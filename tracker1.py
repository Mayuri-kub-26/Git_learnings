import logging
import threading
import os
import numpy as np
import cv2
from collections import deque
from src.core.config import cfg

logger = logging.getLogger(__name__)

try:
    from src.detection.bytetracker.byte_tracker import BYTETracker
except (ImportError, ModuleNotFoundError) as e:
    logger.warning(f"BYTETracker could not be loaded: {e}")
    BYTETracker = None

class NanoTracker:
    """
    High-performance single object tracker using OpenCV's TrackerNano (ONNX)
    """
    def __init__(self):
        self.tracker = None
        self.bbox = None
        self.last_known_bbox = None
        self.frames_lost = 0
        self.max_lost_frames = 30
        
        # Paths to ONNX models
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        self.backbone_path = os.path.join(base_dir, "models", "nanotrack_backbone.onnx")
        self.head_path = os.path.join(base_dir, "models", "nanotrack_head.onnx")
        
    def init(self, frame, bbox):
        """Initialize tracker with bounding box"""
        try:
            params = cv2.TrackerNano_Params()
            params.backbone = self.backbone_path
            params.neckhead = self.head_path
            params.backend = cv2.dnn.DNN_BACKEND_OPENCV
            params.target = cv2.dnn.DNN_TARGET_CPU
            
            self.tracker = cv2.TrackerNano_create(params)
            self.tracker.init(frame, bbox)
            self.bbox = bbox
            self.last_known_bbox = bbox
            self.frames_lost = 0
            return True
        except Exception as e:
            logger.error(f"Failed to initialize NanoTracker: {e}")
            return False
    
    def update(self, frame):
        """Update tracker and handle lost tracking"""
        if self.tracker is None:
            return False, None
        
        try:
            success, bbox = self.tracker.update(frame)
            
            if success:
                self.bbox = bbox
                self.last_known_bbox = bbox
                self.frames_lost = 0
                return True, bbox
        except Exception as e:
            logger.error(f"NanoTracker update failed: {e}")
        
        self.frames_lost += 1
        return False, None
    
    def stop(self):
        """Stop tracking"""
        self.tracker = None
        self.bbox = None


class ObjectTracker:
    def __init__(self, detector=None):
        self.tracker_type = cfg.get("tracking.tracker_type", "NANO")
        self.tracker = None
        self.tracking_active = False
        self.detector = detector
        self.tracked_id = None
        self.lock = threading.Lock()
        
        # Auto-recovery settings
        self.auto_recover = cfg.get("tracking.auto_recover", True)
        self.recovery_attempts = 0
        self.max_recovery_attempts = 5
        self.frames_since_lost = 0
        # Status information
        self.last_valid_bbox = None
        self.current_confidence = 0.0
        self.status = "IDLE"
        
        # Template matching for re-detection
        self.template = None
        self.template_bbox = None
        
        # Motion prediction
        self.velocity = (0, 0)
        
        # ByteTracker args
        class Args:
            track_thresh = cfg.get("tracking.bytetracker.track_thresh", 0.1)
            track_buffer = cfg.get("tracking.bytetracker.track_buffer", 30)
            match_thresh = cfg.get("tracking.bytetracker.match_thresh", 0.9)
            mot20 = cfg.get("tracking.bytetracker.mot20", False)
        self.byte_args = Args()

    def _create_tracker(self):
        if self.tracker_type == 'NANO':
            return NanoTracker()
        elif self.tracker_type == 'CSRT':
            return cv2.TrackerCSRT_create()
        elif self.tracker_type == 'KCF':
            return cv2.TrackerKCF_create()
        elif self.tracker_type == 'MOSSE':
            return cv2.legacy.TrackerMOSSE_create()
        elif self.tracker_type == 'BYTE':
            return BYTETracker(self.byte_args)
        else:
            return NanoTracker()

    def _extract_template(self, frame, bbox):
        """Extract template from frame for re-detection"""
        x, y, w, h = [int(v) for v in bbox]
        if x >= 0 and y >= 0 and x + w <= frame.shape[1] and y + h <= frame.shape[0]:
            self.template = frame[y:y+h, x:x+w].copy()
            self.template_bbox = (w, h)
            return True
        return False

    def _attempt_redetection(self, frame):
        """
        Attempt to re-detect lost object using template matching
        """
        if self.template is None or self.tracker_type == 'BYTE':
            return False, None
        
        # Get search area for re-detection
        if self.last_valid_bbox:
            x, y, w, h = self.last_valid_bbox
            # Expand search area
            expansion = 2.0 + (self.frames_since_lost / 30)
            search_w = int(w * expansion)
            search_h = int(h * expansion)
            search_x = max(0, int(x - search_w/2))
            search_y = max(0, int(y - search_h/2))
            search_area = (search_x, search_y, 
                          min(search_w, frame.shape[1] - search_x),
                          min(search_h, frame.shape[0] - search_y))
        else:
            search_area = None
        
        # Use full frame if no search area or object might be anywhere
        if search_area is None or self.frames_since_lost > 30:
            search_frame = frame
            offset_x, offset_y = 0, 0
        else:
            sx, sy, sw, sh = search_area
            search_frame = frame[sy:sy+sh, sx:sx+sw]
            offset_x, offset_y = sx, sy
        
        # Template matching
        if search_frame.shape[0] < self.template.shape[0] or \
           search_frame.shape[1] < self.template.shape[1]:
            return False, None
        
        # Use normalized cross-correlation
        result = cv2.matchTemplate(search_frame, self.template, cv2.TM_CCOEFF_NORMED)
        min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(result)
        
        # Threshold for re-detection (Higher is more stable)
        threshold = 0.85 - (self.frames_since_lost * 0.005)  # More strict initially
        threshold = max(0.65, threshold)  # Minimum threshold high to prevent shifting
        
        if max_val > threshold:
            # Found match
            tw, th = self.template_bbox
            x = max_loc[0] + offset_x
            y = max_loc[1] + offset_y
            
            # Additional size/aspect ratio validation to prevent "shifting" to background
            current_ratio = tw / th
            orig_ratio = self.template_bbox[0] / self.template_bbox[1]
            if 0.8 < (current_ratio / orig_ratio) < 1.2:
                return True, (x, y, tw, th)
        
        return False, None

    def init(self, frame, bbox):
        """Initialize tracker with frame and bbox (x, y, w, h)"""
        with self.lock:
            self.tracker = self._create_tracker()
            self.tracking_active = True
            self.recovery_attempts = 0
            self.frames_since_lost = 0
            self.last_valid_bbox = bbox
            
            # Extract template for re-detection
            self._extract_template(frame, bbox)
            
            if self.tracker_type == 'BYTE':
                if self.detector:
                    detections = self.detector.detect(frame)
                    x, y, w, h = bbox
                    mx, my = x + w/2, y + h/2
                    
                    min_dist = float('inf')
                    best_id = None
                    
                    formatted_dets = []
                    for label, score, (dx, dy, dw, dh) in detections:
                        formatted_dets.append([dx, dy, dx+dw, dy+dh, score])
                    
                    if formatted_dets:
                        dets_np = np.array(formatted_dets, dtype=float)
                        online_targets = self.tracker.update(dets_np)
                        
                        for t in online_targets:
                            tx, ty, tw, th = t.tlwh
                            tcx, tcy = tx + tw/2, ty + th/2
                            dist = ((tcx - mx)**2 + (tcy - my)**2)**0.5
                            
                            if dist < min_dist:
                                min_dist = dist
                                best_id = t.track_id
                        
                        if best_id is not None and min_dist < 100:
                            self.tracked_id = best_id
                            logger.info(f"ByteTracker locked on ID: {self.tracked_id}")
                        else:
                            logger.warning("ByteTracker could not match init bbox to an object ID")
                            self.tracking_active = False
                else:
                    logger.error("ByteTracker requires a detector!")
                    self.tracking_active = False
            
            else:
                self.tracker.init(frame, bbox)
                
            logger.info(f"Tracker initialized ({self.tracker_type}) with auto-recovery")

    def update(self, frame):
        """Update tracker with automatic re-detection and occlusion handling"""
        
        # For ByteTracker, need detections first
        detections = None
        if self.tracker_type == 'BYTE' and self.detector and self.tracking_active:
            detections = self.detector.detect(frame)

        with self.lock:
            if not self.tracking_active or self.tracker is None:
                return False, None
            
            # ByteTracker update
            if self.tracker_type == 'BYTE':
                if not detections:
                    self.frames_since_lost += 1
                    return False, None
                
                formatted_dets = []
                for label, score, (x, y, w, h) in detections:
                    formatted_dets.append([x, y, x+w, y+h, score])
                
                if not formatted_dets:
                    formatted_dets = np.empty((0, 5))
                else:
                    formatted_dets = np.array(formatted_dets, dtype=float)

                online_targets = self.tracker.update(formatted_dets)
                
                for t in online_targets:
                    if t.track_id == self.tracked_id:
                        x, y, w, h = t.tlwh
                        self.last_valid_bbox = (x, y, w, h)
                        self.frames_since_lost = 0
                        return True, (x, y, w, h)
                
                self.frames_since_lost += 1
                return False, None
            
            # Standard tracker update (Nano, CSRT, etc.)
            success, bbox = self.tracker.update(frame)
            
            # --- REAL-TIME VERIFICATION ---
            # Even if tracker says "success", verify it matches the ORIGINAL template
            if success and self.template is not None:
                x, y, w, h = [int(v) for v in bbox]
                if x >= 0 and y >= 0 and x+w <= frame.shape[1] and y+h <= frame.shape[0]:
                    roi = frame[y:y+h, x:x+w]
                    
                    # SCALE-INVARIANT VERIFICATION: Resize ROI to match template shape
                    # This allows tracking even if the object gets closer or further away
                    try:
                        roi_resized = cv2.resize(roi, (self.template.shape[1], self.template.shape[0]))
                        res = cv2.matchTemplate(roi_resized, self.template, cv2.TM_CCOEFF_NORMED)
                        _, max_val, _, _ = cv2.minMaxLoc(res)
                        self.current_confidence = max_val
                        
                        # Use 0.55 for persistence (handles light/angle changes better)
                        # but still rejects completely different objects (shifts)
                        if max_val < 0.55:
                            success = False
                    except Exception:
                        success = False
                        self.current_confidence = 0.0
                else:
                    self.current_confidence = 0.0
                    success = False
            # ------------------------------

            if success:
                self.status = "TRACKING"
                # Calculate velocity for motion prediction during occlusion
                if self.last_valid_bbox:
                    lx, ly, lw, lh = self.last_valid_bbox
                    cx, cy, cw, ch = bbox
                    # Use smoothing for velocity to avoid noise
                    alpha = 0.3
                    nvx = cx - lx
                    nvy = cy - ly
                    self.velocity = (alpha * nvx + (1-alpha) * self.velocity[0],
                                   alpha * nvy + (1-alpha) * self.velocity[1])
                
                self.last_valid_bbox = bbox
                self.frames_since_lost = 0
                self.recovery_attempts = 0
                return True, bbox
            
            # Tracking lost - attempt motion prediction or auto-recovery
            self.frames_since_lost += 1
            self.status = "SEARCHING" if self.frames_since_lost < 60 else "LOST"
            
            # Motion prediction: if we just lost it, keep moving the box
            if self.frames_since_lost < 45 and self.last_valid_bbox: # Increased to 1.5s
                vx, vy = self.velocity
                lx, ly, lw, lh = self.last_valid_bbox
                predicted_bbox = (lx + vx, ly + vy, lw, lh)
                # Keep the predicted box within bounds
                self.last_valid_bbox = (max(0, predicted_bbox[0]), max(0, predicted_bbox[1]), lw, lh)
            
            if self.auto_recover:
                # Try to re-detect 
                redetected, new_bbox = self._attempt_redetection(frame)
                
                if redetected:
                    logger.info("Object re-detected (Overlap/Occlusion resolved)")
                    # Reinitialize tracker with new bbox
                    self.tracker = self._create_tracker()
                    self.tracker.init(frame, new_bbox)
                    
                    self.last_valid_bbox = new_bbox
                    self.frames_since_lost = 0
                    self.velocity = (0, 0)
                    
                    return True, new_bbox
            
            return False, None

    def stop(self):
        """Stop tracking"""
        with self.lock:
            if isinstance(self.tracker, NanoTracker):
                self.tracker.stop()
            self.tracker = None
            self.tracking_active = False
            self.tracked_id = None
            self.template = None
            self.last_valid_bbox = None
            self.frames_since_lost = 0
