"""Classical-DIP vehicle detector: MOG2 + morphology + perspective-aware contours."""
import cv2
import numpy as np


class VehicleDetector:
    def __init__(self, history=400, var_threshold=24, learning_rate=0.001,
                 warmup_frames=45, close_k=7, open_k=3,
                 far_min_area=45, near_min_area=260, max_area_frac=0.20,
                 min_width=5, min_height=5):
        self.bg = cv2.createBackgroundSubtractorMOG2(
            history=history, varThreshold=var_threshold, detectShadows=True)
        self.learning_rate = learning_rate
        self.warmup_frames = warmup_frames
        self.far_min_area = far_min_area
        self.near_min_area = near_min_area
        self.max_area_frac = max_area_frac
        self.min_width = min_width
        self.min_height = min_height
        self.k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_k, open_k))
        self.k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k))
        self.frames_seen = 0

    def get_mask(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        raw = self.bg.apply(gray, learningRate=self.learning_rate)
        self.frames_seen += 1
        # Keep definite foreground only; MOG2 shadow pixels have value 127.
        mask = cv2.inRange(raw, 200, 255)
        if self.frames_seen <= self.warmup_frames:
            return np.zeros_like(mask)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.k_open)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.k_close)
        return mask

    def find_vehicles(self, mask):
        binary = np.where(np.asarray(mask, dtype=np.uint8) > 0, 255, 0).astype(np.uint8)
        height, width = binary.shape[:2]
        max_area = self.max_area_frac * height * width
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections = []
        for contour in contours:
            area = cv2.contourArea(contour)
            x, y, w, h = cv2.boundingRect(contour)
            center_y = y + h / 2.0
            # Perspective compensation: smaller blobs are accepted near the horizon.
            position = np.clip(center_y / max(height - 1, 1), 0.0, 1.0)
            min_area = self.far_min_area + position * (self.near_min_area - self.far_min_area)
            if area < min_area or area > max_area:
                continue
            if w < self.min_width or h < self.min_height:
                continue
            aspect = w / float(max(h, 1))
            # Broad guard only; this cannot perfectly distinguish people from vehicles.
            if aspect < 0.35 or aspect > 4.5:
                continue
            detections.append({"x": int(x), "y": int(y), "w": int(w),
                               "h": int(h), "area": float(area)})
        return detections, binary

    def __call__(self, frame, mask=None):
        if mask is None:
            mask = self.get_mask(frame)
        return self.find_vehicles(mask)
