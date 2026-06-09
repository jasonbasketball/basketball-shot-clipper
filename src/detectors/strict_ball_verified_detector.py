"""进球检测 v6 — 严格网动 + YOLO球验证

核心逻辑：
1. 检测篮网区域运动峰值（跟v5一样的严格阈值）
2. 但必须同时满足：YOLO模型在该帧附近检测到 Basketball（球）
3. 球必须在篮筐附近才计数

这比v4的颜色检测可靠得多 —— YOLO专门训练过篮球检测。
"""
from dataclasses import dataclass
from typing import List, Optional, Tuple
from collections import deque
import cv2
import numpy as np
from ultralytics import YOLO


@dataclass
class ShotEvent:
    frame_idx: int
    timestamp: float
    confidence: float


class StrictBallVerifiedDetector:
    """v6: 严格网动 + YOLO篮球验证"""

    def __init__(self, model_path: str, confidence_threshold: float = 0.25):
        self.model = YOLO(model_path)
        self.confidence_threshold = confidence_threshold
        self._last_hoop = None
        self._prev_net_gray = None

    def _detect_hoop_and_ball(self, frame: np.ndarray) -> Tuple[Optional[Tuple], bool]:
        """检测篮筐和球，返回 (hoop_bbox, has_ball_near_hoop)"""
        results = self.model(frame, verbose=False)
        best_hoop = None
        best_hoop_conf = 0
        balls = []  # list of (cx, cy, conf)
        
        for r in results:
            if r.boxes is None:
                continue
            for box in r.boxes:
                cls_name = r.names[int(box.cls[0])].lower()
                conf = float(box.conf[0])
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                
                if "hoop" in cls_name and conf >= self.confidence_threshold:
                    if conf > best_hoop_conf:
                        best_hoop_conf = conf
                        best_hoop = (x1, y1, x2, y2)
                elif "basketball" in cls_name and conf >= 0.3:  # 球可以低一点阈值
                    balls.append((cx, cy, conf))
        
        # 检查是否有球在篮筐附近
        has_ball = False
        if best_hoop is not None and balls:
            hx1, hy1, hx2, hy2 = best_hoop
            hoop_cx = (hx1 + hx2) / 2
            hoop_cy = (hy1 + hy2) / 2
            hoop_w = hx2 - hx1
            hoop_h = hy2 - hy1
            
            for bx, by, bconf in balls:
                dist_x = abs(bx - hoop_cx)
                dist_y = abs(by - hoop_cy)
                # 球在篮筐水平2倍宽度、垂直1.5倍高度范围内
                if dist_x < hoop_w * 2.5 and dist_y < hoop_h * 2.0:
                    has_ball = True
                    break
        
        return best_hoop, has_ball

    def _net_motion(self, frame: np.ndarray, hoop: Tuple) -> float:
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = map(int, hoop)
        hw, hh = x2 - x1, y2 - y1
        cx = (x1 + x2) // 2
        nx1, nx2 = max(0, cx - int(hw*0.6)), min(w, cx + int(hw*0.6))
        ny1, ny2 = y2, min(h, y2 + int(hh*2.0))
        if nx2 <= nx1 or ny2 <= ny1:
            return 0.0
        region = frame[ny1:ny2, nx1:nx2]
        gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
        if self._prev_net_gray is None or gray.shape != self._prev_net_gray.shape:
            self._prev_net_gray = gray
            return 0.0
        diff = cv2.absdiff(gray, self._prev_net_gray)
        diff = cv2.GaussianBlur(diff, (5, 5), 0)
        energy = float(np.percentile(diff, 95)) / 255.0
        self._prev_net_gray = gray
        return energy

    def detect_video(self, video_path: str, fps: float,
                     sample_every: int = 2, max_frames: int = None,
                     progress_callback=None) -> List[ShotEvent]:
        cap = cv2.VideoCapture(video_path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if max_frames:
            total = min(total, max_frames)

        events = []
        energy_hist = deque(maxlen=90)
        frame_idx = 0
        last_event_frame = -999
        min_gap_frames = int(15.0 * fps)

        # 追踪球的状态：每帧记录是否有球在篮筐附近
        ball_near_history = deque(maxlen=30)

        while frame_idx < total:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if not ret:
                break

            hoop, has_ball = self._detect_hoop_and_ball(frame)
            ball_near_history.append(has_ball)
            
            if hoop is None:
                frame_idx += sample_every
                continue
            self._last_hoop = hoop

            energy = self._net_motion(frame, hoop)
            energy_hist.append(energy)

            if len(energy_hist) >= 30 and frame_idx - last_event_frame > min_gap_frames:
                recent = list(energy_hist)
                baseline_vals = recent[:-5]
                if baseline_vals:
                    baseline = float(np.median(baseline_vals))
                    mad = float(np.median(np.abs(np.array(baseline_vals) - baseline)))
                    threshold = baseline + max(8.0 * mad, 0.06)

                    if energy > threshold and energy > 0.05:
                        prev_2 = recent[-3] if len(recent) >= 3 else 0
                        if prev_2 < threshold * 0.7:
                            # 关键: 检查最近N帧内是否有球在篮筐附近
                            ball_seen = any(list(ball_near_history)[-10:])
                            
                            if ball_seen:
                                events.append(ShotEvent(
                                    frame_idx=frame_idx,
                                    timestamp=frame_idx / fps if fps > 0 else 0,
                                    confidence=min(0.95, 0.6 + energy * 3),
                                ))
                                last_event_frame = frame_idx

            if frame_idx % 2000 == 0 and progress_callback:
                progress_callback(frame_idx, total)

            frame_idx += sample_every

        cap.release()
        return events
