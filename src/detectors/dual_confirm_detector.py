"""进球检测器 v4 — 双确认: 篮网运动 + 球颜色检测

只有两个条件同时满足才算进球:
1. 篮网区域运动能量飙升 (球穿过网)
2. 篮筐附近检测到球 (排除球员/相机干扰)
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


class DualConfirmDetector:
    """双确认检测器 v4"""

    BALL_COLOR_RANGES = [
        (np.array([5, 60, 60]), np.array([20, 255, 255])),
        (np.array([0, 50, 50]), np.array([10, 255, 255])),
        (np.array([170, 50, 50]), np.array([180, 255, 255])),
    ]

    def __init__(self, model_path: str, confidence_threshold: float = 0.25):
        self.model = YOLO(model_path)
        self.confidence_threshold = confidence_threshold
        self._last_hoop = None
        self._prev_net_gray = None
        self._motion_history = deque(maxlen=60)

    def _detect_hoop(self, frame: np.ndarray) -> Optional[Tuple]:
        results = self.model(frame, verbose=False)
        best, best_area = None, 0
        for r in results:
            if r.boxes is None: continue
            for box in r.boxes:
                if "hoop" in r.names[int(box.cls[0])].lower():
                    conf = float(box.conf[0])
                    if conf >= self.confidence_threshold:
                        x1,y1,x2,y2 = box.xyxy[0].tolist()
                        area = (x2-x1)*(y2-y1)
                        if area > best_area:
                            best_area = area; best = (x1,y1,x2,y2)
        return best

    def _net_motion_energy(self, frame: np.ndarray, hoop: Tuple) -> float:
        """篮网区域运动能量"""
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = map(int, hoop)
        hw, hh = x2 - x1, y2 - y1
        cx = (x1 + x2) // 2

        nx1 = max(0, cx - int(hw * 0.7))
        nx2 = min(w, cx + int(hw * 0.7))
        ny1 = y2
        ny2 = min(h, y2 + int(hh * 2.5))

        if nx2 <= nx1 or ny2 <= ny1:
            return 0.0

        region = frame[ny1:ny2, nx1:nx2]
        gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)

        if self._prev_net_gray is None or gray.shape != self._prev_net_gray.shape:
            self._prev_net_gray = gray
            return 0.0

        diff = cv2.absdiff(gray, self._prev_net_gray)
        diff = cv2.GaussianBlur(diff, (3, 3), 0)
        energy = float(np.percentile(diff, 90)) / 255.0  # 用90分位数代替均值，更抗噪
        self._prev_net_gray = gray
        return energy

    def _ball_near_hoop(self, frame: np.ndarray, hoop: Tuple) -> bool:
        """检测篮筐附近是否有球"""
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = map(int, hoop)
        cx = (x1 + x2) // 2

        # 搜索框：篮筐周围
        sx1 = max(0, cx - 180)
        sx2 = min(w, cx + 180)
        sy1 = max(0, y1 - 120)
        sy2 = min(h, y2 + 50)

        if sx2 <= sx1 or sy2 <= sy1: return False
        roi = frame[sy1:sy2, sx1:sx2]
        if roi.size == 0: return False

        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        mask = None
        for lo, hi in self.BALL_COLOR_RANGES:
            m = cv2.inRange(hsv, lo, hi)
            mask = m if mask is None else cv2.bitwise_or(mask, m)

        kernel = np.ones((2, 2), np.uint8)
        mask = cv2.erode(mask, kernel, iterations=1)
        mask = cv2.dilate(mask, kernel, iterations=2)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            area = cv2.contourArea(c)
            if area < 4: continue
            ((_, _), r) = cv2.minEnclosingCircle(c)
            if 3 <= r <= 18:
                ca = np.pi * r * r
                if ca > 0 and area / ca > 0.4:
                    return True
        return False

    def detect_video(self, video_path: str, fps: float,
                     sample_every: int = 2, max_frames: int = None,
                     progress_callback=None) -> List[ShotEvent]:
        cap = cv2.VideoCapture(video_path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if max_frames: total = min(total, max_frames)

        events = []
        energy_buf = deque(maxlen=45)
        frame_idx = 0

        while frame_idx < total:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if not ret: break

            hoop = self._detect_hoop(frame)
            if hoop is None:
                frame_idx += sample_every; continue
            self._last_hoop = hoop

            energy = self._net_motion_energy(frame, hoop)
            energy_buf.append(energy)
            has_ball = self._ball_near_hoop(frame, hoop)

            if len(energy_buf) >= 15:
                recent = list(energy_buf)
                baseline = float(np.median(recent[:-3]))
                peak = energy

                # 双确认: 网动能量 > 基线4倍 且 检测到球
                if peak > baseline * 4.0 and peak > 0.03 and has_ball:
                    events.append(ShotEvent(
                        frame_idx=frame_idx,
                        timestamp=frame_idx / fps if fps > 0 else 0,
                        confidence=min(0.95, 0.5 + peak * 8),
                    ))

            if frame_idx % 2000 == 0 and progress_callback:
                progress_callback(frame_idx, total)

            frame_idx += sample_every

        cap.release()
        return self._merge(events, fps)

    def _merge(self, events: List[ShotEvent], fps: float) -> List[ShotEvent]:
        if not events: return events
        events.sort(key=lambda e: e.frame_idx)
        merged, cur = [], [events[0]]
        gap = int(3.0 * fps) if fps > 0 else 90
        for e in events[1:]:
            if e.frame_idx - cur[-1].frame_idx <= gap: cur.append(e)
            else: merged.append(max(cur, key=lambda x: x.confidence)); cur = [e]
        if cur: merged.append(max(cur, key=lambda x: x.confidence))
        return merged
