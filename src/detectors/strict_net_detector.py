"""进球检测 v5 — 极致严格的篮网运动峰值检测

只抓最剧烈的篮网运动: 阈值高、间隔大、要求前静后动。
在960x544分辨率下球太小无法可靠检测, 转而依赖唯一可靠的物理信号: 篮网被剧烈扰动。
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


class StrictNetDetector:
    """极致严格网动检测 v5"""

    def __init__(self, model_path: str, confidence_threshold: float = 0.25):
        self.model = YOLO(model_path)
        self.confidence_threshold = confidence_threshold
        self._last_hoop = None
        self._prev_net_gray = None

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
                        area = (x2-x1) * (y2-y1)
                        if area > best_area:
                            best_area = area; best = (x1,y1,x2,y2)
        return best

    def _net_motion(self, frame: np.ndarray, hoop: Tuple) -> float:
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = map(int, hoop)
        hw, hh = x2 - x1, y2 - y1
        cx = (x1 + x2) // 2
        nx1, nx2 = max(0, cx - int(hw*0.6)), min(w, cx + int(hw*0.6))
        ny1, ny2 = y2, min(h, y2 + int(hh*2.0))
        if nx2 <= nx1 or ny2 <= ny1: return 0.0
        region = frame[ny1:ny2, nx1:nx2]
        gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
        if self._prev_net_gray is None or gray.shape != self._prev_net_gray.shape:
            self._prev_net_gray = gray; return 0.0
        diff = cv2.absdiff(gray, self._prev_net_gray)
        diff = cv2.GaussianBlur(diff, (5,5), 0)
        energy = float(np.percentile(diff, 95)) / 255.0
        self._prev_net_gray = gray
        return energy

    def detect_video(self, video_path: str, fps: float,
                     sample_every: int = 2, max_frames: int = None,
                     progress_callback=None) -> List[ShotEvent]:
        cap = cv2.VideoCapture(video_path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if max_frames: total = min(total, max_frames)

        events = []
        energy_hist = deque(maxlen=90)  # 3秒历史
        frame_idx = 0
        last_event_frame = -999
        min_gap_frames = int(15.0 * fps)  # 至少15秒间隔

        while frame_idx < total:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if not ret: break

            hoop = self._detect_hoop(frame)
            if hoop is None:
                frame_idx += sample_every; continue
            self._last_hoop = hoop

            energy = self._net_motion(frame, hoop)
            energy_hist.append(energy)

            if len(energy_hist) >= 30 and frame_idx - last_event_frame > min_gap_frames:
                recent = list(energy_hist)
                # 前25帧作为基线 (排除最近5帧)
                baseline_vals = recent[:-5]
                if baseline_vals:
                    baseline = float(np.median(baseline_vals))
                    mad = float(np.median(np.abs(np.array(baseline_vals) - baseline)))
                    threshold = baseline + max(8.0 * mad, 0.06)

                    # 当前能量远超基线 且 处于上升沿(前两帧较低)
                    if energy > threshold and energy > 0.05:
                        prev_2 = recent[-3] if len(recent) >= 3 else 0
                        if prev_2 < threshold * 0.7:  # 确认是突发的峰值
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
        return events  # 不再合并，每个独立事件都是真的
