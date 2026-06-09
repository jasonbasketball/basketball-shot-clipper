"""混合进球检测器 v2 — 球穿过篮筐轨迹检测"""
from dataclasses import dataclass
from typing import List, Optional, Tuple
import cv2
import numpy as np
from ultralytics.models.yolo.model import YOLO


@dataclass
class ShotEvent:
    """进球事件"""
    frame_idx: int
    timestamp: float
    confidence: float
    bbox: Optional[tuple] = None


class HybridShotDetector:
    """混合检测器 v2

    核心改进：不只检测"球靠近篮筐"，而是检测球从上往下**穿过**篮筐平面。

    判断逻辑：
    1. YOLO 检测篮筐 → 确定篮筐中心点 (hoop_center)
    2. 颜色检测找球 → 追踪球的位置 (ball_y)
    3. 球连续满足: 在篮筐上方 → 进入篮筐区域 → 到篮筐下方 → 进球！
    """

    BALL_COLOR_RANGES = [
        (np.array([5, 60, 60]), np.array([20, 255, 255])),
        (np.array([0, 50, 50]), np.array([10, 255, 255])),
        (np.array([170, 50, 50]), np.array([180, 255, 255])),
    ]

    def __init__(
        self,
        model_path: str,
        confidence_threshold: float = 0.5,
        ball_min_radius: int = 3,
        ball_max_radius: int = 20,
    ):
        self.model = YOLO(model_path)
        self.confidence_threshold = confidence_threshold
        self.ball_min_radius = ball_min_radius
        self.ball_max_radius = ball_max_radius
        self._last_hoop_bbox = None
        self._locked_hoop_bbox = None
        self._locked_hoop_area = 0.0

    def detect_frame(
        self, frame: np.ndarray, frame_idx: int
    ) -> Tuple[Optional[Tuple], List[Tuple]]:
        h, w = frame.shape[:2]
        hoop_bbox = self._detect_hoop(frame)
        balls = []

        if hoop_bbox is not None:
            current_area = self._bbox_area(hoop_bbox)
            if self._locked_hoop_bbox is None or current_area >= self._locked_hoop_area:
                self._locked_hoop_bbox = hoop_bbox
                self._locked_hoop_area = current_area
            self._last_hoop_bbox = self._locked_hoop_bbox
            balls = self._detect_ball_near_hoop(frame, self._last_hoop_bbox, w, h)
        elif self._last_hoop_bbox is not None:
            balls = self._detect_ball_near_hoop(frame, self._last_hoop_bbox, w, h)

        return self._last_hoop_bbox, balls

    @staticmethod
    def _bbox_area(bbox: Tuple) -> float:
        x1, y1, x2, y2 = bbox
        return max(0.0, float(x2 - x1)) * max(0.0, float(y2 - y1))

    def _detect_hoop(self, frame: np.ndarray) -> Optional[Tuple]:
        results = self.model(frame, verbose=False)
        best_hoop = None
        best_area = 0
        for r in results:
            if r.boxes is None:
                continue
            for box in r.boxes:
                cls_name = r.names[int(box.cls[0])].lower()
                conf = float(box.conf[0])
                if "hoop" in cls_name and conf >= self.confidence_threshold:
                    x1,y1,x2,y2 = box.xyxy[0].tolist()
                    area = (x2-x1)*(y2-y1)
                    if area > best_area:
                        best_area = area
                        best_hoop = (x1,y1,x2,y2)
        return best_hoop

    def _detect_ball_near_hoop(
        self, frame: np.ndarray, hoop_bbox: Tuple, w: int, h: int
    ) -> List[Tuple]:
        x1, y1, x2, y2 = map(int, hoop_bbox)
        hoop_cx = (x1 + x2) // 2

        # 扩大搜索区域，特别是篮筐上方（球出手到进球经过的区域）
        search_margin = 200
        sx1 = max(0, hoop_cx - search_margin)
        sx2 = min(w, hoop_cx + search_margin)
        sy1 = max(0, y1 - 150)   # 篮筐上方 150px（球出手轨迹）
        sy2 = min(h, y2 + 60)    # 篮筐下方 60px

        if sx2 <= sx1 or sy2 <= sy1:
            return []

        roi = frame[sy1:sy2, sx1:sx2]
        if roi.size == 0:
            return []

        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        combined_mask: Optional[np.ndarray] = None
        for lower, upper in self.BALL_COLOR_RANGES:
            mask = cv2.inRange(hsv, lower, upper)
            combined_mask = mask if combined_mask is None else cv2.bitwise_or(combined_mask, mask)

        if combined_mask is None:
            return []

        kernel = np.ones((3, 3), np.uint8)
        combined_mask = cv2.erode(combined_mask, kernel, iterations=1)
        combined_mask = cv2.dilate(combined_mask, kernel, iterations=2)

        contours, _ = cv2.findContours(combined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        balls = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < 6:
                continue
            ((cx, cy), radius) = cv2.minEnclosingCircle(contour)
            if self.ball_min_radius <= radius <= self.ball_max_radius:
                circle_area = np.pi * radius * radius
                circularity = area / circle_area if circle_area > 0 else 0
                if circularity > 0.35:
                    balls.append((cx + sx1, cy + sy1, radius))
        return balls

    def _ball_relative_to_hoop(self, ball: Tuple, hoop_bbox: Tuple) -> Optional[str]:
        """判断球相对于篮筐的位置: 'above', 'inside', 'below', 或 None(太远)"""
        bx, by, br = ball
        hx1, hy1, hx2, hy2 = hoop_bbox
        hoop_cx = (hx1 + hx2) / 2
        hoop_w = hx2 - hx1
        hoop_cy = (hy1 + hy2) / 2
        hoop_h = hy2 - hy1

        # 水平距离
        dist_x = abs(bx - hoop_cx)
        # 篮筐横向容忍度: 球必须在篮筐宽度 2 倍以内
        if dist_x > hoop_w * 2.0:
            return None

        # 垂直判断: 球相对于篮筐中心的位置
        if by < hoop_cy - hoop_h * 0.3:
            return "above"   # 球明显在篮筐上方
        elif by > hoop_cy + hoop_h * 0.4:
            return "below"   # 球在篮筐下方
        else:
            return "inside"  # 球在篮筐高度范围内

    def detect_video(
        self, video_path: str, fps: float,
        sample_every: int = 3, max_frames: Optional[int] = None,
        progress_callback=None,
    ) -> List[ShotEvent]:
        """检测进球: 球从上到下穿过篮筐平面"""
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if max_frames:
            total_frames = min(total_frames, max_frames)

        events = []
        frame_idx = 0

        # 状态机: idle → above → inside → below(确认进球)
        state = "idle"
        through_frames: List[int] = []
        min_sequence_frames = 2

        while frame_idx < total_frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if not ret:
                break

            hoop_bbox, balls = self.detect_frame(frame, frame_idx)
            if hoop_bbox is None:
                frame_idx += sample_every
                continue

            # 找最接近篮筐的球
            best_ball = None
            best_dist = float("inf")
            for ball in balls:
                pos = self._ball_relative_to_hoop(ball, hoop_bbox)
                if pos is not None:
                    bx, by, _ = ball
                    hx1, hy1, hx2, hy2 = hoop_bbox
                    hoop_cx = (hx1 + hx2) / 2
                    hoop_cy = (hy1 + hy2) / 2
                    dist = np.sqrt((bx - hoop_cx)**2 + (by - hoop_cy)**2)
                    if dist < best_dist:
                        best_dist = dist
                        best_ball = (ball, pos)

            if best_ball is None:
                state = "idle"
                through_frames = []
                frame_idx += sample_every
                continue

            ball, pos = best_ball

            if state == "idle":
                if pos == "above":
                    state = "above"
                    through_frames = [frame_idx]
                else:
                    through_frames = []

            elif state == "above":
                if pos == "above":
                    through_frames.append(frame_idx)
                elif pos == "inside" and len(through_frames) >= 1:
                    state = "inside"
                    through_frames.append(frame_idx)
                else:
                    state = "idle"
                    through_frames = []

            elif state == "inside":
                if pos == "below":
                    through_frames.append(frame_idx)
                    if len(through_frames) >= min_sequence_frames:
                        events.append(ShotEvent(
                            frame_idx=frame_idx,
                            timestamp=frame_idx / fps if fps > 0 else 0,
                            confidence=min(0.9, 0.65 + len(through_frames) * 0.05),
                        ))
                    state = "idle"
                    through_frames = []
                elif pos == "inside":
                    through_frames.append(frame_idx)
                else:
                    state = "idle"
                    through_frames = []

            if frame_idx % 1500 == 0 and progress_callback:
                progress_callback(frame_idx, total_frames)

            frame_idx += sample_every

        cap.release()
        events = self._merge_events(events, fps)
        return events

    def _merge_events(self, events: List[ShotEvent], fps: float) -> List[ShotEvent]:
        """合并同一进球的多次检测"""
        if not events:
            return events
        events.sort(key=lambda e: e.frame_idx)
        merged = []
        current = [events[0]]
        min_gap = int(5.0 * fps) if fps > 0 else 150

        for e in events[1:]:
            if e.frame_idx - current[-1].frame_idx <= min_gap:
                current.append(e)
            else:
                best = max(current, key=lambda x: x.confidence)
                merged.append(best)
                current = [e]
        if current:
            best = max(current, key=lambda x: x.confidence)
            merged.append(best)
        return merged
