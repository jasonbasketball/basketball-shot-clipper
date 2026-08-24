"""进球检测器 — 检测球穿过篮网的瞬间"""
from dataclasses import dataclass
from typing import List, Optional
import cv2
import numpy as np


@dataclass
class ShotEvent:
    """进球事件"""
    frame_idx: int
    timestamp: float
    confidence: float
    bbox: Optional[tuple] = None  # (x1, y1, x2, y2)


class ShotDetector:
    """进球检测器

    支持两种检测方式:
    1. model — 使用 YOLO 模型检测 "ball-in-basket" 或 "made_shot" 类
    2. trajectory — 基于颜色检测 + 轨迹分析的传统 CV 方法
    """

    # 进球相关类别关键词
    SHOT_KEYWORDS = [
        "ball-in-basket", "made_shot", "basket", "swish",
        "score", "ball_in_basket", "made-shot", "sports ball",
    ]

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        confidence_threshold: float = 0.5,
        method: str = "model",
        ball_color_lower: tuple = (5, 100, 100),
        ball_color_upper: tuple = (25, 255, 255),
    ):
        self.method = method
        self.confidence_threshold = confidence_threshold
        self.ball_color_lower = ball_color_lower
        self.ball_color_upper = ball_color_upper

        if method == "model":
            from ultralytics import YOLO
            self.model = YOLO(model_path)
        else:
            self.model = None

        # 轨迹法用：记录球的运动历史
        self.trajectory_history: List[tuple] = []  # [(frame_idx, x, y), ...]

    def detect_frame(self, frame: np.ndarray, frame_idx: int) -> List[ShotEvent]:
        """检测单帧中是否有进球"""
        if self.method == "model":
            return self._detect_with_model(frame, frame_idx)
        else:
            return self._detect_with_trajectory(frame, frame_idx)

    def _detect_with_model(
        self, frame: np.ndarray, frame_idx: int
    ) -> List[ShotEvent]:
        """使用 YOLO 模型检测进球"""
        results = self.model(frame, verbose=False)
        events = []
        frame_h, frame_w = frame.shape[:2]

        for result in results:
            if result.boxes is None:
                continue
            for box in result.boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                cls_name = result.names[cls_id].lower()

                if conf < self.confidence_threshold:
                    continue

                x1, y1, x2, y2 = box.xyxy[0].tolist()
                ball_center_y = (y1 + y2) / 2

                # "sports ball" 需要在上半部分 (靠近篮筐) 才算进球
                if "sports ball" in cls_name:
                    if ball_center_y < frame_h * 0.45:
                        events.append(ShotEvent(
                            frame_idx=frame_idx,
                            timestamp=0.0,
                            confidence=conf,
                            bbox=(x1, y1, x2, y2),
                        ))
                elif any(k in cls_name for k in self.SHOT_KEYWORDS):
                    events.append(ShotEvent(
                        frame_idx=frame_idx,
                        timestamp=0.0,
                        confidence=conf,
                        bbox=(x1, y1, x2, y2),
                    ))
        return events

    def _detect_with_trajectory(
        self, frame: np.ndarray, frame_idx: int
    ) -> List[ShotEvent]:
        """基于球颜色检测 + 轨迹分析的传统 CV 方法"""
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        lower = np.array(self.ball_color_lower)
        upper = np.array(self.ball_color_upper)
        mask = cv2.inRange(hsv, lower, upper)

        # 形态学去噪
        mask = cv2.erode(mask, None, iterations=2)
        mask = cv2.dilate(mask, None, iterations=2)

        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        events = []
        for contour in contours:
            if cv2.contourArea(contour) < 10:
                continue
            ((x, y), radius) = cv2.minEnclosingCircle(contour)
            if 5 < radius < 50:  # 篮球大小范围
                self.trajectory_history.append((frame_idx, x, y))

        # 保留最近 90 帧的轨迹 (约 3 秒)
        self.trajectory_history = [
            t for t in self.trajectory_history
            if frame_idx - t[0] < 90
        ]

        # 检测轨迹下降穿过篮筐区域 (简化为 y 坐标突降)
        if len(self.trajectory_history) >= 5:
            recent = self.trajectory_history[-5:]
            y_values = [t[2] for t in recent]
            # 球在下降: y 持续增大
            if all(y_values[i] < y_values[i+1] for i in range(len(y_values)-1)):
                # 篮筐假设在图像上半部分 (y < 0.4 * height)
                mid_y = recent[2][2]
                if mid_y < 0.4 * frame.shape[0]:
                    events.append(ShotEvent(
                        frame_idx=frame_idx,
                        timestamp=0.0,
                        confidence=0.7,
                    ))

        return events

    def detect_video(
        self,
        video_path: str,
        fps: float,
        sample_every: int = 1,
        progress_callback=None,
        max_frames: int = None,
    ) -> List[ShotEvent]:
        """检测整个视频中的进球

        Args:
            video_path: 视频文件路径
            fps: 帧率
            sample_every: 每隔多少帧检测一次
            progress_callback: 进度回调 fn(current_frame, total_frames)
            max_frames: 最多处理帧数 (用于快速测试)

        Returns:
            按帧索引排序的进球事件列表
        """
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if max_frames:
            total_frames = min(total_frames, max_frames)
        events = []
        frame_idx = 0

        while frame_idx < total_frames:
            # 跳到目标帧
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if not ret:
                # 回退到顺序读取
                break

            frame_events = self.detect_frame(frame, frame_idx)
            for e in frame_events:
                e.timestamp = frame_idx / fps if fps > 0 else 0.0
            events.extend(frame_events)

            if progress_callback and frame_idx % 500 == 0:
                progress_callback(frame_idx, total_frames)

            frame_idx += sample_every

        cap.release()

        # 合并相邻检测 (同一进球可能跨多帧)
        events = self._merge_adjacent_events(events, fps, min_gap_seconds=2.0)

        return events

    def _merge_adjacent_events(
        self,
        events: List[ShotEvent],
        fps: float,
        min_gap_seconds: float = 2.0,
    ) -> List[ShotEvent]:
        """合并属于同一个进球的连续检测帧"""
        if not events:
            return events

        events.sort(key=lambda e: e.frame_idx)
        merged = []
        current_group = [events[0]]

        min_gap_frames = int(min_gap_seconds * fps) if fps > 0 else 60

        for event in events[1:]:
            if event.frame_idx - current_group[-1].frame_idx <= min_gap_frames:
                current_group.append(event)
            else:
                # 取置信度最高的作为代表
                best = max(current_group, key=lambda e: e.confidence)
                merged.append(best)
                current_group = [event]

        if current_group:
            best = max(current_group, key=lambda e: e.confidence)
            merged.append(best)

        return merged
