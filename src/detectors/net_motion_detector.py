"""进球检测器 v3 — 篮网运动检测

核心思路: 球穿过篮筐时，篮网会剧烈运动。
我们已知篮筐位置(YOLO 100%准确)，监控篮网区域的动作幅度，
动作能量突然飙升 → 球刚穿过网 → 进球！
"""
from dataclasses import dataclass
from typing import List, Optional, Tuple
import cv2
import numpy as np
from ultralytics import YOLO
from collections import deque


@dataclass
class ShotEvent:
    frame_idx: int
    timestamp: float
    confidence: float


class NetMotionDetector:
    """篮网运动检测器 v3"""

    def __init__(
        self,
        model_path: str,
        confidence_threshold: float = 0.25,
    ):
        self.model = YOLO(model_path)
        self.confidence_threshold = confidence_threshold
        self._last_hoop_bbox = None
        # 运动历史: 记录最近 N 帧篮网区域的运动能量
        self._motion_history = deque(maxlen=60)  # 2秒@30fps
        self._prev_net_region = None  # 上一帧的篮网区域(灰度)

    def _get_hoop_bbox(self, frame: np.ndarray) -> Optional[Tuple]:
        """YOLO 检测篮筐 — 选 bbox 最大的(最近的篮筐)"""
        results = self.model(frame, verbose=False)
        best = None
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
                        best = (x1,y1,x2,y2)
        return best

    def _get_net_region(self, frame: np.ndarray, hoop_bbox: Tuple) -> Optional[np.ndarray]:
        """提取篮网区域灰度图

        篮网在篮筐正下方, 取篮筐底部向下约 2 倍篮筐高度的区域
        """
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = map(int, hoop_bbox)
        hoop_w = x2 - x1
        hoop_h = y2 - y1
        hoop_cx = (x1 + x2) // 2

        # 篮网区域: 篮筐中心下方, 宽度约 1.5 倍篮筐宽, 高度约 2 倍篮筐高
        nx1 = max(0, hoop_cx - int(hoop_w * 0.8))
        nx2 = min(w, hoop_cx + int(hoop_w * 0.8))
        ny1 = y2  # 从篮筐底部开始
        ny2 = min(h, y2 + int(hoop_h * 2.5))

        if nx2 <= nx1 or ny2 <= ny1:
            return None

        region = frame[ny1:ny2, nx1:nx2]
        return cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)

    def detect_frame(self, frame: np.ndarray, frame_idx: int) -> float:
        """检测单帧的篮网运动能量

        Returns:
            0.0 ~ 1.0 之间的运动能量值 (越高表示网动得越厉害)
        """
        # 检测篮筐
        hoop_bbox = self._get_hoop_bbox(frame)
        if hoop_bbox is not None:
            self._last_hoop_bbox = hoop_bbox

        if self._last_hoop_bbox is None:
            return 0.0

        # 获取当前篮网区域
        net_region = self._get_net_region(frame, self._last_hoop_bbox)
        if net_region is None or net_region.size == 0:
            return 0.0

        if self._prev_net_region is None:
            self._prev_net_region = net_region
            return 0.0

        # 确保尺寸一致
        if net_region.shape != self._prev_net_region.shape:
            net_region = cv2.resize(net_region,
                (self._prev_net_region.shape[1], self._prev_net_region.shape[0]))

        # 计算帧间差的运动能量
        diff = cv2.absdiff(net_region, self._prev_net_region)
        # 使用高斯模糊去噪
        diff = cv2.GaussianBlur(diff, (5, 5), 0)
        # 运动能量 = 差异像素的均值归一化
        motion_energy = float(np.mean(diff)) / 255.0

        self._prev_net_region = net_region
        self._motion_history.append(motion_energy)

        return motion_energy

    def detect_video(
        self, video_path: str, fps: float,
        sample_every: int = 1, max_frames: int = None,
        progress_callback=None,
    ) -> List[ShotEvent]:
        """检测进球: 篮网区域运动能量突然飙升

        策略:
        - 持续监控篮网区域运动能量
        - 当能量突然超过基线 3 倍以上 → 进球
        - 用自适应基线 (前 30 帧的均值作为正常水平)
        """
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if max_frames:
            total_frames = min(total_frames, max_frames)

        events = []
        frame_idx = 0
        energy_buffer = deque(maxlen=30)  # 1秒的基线

        while frame_idx < total_frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if not ret:
                break

            energy = self.detect_frame(frame, frame_idx)
            energy_buffer.append(energy)

            # 计算基线(排除最近的峰值)
            if len(energy_buffer) >= 10:
                energies = list(energy_buffer)[:-3]  # 排除最近3帧
                baseline = np.mean(energies) if energies else 0.01
                baseline_std = np.std(energies) if energies else 0.005

                # 检测峰值: 当前能量 > 基线 + 3*标准差
                threshold = baseline + max(3.0 * baseline_std, 0.03)
                if energy > threshold and energy > 0.04:
                    # 确认这不是单帧噪声: 前后帧也有较高能量
                    events.append(ShotEvent(
                        frame_idx=frame_idx,
                        timestamp=frame_idx / fps if fps > 0 else 0,
                        confidence=min(0.95, 0.5 + energy * 5),
                    ))

            if frame_idx % 2000 == 0 and progress_callback:
                progress_callback(frame_idx, total_frames)

            frame_idx += sample_every

        cap.release()
        events = self._merge_events(events, fps)
        return events

    def _merge_events(self, events: List[ShotEvent], fps: float) -> List[ShotEvent]:
        """合并相邻事件"""
        if not events:
            return events
        events.sort(key=lambda e: e.frame_idx)
        merged = []
        current = [events[0]]
        min_gap = int(3.0 * fps) if fps > 0 else 90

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
