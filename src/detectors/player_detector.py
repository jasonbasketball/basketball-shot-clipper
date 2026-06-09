"""球员检测与追踪器"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np
from ultralytics import YOLO
import supervision as sv


@dataclass
class PlayerTrack:
    """球员追踪记录"""
    track_id: int
    positions: List[Tuple[int, float, float, float, float]] = field(default_factory=list)
    # [(frame_idx, x1, y1, x2, y2), ...]
    best_frame_idx: int = 0
    best_bbox: Optional[Tuple[float, float, float, float]] = None
    jersey_number: Optional[str] = None
    label: Optional[str] = None
    # 最近活跃帧
    last_seen_frame: int = 0


class PlayerTracker:
    """球员检测与追踪器

    使用 YOLO 检测人体 + ByteTrack 进行多目标追踪，
    为每个球员分配稳定 ID 并记录运动轨迹。
    """

    def __init__(
        self,
        model_path: str = "yolov8x.pt",
        confidence_threshold: float = 0.5,
    ):
        self.model = YOLO(model_path)
        self.confidence_threshold = confidence_threshold
        self.tracker = sv.ByteTrack()
        self.tracks: Dict[int, PlayerTrack] = {}
        self._frame_count: int = 0
        try:
            import torch
            self.device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
        except Exception:
            self.device = 'cpu'
        try:
            self.model.to(self.device)
        except Exception:
            self.device = 'cpu'
        self.half_enabled = False
        if self.device.startswith('cuda'):
            try:
                self.model.model.half()
                self.half_enabled = True
            except Exception:
                self.half_enabled = False

    def detect_players(self, frame: np.ndarray) -> sv.Detections:
        """检测帧中所有人体 (class_id=0 是 person)

        Args:
            frame: BGR 图像帧

        Returns:
            supervision Detections 对象
        """
        results = self.model(
            frame,
            classes=[0],
            verbose=False,
            device=self.device,
            half=self.half_enabled,
        )

        detections_list = []
        for result in results:
            if result.boxes is None:
                continue
            boxes = result.boxes.xyxy.cpu().numpy()
            confidences = result.boxes.conf.cpu().numpy()
            class_ids = result.boxes.cls.cpu().numpy().astype(int)

            for box, conf, cls_id in zip(boxes, confidences, class_ids):
                if conf >= self.confidence_threshold:
                    detections_list.append([*box, conf, cls_id])

        if not detections_list:
            return sv.Detections.empty()

        detections_array = np.array(detections_list)
        return sv.Detections(
            xyxy=detections_array[:, :4],
            confidence=detections_array[:, 4],
            class_id=detections_array[:, 5].astype(int),
        )

    def update(
        self, frame: np.ndarray, frame_idx: int
    ) -> Dict[int, np.ndarray]:
        """更新追踪状态

        Args:
            frame: 当前帧
            frame_idx: 帧索引

        Returns:
            {track_id: bbox_xyxy} 当前帧的追踪结果
        """
        detections = self.detect_players(frame)
        tracked_detections = self.tracker.update_with_detections(detections)

        current_tracks: Dict[int, np.ndarray] = {}

        if len(tracked_detections) > 0:
            for i in range(len(tracked_detections)):
                track_id = int(tracked_detections.tracker_id[i])
                bbox = tracked_detections.xyxy[i].copy()

                current_tracks[track_id] = bbox

                # 初始化或更新追踪记录
                if track_id not in self.tracks:
                    self.tracks[track_id] = PlayerTrack(track_id=track_id)

                track = self.tracks[track_id]
                track.positions.append((
                    frame_idx,
                    float(bbox[0]), float(bbox[1]),
                    float(bbox[2]), float(bbox[3]),
                ))
                track.last_seen_frame = frame_idx

                # 保存最佳帧 (bbox 面积最大 = 最完整的检测)
                area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
                if track.best_bbox is None or area > self._bbox_area(track.best_bbox):
                    track.best_frame_idx = frame_idx
                    track.best_bbox = tuple(float(v) for v in bbox)

        self._frame_count += 1
        return current_tracks

    def get_player_at(
        self,
        frame_idx: int,
        position: Tuple[float, float],
        max_distance: float = 300.0,
        look_around: int = 10,
    ) -> Optional[int]:
        """查找指定帧中离某位置最近的球员

        Args:
            frame_idx: 目标帧
            position: (x, y) 参考位置 (如篮筐位置)
            max_distance: 最大允许距离 (像素)
            look_around: 前后搜索帧数范围

        Returns:
            最近的球员 track_id，或 None
        """
        closest_id = None
        closest_dist = float("inf")

        for track_id, track in self.tracks.items():
            # 检查该球员在目标时刻附近是否可见
            if abs(track.last_seen_frame - frame_idx) > 60:  # 2 秒内
                continue

            for pos in track.positions:
                f_idx, x1, y1, x2, y2 = pos
                if abs(f_idx - frame_idx) <= look_around:
                    # 球员中心点 (脚部区域更稳定)
                    cx = (x1 + x2) / 2
                    cy = y2  # 底部 (脚)
                    dist = np.sqrt((cx - position[0]) ** 2 + (cy - position[1]) ** 2)
                    if dist < closest_dist and dist < max_distance:
                        closest_dist = dist
                        closest_id = track_id

        return closest_id

    def get_player_thumbnail(
        self, track_id: int
    ) -> Optional[Tuple[int, Tuple[float, ...]]]:
        """获取球员最佳缩略图帧索引和 bbox

        Returns:
            (frame_idx, (x1, y1, x2, y2)) 或 None
        """
        if track_id in self.tracks:
            track = self.tracks[track_id]
            if track.best_bbox is not None:
                return (track.best_frame_idx, track.best_bbox)
        return None

    def get_active_tracks(self, max_idle_frames: int = 60) -> Dict[int, PlayerTrack]:
        """获取活跃的追踪记录 (最近活跃的球员)"""
        return {
            tid: t for tid, t in self.tracks.items()
            if self._frame_count - t.last_seen_frame <= max_idle_frames
        }

    @staticmethod
    def _bbox_area(bbox: Tuple[float, ...]) -> float:
        """计算 bbox 面积"""
        if len(bbox) < 4:
            return 0.0
        return (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
