"""球员追踪器测试"""
import pytest
import numpy as np
from src.detectors.player_detector import PlayerTracker, PlayerTrack

# 注: 本机 yolov8x.pt 权重损坏 (12MB, 应为 131MB), 测试统一用有效的 yolov8n.pt
TEST_MODEL = "yolov8n.pt"


def _model_available():
    """检查 YOLO 模型推理是否可用"""
    try:
        tracker = PlayerTracker(model_path=TEST_MODEL)
        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        tracker.model(frame, verbose=False)
        return True
    except Exception:
        return False


MODEL_OK = _model_available()


class TestPlayerTrack:
    """PlayerTrack 数据类测试"""

    def test_create_track(self):
        track = PlayerTrack(track_id=1)
        assert track.track_id == 1
        assert track.positions == []
        assert track.best_bbox is None
        assert track.jersey_number is None
        assert track.label is None

    def test_add_position(self):
        track = PlayerTrack(track_id=1)
        track.positions.append((100, 10.0, 20.0, 100.0, 200.0))
        assert len(track.positions) == 1
        assert track.positions[0][0] == 100


class TestPlayerTracker:
    """PlayerTracker 单元测试"""

    def test_init_defaults(self):
        tracker = PlayerTracker(model_path=TEST_MODEL)
        assert tracker.confidence_threshold == 0.5
        assert tracker.tracks == {}
        assert tracker._frame_count == 0

    def test_init_custom_threshold(self):
        tracker = PlayerTracker(model_path=TEST_MODEL, confidence_threshold=0.3)
        assert tracker.confidence_threshold == 0.3

    def test_init_custom_model(self):
        tracker = PlayerTracker(model_path=TEST_MODEL)
        assert tracker.model is not None

    @pytest.mark.skipif(not MODEL_OK, reason="YOLO model inference not available in this environment")
    def test_detect_players_empty_frame(self):
        """纯黑帧不应检测到人"""
        tracker = PlayerTracker(model_path=TEST_MODEL)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        detections = tracker.detect_players(frame)
        assert len(detections) == 0

    @pytest.mark.skipif(not MODEL_OK, reason="YOLO model inference not available in this environment")
    def test_update_empty_frame(self):
        """空帧更新追踪"""
        tracker = PlayerTracker(model_path=TEST_MODEL)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        result = tracker.update(frame, 0)
        assert result == {}

    def test_get_player_at_no_tracks(self):
        """无追踪时返回 None"""
        tracker = PlayerTracker(model_path=TEST_MODEL)
        result = tracker.get_player_at(100, (320, 240))
        assert result is None

    def test_get_player_thumbnail_no_tracks(self):
        """无追踪时返回 None"""
        tracker = PlayerTracker(model_path=TEST_MODEL)
        result = tracker.get_player_thumbnail(999)
        assert result is None

    def test_bbox_area(self):
        """bbox 面积计算"""
        area = PlayerTracker._bbox_area((0, 0, 100, 200))
        assert area == 20000.0

    def test_bbox_area_short_tuple(self):
        """短 tuple 返回 0"""
        area = PlayerTracker._bbox_area((1, 2, 3))
        assert area == 0.0

    def test_get_active_tracks(self):
        """活跃追踪过滤"""
        tracker = PlayerTracker(model_path=TEST_MODEL)
        tracker.tracks[1] = PlayerTrack(track_id=1)
        tracker.tracks[1].last_seen_frame = 0
        tracker._frame_count = 100
        # track 1 已经 100 帧没见过了
        active = tracker.get_active_tracks(max_idle_frames=60)
        assert 1 not in active

    def test_track_positions_recorded(self):
        """验证位置记录"""
        tracker = PlayerTracker(model_path=TEST_MODEL)
        tracker.tracks[42] = PlayerTrack(track_id=42)
        tracker.tracks[42].positions.append((50, 100.0, 150.0, 300.0, 500.0))
        assert len(tracker.tracks[42].positions) == 1
        f_idx, x1, y1, x2, y2 = tracker.tracks[42].positions[0]
        assert f_idx == 50
        assert x2 == 300.0
