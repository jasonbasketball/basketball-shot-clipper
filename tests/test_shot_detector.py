"""进球检测器测试"""
import pytest
import numpy as np
from src.detectors.shot_detector import ShotDetector, ShotEvent


class TestShotDetector:
    """ShotDetector 单元测试"""

    def test_init_with_model(self):
        """测试 model 模式初始化"""
        detector = ShotDetector(method="model", model_path="yolov8n.pt")
        assert detector.method == "model"
        assert detector.confidence_threshold == 0.5
        assert detector.model is not None

    def test_init_with_trajectory(self):
        """测试 trajectory 模式初始化"""
        detector = ShotDetector(method="trajectory")
        assert detector.method == "trajectory"
        assert detector.model is None

    def test_init_custom_threshold(self):
        """测试自定义置信度阈值"""
        detector = ShotDetector(confidence_threshold=0.7)
        assert detector.confidence_threshold == 0.7

    def test_merge_adjacent_events_empty(self):
        """空列表合并"""
        detector = ShotDetector(method="model")
        result = detector._merge_adjacent_events([], 30.0)
        assert result == []

    def test_merge_adjacent_events_single(self):
        """单事件不需要合并"""
        detector = ShotDetector(method="model")
        events = [
            ShotEvent(frame_idx=100, timestamp=3.33, confidence=0.9),
        ]
        result = detector._merge_adjacent_events(events, 30.0)
        assert len(result) == 1
        assert result[0].frame_idx == 100
        assert result[0].confidence == 0.9

    def test_merge_adjacent_events_group(self):
        """同组内合并，取最高置信度"""
        detector = ShotDetector(method="model")
        events = [
            ShotEvent(frame_idx=100, timestamp=3.33, confidence=0.7),
            ShotEvent(frame_idx=102, timestamp=3.40, confidence=0.9),
            ShotEvent(frame_idx=105, timestamp=3.50, confidence=0.8),
        ]
        result = detector._merge_adjacent_events(events, 30.0)
        assert len(result) == 1
        assert result[0].confidence == 0.9
        assert result[0].frame_idx == 102

    def test_merge_adjacent_events_separate_groups(self):
        """不同组应分开保留"""
        detector = ShotDetector(method="model")
        events = [
            ShotEvent(frame_idx=100, timestamp=3.33, confidence=0.9),
            ShotEvent(frame_idx=200, timestamp=6.66, confidence=0.85),
            ShotEvent(frame_idx=202, timestamp=6.73, confidence=0.88),
        ]
        result = detector._merge_adjacent_events(events, 30.0)
        assert len(result) == 2
        assert result[0].frame_idx == 100
        assert result[1].frame_idx == 202  # 最高置信度

    def test_merge_adjacent_custom_gap(self):
        """自定义间隔阈值"""
        detector = ShotDetector(method="model")
        events = [
            ShotEvent(frame_idx=100, timestamp=3.33, confidence=0.9),
            ShotEvent(frame_idx=130, timestamp=4.33, confidence=0.85),
        ]
        # 默认 2s = 60 frames @ 30fps, 所以 130-100=30 < 60 会合并
        result_default = detector._merge_adjacent_events(events, 30.0)
        assert len(result_default) == 1

        # 设置 gap=0.5s = 15 frames, 30 > 15 应该分开
        result_short = detector._merge_adjacent_events(events, 30.0, min_gap_seconds=0.5)
        assert len(result_short) == 2

    def test_shot_keywords_match(self):
        """验证进球关键词匹配"""
        detector = ShotDetector(method="trajectory")
        # 验证所有关键词都是小写 (匹配逻辑使用 lower())
        for kw in detector.SHOT_KEYWORDS:
            assert kw == kw.lower(), f"Keyword '{kw}' should be lowercase"

    def test_trajectory_init(self):
        """轨迹检测器初始化状态"""
        detector = ShotDetector(method="trajectory")
        assert detector.trajectory_history == []
        assert detector.ball_color_lower == (5, 100, 100)

    def test_detect_on_black_frame_trajectory(self):
        """纯黑帧不应检测到进球"""
        detector = ShotDetector(method="trajectory")
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        events = detector.detect_frame(frame, 0)
        assert events == []

    def test_shot_event_dataclass(self):
        """验证 ShotEvent 数据类"""
        event = ShotEvent(
            frame_idx=42,
            timestamp=1.4,
            confidence=0.95,
            bbox=(100, 200, 300, 400),
        )
        assert event.frame_idx == 42
        assert event.timestamp == 1.4
        assert event.confidence == 0.95
        assert event.bbox == (100, 200, 300, 400)
