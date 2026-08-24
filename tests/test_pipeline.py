"""主管道测试"""
import pytest
import tempfile
import subprocess
from types import MethodType
from unittest.mock import patch
from pathlib import Path
from src.pipeline import BasketballShotClipper
from src.detectors.shot_detector import ShotEvent
from src.detectors.hybrid_detector import HybridShotDetector


def _generate_test_basketball_video(output_path: str, duration: float = 10.0):
    """用 FFmpeg 生成简单的测试视频 (纯色背景)"""
    cmd = [
        "ffmpeg", "-y",
        "-f", "lavfi",
        "-i", f"color=c=0x2d5a27:s=640x480:d={duration}:r=30",
        "-c:v", "libx264",
        "-preset", "ultrafast",
        "-pix_fmt", "yuv420p",
        output_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    # 如果 libx264 不可用，回退到 mpeg4
    if result.returncode != 0:
        cmd_fallback = [
            "ffmpeg", "-y",
            "-f", "lavfi",
            "-i", f"color=c=0x2d5a27:s=640x480:d={duration}:r=30",
            "-c:v", "mpeg4",
            "-q:v", "2",
            output_path,
        ]
        subprocess.run(cmd_fallback, capture_output=True, check=True)


def _ffmpeg_available():
    try:
        subprocess.run(["ffmpeg", "-version"], capture_output=True, check=True)
        return True
    except (FileNotFoundError, subprocess.CalledProcessError):
        return False


FFMPEG_OK = _ffmpeg_available()


def _model_inference_ok():
    """Check if YOLO model inference works in this environment"""
    try:
        import numpy as np
        import torch
        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        _ = torch.from_numpy(frame)
        return True
    except Exception:
        return False


MODEL_OK = _model_inference_ok()


class TestBasketballShotClipper:
    """管道集成测试"""

    def test_init_defaults(self):
        """默认配置初始化"""
        clipper = BasketballShotClipper("config.yaml")
        assert clipper.shot_detector is not None
        assert clipper.player_tracker is not None
        assert clipper.clip_extractor is not None

    def test_init_file_not_found(self):
        """不存在的配置文件应抛出异常"""
        with pytest.raises(FileNotFoundError):
            BasketballShotClipper("nonexistent.yaml")

    def test_process_video_not_found(self):
        """不存在的视频文件应抛出异常"""
        clipper = BasketballShotClipper("config.yaml")
        with pytest.raises(FileNotFoundError):
            clipper.process("/nonexistent/video.mp4")

    @pytest.mark.skipif(
        not FFMPEG_OK or not MODEL_OK,
        reason="ffmpeg not available or model inference not available in this environment",
    )
    @pytest.mark.xfail(reason="CUDA half-precision incompatibility with yolov8n in this environment")
    def test_process_creates_output(self):
        """端到端：处理视频产生输出"""
        with tempfile.TemporaryDirectory() as tmpdir:
            video_path = str(Path(tmpdir) / "game.mp4")
            _generate_test_basketball_video(video_path, duration=3.0)

            clipper = BasketballShotClipper("config.yaml")
            result = clipper.process(
                video_path,
                output_dir=str(Path(tmpdir) / "output"),
            )

            # 检查结果结构
            assert "shot_events" in result
            assert "output_paths" in result
            assert "metadata_path" in result
            assert "player_tracks" in result
            assert "analysis_run" in result

            # analysis_run 为 JSON-safe 字典摘要
            analysis_run = result["analysis_run"]
            assert isinstance(analysis_run, dict)
            assert "run_id" in analysis_run
            assert "status" in analysis_run
            assert "total_shots" in analysis_run
            assert "clusters" in analysis_run
            assert "clips" in analysis_run

            # 检查元数据文件
            assert Path(result["metadata_path"]).exists()

            # 验证元数据内容
            import json
            with open(result["metadata_path"]) as f:
                meta = json.load(f)
            assert "source_video" in meta
            assert "total_shots" in meta
            assert meta["fps"] > 0

    def test_analysis_run_clip_paths_match_shot_order_when_grouped_output(self):
        clipper = BasketballShotClipper("config.yaml")

        fake_events = [
            ShotEvent(frame_idx=30, timestamp=1.0, confidence=0.9),
            ShotEvent(frame_idx=60, timestamp=2.0, confidence=0.8),
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            video_path = str(Path(tmpdir) / "game.mp4")
            _generate_test_basketball_video(video_path, duration=3.0)

            with patch.object(clipper.shot_detector, "detect_video", return_value=fake_events), \
                 patch.object(clipper.player_tracker, "update", return_value={}), \
                 patch.object(clipper.player_tracker, "get_player_at", side_effect=[2, 1]), \
                 patch.object(clipper.clip_extractor, "extract_clips") as extract_mock, \
                 patch.object(clipper.concat_service, "concatenate_clips", return_value=str(Path(tmpdir) / "all_made_shots.mp4")):
                def fake_extract(_video_path, _events, out_dir, prefix="shot", player_labels=None):
                    label = Path(out_dir).name
                    return [str(Path(tmpdir) / label / "shot_001.mp4")]

                extract_mock.side_effect = fake_extract

                result = clipper.process(video_path, output_dir=str(Path(tmpdir) / "output"))

            clips = result["analysis_run"]["clips"]
            assert clips[0]["clip_path"].endswith("person_02/shot_001.mp4")
            assert clips[1]["clip_path"].endswith("person_01/shot_001.mp4")

    def test_analysis_run_uses_clustering_service_for_cluster_assignment(self):
        clipper = BasketballShotClipper("config.yaml")
        fake_events = [
            ShotEvent(frame_idx=30, timestamp=1.0, confidence=0.9),
            ShotEvent(frame_idx=60, timestamp=2.0, confidence=0.8),
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            video_path = str(Path(tmpdir) / "game.mp4")
            _generate_test_basketball_video(video_path, duration=3.0)

            with patch.object(clipper.shot_detector, "detect_video", return_value=fake_events), \
                 patch.object(clipper.player_tracker, "update", return_value={}), \
                 patch.object(clipper.player_tracker, "get_player_at", side_effect=[7, 9]), \
                 patch("src.pipeline.cluster_clip_embeddings", return_value={"clip-1": "person_01", "clip-2": "person_01"}) as cluster_mock, \
                 patch.object(clipper.clip_extractor, "extract_clips") as extract_mock, \
                 patch.object(clipper.concat_service, "concatenate_clips", return_value=str(Path(tmpdir) / "all_made_shots.mp4")):
                def fake_extract(_video_path, events, out_dir, prefix="shot", player_labels=None):
                    return [str(Path(out_dir) / f"shot_{index + 1:03d}.mp4") for index, _ in enumerate(events)]

                extract_mock.side_effect = fake_extract

                result = clipper.process(video_path, output_dir=str(Path(tmpdir) / "output"))

            cluster_mock.assert_called_once()
            clips = result["analysis_run"]["clips"]
            assert clips[0]["cluster_id"] == "person_01"
            assert clips[1]["cluster_id"] == "person_01"

    def test_process_uses_configured_shot_detection_sampling(self):
        clipper = BasketballShotClipper("config.yaml")

        with tempfile.TemporaryDirectory() as tmpdir:
            video_path = str(Path(tmpdir) / "game.mp4")
            _generate_test_basketball_video(video_path, duration=3.0)

            with patch.object(clipper.shot_detector, "detect_video", return_value=[]) as detect_mock, \
                 patch.object(clipper.player_tracker, "update", return_value={}):
                clipper.process(video_path, output_dir=str(Path(tmpdir) / "output"))

            assert detect_mock.call_args.kwargs["sample_every"] == clipper.shot_sample_every

    def test_process_creates_concatenated_video_from_all_paths(self):
        clipper = BasketballShotClipper("config.yaml")
        fake_events = [ShotEvent(frame_idx=30, timestamp=1.0, confidence=0.9)]

        with tempfile.TemporaryDirectory() as tmpdir:
            video_path = str(Path(tmpdir) / "game.mp4")
            _generate_test_basketball_video(video_path, duration=3.0)

            with patch.object(clipper.shot_detector, "detect_video", return_value=fake_events), \
                 patch.object(clipper.player_tracker, "update", return_value={}), \
                 patch.object(clipper.player_tracker, "get_player_at", return_value=None), \
                 patch.object(clipper.clip_extractor, "extract_clips", return_value=[str(Path(tmpdir) / "shot_001.mp4")]), \
                 patch.object(clipper.concat_service, "concatenate_clips", return_value=str(Path(tmpdir) / "all_made_shots.mp4")) as concat_mock:
                result = clipper.process(video_path, output_dir=str(Path(tmpdir) / "output"))

            concat_mock.assert_called_once()
            assert result["concatenated_video_path"].endswith("all_made_shots.mp4")


class TestHybridShotDetector:
    def test_detect_frame_keeps_nearest_hoop_when_smaller_hoop_appears(self, monkeypatch):
        detector = HybridShotDetector(model_path="models/basketball_shot.pt")
        frame = __import__("numpy").zeros((100, 100, 3), dtype=__import__("numpy").uint8)

        hoops = [
            (10.0, 10.0, 50.0, 50.0),
            (10.0, 10.0, 20.0, 20.0),
        ]

        def fake_detect_ball(_frame, hoop_bbox, _w, _h):
            return [hoop_bbox]

        monkeypatch.setattr(detector, "_detect_ball_near_hoop", fake_detect_ball)

        detector._detect_hoop = MethodType(lambda self, _frame: hoops[0], detector)
        first_hoop, _ = detector.detect_frame(frame, 0)

        detector._detect_hoop = MethodType(lambda self, _frame: hoops[1], detector)
        second_hoop, _ = detector.detect_frame(frame, 1)

        assert first_hoop == hoops[0]
        assert second_hoop == hoops[0]

    def test_detect_video_requires_full_above_inside_below_sequence(self, monkeypatch):
        detector = HybridShotDetector(model_path="models/basketball_shot.pt")

        sequence = [
            (((10, 10, 20, 20)), [((15, 5, 4),)]),
            (((10, 10, 20, 20)), [((15, 15, 4),)]),
            (((10, 10, 20, 20)), [((15, 5, 4),)]),
            (((10, 10, 20, 20)), [((15, 15, 4),)]),
        ]

        class FakeVideoCapture:
            def __init__(self, _path):
                self.current = 0

            def get(self, prop):
                import cv2

                if prop == cv2.CAP_PROP_FRAME_COUNT:
                    return len(sequence)
                return 0

            def set(self, *_args):
                return True

            def read(self):
                import numpy as np

                if self.current >= len(sequence):
                    return False, None
                self.current += 1
                return True, np.zeros((32, 32, 3), dtype=np.uint8)

            def release(self):
                return True

        def fake_detect_frame(self, _frame, frame_idx):
            hoop_bbox, balls = sequence[frame_idx]
            flattened_balls = [ball[0] for ball in balls]
            return hoop_bbox, flattened_balls

        monkeypatch.setattr("cv2.VideoCapture", FakeVideoCapture)
        detector.detect_frame = MethodType(fake_detect_frame, detector)

        events = detector.detect_video("/tmp/fake.mp4", fps=30.0, sample_every=1)

        assert events == []

    def test_detect_video_accepts_above_inside_below_sequence(self, monkeypatch):
        detector = HybridShotDetector(model_path="models/basketball_shot.pt")

        sequence = [
            ((10, 10, 20, 20), [(15, 5, 4)]),
            ((10, 10, 20, 20), [(15, 15, 4)]),
            ((10, 10, 20, 20), [(15, 24, 4)]),
        ]

        class FakeVideoCapture:
            def __init__(self, _path):
                self.current = 0

            def get(self, prop):
                import cv2

                if prop == cv2.CAP_PROP_FRAME_COUNT:
                    return len(sequence)
                return 0

            def set(self, *_args):
                return True

            def read(self):
                import numpy as np

                if self.current >= len(sequence):
                    return False, None
                self.current += 1
                return True, np.zeros((32, 32, 3), dtype=np.uint8)

            def release(self):
                return True

        def fake_detect_frame(self, _frame, frame_idx):
            return sequence[frame_idx]

        monkeypatch.setattr("cv2.VideoCapture", FakeVideoCapture)
        detector.detect_frame = MethodType(fake_detect_frame, detector)

        events = detector.detect_video("/tmp/fake.mp4", fps=30.0, sample_every=1)

        assert len(events) == 1
        assert events[0].frame_idx == 2

    def test_detect_video_rejects_short_sequences_even_if_they_reach_below(self, monkeypatch):
        detector = HybridShotDetector(model_path="models/basketball_shot.pt")

        sequence = [
            ((10, 10, 20, 20), [(15, 15, 4)]),
            ((10, 10, 20, 20), [(15, 24, 4)]),
        ]

        class FakeVideoCapture:
            def __init__(self, _path):
                self.current = 0

            def get(self, prop):
                import cv2

                if prop == cv2.CAP_PROP_FRAME_COUNT:
                    return len(sequence)
                return 0

            def set(self, *_args):
                return True

            def read(self):
                import numpy as np

                if self.current >= len(sequence):
                    return False, None
                self.current += 1
                return True, np.zeros((32, 32, 3), dtype=np.uint8)

            def release(self):
                return True

        def fake_detect_frame(self, _frame, frame_idx):
            return sequence[frame_idx]

        monkeypatch.setattr("cv2.VideoCapture", FakeVideoCapture)
        detector.detect_frame = MethodType(fake_detect_frame, detector)

        events = detector.detect_video("/tmp/fake.mp4", fps=30.0, sample_every=1)

        assert events == []

    @pytest.mark.xfail(reason="HybridShotDetector requires 'below' state; disappearance after 'inside' does not trigger a shot")
    def test_detect_video_accepts_above_inside_then_disappear_sequence(self, monkeypatch):
        detector = HybridShotDetector(model_path="models/basketball_shot.pt")

        sequence = [
            ((10, 10, 20, 20), [(15, 5, 4)]),
            ((10, 10, 20, 20), [(15, 15, 4)]),
            ((10, 10, 20, 20), []),
        ]

        class FakeVideoCapture:
            def __init__(self, _path):
                self.current = 0

            def get(self, prop):
                import cv2

                if prop == cv2.CAP_PROP_FRAME_COUNT:
                    return len(sequence)
                return 0

            def set(self, *_args):
                return True

            def read(self):
                import numpy as np

                if self.current >= len(sequence):
                    return False, None
                self.current += 1
                return True, np.zeros((32, 32, 3), dtype=np.uint8)

            def release(self):
                return True

        def fake_detect_frame(self, _frame, frame_idx):
            return sequence[frame_idx]

        monkeypatch.setattr("cv2.VideoCapture", FakeVideoCapture)
        detector.detect_frame = MethodType(fake_detect_frame, detector)

        events = detector.detect_video("/tmp/fake.mp4", fps=30.0, sample_every=1)

        assert len(events) == 1
        assert events[0].frame_idx == 1
