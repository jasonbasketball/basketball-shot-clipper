"""片段截取器测试"""
import pytest
import tempfile
import subprocess
from pathlib import Path
from src.extractors.clip_extractor import ClipExtractor
from src.detectors.shot_detector import ShotEvent


def _generate_test_video(output_path: str, duration: float = 5.0):
    """用 FFmpeg 生成测试视频"""
    cmd = [
        "ffmpeg", "-y",
        "-f", "lavfi",
        "-i", f"testsrc=duration={duration}:size=320x240:rate=30",
        "-f", "lavfi",
        "-i", f"sine=frequency=440:duration={duration}",
        "-shortest",
        "-c:v", "libx264",
        "-preset", "ultrafast",
        "-pix_fmt", "yuv420p",
        output_path,
    ]
    subprocess.run(cmd, capture_output=True, check=True)


def _ffmpeg_available():
    """检查 ffmpeg 是否可用"""
    try:
        subprocess.run(["ffmpeg", "-version"], capture_output=True, check=True)
        return True
    except (FileNotFoundError, subprocess.CalledProcessError):
        return False


FFMPEG_OK = _ffmpeg_available()


class TestClipExtractor:
    """ClipExtractor 单元测试"""

    def test_init_defaults(self):
        extractor = ClipExtractor()
        assert extractor.before_seconds == 3.0
        assert extractor.after_seconds == 3.0
        assert extractor.output_codec == "h264"
        assert extractor.output_fps == 30

    def test_init_custom(self):
        extractor = ClipExtractor(
            before_seconds=5.0,
            after_seconds=2.0,
            output_codec="h265",
            output_fps=60,
        )
        assert extractor.before_seconds == 5.0
        assert extractor.after_seconds == 2.0
        assert extractor.output_codec == "h265"
        assert extractor.output_fps == 60

    @pytest.mark.skipif(not FFMPEG_OK, reason="ffmpeg not available")
    def test_extract_single_clip(self):
        """截取单个片段"""
        with tempfile.TemporaryDirectory() as tmpdir:
            video_path = str(Path(tmpdir) / "test.mp4")
            output_path = str(Path(tmpdir) / "clip.mp4")

            _generate_test_video(video_path, duration=5.0)

            extractor = ClipExtractor(
                before_seconds=1.0, after_seconds=0.5
            )
            result = extractor.extract_single(
                video_path, timestamp=2.5, output_path=output_path
            )

            assert result is not None
            assert Path(output_path).exists()
            # 检查文件大小 > 0
            assert Path(output_path).stat().st_size > 0

    def test_extract_single_uses_exact_three_seconds_before_and_after(self, monkeypatch):
        extractor = ClipExtractor(before_seconds=3.0, after_seconds=3.0)
        captured = {}

        def fake_extract(video_path, start_time, duration, output_path):
            captured["video_path"] = video_path
            captured["start_time"] = start_time
            captured["duration"] = duration
            captured["output_path"] = output_path
            return True

        monkeypatch.setattr(extractor, "_extract_one", fake_extract)

        result = extractor.extract_single(
            video_path="/tmp/game.mp4",
            timestamp=10.0,
            output_path="/tmp/clip.mp4",
        )

        assert result == "/tmp/clip.mp4"
        assert captured["start_time"] == 7.0
        assert captured["duration"] == 6.0

    @pytest.mark.skipif(not FFMPEG_OK, reason="ffmpeg not available")
    def test_extract_clips_batch(self):
        """批量截取片段"""
        with tempfile.TemporaryDirectory() as tmpdir:
            video_path = str(Path(tmpdir) / "test.mp4")
            out_dir = str(Path(tmpdir) / "output")

            _generate_test_video(video_path, duration=10.0)

            events = [
                ShotEvent(frame_idx=60, timestamp=2.0, confidence=0.9),
                ShotEvent(frame_idx=150, timestamp=5.0, confidence=0.85),
                ShotEvent(frame_idx=240, timestamp=8.0, confidence=0.8),
            ]

            extractor = ClipExtractor(
                before_seconds=1.0, after_seconds=0.5
            )
            paths = extractor.extract_clips(
                video_path, events, out_dir,
                prefix="shot",
            )

            assert len(paths) == 3
            for p in paths:
                assert Path(p).exists()
                assert Path(p).stat().st_size > 0

    @pytest.mark.skipif(not FFMPEG_OK, reason="ffmpeg not available")
    def test_extract_start_of_video(self):
        """视频开头截取 (start_time 被 clamp)"""
        with tempfile.TemporaryDirectory() as tmpdir:
            video_path = str(Path(tmpdir) / "test.mp4")
            output_path = str(Path(tmpdir) / "clip.mp4")

            _generate_test_video(video_path, duration=5.0)

            extractor = ClipExtractor(
                before_seconds=3.0, after_seconds=1.5
            )
            # timestamp=0.5s, before_seconds=3.0 → start=0 (clamped)
            result = extractor.extract_single(
                video_path, timestamp=0.5, output_path=output_path
            )

            assert result is not None
            assert Path(output_path).exists()

    @pytest.mark.skipif(not FFMPEG_OK, reason="ffmpeg not available")
    def test_player_labels_in_filename(self):
        """球员标签应出现在文件名中"""
        with tempfile.TemporaryDirectory() as tmpdir:
            video_path = str(Path(tmpdir) / "test.mp4")
            out_dir = str(Path(tmpdir) / "output")

            _generate_test_video(video_path, duration=5.0)

            events = [
                ShotEvent(frame_idx=90, timestamp=3.0, confidence=0.9),
            ]

            player_labels = {90: "player_23"}

            extractor = ClipExtractor(
                before_seconds=1.0, after_seconds=0.5
            )
            paths = extractor.extract_clips(
                video_path, events, out_dir,
                player_labels=player_labels,
            )

            assert len(paths) == 1
            assert "player_23" in str(Path(paths[0]).name)
