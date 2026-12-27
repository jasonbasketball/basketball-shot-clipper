"""prepare_video 免标定集成测试 (v2.0 优化1)。

动态机位视频: 自动相机运动预检 -> needs_calibration=False (免手动框网)。
固定机位未标定视频: 仍需拖框标定 (返回预览图)。
"""
from pathlib import Path

import pytest
import yaml

from src.services.analysis_service import AnalysisService


def _make_config(tmp_path: Path) -> str:
    cfg = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))
    cfg.setdefault("shot_detection", {})["method"] = "adaptive"
    cfg["shot_detection"]["per_video"] = {}  # 清空标定, 强制走预检
    cfg["shot_detection"]["default_segments"] = []
    p = tmp_path / "config.yaml"
    p.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    return str(p)


def test_prepare_video_dynamic_camera_skips_calibration(tmp_path: Path):
    from tests.test_adaptive_detector import _write_synth_video
    video = _write_synth_video(tmp_path / "handheld.mp4", n_frames=150, shift_per_frame=3)
    service = AnalysisService(config_path=_make_config(tmp_path), runs_dir=tmp_path / "runs")
    result = service.prepare_video(video)
    assert result["needs_calibration"] is False
    assert result.get("camera_mode") == "dynamic"
    assert result.get("source") == "dynamic_camera"


def test_prepare_video_static_camera_still_requires_calibration(tmp_path: Path):
    from tests.test_adaptive_detector import _write_synth_video
    video = _write_synth_video(tmp_path / "tripod.mp4", n_frames=150, shift_per_frame=0)
    service = AnalysisService(config_path=_make_config(tmp_path), runs_dir=tmp_path / "runs")
    result = service.prepare_video(video)
    assert result["needs_calibration"] is True
    assert "preview_image" in result


def test_prepare_video_missing_video_raises(tmp_path: Path):
    from src.services.analysis_service import AnalysisServiceError
    service = AnalysisService(config_path=_make_config(tmp_path), runs_dir=tmp_path / "runs")
    with pytest.raises(AnalysisServiceError):
        service.prepare_video(str(tmp_path / "不存在.mp4"))

def test_saved_roi_uses_actual_frame_bounds(tmp_path: Path):
    from tests.test_adaptive_detector import _write_synth_video
    from src.services.analysis_service import AnalysisServiceError
    video = _write_synth_video(tmp_path / "tripod.mp4", n_frames=30, shift_per_frame=0)
    service = AnalysisService(config_path=_make_config(tmp_path), runs_dir=tmp_path / "runs")
    with pytest.raises(AnalysisServiceError):
        service.save_pending_roi(video, -5, 5, 40, 30)
    service.save_pending_roi(video, 8, 15, 40, 55)
    reopened = AnalysisService(config_path=service.config_path, runs_dir=tmp_path / "runs")
    assert reopened.prepare_video(video)["needs_calibration"] is False
