"""adaptive 检测器单元/边界测试 (v2.0)。

覆盖: 灵敏度预设、网ROI几何、召回优先门控决策矩阵、篮筐轨迹插值、
相机运动分类 (静态/动态/缺失文件)、模型缺失降级、网动事件证据字段。
"""
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.detectors.adaptive_detector import (
    AdaptiveDetector,
    SENSITIVITY_PRESETS,
    classify_camera_motion,
)
from src.detectors.net_ripple_detector import ShotEvent as RippleShotEvent


# ================= 灵敏度预设 =================

def test_sensitivity_presets_shape():
    for name, preset in SENSITIVITY_PRESETS.items():
        assert "ball_mode" in preset
        assert "gate_ball_floor" in preset
        assert "gate_energy_keep" in preset
        assert "peak_k" in preset
    assert SENSITIVITY_PRESETS["balanced"]["ball_mode"] == "gate"
    assert SENSITIVITY_PRESETS["sensitive"]["ball_mode"] == "score"
    assert SENSITIVITY_PRESETS["strict"]["gate_ball_floor"] > SENSITIVITY_PRESETS["balanced"]["gate_ball_floor"]


def test_unknown_sensitivity_falls_back_to_balanced():
    det = AdaptiveDetector(segments=[(None, (0, 0, 10, 10))], models_dir=".", sensitivity="nonsense")
    assert det.ball_mode == SENSITIVITY_PRESETS["balanced"]["ball_mode"]
    assert det.gate_ball_floor == SENSITIVITY_PRESETS["balanced"]["gate_ball_floor"]


# ================= 网 ROI 几何 =================

def test_net_from_hoop_geometry():
    x1, y1, x2, y2 = AdaptiveDetector._net_from_hoop((100, 100, 200, 140))
    # 水平内缩 12%
    assert x1 > 100 and x2 < 200
    # 网在筐框下半部开始, 向下延伸接住穿网球
    assert y1 > 100
    assert y2 > 140
    assert x2 > x1 and y2 > y1


def test_net_from_hoop_small_box():
    x1, y1, x2, y2 = AdaptiveDetector._net_from_hoop((50, 50, 70, 62))
    assert x2 > x1 and y2 > y1


# ================= 召回优先门控决策 =================
# 原则: 高能量保留; 有球证据保留; 仅"能量弱+完全无球"剔除

GK = AdaptiveDetector._gate_keep

def test_gate_score_and_off_modes_never_reject():
    for mode in ("score", "off"):
        assert GK(mode, ball_score=0.0, energy=0.0, ball_floor=0.45, energy_keep=25.0)


def test_gate_high_energy_always_kept_even_without_ball():
    # 扣篮/挂框: 球常看不到, 能量 13 (均衡档) / 25 (严格档) 以上一律保留
    assert GK("gate", ball_score=0.0, energy=13.0, ball_floor=0.15, energy_keep=13.0)
    assert GK("gate", ball_score=0.0, energy=30.0, ball_floor=0.45, energy_keep=25.0)


def test_gate_ball_evidence_kept_even_weak_energy():
    # 只要瞥见球 (哪怕 0.4 的 ball_far) 且 >= floor 就保留
    assert GK("gate", ball_score=0.4, energy=2.0, ball_floor=0.15, energy_keep=13.0)
    assert GK("gate", ball_score=0.9, energy=0.0, ball_floor=0.45, energy_keep=25.0)


def test_gate_rejects_only_no_ball_weak_energy():
    # 唯一被剔除的情况: 能量弱 + 完全无球
    assert not GK("gate", ball_score=0.0, energy=5.0, ball_floor=0.15, energy_keep=13.0)
    assert not GK("gate", ball_score=0.14, energy=12.9, ball_floor=0.15, energy_keep=13.0)


def test_gate_boundaries_keep():
    # 边界值取"保留"侧 (召回优先)
    assert GK("gate", ball_score=0.15, energy=0.0, ball_floor=0.15, energy_keep=13.0)
    assert GK("gate", ball_score=0.0, energy=13.0, ball_floor=0.15, energy_keep=13.0)


def test_gate_strict_rejects_ball_far():
    # 严格档 floor=0.45: ball_far(0.4) 不足以保留
    assert not GK("gate", ball_score=0.4, energy=5.0, ball_floor=0.45, energy_keep=25.0)


# ================= 篮筐轨迹插值 =================

def _det():
    return AdaptiveDetector(segments=[(None, (0, 0, 10, 10))], models_dir=".", sensitivity="balanced")


def test_hoop_track_roi_empty_track():
    assert _det()._hoop_track_roi([], 5.0) is None


def test_hoop_track_roi_before_first_uses_first():
    track = [(10.0, (100, 100, 140, 130)), (20.0, (300, 100, 340, 130))]
    roi = _det()._hoop_track_roi(track, 0.0)
    expected = AdaptiveDetector._net_from_hoop((100, 100, 140, 130))
    assert roi == expected


def test_hoop_track_roi_after_last_uses_last():
    track = [(10.0, (100, 100, 140, 130)), (20.0, (300, 100, 340, 130))]
    roi = _det()._hoop_track_roi(track, 999.0)
    expected = AdaptiveDetector._net_from_hoop((300, 100, 340, 130))
    assert roi == expected


def test_hoop_track_roi_interpolates_midpoint():
    track = [(10.0, (100, 100, 140, 130)), (20.0, (300, 100, 340, 130))]
    roi = _det()._hoop_track_roi(track, 15.0)
    mid_box = AdaptiveDetector._net_from_hoop((200, 100, 240, 130))
    for a, b in zip(roi, mid_box):
        assert abs(a - b) <= 1


# ================= 相机运动分类 (合成视频) =================

def _write_synth_video(path: Path, n_frames: int, shift_per_frame: int = 0, fps: int = 30):
    """生成带纹理的合成视频; shift_per_frame>0 时整幅横向平移 (模拟相机摇动)。"""
    rng = np.random.RandomState(42)
    base = rng.randint(0, 255, (96, 320), dtype=np.uint8)  # 宽幅纹理便于平移
    base = cv2.GaussianBlur(base, (3, 3), 0)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (160, 96))
    assert writer.isOpened(), "cv2.VideoWriter 打开失败"
    for i in range(n_frames):
        shifted = np.roll(base, shift_per_frame * i, axis=1)
        frame = cv2.cvtColor(shifted[:96, :160], cv2.COLOR_GRAY2BGR)
        writer.write(frame)
    writer.release()
    return str(path)


def test_classify_camera_static_video(tmp_path: Path):
    v = _write_synth_video(tmp_path / "static.mp4", n_frames=120, shift_per_frame=0)
    mode, p50, frac = classify_camera_motion(v, sample_fps=4.0, max_checks=50)
    assert mode == "static"
    assert p50 < 1.2


def test_classify_camera_dynamic_video(tmp_path: Path):
    v = _write_synth_video(tmp_path / "dynamic.mp4", n_frames=120, shift_per_frame=3)
    mode, p50, frac = classify_camera_motion(v, sample_fps=4.0, max_checks=50)
    assert mode == "dynamic"
    assert frac > 0.5


def test_classify_camera_missing_file_graceful():
    mode, p50, frac = classify_camera_motion(r"Z:\不存在\视频.mp4")
    assert mode == "static"
    assert p50 == 0.0 and frac == 0.0


# ================= 模型缺失降级 =================

def test_missing_models_degrade_gracefully(tmp_path: Path):
    det = AdaptiveDetector(segments=[(None, (0, 0, 10, 10))], models_dir=str(tmp_path), sensitivity="balanced")
    det._ensure_models()  # 不应抛异常
    assert det._hoop_model is None and det._ball_model is None
    # 球验证缺失 -> 中性分 0.5 + 'no_model'
    score, ev = det._verify_ball("whatever.mp4", 30.0, 100, lambda t: (0, 0, 10, 10))
    assert (score, ev) == (0.5, "no_model")
    # 中性分 0.5 >= balanced floor 0.15 -> 不剔除 (模型缺失不造成漏检)
    assert det._gate_keep(det.ball_mode, score, energy=1.0,
                          ball_floor=det.gate_ball_floor, energy_keep=det.gate_energy_keep)


# ================= 网动事件证据字段 =================

def test_ripple_shot_event_detail_default_none():
    e = RippleShotEvent(frame_idx=0, timestamp=0.0, confidence=0.6, method="net_ripple")
    assert e.detail is None


def test_gate_uses_energy_from_detail():
    # 模拟 _detect_static 的能量提取: detail 缺失时按 0 处理
    e = RippleShotEvent(frame_idx=0, timestamp=0.0, confidence=0.6, method="net_ripple")
    energy = float((e.detail or {}).get("energy", 0.0))
    assert energy == 0.0
    e2 = RippleShotEvent(frame_idx=0, timestamp=0.0, confidence=0.9, method="net_ripple",
                         detail={"energy": 20.0})
    energy2 = float((e2.detail or {}).get("energy", 0.0))
    assert energy2 == 20.0
    assert AdaptiveDetector._gate_keep("gate", 0.0, energy2, 0.15, 13.0)
