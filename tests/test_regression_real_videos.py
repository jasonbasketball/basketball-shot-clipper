"""真实视频回归测试 (慢, 分钟级)。运行: pytest -m slow

防回归锚点:
- 2917: 已确认进球 199.6s 必须召回; 均衡档事件数 >= 13 (召回优先)
- 49fc: 均衡档 >= 20
- 篮球视频: 均衡档 >= 20
- f249 真实手持动态视频: 必须判为动态机位, 且检出 >= 3 个带证据事件
"""
from pathlib import Path

import pytest

from src.detectors.adaptive_detector import AdaptiveDetector, classify_camera_motion

V_2917 = r"D:\BOMBE篮球录像\20260613\2917c1306ca60dd7bd308509fef4b9ba.mp4"
V_49FC = r"D:\BOMBE篮球录像\20260613\49fcb2535756ebd3b6264a0a004d67d9.mp4"
V_LQSP = r"D:\BOMBE篮球录像\20260613\篮球视频.mp4"
V_DYNAMIC = r"D:\BOMBE篮球录像\f2498cf21e5d7cb6363bcd8ae9ca2f79.mp4"

ALL_VIDEOS = [V_2917, V_49FC, V_LQSP, V_DYNAMIC]

pytestmark = pytest.mark.slow

skip_missing = pytest.mark.skipif(
    not all(Path(v).is_file() for v in ALL_VIDEOS),
    reason="真实视频文件不全 (需要 D:\\BOMBE篮球录像)",
)

STATIC_SEGS = [(450.0, (752, 150, 796, 184)), (None, (662, 156, 688, 184))]


@skip_missing
def test_anchor_199_6_recalled_and_count_2917():
    det = AdaptiveDetector(segments=STATIC_SEGS, models_dir=".", sensitivity="balanced")
    events = det.detect_video(V_2917, fps=30.0)
    assert det.camera_mode == "static"
    hits = [e for e in events if abs(e.timestamp - 199.6) <= 2.5]
    assert hits, "唯一确认进球 199.6s 未召回"
    assert len(events) >= 13, f"召回不足: {len(events)}"


@skip_missing
def test_balanced_recall_49fc():
    det = AdaptiveDetector(segments=STATIC_SEGS, models_dir=".", sensitivity="balanced")
    events = det.detect_video(V_49FC, fps=30.0)
    assert det.camera_mode == "static"
    assert len(events) >= 20, f"召回不足: {len(events)}"


@skip_missing
def test_balanced_recall_lqsp():
    det = AdaptiveDetector(segments=[(None, (516, 236, 536, 270))], models_dir=".", sensitivity="balanced")
    events = det.detect_video(V_LQSP, fps=30.0)
    assert det.camera_mode == "static"
    assert len(events) >= 20, f"召回不足: {len(events)}"


@skip_missing
def test_real_dynamic_video_classified_dynamic():
    mode, p50, frac = classify_camera_motion(V_DYNAMIC, max_checks=300)
    assert mode == "dynamic", f"真实手持视频被判为静态 (p50={p50:.2f}, frac={frac:.2f})"


@skip_missing
def test_real_dynamic_video_detects_events():
    det = AdaptiveDetector(segments=[], models_dir=".", sensitivity="balanced")
    events = det.detect_video(V_DYNAMIC, fps=30.0)
    assert det.camera_mode == "dynamic"
    assert len(events) >= 3, f"动态视频检出不足: {len(events)}"
    # 至少一半事件带篮球证据或高能量 (误报防线仍然在工作)
    evidenced = [e for e in events
                 if (e.detail or {}).get("ball", "").startswith(("ball", "in_basket", "score_rim"))
                 or (e.detail or {}).get("energy", 0) >= 13]
    assert len(evidenced) >= len(events) // 2
