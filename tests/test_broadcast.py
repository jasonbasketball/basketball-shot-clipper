"""Score strip safeguards and comparison against manually checked shooting times."""
from pathlib import Path
import numpy as np
import pytest

GAME = next(Path("D:/BOMBE篮球录像").glob("f249*.mp4"), None)
# Approximate times of the ball at the rim, not scoreboard update times.
RIM_TIMES = [83.2, 120.4, 220.0, 252.7, 347.1, 374.1, 573.6, 607.0, 641.2,
             664.4, 717.4, 740.2, 782.0, 898.2, 913.5]


def test_skip_unrelated_and_unstable_overlays():
    from src.detectors.broadcast import strip_features, score_changes
    assert strip_features(np.zeros((324, 720, 3), np.uint8)) is None
    assert score_changes([None] * 72) == []
    rng = np.random.default_rng(21)
    assert score_changes(list(rng.random((100, 2, 12, 16)))) == []


def test_only_persistent_single_team_change():
    from src.detectors.broadcast import score_changes
    frames = np.zeros((140, 2, 12, 16), np.float32)
    frames[15:18, 1] = .3  # short obstruction
    frames[35:, 0, 4:9, 10:13] = 1
    frames[70:, 1, 3:9, 4:8] = 1
    frames[105:, :, 4:8, 1:4] = 1  # both teams changing at once
    assert score_changes(list(frames)) == [35, 70]


@pytest.mark.slow
@pytest.mark.skipif(not GAME, reason="Local broadcast not present")
def test_scoring_plays_one_to_one():
    from src.detectors.adaptive_detector import AdaptiveDetector
    events = AdaptiveDetector(models_dir=".").detect_video(str(GAME), 30)
    assert len(events) == len(RIM_TIMES)
    for event, target in zip(events, RIM_TIMES):
        assert abs(event.timestamp - target) < 1.0, (event.timestamp, target)
        assert event.detail["ball"].startswith("score_rim")
