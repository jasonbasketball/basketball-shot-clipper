"""YoloBallDetector 轨迹判定测试。"""

from src.detectors.yolo_ball_detector import BallTrack, YoloBallDetector


def _build_detector() -> YoloBallDetector:
    # 绕过真实 YOLO 初始化，专注测试纯逻辑方法。
    detector = YoloBallDetector.__new__(YoloBallDetector)
    detector._target_hoop = None
    return detector


def test_is_scoring_track_accepts_ordered_crossing_sequence():
    hoop = (40.0, 40.0, 60.0, 50.0)
    track = BallTrack(
        track_id=1,
        last_frame=14,
        last_x=50.0,
        last_y=55.0,
        observations=[
            (10, 50.0, 35.0, "above", 0.80),
            (12, 50.0, 44.0, "inside", 0.84),
            (14, 50.0, 55.0, "below", 0.88),
        ],
    )

    assert YoloBallDetector._is_scoring_track(track, hoop)


def test_is_scoring_track_rejects_missing_inside_state():
    hoop = (40.0, 40.0, 60.0, 50.0)
    track = BallTrack(
        track_id=1,
        last_frame=14,
        last_x=90.0,
        last_y=55.0,
        observations=[
            (10, 90.0, 30.0, "above", 0.80),
            (12, 90.0, 34.0, "above", 0.82),
            (14, 90.0, 55.0, "below", 0.86),
        ],
    )

    assert not YoloBallDetector._is_scoring_track(track, hoop)


def test_is_scoring_track_rejects_non_monotonic_downward_motion():
    hoop = (40.0, 40.0, 60.0, 50.0)
    track = BallTrack(
        track_id=1,
        last_frame=16,
        last_x=50.0,
        last_y=55.0,
        observations=[
            (10, 50.0, 35.0, "above", 0.80),
            (12, 50.0, 44.0, "inside", 0.84),
            (14, 50.0, 30.0, "inside", 0.83),
            (16, 50.0, 55.0, "below", 0.88),
        ],
    )

    assert not YoloBallDetector._is_scoring_track(track, hoop)


def test_update_ball_tracks_keeps_same_track_for_continuous_ball():
    detector = _build_detector()
    hoop = (40.0, 40.0, 60.0, 50.0)
    tracks = {}

    next_track_id = detector._update_ball_tracks(
        active_tracks=tracks,
        candidates=[(0.80, 50.0, 35.0)],
        frame_idx=10,
        hoop=hoop,
        history_gap_frames=45,
        max_track_stale_frames=20,
        max_match_distance=20.0,
        next_track_id=1,
    )

    assert next_track_id == 2
    assert len(tracks) == 1

    next_track_id = detector._update_ball_tracks(
        active_tracks=tracks,
        candidates=[(0.82, 52.0, 44.0)],
        frame_idx=12,
        hoop=hoop,
        history_gap_frames=45,
        max_track_stale_frames=20,
        max_match_distance=20.0,
        next_track_id=next_track_id,
    )

    assert next_track_id == 2
    assert len(tracks) == 1
    track = tracks[1]
    assert track.last_frame == 12
    assert len(track.observations) == 2
    assert track.observations[0][3] == "above"
    assert track.observations[1][3] == "inside"


def test_pick_scoring_track_rejects_low_confidence_track():
    detector = _build_detector()
    hoop = (40.0, 40.0, 60.0, 50.0)
    track = BallTrack(
        track_id=1,
        last_frame=16,
        last_x=50.0,
        last_y=55.0,
        observations=[
            (10, 50.0, 44.0, "inside", 0.009),
            (12, 50.0, 44.5, "inside", 0.0095),
            (16, 50.0, 55.0, "below", 0.009),
        ],
    )

    picked = detector._pick_scoring_track(
        active_tracks={1: track},
        frame_idx=16,
        hoop=hoop,
        min_gap=150,
        max_track_stale_frames=75,
    )

    assert picked is None


def test_pick_scoring_track_accepts_reasonable_confidence_track():
    detector = _build_detector()
    hoop = (40.0, 40.0, 60.0, 50.0)
    track = BallTrack(
        track_id=1,
        last_frame=16,
        last_x=50.0,
        last_y=55.0,
        observations=[
            (10, 50.0, 44.0, "inside", 0.25),
            (12, 50.0, 45.0, "inside", 0.30),
            (16, 50.0, 55.0, "below", 0.28),
        ],
    )

    picked = detector._pick_scoring_track(
        active_tracks={1: track},
        frame_idx=16,
        hoop=hoop,
        min_gap=150,
        max_track_stale_frames=75,
    )

    assert picked is not None
    chosen_track, chosen_conf = picked
    assert chosen_track.track_id == 1
    assert chosen_conf >= 0.25
