from pathlib import Path

import pytest

from src.detectors.shot_detector import ShotEvent
from src.extractors.clip_extractor import ClipExtractor
from src.services.analysis_service import AnalysisService, AnalysisServiceError


def test_clips_do_not_replay_the_previous_possession(monkeypatch, tmp_path):
    cuts = []
    extractor = ClipExtractor(before_seconds=4.5, after_seconds=2.5)
    monkeypatch.setattr(extractor, "_extract_one",
                        lambda video, start, length, path: cuts.append((start, start+length)) or True)
    events = [ShotEvent(frame_idx=i, timestamp=t, confidence=.8)
              for i, t in enumerate((.5, 12, 17, 30))]
    paths = extractor.extract_clips("game", events, str(tmp_path), start_index=3)
    assert [Path(p).name[:8] for p in paths] == ["shot_003", "shot_004", "shot_005", "shot_006"]
    assert cuts[0] == (0, 3)
    assert cuts[-1] == (25.5, 32.5)
    assert cuts[1][1] == pytest.approx(cuts[2][0])
    assert 12 < cuts[1][1] < 17


def test_selected_export_is_ordered_unique_and_non_destructive(tmp_path, monkeypatch):
    service = AnalysisService(runs_dir=tmp_path / 'runs')
    paths = [tmp_path / f"shot{i}.mp4" for i in range(3)]
    for path in paths:
        path.write_bytes(b'clip')
    service.storage.save_run(service.analysis_run_from_dict(dict(
        run_id="game", display_name="game", source_video="game.mp4", status="completed",
        total_shots=3, output_dir=str(tmp_path),
        clips=[dict(clip_id=str(i), shot_index=i, clip_path=str(path),
                    cluster_id="unknown", timestamp_seconds=i*10) for i, path in enumerate(paths)])))
    calls = []
    def concatenate(clips, output):
        calls.append(clips)
        Path(output).write_bytes(b'new video')
        return str(output)
    monkeypatch.setattr(service.clipper.concat_service, "concatenate_clips", concatenate)
    from datetime import datetime
    class FrozenClock(datetime):
        @classmethod
        def now(cls):
            return cls(2026, 12, 28)
    monkeypatch.setattr("src.services.analysis_service.datetime", FrozenClock)
    first = service.export_selection("game", ["2", "0", "0"])
    second = service.export_selection("game", ["0", "1"])
    assert first["path"] != second["path"]
    assert calls[0] == [str(paths[0]), str(paths[2])]
    assert all(path.read_bytes() == b"clip" for path in paths)
    for invalid in ([], ["4"], ["0", "../"]):
        with pytest.raises(AnalysisServiceError):
            service.export_selection("game", invalid)
