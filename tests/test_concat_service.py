"""片段拼接服务测试"""
from pathlib import Path

from src.domain.models import AnalysisRun, ShotClip
from src.services.concat_service import ConcatService


def test_concat_service_orders_clips_by_shot_index(tmp_path: Path, monkeypatch):
    service = ConcatService()
    first = tmp_path / "shot_001.mp4"
    second = tmp_path / "shot_002.mp4"
    first.write_bytes(b"one")
    second.write_bytes(b"two")

    run = AnalysisRun(
        run_id="run-1",
        source_video="D:/篮球视频.mp4",
        display_name="篮球视频",
        status="completed",
        total_shots=2,
        clips=[
            ShotClip(
                clip_id="clip-2",
                shot_index=2,
                timestamp_seconds=20.0,
                clip_path=str(second),
                cluster_id="person_02",
            ),
            ShotClip(
                clip_id="clip-1",
                shot_index=1,
                timestamp_seconds=10.0,
                clip_path=str(first),
                cluster_id="person_01",
            ),
        ],
    )

    captured = {}

    def fake_concat(clip_paths, output_path):
        captured["clip_paths"] = clip_paths
        captured["output_path"] = output_path
        Path(output_path).write_bytes(b"joined")
        return output_path

    monkeypatch.setattr(service, "concatenate_clips", fake_concat)

    output = service.concatenate_run(run, tmp_path / "joined.mp4")

    assert output == str(tmp_path / "joined.mp4")
    assert captured["clip_paths"] == [str(first), str(second)]


def test_concat_service_builds_ffmpeg_concat_list(tmp_path: Path, monkeypatch):
    service = ConcatService()
    clip_a = tmp_path / "a.mp4"
    clip_b = tmp_path / "b.mp4"
    clip_a.write_bytes(b"a")
    clip_b.write_bytes(b"b")
    output = tmp_path / "joined.mp4"
    command_capture = {}

    def fake_run(command, capture_output, text, check):
        command_capture["command"] = command
        command_capture["list"] = Path(command[command.index("-i")+1]).read_text(encoding="utf-8")
        output.write_bytes(b"joined")

        class Result:
            returncode = 0
            stderr = ""

        return Result()

    monkeypatch.setattr("src.services.concat_service.subprocess.run", fake_run)

    result = service.concatenate_clips([str(clip_a), str(clip_b)], output)

    assert result == str(output)
    assert not list(tmp_path.glob("*.concat.txt"))
    contents = command_capture["list"]
    # ffmpeg concat 列表统一用正斜杠路径 (服务内部规范化)
    assert f"file '{clip_a.as_posix()}'" in contents
    assert f"file '{clip_b.as_posix()}'" in contents
    assert command_capture["command"][0:4] == ["ffmpeg", "-y", "-f", "concat"]
