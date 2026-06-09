"""分析运行存储测试"""
from pathlib import Path

from src.domain.models import AnalysisRun, ClusterGroup, ShotClip
from src.services.storage import AnalysisStorage


def test_save_and_load_analysis_run(tmp_path: Path):
    storage = AnalysisStorage(tmp_path)
    run = AnalysisRun(
        run_id="game-001",
        source_video="D:/篮球视频.mp4",
        display_name="篮球视频",
        status="completed",
        total_shots=2,
        output_dir="D:/WSL/output/game-001",
        concatenated_video_path="D:/WSL/output/game-001/all_made_shots.mp4",
        clusters=[
            ClusterGroup(
                cluster_id="person_a",
                display_name="Person A",
                clip_ids=["clip-1"],
            )
        ],
        clips=[
            ShotClip(
                clip_id="clip-1",
                shot_index=1,
                timestamp_seconds=12.5,
                clip_path="analysis_runs/game-001/clips/shot_001.mp4",
                thumbnail_path="analysis_runs/game-001/thumbnails/shot_001.jpg",
                cluster_id="person_a",
            )
        ],
    )

    metadata_path = storage.save_run(run)
    loaded = storage.load_run("game-001")

    assert metadata_path.exists()
    assert loaded.run_id == "game-001"
    assert loaded.output_dir == "D:/WSL/output/game-001"
    assert loaded.concatenated_video_path == "D:/WSL/output/game-001/all_made_shots.mp4"
    assert loaded.clusters[0].display_name == "Person A"
    assert loaded.clips[0].cluster_id == "person_a"
