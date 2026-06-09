"""桌面端分析服务测试。"""
from pathlib import Path

import pytest

from src.services.analysis_service import AnalysisService, ClusterNotFoundError, RunNotFoundError


def test_analysis_service_returns_json_safe_summary(tmp_path: Path):
    service = AnalysisService(config_path="config.yaml", runs_dir=tmp_path)

    summary = service.build_summary(
        source_video="D:/篮球视频.mp4",
        analysis_run={
            "run_id": "run-1",
            "status": "completed",
            "output_dir": "D:/WSL/output/run-1",
            "concatenated_video_path": "D:/WSL/output/run-1/all_made_shots.mp4",
            "clusters": [
                {
                    "cluster_id": "person_01",
                    "display_name": "Person A",
                    "clip_ids": ["clip-1"],
                }
            ],
            "clips": [
                {
                    "clip_id": "clip-1",
                    "clip_path": "clips/shot_001.mp4",
                    "cluster_id": "person_01",
                    "timestamp_seconds": 8.0,
                    "shot_index": 1,
                }
            ],
        },
    )

    assert summary["sourceVideo"] == "D:/篮球视频.mp4"
    assert summary["outputDirectory"] == "D:/WSL/output/run-1"
    assert summary["concatenatedVideoPath"] == "D:/WSL/output/run-1/all_made_shots.mp4"
    assert summary["clusters"][0]["displayName"] == "Person A"
    assert summary["clips"][0]["clusterId"] == "person_01"


def test_analysis_service_can_list_saved_runs(tmp_path: Path):
    service = AnalysisService(config_path="config.yaml", runs_dir=tmp_path)
    service.storage.save_run(
        service.analysis_run_from_dict(
            {
                "run_id": "run-1",
                "source_video": "D:/篮球视频.mp4",
                "display_name": "篮球视频",
                "status": "completed",
                "total_shots": 1,
                "clusters": [],
                "clips": [],
            }
        )
    )

    runs = service.list_runs()

    assert len(runs) == 1
    assert runs[0]["runId"] == "run-1"
    assert runs[0]["clusters"] == []
    assert runs[0]["clips"] == []


def test_analysis_service_can_rename_cluster(tmp_path: Path):
    service = AnalysisService(config_path="config.yaml", runs_dir=tmp_path)
    service.storage.save_run(
        service.analysis_run_from_dict(
            {
                "run_id": "run-1",
                "source_video": "D:/篮球视频.mp4",
                "display_name": "篮球视频",
                "status": "completed",
                "total_shots": 1,
                "clusters": [
                    {
                        "cluster_id": "person_01",
                        "display_name": "Person 1",
                        "clip_ids": ["clip-1"],
                    }
                ],
                "clips": [
                    {
                        "clip_id": "clip-1",
                        "shot_index": 1,
                        "timestamp_seconds": 1.0,
                        "clip_path": str(tmp_path / "clip.mp4"),
                        "cluster_id": "person_01",
                    }
                ],
            }
        )
    )

    result = service.rename_cluster("run-1", "person_01", "张三")
    renamed_run = service.storage.load_run("run-1")

    assert result == {"ok": True, "clusterId": "person_01", "displayName": "张三"}
    assert renamed_run.clusters[0].display_name == "张三"


def test_analysis_service_can_export_cluster(tmp_path: Path):
    service = AnalysisService(config_path="config.yaml", runs_dir=tmp_path)
    clip_path = tmp_path / "clip.mp4"
    clip_path.write_bytes(b"test clip")
    service.storage.save_run(
        service.analysis_run_from_dict(
            {
                "run_id": "run-1",
                "source_video": "D:/篮球视频.mp4",
                "display_name": "篮球视频",
                "status": "completed",
                "total_shots": 1,
                "clusters": [
                    {
                        "cluster_id": "person_01",
                        "display_name": "Person 1",
                        "clip_ids": ["clip-1"],
                    }
                ],
                "clips": [
                    {
                        "clip_id": "clip-1",
                        "shot_index": 1,
                        "timestamp_seconds": 1.0,
                        "clip_path": str(clip_path),
                        "cluster_id": "person_01",
                    }
                ],
            }
        )
    )

    result = service.export_cluster("run-1", "person_01", tmp_path / "exports")

    assert result["ok"] is True
    assert result["clusterId"] == "person_01"
    assert len(result["exportedPaths"]) == 1
    assert Path(result["exportedPaths"][0]).exists()


def test_analysis_service_rename_cluster_raises_structured_error_for_missing_run(tmp_path: Path):
    service = AnalysisService(config_path="config.yaml", runs_dir=tmp_path)

    with pytest.raises(RunNotFoundError) as error:
        service.rename_cluster("missing-run", "person_01", "张三")

    assert error.value.code == "run_not_found"
    assert str(error.value) == "Analysis run 'missing-run' was not found."


def test_analysis_service_export_cluster_raises_structured_error_for_missing_cluster(tmp_path: Path):
    service = AnalysisService(config_path="config.yaml", runs_dir=tmp_path)
    clip_path = tmp_path / "clip.mp4"
    clip_path.write_bytes(b"test clip")
    service.storage.save_run(
        service.analysis_run_from_dict(
            {
                "run_id": "run-1",
                "source_video": "D:/篮球视频.mp4",
                "display_name": "篮球视频",
                "status": "completed",
                "total_shots": 1,
                "clusters": [
                    {
                        "cluster_id": "person_01",
                        "display_name": "Person 1",
                        "clip_ids": ["clip-1"],
                    }
                ],
                "clips": [
                    {
                        "clip_id": "clip-1",
                        "shot_index": 1,
                        "timestamp_seconds": 1.0,
                        "clip_path": str(clip_path),
                        "cluster_id": "person_01",
                    }
                ],
            }
        )
    )

    with pytest.raises(ClusterNotFoundError) as error:
        service.export_cluster("run-1", "person_99", tmp_path / "exports")

    assert error.value.code == "cluster_not_found"
    assert str(error.value) == "Cluster 'person_99' was not found in analysis run 'run-1'."
