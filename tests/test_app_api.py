"""Python 桌面桥接 API 测试。"""
import json
import subprocess
import sys
from pathlib import Path

from src.services.analysis_service import AnalysisService


def test_app_api_healthcheck():
    result = subprocess.run(
        [sys.executable, "-m", "src.app_api", "healthcheck"],
        capture_output=True,
        text=True,
        check=True,
    )

    payload = json.loads(result.stdout)
    assert payload == {"ok": True}


def test_app_api_list_runs(tmp_path: Path):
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

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.app_api",
            "list-runs",
            "--runs-dir",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )

    payload = json.loads(result.stdout)
    assert len(payload) == 1
    assert payload[0]["runId"] == "run-1"


def test_app_api_returns_structured_json_error_for_missing_run(tmp_path: Path):
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.app_api",
            "rename-cluster",
            "--runs-dir",
            str(tmp_path),
            "--run-id",
            "missing-run",
            "--cluster-id",
            "person_01",
            "--display-name",
            "张三",
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 1
    payload = json.loads(result.stdout)
    assert payload == {
        "ok": False,
        "error": {
            "code": "run_not_found",
            "message": "Analysis run 'missing-run' was not found.",
        },
    }


def test_app_api_returns_structured_json_error_for_missing_cluster(tmp_path: Path):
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

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.app_api",
            "export-cluster",
            "--runs-dir",
            str(tmp_path),
            "--run-id",
            "run-1",
            "--cluster-id",
            "person_99",
            "--destination-dir",
            str(tmp_path / "exports"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 1
    payload = json.loads(result.stdout)
    assert payload == {
        "ok": False,
        "error": {
            "code": "cluster_not_found",
            "message": "Cluster 'person_99' was not found in analysis run 'run-1'.",
        },
    }
