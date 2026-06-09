"""桌面端可调用的分析服务层。"""
from pathlib import Path
from typing import Any

from ..domain.models import AnalysisRun, ClusterGroup, ShotClip
from ..pipeline import BasketballShotClipper
from ..utils import ensure_dir
from .export_service import ExportService
from .storage import AnalysisStorage


class AnalysisServiceError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message

    def to_dict(self) -> dict[str, str]:
        return {"code": self.code, "message": self.message}


class RunNotFoundError(AnalysisServiceError):
    def __init__(self, run_id: str):
        super().__init__("run_not_found", f"Analysis run '{run_id}' was not found.")


class ClusterNotFoundError(AnalysisServiceError):
    def __init__(self, run_id: str, cluster_id: str):
        super().__init__("cluster_not_found", f"Cluster '{cluster_id}' was not found in analysis run '{run_id}'.")


class AnalysisService:
    def __init__(self, config_path: str = "config.yaml", runs_dir: str | Path | None = None):
        self.config_path = config_path
        self.clipper = BasketballShotClipper(config_path)
        configured_runs_dir = self.clipper.config.get("storage", {}).get("runs_dir", "./analysis_runs")
        self.runs_dir = ensure_dir(runs_dir or configured_runs_dir)
        self.storage = AnalysisStorage(self.runs_dir)
        self.export_service = ExportService()

    def analysis_run_from_dict(self, payload: dict[str, Any]) -> AnalysisRun:
        clusters = [ClusterGroup(**item) for item in payload.get("clusters", [])]
        clips = [ShotClip(**item) for item in payload.get("clips", [])]
        return AnalysisRun(
            run_id=payload["run_id"],
            source_video=payload["source_video"],
            display_name=payload["display_name"],
            status=payload["status"],
            total_shots=payload["total_shots"],
            output_dir=payload.get("output_dir"),
            concatenated_video_path=payload.get("concatenated_video_path"),
            clusters=clusters,
            clips=clips,
        )

    def build_summary(self, source_video: str, analysis_run: dict[str, Any]) -> dict[str, Any]:
        return {
            "sourceVideo": source_video,
            "runId": analysis_run["run_id"],
            "status": analysis_run["status"],
            "totalShots": analysis_run.get("total_shots", 0),
            "outputDirectory": analysis_run.get("output_dir"),
            "concatenatedVideoPath": analysis_run.get("concatenated_video_path"),
            "clusters": [
                {
                    "clusterId": cluster["cluster_id"],
                    "displayName": cluster["display_name"],
                    "clipIds": cluster.get("clip_ids", []),
                }
                for cluster in analysis_run.get("clusters", [])
            ],
            "clips": [
                {
                    "clipId": clip["clip_id"],
                    "clusterId": clip["cluster_id"],
                    "clipPath": clip["clip_path"],
                    "thumbnailPath": clip.get("thumbnail_path"),
                    "timestampSeconds": clip["timestamp_seconds"],
                    "shotIndex": clip["shot_index"],
                }
                for clip in analysis_run.get("clips", [])
            ],
        }

    def list_runs(self) -> list[dict[str, Any]]:
        runs: list[dict[str, Any]] = []
        for run_id in self.storage.list_run_ids():
            try:
                run = self.storage.load_run(run_id)
            except FileNotFoundError:
                continue
            runs.append(
                self.build_summary(
                    run.source_video,
                    run.to_dict(),
                )
            )
        return runs

    def require_run(self, run_id: str) -> AnalysisRun:
        try:
            return self.storage.load_run(run_id)
        except FileNotFoundError as error:
            raise RunNotFoundError(run_id) from error

    def require_cluster(self, run: AnalysisRun, cluster_id: str) -> ClusterGroup:
        for cluster in run.clusters:
            if cluster.cluster_id == cluster_id:
                return cluster
        raise ClusterNotFoundError(run.run_id, cluster_id)

    def process_video(
        self,
        video_path: str,
        output_dir: str | None = None,
        progress_callback=None,
        skip_player_tracking: bool = False,
    ) -> dict[str, Any]:
        resolved_output_dir = None
        if output_dir:
            resolved_output_dir = str(Path(output_dir) / Path(video_path).stem)

        result = self.clipper.process(
            video_path=video_path,
            output_dir=resolved_output_dir,
            progress_callback=progress_callback,
            skip_player_tracking=skip_player_tracking,
        )
        analysis_run = self.analysis_run_from_dict(result["analysis_run"])
        self.storage.save_run(analysis_run)
        return self.build_summary(video_path, result["analysis_run"])

    def rename_cluster(self, run_id: str, cluster_id: str, display_name: str) -> dict[str, Any]:
        run = self.require_run(run_id)
        self.require_cluster(run, cluster_id)
        updated_clusters: list[ClusterGroup] = []

        for cluster in run.clusters:
            if cluster.cluster_id == cluster_id:
                updated_clusters.append(
                    ClusterGroup(
                        cluster_id=cluster.cluster_id,
                        display_name=display_name,
                        clip_ids=cluster.clip_ids,
                    )
                )
            else:
                updated_clusters.append(cluster)

        updated_run = AnalysisRun(
            run_id=run.run_id,
            source_video=run.source_video,
            display_name=run.display_name,
            status=run.status,
            total_shots=run.total_shots,
            output_dir=run.output_dir,
            concatenated_video_path=run.concatenated_video_path,
            clusters=updated_clusters,
            clips=run.clips,
        )
        self.storage.save_run(updated_run)
        return {"ok": True, "clusterId": cluster_id, "displayName": display_name}

    def export_cluster(self, run_id: str, cluster_id: str, destination_dir: str | Path) -> dict[str, Any]:
        run = self.require_run(run_id)
        self.require_cluster(run, cluster_id)
        exported_paths = self.export_service.export_cluster(run, cluster_id, destination_dir)
        return {"ok": True, "clusterId": cluster_id, "exportedPaths": exported_paths}
