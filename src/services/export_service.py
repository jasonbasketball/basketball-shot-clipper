"""导出服务。"""
import shutil
from pathlib import Path

from ..domain.models import AnalysisRun
from ..utils import ensure_dir


class ExportService:
    def export_cluster(self, run: AnalysisRun, cluster_id: str, destination_dir: str | Path) -> list[str]:
        destination = ensure_dir(destination_dir)
        exported_paths: list[str] = []

        for clip in run.clips:
            if clip.cluster_id != cluster_id or not clip.clip_path:
                continue

            source_path = Path(clip.clip_path)
            if not source_path.exists():
                continue

            target_path = destination / source_path.name
            shutil.copy2(source_path, target_path)
            exported_paths.append(str(target_path))

        return exported_paths
