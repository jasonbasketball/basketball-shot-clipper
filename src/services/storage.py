"""分析运行持久化存储服务。"""
import json
from pathlib import Path

from ..domain.models import AnalysisRun, ClusterGroup, ShotClip


class AnalysisStorage:
    def __init__(self, base_dir: str | Path):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def save_run(self, run: AnalysisRun) -> Path:
        run_dir = self.base_dir / run.run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        metadata_path = run_dir / "metadata.json"
        metadata_path.write_text(
            json.dumps(run.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return metadata_path

    def load_run(self, run_id: str) -> AnalysisRun:
        metadata_path = self.base_dir / run_id / "metadata.json"
        payload = json.loads(metadata_path.read_text(encoding="utf-8"))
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

    def list_run_ids(self) -> list[str]:
        files = sorted(self.base_dir.glob("*/metadata.json"),
                       key=lambda path: path.stat().st_mtime, reverse=True)
        return [path.parent.name for path in files]
