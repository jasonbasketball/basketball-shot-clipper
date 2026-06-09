"""片段拼接服务。"""
import subprocess
from pathlib import Path

from ..domain.models import AnalysisRun


class ConcatService:
    def concatenate_run(self, run: AnalysisRun, output_path: str | Path) -> str:
        ordered_clips = [
            clip.clip_path
            for clip in sorted(run.clips, key=lambda item: item.shot_index)
            if clip.clip_path
        ]
        return str(self.concatenate_clips(ordered_clips, output_path))

    def concatenate_clips(self, clip_paths: list[str], output_path: str | Path) -> str:
        output_path = Path(output_path).resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        concat_list_path = output_path.with_suffix(".concat.txt")

        concat_entries: list[str] = []
        for path in clip_paths:
            # Use absolute POSIX-style paths to avoid Windows concat demuxer
            # resolving relative paths against the list file directory.
            clip_path = Path(path).resolve()
            concat_entries.append(f"file '{clip_path.as_posix()}'")

        concat_list_path.write_text(
            "\n".join(concat_entries),
            encoding="utf-8",
        )

        command = [
            "ffmpeg",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_list_path),
            "-c",
            "copy",
            str(output_path),
        ]
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        if result.returncode != 0:
            raise RuntimeError(result.stderr or "Failed to concatenate clips")
        return str(output_path)
