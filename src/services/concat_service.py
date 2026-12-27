"""片段拼接服务。"""
import subprocess
import tempfile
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

        concat_entries: list[str] = []
        for path in clip_paths:
            # Use absolute POSIX-style paths to avoid Windows concat demuxer
            # resolving relative paths against the list file directory.
            clip_path = Path(path).resolve()
            safe_path = clip_path.as_posix().replace("'", "'\\''")
            concat_entries.append(f"file '{safe_path}'")

        with tempfile.NamedTemporaryFile("w", suffix=".concat.txt", dir=output_path.parent,
                                         encoding="utf-8", delete=False) as manifest:
            concat_list_path = Path(manifest.name)
            manifest.write("\n".join(concat_entries))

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
            "-movflags", "+faststart",
            str(output_path),
        ]
        try:
            result = subprocess.run(command, capture_output=True, text=False, check=False)
            if result.returncode != 0:
                raise RuntimeError(result.stderr.decode("utf8", "replace")[-1500:] or "拼接失败")
        finally:
            concat_list_path.unlink(missing_ok=True)
        return str(output_path)
