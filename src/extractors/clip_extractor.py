"""视频片段截取器"""
import subprocess
from pathlib import Path
from typing import List, Optional
from ..detectors.shot_detector import ShotEvent
from ..utils import ensure_dir


class ClipExtractor:
    """使用 FFmpeg 精确截取视频片段

    从进球时刻前后截取指定时长的视频片段。
    """

    def __init__(
        self,
        before_seconds: float = 3.0,
        after_seconds: float = 3.0,
        output_codec: str = "h264",
        output_fps: int = 30,
    ):
        self.before_seconds = before_seconds
        self.after_seconds = after_seconds
        self.output_codec = output_codec
        self.output_fps = output_fps

    def extract_clips(
        self,
        video_path: str,
        events: List[ShotEvent],
        output_dir: str,
        player_labels: Optional[dict] = None,
        prefix: str = "shot",
    ) -> List[str]:
        """批量截取进球片段

        Args:
            video_path: 源视频路径
            events: 进球事件列表
            output_dir: 输出目录
            player_labels: {frame_idx: "player_name"} 球员标签映射
            prefix: 文件名前缀

        Returns:
            成功生成的片段文件路径列表
        """
        output_dir_path = ensure_dir(output_dir)
        output_paths: List[str] = []

        for i, event in enumerate(events):
            start_time = max(0, event.timestamp - self.before_seconds)
            duration = self.before_seconds + self.after_seconds

            # 确定球员标签
            player_tag = "unknown"
            if player_labels and event.frame_idx in player_labels:
                player_tag = player_labels[event.frame_idx]

            # 文件名
            filename = (
                f"{prefix}_{i + 1:03d}_{player_tag}"
                f"_t{event.timestamp:.1f}s.mp4"
            )
            output_path = str(output_dir_path / filename)

            success = self._extract_one(
                video_path, start_time, duration, output_path
            )
            if success:
                output_paths.append(output_path)

        return output_paths

    def extract_single(
        self,
        video_path: str,
        timestamp: float,
        output_path: str,
    ) -> Optional[str]:
        """截取单个片段

        Args:
            video_path: 源视频路径
            timestamp: 进球时间戳 (秒)
            output_path: 输出文件路径

        Returns:
            成功时返回输出路径，失败返回 None
        """
        start_time = max(0, timestamp - self.before_seconds)
        duration = self.before_seconds + self.after_seconds

        success = self._extract_one(
            video_path, start_time, duration, output_path
        )
        return output_path if success else None

    def extract_thumbnail(
        self,
        video_path: str,
        timestamp: float,
        output_path: str,
        width: int = 320,
    ) -> Optional[str]:
        """在进球时刻抽一帧作为缩略图 (jpg)。失败返回 None, 不阻断主流程。"""
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        t = max(0.0, timestamp)
        cmd = [
            "ffmpeg", "-y",
            "-ss", f"{t:.3f}",
            "-i", str(video_path),
            "-frames:v", "1",
            "-vf", f"scale={width}:-2",
            "-q:v", "4",
            "-loglevel", "error",
            str(output_path),
        ]
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="ignore")
            if result.returncode != 0:
                return None
            return output_path if Path(output_path).exists() else None
        except Exception:
            return None

    def _extract_one(
        self,
        video_path: str,
        start_time: float,
        duration: float,
        output_path: str,
    ) -> bool:
        """内部：执行单个 FFmpeg 截取

        使用 -ss 在 -i 之前 (输入 seek): 重编码模式下同样帧精确, 且避免重头解码。
        """
        # 确保输出目录存在
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)

        codec_map = {
            "h264": "libx264",
            "h265": "libx265",
            "copy": "copy",
        }
        vcodec = codec_map.get(self.output_codec, "libx264")

        cmd = [
            "ffmpeg", "-y",
            "-ss", str(start_time),     # 输入 seek: 跳到最近关键帧再精确解码, 比重头解码快 ~20x
            "-i", str(video_path),      # 重编码模式下输入 seek 同样是帧精确
            "-t", str(duration),
            "-c:v", vcodec,
            "-preset", "fast",
            "-crf", "23",
            "-r", str(self.output_fps),
            "-c:a", "aac",                # 保留音频
            "-b:a", "128k",
            "-avoid_negative_ts", "make_zero",
            "-loglevel", "error",
            str(output_path),
        ]

        try:
            result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="ignore")
            if result.returncode != 0:
                print(f"  FFmpeg error: {result.stderr[:200]}")
                return False
            return True
        except FileNotFoundError:
            print("  Error: ffmpeg not found. Please install ffmpeg.")
            return False
        except Exception as e:
            print(f"  Error extracting clip: {e}")
            return False
