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

    def clip_window(self, timestamp, previous=None, following=None):
        """相邻片段重叠时在两球之间按预留时长比例切开，保留两个进球。"""
        before, after = self.before_seconds, self.after_seconds
        span = before + after
        if min(before, after) < 0 or span <= 0:
            raise ValueError("片段前后时长必须非负且总时长大于零")
        start = max(0.0, timestamp - before)
        end = timestamp + after
        if previous is not None and timestamp - previous < span:
            start = max(start, previous + (timestamp - previous) * after / span)
        if following is not None and following - timestamp < span:
            end = min(end, timestamp + (following - timestamp) * after / span)
        return start, end - start

    def extract_clips(
        self,
        video_path: str,
        events: List[ShotEvent],
        output_dir: str,
        player_labels: Optional[dict] = None,
        prefix: str = "shot",
        start_index: int = 1,
        previous: Optional[float] = None,
        following: Optional[float] = None,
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
            start_time, duration = self.clip_window(
                event.timestamp,
                events[i-1].timestamp if i else previous,
                events[i+1].timestamp if i+1 < len(events) else following,
            )

            # 确定球员标签
            player_tag = ""
            if player_labels and event.frame_idx in player_labels:
                player_tag = "_" + str(player_labels[event.frame_idx])

            # 文件名
            filename = (
                f"{prefix}_{start_index + i:03d}{player_tag}"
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
        start_time, duration = self.clip_window(timestamp)

        success = self._extract_one(
            video_path, start_time, duration, output_path
        )
        return output_path if success else None

    def extract_thumbnail(
        self,
        video_path: str,
        timestamp: float,
        output_path: str,
        width: int = 480,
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
            "-map", "0:v:0", "-map", "0:a:0?",
            *([] if vcodec == "copy" else [
                "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
                "-r", str(self.output_fps),
            ]),
            "-c:a", "aac", "-b:a", "160k",
            "-af", f"afade=t=in:d=0.04,afade=t=out:st={max(0, duration-.07):.4f}:d=0.07",
            "-movflags", "+faststart",
            "-loglevel", "error",
            str(output_path),
        ]

        try:
            result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="ignore")
            if result.returncode != 0:
                print(f"  FFmpeg error: {result.stderr[:200]}")
                return False
            return Path(output_path).is_file() and Path(output_path).stat().st_size > 0
        except FileNotFoundError:
            print("  Error: ffmpeg not found. Please install ffmpeg.")
            return False
        except Exception as e:
            print(f"  Error extracting clip: {e}")
            return False
