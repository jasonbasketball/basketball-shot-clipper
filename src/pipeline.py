"""主处理管道"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional, Protocol, Sequence

import cv2

# 重依赖 (ultralytics/torch/supervision/easyocr) 全部按需懒加载,
# 使 net_ripple 流程只需 cv2 + numpy + pyyaml 即可运行。
from .detectors.net_ripple_detector import NetRippleDetector
from .domain.models import AnalysisRun, ClusterGroup, ShotClip
from .extractors.clip_extractor import ClipExtractor
from .services.clustering import cluster_clip_embeddings
from .services.concat_service import ConcatService
from .utils import load_config, setup_logging


class BasketballShotClipper:
    def __init__(self, config_path: str = "config.yaml"):
        self.config = load_config(config_path)
        self.logger = setup_logging()

        model_config = self.config["models"]
        shot_config = self.config["shot_detection"]
        player_config = self.config["player_tracking"]
        jersey_config = self.config["jersey_number"]
        clip_config = self.config["clip_extraction"]

        method = shot_config.get("method", "model")
        model_path = model_config.get("shot_detector", "models/basketball_shot.pt")
        threshold = model_config.get("confidence_threshold", 0.25)
        sensitivity = shot_config.get("sensitivity", "balanced")

        if method == "adaptive":
            from .detectors.adaptive_detector import AdaptiveDetector
            default = [
                (seg.get("until"), tuple(seg["roi"]))
                for seg in shot_config.get("default_segments", shot_config.get("segments", []))
            ]
            # ONNX 模型目录: 开发环境=仓库根, 打包环境=resources/python
            models_dir = str(Path(__file__).resolve().parent.parent)
            self.shot_detector = AdaptiveDetector(
                segments=default, models_dir=models_dir, sensitivity=sensitivity,
                broadcast=shot_config.get("broadcast", True))
            self._shot_detector_default_segments = default
            self._per_video_segments = {
                k: [(seg.get("until"), tuple(seg["roi"])) for seg in v]
                for k, v in shot_config.get("per_video", {}).items()
            }
        elif method == "net_ripple":
            default = [
                (seg.get("until"), tuple(seg["roi"]))
                for seg in shot_config.get("default_segments", shot_config.get("segments", []))
            ]
            self.shot_detector = NetRippleDetector(default)
            self._shot_detector_default_segments = default
            # 按视频文件覆盖 segments: per_video 的 key 是视频文件名 (无扩展名)
            self._per_video_segments = {
                k: [(seg.get("until"), tuple(seg["roi"])) for seg in v]
                for k, v in shot_config.get("per_video", {}).items()
            }
        elif method == "yolo_ball":
            from .detectors.yolo_ball_detector import YoloBallDetector
            self.shot_detector = YoloBallDetector(model_path)
        elif method == "strict_ball":
            from .detectors.strict_ball_verified_detector import StrictBallVerifiedDetector
            self.shot_detector = StrictBallVerifiedDetector(model_path, threshold)
        elif method == "improved_ball":
            from .detectors.improved_ball_detector import ImprovedBallDetector
            self.shot_detector = ImprovedBallDetector(
                hoop_model_path=model_path,
                ball_model_path=model_config.get("shot_ball_detector", "models/yolo11s_basketball.pt"),
                extra_ball_model_path=model_config.get("extra_ball_detector"),
            )
        elif method == "strict":
            from .detectors.strict_net_detector import StrictNetDetector
            self.shot_detector = StrictNetDetector(model_path, threshold)
        elif method == "net_motion":
            from .detectors.net_motion_detector import NetMotionDetector
            self.shot_detector = NetMotionDetector(model_path, threshold)
        elif method == "dual":
            from .detectors.dual_confirm_detector import DualConfirmDetector
            self.shot_detector = DualConfirmDetector(model_path, threshold)
        elif method == "hybrid":
            from .detectors.hybrid_detector import HybridShotDetector
            self.shot_detector = HybridShotDetector(model_path, threshold)
        else:
            from .detectors.shot_detector import ShotDetector
            self.shot_detector = ShotDetector(model_path, threshold, method=method)

        self.shot_method = method
        default_sample_every = 2 if method in ("yolo_ball",) else 1
        self.shot_sample_every = max(1, int(shot_config.get("sample_every", default_sample_every)))
        self.shot_max_frames = shot_config.get("max_frames")
        self.shot_min_confidence = float(shot_config.get("min_confidence", 0.55))
        self.player_tracker = None  # 懒加载: 仅在需要球员追踪时才加载 YOLO 模型
        self._player_tracker_config = {
            "model_path": model_config.get("player_detector", "yolov8x.pt"),
            "confidence_threshold": player_config.get("min_detection_confidence", 0.5),
        }
        self.player_frame_step = max(1, int(player_config.get("frame_step", 5)))
        # OCR 初始化开销较大，当前流程暂未使用号码识别结果，先按需延迟加载。
        self.number_ocr = None
        self.number_ocr_enabled = jersey_config.get("enabled", True)
        self.number_ocr_method = jersey_config.get("method", "easyocr")
        self.clip_extractor = ClipExtractor(
            before_seconds=clip_config.get("before_seconds", 3.0),
            after_seconds=clip_config.get("after_seconds", 3.0),
            output_codec=clip_config.get("output_codec", "h264"),
            output_fps=clip_config.get("output_fps", 30),
        )
        self.concat_service = ConcatService()

    def process(self, video_path: str, output_dir: Optional[str] = None, progress_callback=None,
                skip_player_tracking: bool = False, sensitivity: Optional[str] = None) -> dict:
        video_file = Path(video_path)
        if not video_file.exists():
            raise FileNotFoundError(f"Video not found: {video_file}")

        # 运行时灵敏度覆盖 (UI 传入)
        if sensitivity and hasattr(self.shot_detector, "sensitivity"):
            from .detectors.adaptive_detector import SENSITIVITY_PRESETS
            if sensitivity in SENSITIVITY_PRESETS:
                preset = SENSITIVITY_PRESETS[sensitivity]
                self.shot_detector.sensitivity = sensitivity
                self.shot_detector.ball_mode = preset["ball_mode"]
                self.shot_detector.gate_ball_floor = preset["gate_ball_floor"]
                self.shot_detector.gate_energy_keep = preset["gate_energy_keep"]
                self.shot_detector.peak_k = preset["peak_k"]
                self.logger.info(f"  Sensitivity override: {sensitivity}")

        output_path = Path(output_dir) if output_dir else Path(self.config["output"]["base_dir"]) / video_file.stem
        output_path.mkdir(parents=True, exist_ok=True)
        self.logger.info(f"Processing: {video_file} → {output_path}")

        capture = cv2.VideoCapture(str(video_file))
        fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        capture.release()
        if total_frames < 1 or fps <= 0:
            raise ValueError("无法读取视频，请检查文件是否完整、编码是否支持。")
        duration = total_frames / fps
        self.logger.info(f"Video: {total_frames} frames, {fps:.1f} fps, {duration:.0f}s")

        # 解析当前视频要用的 segments: 优先 per_video, 次之 default_segments,
        # 都没有 -> 调自动识别 (尝试找到最近筐).
        method = self.config.get("shot_detection", {}).get("method", "model")
        per_video = getattr(self, "_per_video_segments", {})
        override = per_video.get(video_file.stem)
        default = getattr(self, "_shot_detector_default_segments", None)
        use_segments = None

        if override:
            use_segments = override
            self.logger.info(f"  Using per_video segments for '{video_file.stem}': {len(override)} segments")
        elif default:
            use_segments = default
            self.logger.info(f"  Using default_segments: {len(default)} segments")
        elif method in ("net_ripple", "adaptive"):
            self._cb(progress_callback, "定位篮筐", 0, 1)
            from .detectors.hoop_detector import detect_segments as _detect
            detected = _detect(str(video_file))
            if detected:
                use_segments = detected
                self.logger.info(f"  Auto-detected {len(detected)} segments: {[(u, r) for u, r in detected]}")
            else:
                self.logger.warning("  Auto-detect failed; no segments configured for this video")
            self._cb(progress_callback, "定位篮筐", 1, 1)

        if use_segments:
            self.shot_detector.segments = [
                {"until": u, "net": r, "ext": (r[0] - 14, r[1] - 10, r[2] + 14, r[3] + 38)}
                for u, r in use_segments
            ]
        else:
            self.shot_detector.segments = []

        self.logger.info("Phase 1/4: Detecting shots...")
        self._cb(progress_callback, "进球检测", 0, max(total_frames, 1))
        shot_events = self.shot_detector.detect_video(
            str(video_file),
            fps,
            sample_every=self.shot_sample_every,
            progress_callback=lambda current, total: self._cb(progress_callback, "进球检测", current, total),
            max_frames=self.shot_max_frames,
        )
        shot_events = sorted((e for e in shot_events if e.confidence >= self.shot_min_confidence),
                             key=lambda e: e.timestamp)
        self._cb(progress_callback, "进球检测", max(total_frames, 1), max(total_frames, 1))
        self.logger.info(f"  Found {len(shot_events)} shots")

        player_tracks: dict = {}
        if skip_player_tracking:
            self.logger.info("Phase 2/4: Tracking players [SKIPPED for speed]")
            self._cb(progress_callback, "球员追踪", 1, 1)
        else:
            self.logger.info("Phase 2/4: Tracking players...")
            self._cb(progress_callback, "球员追踪", 0, max(total_frames, 1))
            player_tracks = self._track_players(str(video_file), total_frames, progress_callback)
            self._cb(progress_callback, "球员追踪", max(total_frames, 1), max(total_frames, 1))
            self.logger.info(f"  {len(self.player_tracker.tracks)} players")

        self.logger.info("Phase 3/4: Extracting clips...")
        self._cb(progress_callback, "片段提取", 0, max(len(shot_events), 1))
        output_paths, clip_models, cluster_models = self._extract_and_group_clips(
            video_path=str(video_file),
            output_dir=output_path,
            shot_events=shot_events,
            progress_callback=progress_callback,
        )
        self._cb(progress_callback, "片段提取", max(len(shot_events), 1), max(len(shot_events), 1))

        concatenated_video_path = None
        if output_paths:
            self._cb(progress_callback, "拼接输出", 0, 1)
            concatenated_video_path = self.concat_service.concatenate_clips(
                output_paths,
                output_path / "all_made_shots.mp4",
            )
            self._cb(progress_callback, "拼接输出", 1, 1)

        analysis_run = AnalysisRun(
            run_id=output_path.name or video_file.stem,
            source_video=str(video_file),
            display_name=video_file.stem,
            status="completed",
            total_shots=len(shot_events),
            output_dir=str(output_path),
            concatenated_video_path=concatenated_video_path,
            clusters=cluster_models,
            clips=clip_models,
        )

        metadata_payload = {
            "source_video": str(video_file),
            "fps": fps,
            "duration": duration,
            "method": self.shot_method,
            "total_shots": len(shot_events),
            "clips": len(output_paths),
            "concatenated_video_path": concatenated_video_path,
            "shots": [
                {
                    "n": index + 1,
                    "t": round(event.timestamp, 1),
                    "frame": event.frame_idx,
                    "conf": round(event.confidence, 3),
                    "evidence": (getattr(event, "detail", None) or {}).get("ball"),
                    "score_update": (getattr(event, "detail", None) or {}).get("score_update"),
                }
                for index, event in enumerate(shot_events)
            ],
            "analysis_run": analysis_run.to_dict(),
        }
        metadata_path = output_path / "metadata.json"
        metadata_path.write_text(json.dumps(metadata_payload, indent=2, ensure_ascii=False), encoding="utf-8")

        self.logger.info(f"Done! {len(shot_events)} shots → {len(output_paths)} clips")
        self._cb(progress_callback, "完成", 1, 1)
        return {
            "shot_events": shot_events,
            "output_paths": output_paths,
            "metadata_path": str(metadata_path),
            "player_tracks": player_tracks,
            "concatenated_video_path": concatenated_video_path,
            "analysis_run": analysis_run.to_dict(),
        }

    def _track_players(self, video_path: str, total_frames: int, progress_callback=None) -> dict[int, list[float]]:
        if self.player_tracker is None:
            from .detectors.player_detector import PlayerTracker
            self.player_tracker = PlayerTracker(**self._player_tracker_config)
        capture = cv2.VideoCapture(video_path)
        frame_index = 0
        current_tracks: dict[int, list[float]] = {}

        while frame_index < total_frames:
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, frame = capture.read()
            if not ok:
                break

            raw_tracks = self.player_tracker.update(frame, frame_index)
            current_tracks = {
                track_id: [float(value) for value in (bbox.tolist() if hasattr(bbox, "tolist") else bbox)]
                for track_id, bbox in raw_tracks.items()
            }
            if frame_index % 1000 == 0:
                self._cb(progress_callback, "球员追踪", frame_index, total_frames)
            frame_index += self.player_frame_step

        capture.release()
        return current_tracks

    def _extract_and_group_clips(
        self,
        video_path: str,
        output_dir: Path,
        shot_events: Sequence[ShotEventLike],
        progress_callback=None,
    ) -> tuple[list[str], list[ShotClip], list[ClusterGroup]]:
        clip_records: list[dict[str, Any]] = []
        output_paths: list[str] = []
        total_shots = max(len(shot_events), 1)

        for shot_index, event in enumerate(shot_events, start=1):
            player_id = (
                self.player_tracker.get_player_at(event.frame_idx, (0.0, 0.0))
                if self.player_tracker is not None
                else None
            )
            default_cluster_id = f"person_{player_id:02d}" if player_id is not None else "unknown"
            shot_dir = output_dir / default_cluster_id
            clip_paths = self.clip_extractor.extract_clips(
                video_path,
                [event],
                str(shot_dir),
                start_index=shot_index,
                previous=shot_events[shot_index-2].timestamp if shot_index > 1 else None,
                following=shot_events[shot_index].timestamp if shot_index < total_shots else None,
            )
            if not clip_paths:
                raise RuntimeError(f"第 {shot_index} 段导出失败，请检查 FFmpeg、输出目录和磁盘空间。")

            clip_id = f"clip-{shot_index}"
            clip_path = clip_paths[0]
            output_paths.append(clip_path)
            # 缩略图: 进球时刻帧, 与片段同目录同名 .jpg
            thumb_path = str(Path(clip_path).with_suffix(".jpg"))
            thumb_path = self.clip_extractor.extract_thumbnail(
                video_path, event.timestamp, thumb_path)
            detail = getattr(event, "detail", None) or {}
            ball_evidence = detail.get("ball") if isinstance(detail, dict) else None
            clip_records.append(
                {
                    "clip_id": clip_id,
                    "clip_path": clip_path,
                    "shot_index": shot_index,
                    "timestamp_seconds": event.timestamp,
                    "cluster_id": default_cluster_id,
                    "default_cluster_id": default_cluster_id,
                    "embedding": [float(player_id if player_id is not None else shot_index)],
                    "thumbnail_path": thumb_path,
                    "confidence": float(getattr(event, "confidence", 0.0) or 0.0),
                    "ball_evidence": ball_evidence,
                }
            )
            self._cb(progress_callback, "片段提取", shot_index, total_shots)

        assignments = cluster_clip_embeddings(clip_records) if clip_records else {}

        cluster_to_clip_ids: dict[str, list[str]] = {}
        clip_models: list[ShotClip] = []
        for clip in clip_records:
            clip_id = str(clip["clip_id"])
            default_cluster_id = str(clip["default_cluster_id"])
            cluster_id = assignments.get(clip_id, default_cluster_id)
            # 没有球员身份信息 (未启用/未识别) 的片段不参与"猜人"分组,
            # 否则每个进球都会被当成一个不存在的球员 (Person 01/02/...)
            if default_cluster_id == "unknown":
                cluster_id = "unknown"
            clip_path = str(clip["clip_path"])
            cluster_to_clip_ids.setdefault(cluster_id, []).append(clip_id)
            clip_models.append(
                ShotClip(
                    clip_id=clip_id,
                    shot_index=int(clip["shot_index"]),
                    timestamp_seconds=float(clip["timestamp_seconds"]),
                    clip_path=clip_path,
                    thumbnail_path=clip["thumbnail_path"],
                    cluster_id=cluster_id,
                    confidence=clip.get("confidence"),
                    ball_evidence=clip.get("ball_evidence"),
                )
            )

        cluster_models = [
            ClusterGroup(
                cluster_id=cluster_id,
                display_name=self._cluster_display_name(cluster_id),
                clip_ids=clip_ids,
            )
            for cluster_id, clip_ids in sorted(cluster_to_clip_ids.items())
        ]

        return output_paths, clip_models, cluster_models

    @staticmethod
    def _cluster_display_name(cluster_id: str) -> str:
        """分组显示名: 未分组 / 球员 NN (中文界面)。"""
        if cluster_id == "unknown":
            return "未分组"
        if cluster_id.startswith("person_"):
            suffix = cluster_id.split("_", 1)[1]
            return f"球员 {suffix}"
        return cluster_id.replace("_", " ").title()

    @staticmethod
    def _cb(callback, phase, current, total):
        if callback:
            try:
                callback(phase, current, total)
            except Exception:
                pass


class ShotEventLike(Protocol):
    frame_idx: int
    timestamp: float
    confidence: float
