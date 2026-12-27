"""桌面端可调用的分析服务层。"""
import logging
import re
from datetime import datetime
import shutil
import tempfile
from pathlib import Path
from typing import Any, Optional

import cv2
import yaml

from ..domain.models import AnalysisRun, ClusterGroup, ShotClip
from ..pipeline import BasketballShotClipper
from ..utils import ensure_dir, load_config
from .export_service import ExportService
from .storage import AnalysisStorage


logger = logging.getLogger("basketball_clipper")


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

    # ---- 标定支持 ----
    def prepare_video(self, video_path: str) -> dict[str, Any]:
        """检查视频是否已标定 (per_video 命中). 未标定时返回预览图 (data URL),
        让用户拖框确认后写入 per_video.

        不再调自动识别 (实测这个场地不靠谱, 而且扫一遍视频要 1-2 分钟, 体验差).
        """
        stem = Path(video_path).stem
        shot_cfg = self.clipper.config.get("shot_detection", {})
        per_video = shot_cfg.get("per_video", {})
        if not Path(video_path).is_file():
            raise AnalysisServiceError("video_not_found", f"Video file not found: {video_path}")

        # 其他球场的近筐位置可以完全不同。只按当前帧尺寸检查所有已保存的框。
        existing = per_video.get(stem)
        if existing:
            width, height = self._frame_size(video_path)
            if all(self._valid_roi(seg.get("roi", []), width, height) for seg in existing):
                return {"needs_calibration": False, "source": "per_video", "video_stem": stem}
            preview = self._extract_preview_frame(video_path)
            return {
                "needs_calibration": True, "video_stem": stem,
                "preview_image": preview["data_url"], "preview_path": preview["path"],
                "auto_suggestion": None,
                "warning": "上次保存的选框超出当前画面或太小，请重新框选篮网。",
            }

        method = shot_cfg.get("method", "")
        if method == "adaptive":
            try:
                from ..detectors.adaptive_detector import classify_camera_motion
                mode, p50, frac = classify_camera_motion(video_path, max_checks=160)
                if mode == "dynamic":
                    logger.info(
                        "prepare_video: %s 为动态机位 (p50=%.2fpx, frac=%.2f) -> 免标定",
                        stem, p50, frac)
                    return {
                        "needs_calibration": False,
                        "source": "dynamic_camera",
                        "camera_mode": "dynamic",
                        "video_stem": stem,
                    }
            except Exception as e:
                logger.warning("camera motion pre-check failed (%s) -> 走标定流程", e)

        # 3. 固定机位未标定: 生成预览图 (data URL), 让用户拖框
        preview = self._extract_preview_frame(video_path)
        return {
            "needs_calibration": True,
            "video_stem": stem,
            "preview_image": preview["data_url"],
            "preview_path": preview["path"],
            "auto_suggestion": None,  # 不再自动识别 (既慢又不准)
        }

    @staticmethod
    def _frame_size(video_path):
        cap = cv2.VideoCapture(video_path)
        try:
            return int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        finally:
            cap.release()

    @staticmethod
    def _valid_roi(roi, width, height):
        if not isinstance(roi, (list, tuple)) or len(roi) != 4:
            return False
        x1, y1, x2, y2 = roi
        return 0 <= x1 <= x2 - 8 and x2 <= width and 0 <= y1 <= y2 - 8 and y2 <= height

    def save_pending_roi(self, video_path: str, x1: int, y1: int, x2: int, y2: int) -> dict[str, Any]:
        """把用户框选的网 ROI 写入 config.yaml 的 per_video[stem]."""
        if not self._valid_roi([x1, y1, x2, y2], *self._frame_size(video_path)):
            raise AnalysisServiceError("invalid_roi", "选框应在画面内，且宽高至少为 8 像素。")
        stem = Path(video_path).stem
        cfg = load_config(self.config_path)
        shot = cfg.setdefault("shot_detection", {})
        pv = shot.setdefault("per_video", {})
        pv[stem] = [{"until": None, "roi": [int(x1), int(y1), int(x2), int(y2)]}]
        with open(self.config_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
        # 重载 detector 的 per_video 配置
        self.clipper._per_video_segments = {
            k: [(seg.get("until"), tuple(seg["roi"])) for seg in v]
            for k, v in shot.get("per_video", {}).items()
        }
        return {"ok": True, "video_stem": stem, "roi": [x1, y1, x2, y2]}

    def clear_video_roi(self, video_path: str) -> dict[str, Any]:
        """删除该视频在 per_video 里的条目 (用 default_segments 兜底)."""
        stem = Path(video_path).stem
        cfg = load_config(self.config_path)
        shot = cfg.setdefault("shot_detection", {})
        pv = shot.setdefault("per_video", {})
        existed = pv.pop(stem, None) is not None
        with open(self.config_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
        # 同步内存
        self.clipper._per_video_segments = {
            k: [(seg.get("until"), tuple(seg["roi"])) for seg in v]
            for k, v in shot.get("per_video", {}).items()
        }
        return {"ok": True, "video_stem": stem, "removed": existed}

    def _extract_preview_frame(self, video_path: str) -> dict[str, Any]:
        """抽一帧 + 画网格, 写到运行目录下的 calib_previews/. 返回 {'path': 绝对路径, 'data_url': 'data:image/png;base64,...'}."""
        import base64 as _b64

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise AnalysisServiceError("video_open_failed", f"Cannot open video: {video_path}")
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        # 顺序读到 ~10% 位置 (避免 cap.set 在 HEVC 上卡住)
        target_frame = max(1, int(total * 0.1)) if total > 0 else 30
        frame = None
        for fi in range(target_frame + 1):
            ok, f = cap.read()
            if not ok:
                break
            if fi >= target_frame:
                frame = f
                break
        cap.release()
        if frame is None:
            raise AnalysisServiceError("frame_read_failed", "Failed to read preview frame")

        out = frame.copy()
        h, w = out.shape[:2]
        for x in range(50, w, 50):
            cv2.line(out, (x, 0), (x, h), (0, 255, 255), 1)
            cv2.putText(out, str(x), (x + 2, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
        for y in range(50, h, 50):
            cv2.line(out, (0, y), (w, y), (0, 255, 255), 1)
            cv2.putText(out, str(y), (2, y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
        cv2.putText(out, "Drag a box around the nearest hoop's net", (10, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)

        preview_dir = self.runs_dir / "calib_previews"
        ensure_dir(preview_dir)
        import time as _t
        out_path = preview_dir / f"{Path(video_path).stem}_{int(_t.time())}.png"
        # cv2.imwrite 在 Windows 走 CRT, 中文路径会静默写失败 -> imencode + Python 写文件
        abs_path = str(out_path.resolve())
        ok, buf = cv2.imencode(".png", out)
        if not ok:
            raise AnalysisServiceError("frame_write_failed", "Failed to encode preview frame")
        with open(abs_path, "wb") as f:
            f.write(buf.tobytes())
        with open(abs_path, "rb") as f:
            data_url = "data:image/png;base64," + _b64.b64encode(f.read()).decode("ascii")
        return {"path": abs_path, "data_url": data_url}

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
                    "confidence": clip.get("confidence"),
                    "ballEvidence": clip.get("ball_evidence"),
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
        sensitivity: str | None = None,
    ) -> dict[str, Any]:
        resolved_output_dir = None
        if output_dir:
            if not Path(video_path).is_file():
                raise AnalysisServiceError("video_not_found", "找不到原始录像，请重新选择。")
            stem = Path(video_path).stem
            if re.fullmatch(r"[0-9a-fA-F]{24,}", stem):
                stem = "录像_" + stem[:8]
            ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
            root = Path(output_dir).resolve()
            for attempt in range(1000):
                suffix = f"_{attempt+1}" if attempt else ""
                dest = root / f"{ts}_{stem[:64]}{suffix}"
                try:
                    dest.mkdir(parents=True)
                except FileExistsError:
                    continue
                resolved_output_dir = str(dest)
                break
            else:
                raise AnalysisServiceError("output_busy", "无法创建独立输出目录，请更换位置。")

        result = self.clipper.process(
            video_path=video_path,
            output_dir=resolved_output_dir,
            progress_callback=progress_callback,
            skip_player_tracking=skip_player_tracking,
            sensitivity=sensitivity,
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

    def export_selection(self, run_id: str, clip_ids: list[str]) -> dict[str, Any]:
        """只接受本次运行中存在的片段 ID，按原片顺序另存，不改动全量集锦。"""
        if Path(run_id).name != run_id or run_id in ("", ".", ".."):
            raise RunNotFoundError(run_id)
        run = self.require_run(run_id)
        ids = set(clip_ids)
        clips = [c for c in sorted(run.clips, key=lambda c: c.shot_index) if c.clip_id in ids]
        if not run.output_dir or not clips or len(clips) != len(ids):
            raise AnalysisServiceError("invalid_selection", "请选择当前剪辑中的有效片段。")
        if not all(Path(c.clip_path).is_file() for c in clips):
            raise AnalysisServiceError("missing_clip", "部分片段已移动或删除，请重新选择。")
        # Windows 时钟精度不保证连续两次调用的时间戳不同，独占创建再交给 FFmpeg。
        stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
        for index in range(1, 1001):
            suffix = f"_{index}" if index > 1 else ""
            target = Path(run.output_dir) / f"精选_{len(clips)}段_{stamp}{suffix}.mp4"
            try:
                target.touch(exist_ok=False)
            except FileExistsError:
                continue
            try:
                path = self.clipper.concat_service.concatenate_clips([c.clip_path for c in clips], target)
            except Exception:
                target.unlink(missing_ok=True)
                raise
            return {"ok": True, "path": path, "count": len(clips)}
        raise AnalysisServiceError("output_busy", "无法新建精选集，请稍后重试。")

    def export_cluster(self, run_id: str, cluster_id: str, destination_dir: str | Path) -> dict[str, Any]:
        run = self.require_run(run_id)
        self.require_cluster(run, cluster_id)
        exported_paths = self.export_service.export_cluster(run, cluster_id, destination_dir)
        return {"ok": True, "clusterId": cluster_id, "exportedPaths": exported_paths}
