"""Electron 桌面端调用的 Python API 入口。"""
import argparse
import json
import sys

from .services.analysis_service import AnalysisService, AnalysisServiceError


def emit_json(payload: object) -> None:
    # ensure_ascii=True: 全部转义为 \uXXXX, 与 Windows 控制台代码页无关,
    # 避免 Electron 端按 UTF-8 解码 GBK 字节流导致中文路径乱码。
    sys.stdout.write(json.dumps(payload, ensure_ascii=True) + "\n")
    sys.stdout.flush()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["healthcheck", "list-runs", "start-analysis", "rename-cluster", "export-cluster", "prepare-video", "save-pending-roi", "clear-video-roi", "export-selection"])
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--runs-dir", default=None)
    parser.add_argument("--video-path", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--clip-id", action="append", default=[])
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--cluster-id", default=None)
    parser.add_argument("--display-name", default=None)
    parser.add_argument("--destination-dir", default=None)
    parser.add_argument("--roi", default=None, help="x1,y1,x2,y2 for save-pending-roi")
    parser.add_argument("--skip-player-tracking", action="store_true", help="Skip yolov8x player tracking to keep analysis fast")
    parser.add_argument("--sensitivity", default=None, choices=["strict", "balanced", "sensitive"],
                        help="Detection sensitivity override (adaptive method)")
    args = parser.parse_args()

    try:
        service = AnalysisService(config_path=args.config, runs_dir=args.runs_dir)

        if args.command == "healthcheck":
            emit_json({"ok": True})
            return

        if args.command == "list-runs":
            emit_json(service.list_runs())
            return

        if args.command == "start-analysis":
            if not args.video_path:
                raise ValueError("--video-path is required for start-analysis")

            def emit_progress(phase: str, current: int, total: int) -> None:
                emit_json(
                    {
                        "event": "progress",
                        "phase": phase,
                        "current": int(current),
                        "total": int(total),
                    }
                )

            emit_json(
                service.process_video(
                    args.video_path,
                    output_dir=args.output_dir,
                    progress_callback=emit_progress,
                    skip_player_tracking=args.skip_player_tracking,
                    sensitivity=args.sensitivity,
                )
            )
            return

        if args.command == "rename-cluster":
            if not args.run_id or not args.cluster_id or args.display_name is None:
                raise ValueError("--run-id, --cluster-id, and --display-name are required for rename-cluster")
            emit_json(service.rename_cluster(args.run_id, args.cluster_id, args.display_name))
            return

        if args.command == "export-selection":
            if not args.run_id or not args.clip_id:
                raise ValueError("请选择至少一段视频")
            emit_json(service.export_selection(args.run_id, args.clip_id))
            return

        if args.command == "export-cluster":
            if not args.run_id or not args.cluster_id or not args.destination_dir:
                raise ValueError("--run-id, --cluster-id, and --destination-dir are required for export-cluster")
            emit_json(service.export_cluster(args.run_id, args.cluster_id, args.destination_dir))
            return

        if args.command == "prepare-video":
            if not args.video_path:
                raise ValueError("--video-path is required for prepare-video")
            emit_json(service.prepare_video(args.video_path))
            return

        if args.command == "save-pending-roi":
            if not args.video_path or not args.roi:
                raise ValueError("--video-path and --roi are required for save-pending-roi")
            parts = [int(p) for p in args.roi.split(",")]
            if len(parts) != 4:
                raise ValueError("--roi must be 'x1,y1,x2,y2'")
            emit_json(service.save_pending_roi(args.video_path, *parts))
            return

        if args.command == "clear-video-roi":
            if not args.video_path:
                raise ValueError("--video-path is required for clear-video-roi")
            emit_json(service.clear_video_roi(args.video_path))
            return
    except AnalysisServiceError as error:
        emit_json({"ok": False, "error": error.to_dict()})
        raise SystemExit(1) from error
    except ValueError as error:
        emit_json({"ok": False, "error": {"code": "invalid_request", "message": str(error)}})
        raise SystemExit(1) from error
    except Exception as error:
        emit_json({"ok": False, "error": {"code": "internal_error", "message": str(error)}})
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
