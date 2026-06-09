"""Electron 桌面端调用的 Python API 入口。"""
import argparse
import json
import sys

from .services.analysis_service import AnalysisService, AnalysisServiceError


def emit_json(payload: object) -> None:
    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["healthcheck", "list-runs", "start-analysis", "rename-cluster", "export-cluster"])
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--runs-dir", default=None)
    parser.add_argument("--video-path", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--cluster-id", default=None)
    parser.add_argument("--display-name", default=None)
    parser.add_argument("--destination-dir", default=None)
    parser.add_argument("--skip-player-tracking", action="store_true", help="Skip yolov8x player tracking to keep analysis fast")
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
                )
            )
            return

        if args.command == "rename-cluster":
            if not args.run_id or not args.cluster_id or args.display_name is None:
                raise ValueError("--run-id, --cluster-id, and --display-name are required for rename-cluster")
            emit_json(service.rename_cluster(args.run_id, args.cluster_id, args.display_name))
            return

        if args.command == "export-cluster":
            if not args.run_id or not args.cluster_id or not args.destination_dir:
                raise ValueError("--run-id, --cluster-id, and --destination-dir are required for export-cluster")
            emit_json(service.export_cluster(args.run_id, args.cluster_id, args.destination_dir))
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
