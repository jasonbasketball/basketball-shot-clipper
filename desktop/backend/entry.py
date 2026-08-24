"""Packaged desktop backend entrypoint for Basketball Shot Clipper."""
from __future__ import annotations

import os
import sys
from pathlib import Path


def main() -> None:
    current_dir = Path(__file__).resolve().parent
    resources_root = current_dir.parent
    python_root = resources_root / "python"

    # Switch CWD so config.yaml and relative model paths resolve correctly
    # (config.yaml references "models/basketball_shot.pt" and "yolov8x.pt"
    # which live under resources/python/).
    os.chdir(python_root)

    if str(python_root) not in sys.path:
        sys.path.insert(0, str(python_root))

    try:
        import onnxruntime
        sys.stdout.write(f"[bootstrap] onnxruntime={onnxruntime.__version__}\n")
        sys.stdout.flush()
    except Exception as e:  # pragma: no cover
        sys.stdout.write(f"[bootstrap] onnxruntime probe failed: {e}\n")
        sys.stdout.flush()

    from src.app_api import main as app_api_main

    app_api_main()


if __name__ == "__main__":
    main()
