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
        import torch
        cuda_ok = bool(torch.cuda.is_available())
        cuda_name = torch.cuda.get_device_name(0) if cuda_ok else "n/a"
        sys.stdout.write(
            f"[bootstrap] torch={torch.__version__} cuda={cuda_ok} device={cuda_name}\n"
        )
        sys.stdout.flush()
    except Exception as e:  # pragma: no cover
        sys.stdout.write(f"[bootstrap] torch probe failed: {e}\n")
        sys.stdout.flush()

    from src.app_api import main as app_api_main

    app_api_main()


if __name__ == "__main__":
    main()
