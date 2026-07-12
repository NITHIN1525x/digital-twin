from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def default_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.cmapss import DATASETS, preprocess_all, preprocess_dataset


def main() -> None:
    project_root = default_project_root()
    parser = argparse.ArgumentParser(description="Preprocess NASA C-MAPSS data into model-ready windows.")
    parser.add_argument("--raw-dir", type=Path, default=project_root / "data" / "raw" / "CMaps")
    parser.add_argument("--processed-dir", type=Path, default=project_root / "data" / "processed")
    parser.add_argument(
        "--dataset",
        choices=[*DATASETS, "all"],
        default="all",
        help="Dataset subset to preprocess. Use 'all' for FD001-FD004.",
    )
    args = parser.parse_args()

    if args.dataset == "all":
        metadata = preprocess_all(args.raw_dir, args.processed_dir)
    else:
        metadata = preprocess_dataset(args.raw_dir, args.processed_dir, args.dataset)

    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
