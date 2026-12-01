"""Command line entry points for download and training."""

from __future__ import annotations

import argparse

from churn_save.config import EXPORT_PATH, RAW_PATH
from churn_save.data import download_dataset, ensure_dataset
from churn_save.pipeline import run_training


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="churn-save",
        description="Download the telco sample, train calibrated churn models, and export the simulator JSON.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("download", help="Download the IBM telco churn CSV")
    train = sub.add_parser("train", help="Train, calibrate, evaluate, and export the web JSON")
    train.add_argument(
        "--skip-download",
        action="store_true",
        help="Use the CSV already stored at data/raw/",
    )
    args = parser.parse_args(argv)
    if args.command == "download":
        path = download_dataset()
        print(f"Wrote {path}")
        return
    path = RAW_PATH if args.skip_download else ensure_dataset()
    if not path.exists():
        raise SystemExit(f"Missing dataset at {path}. Run: uv run churn-save download")
    run_training(path, EXPORT_PATH)


if __name__ == "__main__":
    main()
