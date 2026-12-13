
"""
GWU Praxis Sequential Training Pipeline

Version: 0.4
Date: 2026-12-13

Purpose:
    Execute three sequential YOLOv8 training stages
    using the best checkpoint from each previous stage.
"""

import argparse
import subprocess
import sys
from pathlib import Path

from train_yolo import load_config, DEFAULT_CONFIG


TRAIN_SCRIPT = Path(__file__).resolve().parent / "train_yolo.py"


def main():

    parser = argparse.ArgumentParser(
        description="GWU Praxis sequential YOLO training"
    )

    parser.add_argument(
        "--model",
        choices=["n", "s", "m", "l"],
        required=True
    )

    parser.add_argument(
        "--generic-root",
        type=Path,
        required=True
    )

    parser.add_argument(
        "--field-root",
        type=Path,
        required=True
    )

    parser.add_argument(
        "--board-root",
        type=Path,
        required=True
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True
    )

    parser.add_argument("--device", default="cpu")

    parser.add_argument(
        "--workers",
        type=int,
        default=0
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG
    )

    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--imgsz", type=int)

    parser.add_argument(
        "--train",
        action="store_true"
    )

    args = parser.parse_args()

    config_path = args.config.resolve()

    config = load_config(config_path)

    output_root = args.output.resolve()

    datasets = {
        1: args.generic_root.resolve(),
        2: args.field_root.resolve(),
        3: args.board_root.resolve()
    }

    # Verify execution arguments.

    if args.workers < 0:
        parser.error("--workers cannot be negative")

    for key in ["epochs", "batch", "imgsz"]:

        value = getattr(args, key)

        if value is not None and value <= 0:
            parser.error(f"--{key} must be positive")

    # Verify dataset directories before training.

    for stage, root in datasets.items():

        for split in ["train", "val", "test"]:

            for folder in ["images", "labels"]:

                directory = root / folder / split

                if not directory.is_dir():
                    raise FileNotFoundError(directory)

    print("\nGWU PRAXIS SEQUENTIAL TRAINING")
    print("=" * 60)

    print(f"Model: yolov8{args.model}")
    print(f"Device: {args.device}")
    print(f"Workers: {args.workers}")
    print(f"Output: {output_root}")
    print(f"Training enabled: {args.train}")

    if args.train:

        output_root.mkdir(
            parents=True,
            exist_ok=False
        )

    previous_weights = None

    for stage in [1, 2, 3]:

        stage_name = config["stages"][
            f"stage{stage}"
        ]["name"]

        stage_output = (
            output_root / f"stage{stage}_{stage_name}"
        )

        command = [
            sys.executable,
            str(TRAIN_SCRIPT),
            "--model", args.model,
            "--stage", str(stage),
            "--device", args.device,
            "--workers", str(args.workers),
            "--config", str(config_path),
            "--dataset-root", str(datasets[stage]),
            "--output", str(stage_output)
        ]

        if previous_weights is not None:

            command.extend([
                "--weights",
                str(previous_weights)
            ])

        for key in ["epochs", "batch", "imgsz"]:

            value = getattr(args, key)

            if value is not None:

                command.extend([
                    f"--{key}",
                    str(value)
                ])

        if args.train:

            command.append("--train")

        print(f"\nSTAGE {stage}: {stage_name}")
        print("=" * 60)

        if previous_weights is None:

            print(
                f"Input weights: yolov8{args.model}.pt"
            )

        else:

            print(f"Input weights: {previous_weights}")

        print(f"Dataset: {datasets[stage]}")
        print(f"Output: {stage_output}")
        print("Command arguments:", command, flush=True)

        if args.train:

            subprocess.run(
                command,
                check=True
            )

        previous_weights = (
            stage_output
            / "training"
            / "weights"
            / "best.pt"
        )

        if args.train and not previous_weights.is_file():

            raise FileNotFoundError(previous_weights)

        print(f"Expected checkpoint: {previous_weights}")

    if args.train:

        print("\nPASS: All three training stages completed.")
        print(f"Final model: {previous_weights}")

    else:

        print("\nPASS: Sequential training plan resolved.")
        print("No training has been executed.")


if __name__ == "__main__":
    main()

