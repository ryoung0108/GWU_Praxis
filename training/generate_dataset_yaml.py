
"""
GWU Praxis Dataset Configuration Generator

Version: 1.0
Date: 2026-12-13

Purpose:
    Generate platform-independent YOLO dataset
    configuration files.
"""

import argparse
from pathlib import Path

import yaml


def generate_dataset_yaml(dataset_root, output_path):

    dataset_root = Path(dataset_root).resolve()
    output_path = Path(output_path).resolve()

    # Verify dataset directory structure.

    for split in ["train", "val", "test"]:

        images = dataset_root / "images" / split
        labels = dataset_root / "labels" / split

        if not images.is_dir():
            raise FileNotFoundError(
                f"Missing image directory: {images}"
            )

        if not labels.is_dir():
            raise FileNotFoundError(
                f"Missing label directory: {labels}"
            )

    # Define the YOLO dataset configuration.

    config = {
        "path": dataset_root.as_posix(),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": 10,
        "names": {
            digit: str(digit)
            for digit in range(10)
        }
    }

    # Create the output directory if necessary.

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Write the YAML file.

    with output_path.open("w", encoding="utf-8") as file:

        yaml.safe_dump(
            config,
            file,
            sort_keys=False
        )

    print(f"Dataset root: {dataset_root}")
    print(f"Configuration: {output_path}")
    print("PASS: Dataset YAML generated.")

    return output_path


def main():

    parser = argparse.ArgumentParser(
        description="Generate YOLO dataset YAML"
    )

    parser.add_argument(
        "--dataset-root",
        type=Path,
        required=True
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True
    )

    args = parser.parse_args()

    generate_dataset_yaml(
        args.dataset_root,
        args.output
    )


if __name__ == "__main__":
    main()
