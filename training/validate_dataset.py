
"""
Praxis Dataset Validation Utility
Version: 0.1
Purpose: Read and verify YOLO dataset configuration.
"""

import argparse
from pathlib import Path
import yaml


def load_dataset_config(dataset_path):

    yaml_path = dataset_path / "data.yaml"

    if not yaml_path.is_file():
        raise FileNotFoundError(
            f"Dataset configuration not found: {yaml_path}"
        )

    with yaml_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    return config


def main():

    parser = argparse.ArgumentParser(
        description="Validate a YOLO digit dataset"
    )

    parser.add_argument(
        "--dataset",
        type=Path,
        required=True,
        help="Path to the YOLO dataset directory"
    )

    args = parser.parse_args()

    dataset_path = args.dataset.resolve()

    config = load_dataset_config(dataset_path)

    print("\nPRAXIS DATASET VALIDATION")
    print("=" * 60)

    print(f"Dataset: {dataset_path}")
    print(f"Training: {config['train']}")
    print(f"Validation: {config['val']}")
    print(f"Testing: {config['test']}")

    print("\nClass definitions:")

    for class_id, class_name in config["names"].items():
        print(f"  Class {class_id}: {class_name}")

    print("\nConfiguration successfully loaded.")


if __name__ == "__main__":
    main()
