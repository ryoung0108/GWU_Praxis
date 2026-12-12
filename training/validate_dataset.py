
"""
Praxis Dataset Validation Utility
Version: 0.2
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


def count_dataset_files(dataset_path, config):

    image_extensions = {".jpg", ".jpeg", ".png",
                        ".bmp", ".webp", ".tif", ".tiff"}

    results = {}

    for split in ["train", "val", "test"]:

        image_dir = dataset_path / config[split]
        label_dir = dataset_path / "labels" / split

        if not image_dir.is_dir():
            raise FileNotFoundError(
                f"Image directory not found: {image_dir}"
            )

        if not label_dir.is_dir():
            raise FileNotFoundError(
                f"Label directory not found: {label_dir}"
            )

        images = [
            file for file in image_dir.rglob("*")
            if file.is_file()
            and file.suffix.lower() in image_extensions
        ]

        labels = [
            file for file in label_dir.rglob("*")
            if file.is_file()
            and file.suffix.lower() == ".txt"
        ]

        results[split] = {
            "images": len(images),
            "labels": len(labels)
        }

    return results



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

    
    results = count_dataset_files(dataset_path, config)

    print("\nDATASET FILE COUNTS")
    print("=" * 60)

    print(f"{'Split':<15}{'Images':>10}{'Labels':>10}")
    print("-" * 35)

    total_images = 0
    total_labels = 0

    for split, counts in results.items():

        print(
            f"{split:<15}"
            f"{counts['images']:>10,}"
            f"{counts['labels']:>10,}"
        )

        total_images += counts["images"]
        total_labels += counts["labels"]

    print("-" * 35)

    print(
        f"{'TOTAL':<15}"
        f"{total_images:>10,}"
        f"{total_labels:>10,}"
    )


if __name__ == "__main__":
    main()
