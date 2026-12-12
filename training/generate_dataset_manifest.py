
"""
Praxis Dataset Manifest Generator
Version: 1.0

Generate a portable CSV manifest containing
relative paths, file sizes and SHA-256 hashes.
"""

import argparse
import csv
from pathlib import Path

from validate_dataset import calculate_sha256


def generate_manifest(dataset_path, output_path):

    records = []

    image_extensions = {
        ".jpg", ".jpeg", ".png",
        ".bmp", ".webp", ".tif", ".tiff"
    }

    for directory in ["images", "labels"]:

        root = dataset_path / directory

        if not root.is_dir():
            raise FileNotFoundError(root)

        for file in root.rglob("*"):

            if not file.is_file():
                continue

            if directory == "images":
                if file.suffix.lower() not in image_extensions:
                    continue

            if directory == "labels":
                if file.suffix.lower() != ".txt":
                    continue

            records.append({
                "relative_path": file.relative_to(
                    dataset_path
                ).as_posix(),
                "bytes": file.stat().st_size,
                "sha256": calculate_sha256(file)
            })

    records.sort(
        key=lambda record: record["relative_path"]
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with output_path.open(
        "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "relative_path",
                "bytes",
                "sha256"
            ],
            lineterminator="\n"
        )

        writer.writeheader()
        writer.writerows(records)

    print("\nDATASET MANIFEST")
    print("=" * 60)
    print(f"Dataset: {dataset_path}")
    print(f"Files indexed: {len(records):,}")
    print(f"Manifest: {output_path}")

    print(
        f"Manifest SHA-256: "
        f"{calculate_sha256(output_path)}"
    )


def main():

    parser = argparse.ArgumentParser(
        description="Generate Praxis dataset manifest"
    )

    parser.add_argument(
        "--dataset",
        type=Path,
        required=True
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True
    )

    args = parser.parse_args()

    generate_manifest(
        args.dataset.resolve(),
        args.output.resolve()
    )


if __name__ == "__main__":
    main()
