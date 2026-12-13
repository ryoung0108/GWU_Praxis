
"""
GWU Praxis Smoke-Test Dataset Generator

Version: 1.0
Date: 2026-12-13

Purpose:
    Create small, reproducible dataset subsets
    for local training software verification.

    Original datasets are not modified.
"""

import argparse
import random
import shutil

from pathlib import Path


IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
}

SPLIT_COUNTS = {
    "train": 32,
    "val": 16,
    "test": 8
}


def create_smoke_dataset(source, destination, seed):

    source = Path(source).resolve()
    destination = Path(destination).resolve()

    rng = random.Random(seed)

    selected = {}

    # Select and verify files before copying.

    for split, count in SPLIT_COUNTS.items():

        image_dir = source / "images" / split
        label_dir = source / "labels" / split

        images = sorted(
            path for path in image_dir.iterdir()
            if path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
        )

        if len(images) < count:

            raise ValueError(
                f"Insufficient images in {split}"
            )

        sampled_images = rng.sample(images, count)

        pairs = []

        for image in sampled_images:

            label = label_dir / f"{image.stem}.txt"

            if not label.is_file():

                raise FileNotFoundError(label)

            pairs.append((image, label))

        selected[split] = pairs

    # Prevent accidental modification of existing data.

    destination.mkdir(
        parents=True,
        exist_ok=False
    )

    print("\nSMOKE-TEST DATASET GENERATOR")
    print("=" * 60)

    print(f"Source: {source}")
    print(f"Destination: {destination}")
    print(f"Random seed: {seed}")

    total_images = 0
    total_bytes = 0

    for split, pairs in selected.items():

        image_output = (
            destination / "images" / split
        )

        label_output = (
            destination / "labels" / split
        )

        image_output.mkdir(parents=True)
        label_output.mkdir(parents=True)

        for image, label in pairs:

            shutil.copy2(
                image,
                image_output / image.name
            )

            shutil.copy2(
                label,
                label_output / label.name
            )

            total_bytes += (
                image.stat().st_size
                + label.stat().st_size
            )

            total_images += 1

        print(
            f"{split}: {len(pairs)} images "
            f"and {len(pairs)} labels"
        )

    print("\nDATASET SUMMARY")
    print("=" * 60)

    print(f"Total images: {total_images}")
    print(f"Total labels: {total_images}")
    print(f"Total bytes: {total_bytes:,}")

    print(
        f"Storage: "
        f"{total_bytes / 1024**2:.2f} MiB"
    )

    print("\nPASS: Smoke-test dataset created.")


def main():

    parser = argparse.ArgumentParser(
        description="Create smoke-test dataset"
    )

    parser.add_argument(
        "--source",
        type=Path,
        required=True
    )

    parser.add_argument(
        "--destination",
        type=Path,
        required=True
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=8599
    )

    args = parser.parse_args()

    create_smoke_dataset(
        args.source,
        args.destination,
        args.seed
    )


if __name__ == "__main__":
    main()
