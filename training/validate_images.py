
"""
Praxis Image Readability Validator
Version: 1.0

Verify that all dataset images can be decoded.
"""

import argparse
from pathlib import Path
from collections import Counter
from PIL import Image


def validate_images(dataset_path):

    extensions = {
        ".jpg", ".jpeg", ".png",
        ".bmp", ".webp", ".tif", ".tiff"
    }

    total = 0
    errors = []
    resolutions = Counter()

    for split in ["train", "val", "test"]:

        image_dir = dataset_path / "images" / split

        if not image_dir.is_dir():
            raise FileNotFoundError(image_dir)

        split_count = 0

        for file in sorted(image_dir.rglob("*")):

            if not file.is_file():
                continue

            if file.suffix.lower() not in extensions:
                continue

            total += 1
            split_count += 1

            try:
                with Image.open(file) as image:

                    image.load()

                    width, height = image.size

                    resolutions[(width, height)] += 1

            except Exception as error:

                errors.append(f"{file}: {error}")

        print(f"{split}: {split_count:,} images checked")

    print("\nIMAGE READABILITY VALIDATION")
    print("=" * 60)

    print(f"Images examined: {total:,}")
    print(f"Readable images: {total - len(errors):,}")
    print(f"Unreadable images: {len(errors):,}")

    print("\nMost common stored image dimensions:")

    for (width, height), count in resolutions.most_common(10):

        print(f"  {width} x {height}: {count:,}")

    print(f"\nUnique image dimensions: {len(resolutions):,}")

    for error in errors[:20]:
        print(error)

    if errors:
        print("\nFAIL: Unreadable images detected.")
        raise SystemExit(1)

    print("\nPASS: All images are readable.")


def main():

    parser = argparse.ArgumentParser(
        description="Validate Praxis image readability"
    )

    parser.add_argument(
        "--dataset",
        type=Path,
        required=True
    )

    args = parser.parse_args()

    validate_images(args.dataset.resolve())


if __name__ == "__main__":
    main()
