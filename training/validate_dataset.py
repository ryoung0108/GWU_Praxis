
"""
Praxis Dataset Validation Utility
Version: 0.6
Purpose: Read and verify YOLO dataset configuration.
"""

import argparse
from pathlib import Path
import yaml
import math
import hashlib
from collections import defaultdict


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


def validate_image_label_pairs(dataset_path, config):

    image_extensions = {
        ".jpg", ".jpeg", ".png",
        ".bmp", ".webp", ".tif", ".tiff"
    }

    results = {}

    for split in ["train", "val", "test"]:

        image_dir = dataset_path / config[split]
        label_dir = dataset_path / "labels" / split

        image_names = {
            file.relative_to(image_dir)
                .with_suffix("").as_posix()
            for file in image_dir.rglob("*")
            if file.is_file()
            and file.suffix.lower() in image_extensions
        }

        label_names = {
            file.relative_to(label_dir)
                .with_suffix("").as_posix()
            for file in label_dir.rglob("*")
            if file.is_file()
            and file.suffix.lower() == ".txt"
        }

        missing_labels = image_names - label_names
        orphan_labels = label_names - image_names
        matched_pairs = image_names & label_names

        results[split] = {
            "matched_pairs": len(matched_pairs),
            "missing_labels": sorted(missing_labels),
            "orphan_labels": sorted(orphan_labels)
        }

    return results


def validate_annotations(dataset_path):

    results = {}
    tolerance = 0.000001

    for split in ["train", "val", "test"]:

        label_dir = dataset_path / "labels" / split

        annotation_count = 0
        valid_count = 0
        empty_files = 0
        errors = []

        class_counts = {
            digit: 0 for digit in range(10)
        }

        for file in sorted(label_dir.rglob("*")):

            if not file.is_file():
                continue

            if file.suffix.lower() != ".txt":
                continue

            lines = file.read_text(
                encoding="utf-8-sig"
            ).splitlines()

            lines = [
                line for line in lines
                if line.strip()
            ]
  
            if not lines:
                empty_files += 1

                if not file.stem.startswith(
                    f"{split}_negative_"
                ):
                    errors.append(
                        f"{file}: Unexpected empty annotation"
                    )

                continue


            for line_number, line in enumerate(lines, 1):

                annotation_count += 1

                try:

                    values = line.split()

                    if len(values) != 5:
                        raise ValueError(
                            "Expected five values"
                        )

                    class_id = int(values[0])

                    if not 0 <= class_id <= 9:
                        raise ValueError(
                            "Invalid class ID"
                        )

                    x, y, w, h = map(float, values[1:])

                    if not all(
                        math.isfinite(v)
                        for v in [x, y, w, h]
                    ):
                        raise ValueError(
                            "Non-finite coordinate"
                        )

                    if not (0 <= x <= 1 and 0 <= y <= 1):
                        raise ValueError(
                            "Invalid center coordinates"
                        )

                    if not (0 < w <= 1 and 0 < h <= 1):
                        raise ValueError(
                            "Invalid width or height"
                        )

                    if (
                        x - w / 2 < -tolerance
                        or x + w / 2 > 1 + tolerance
                        or y - h / 2 < -tolerance
                        or y + h / 2 > 1 + tolerance
                    ):
                        raise ValueError(
                            "Bounding box outside image"
                        )

                    valid_count += 1
                    class_counts[class_id] += 1

                except ValueError as error:

                    errors.append(
                        f"{file}, annotation "
                        f"{line_number}: {error}"
                    )

        results[split] = {
            "annotations": annotation_count,
            "valid": valid_count,
            "empty_files": empty_files,
            "errors": errors,
            "class_counts": class_counts
        }

    return results


def calculate_sha256(file_path):

    sha256 = hashlib.sha256()

    with file_path.open("rb") as file:

        while chunk := file.read(1024 * 1024):
            sha256.update(chunk)

    return sha256.hexdigest()


def analyze_dataset_storage(dataset_path, config):

    image_extensions = {
        ".jpg", ".jpeg", ".png",
        ".bmp", ".webp", ".tif", ".tiff"
    }

    image_hashes = defaultdict(list)
    storage = {}

    for split in ["train", "val", "test"]:

        image_dir = dataset_path / config[split]
        label_dir = dataset_path / "labels" / split

        image_bytes = 0
        label_bytes = 0

        print(f"Analyzing {split} files...", flush=True)

        for file in sorted(image_dir.rglob("*")):

            if not file.is_file():
                continue

            if file.suffix.lower() not in image_extensions:
                continue

            image_bytes += file.stat().st_size

            file_hash = calculate_sha256(file)

            image_hashes[file_hash].append({
                "split": split,
                "file": file.relative_to(
                    dataset_path
                ).as_posix()
            })

        for file in label_dir.rglob("*"):

            if file.is_file() and file.suffix.lower() == ".txt":
                label_bytes += file.stat().st_size

        storage[split] = {
            "image_bytes": image_bytes,
            "label_bytes": label_bytes,
            "total_bytes": image_bytes + label_bytes
        }

    within_split_duplicates = []
    cross_split_duplicates = []

    for file_hash, files in image_hashes.items():

        if len(files) < 2:
            continue

        splits = {entry["split"] for entry in files}

        if len(splits) > 1:

            cross_split_duplicates.append({
                "sha256": file_hash,
                "files": files
            })

        for split in sorted(splits):

            same_split = [
                entry for entry in files
                if entry["split"] == split
            ]

            if len(same_split) > 1:

                within_split_duplicates.append({
                    "sha256": file_hash,
                    "split": split,
                    "files": same_split
                })

    return {
        "storage": storage,
        "unique_images": len(image_hashes),
        "within_split_duplicates": within_split_duplicates,
        "cross_split_duplicates": cross_split_duplicates
    }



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

    
    pairing_results = validate_image_label_pairs(
        dataset_path, config
    )

    print("\nIMAGE-LABEL PAIRING")
    print("=" * 60)

    print(
        f"{'Split':<10}"
        f"{'Matched':>10}"
        f"{'Missing':>10}"
        f"{'Orphans':>10}"
    )

    print("-" * 40)

    total_errors = 0

    for split, counts in pairing_results.items():

        missing = len(counts["missing_labels"])
        orphans = len(counts["orphan_labels"])

        print(
            f"{split:<10}"
            f"{counts['matched_pairs']:>10,}"
            f"{missing:>10,}"
            f"{orphans:>10,}"
        )

        total_errors += missing + orphans

        for name in counts["missing_labels"][:10]:
            print(f"  Missing label: {name}")

        for name in counts["orphan_labels"][:10]:
            print(f"  Orphan label: {name}")

    print("-" * 40)

    if total_errors == 0:
        print("PASS: All image-label names match.")
    else:
        print(f"FAIL: {total_errors} pairing errors.")
        raise SystemExit(1)

    
    annotation_results = validate_annotations(
        dataset_path
    )

    print("\nANNOTATION VALIDATION")
    print("=" * 60)

    print(
        f"{'Split':<10}"
        f"{'Objects':>12}"
        f"{'Valid':>12}"
        f"{'Empty':>10}"
        f"{'Errors':>10}"
    )

    print("-" * 54)

    total_errors = 0

    for split, counts in annotation_results.items():

        error_count = len(counts["errors"])

        print(
            f"{split:<10}"
            f"{counts['annotations']:>12,}"
            f"{counts['valid']:>12,}"
            f"{counts['empty_files']:>10,}"
            f"{error_count:>10,}"
        )

        total_errors += error_count

        for error in counts["errors"][:10]:
            print(f"  {error}")

    print("-" * 54)

    if total_errors == 0:
        print("PASS: All annotations are valid.")
    else:
        print(f"FAIL: {total_errors} annotation errors.")
        raise SystemExit(1)

    
    print("\nDIGIT CLASS DISTRIBUTION")
    print("=" * 60)

    print(
        f"{'Digit':<10}"
        f"{'Train':>12}"
        f"{'Val':>12}"
        f"{'Test':>12}"
        f"{'Total':>12}"
    )

    print("-" * 58)

    grand_total = 0

    for digit in range(10):

        train_count = annotation_results[
            "train"
        ]["class_counts"][digit]

        val_count = annotation_results[
            "val"
        ]["class_counts"][digit]

        test_count = annotation_results[
            "test"
        ]["class_counts"][digit]

        total = train_count + val_count + test_count

        grand_total += total

        print(
            f"{digit:<10}"
            f"{train_count:>12,}"
            f"{val_count:>12,}"
            f"{test_count:>12,}"
            f"{total:>12,}"
        )

    print("-" * 58)

    print(f"Total annotated digits: {grand_total:,}")

    expected_total = sum(
        counts["valid"]
        for counts in annotation_results.values()
    )

    if grand_total == expected_total:
        print("PASS: Class counts match annotation counts.")
    else:
        print("FAIL: Class count discrepancy.")
        raise SystemExit(1)

    
    print("\nDATASET STORAGE AND DUPLICATE ANALYSIS")
    print("=" * 60)

    analysis = analyze_dataset_storage(
        dataset_path, config
    )

    print(
        f"\n{'Split':<10}"
        f"{'Images MiB':>15}"
        f"{'Labels MiB':>15}"
        f"{'Total MiB':>15}"
    )

    print("-" * 55)

    total_bytes = 0

    for split, sizes in analysis["storage"].items():

        print(
            f"{split:<10}"
            f"{sizes['image_bytes'] / 1024**2:>15,.2f}"
            f"{sizes['label_bytes'] / 1024**2:>15,.2f}"
            f"{sizes['total_bytes'] / 1024**2:>15,.2f}"
        )

        total_bytes += sizes["total_bytes"]

    print("-" * 55)

    print(f"Total storage: {total_bytes / 1024**3:.3f} GiB")

    print("\nDUPLICATE IMAGE ANALYSIS")
    print("=" * 60)

    within = analysis["within_split_duplicates"]
    cross = analysis["cross_split_duplicates"]

    print(
        f"Unique image hashes: "
        f"{analysis['unique_images']:,}"
    )

    print(f"Within-split duplicate groups: {len(within):,}")
    print(f"Cross-split duplicate groups: {len(cross):,}")

    for group in within[:10]:

        print("\nWithin-split duplicate:")

        for entry in group["files"][:10]:
            print(f"  {entry['file']}")

    for group in cross[:10]:

        print("\nCross-split duplicate:")

        for entry in group["files"][:10]:
            print(f"  {entry['file']}")

    if cross:
        print("\nFAIL: Exact cross-split duplicates detected.")
        raise SystemExit(1)

    elif within:
        print("\nWARNING: Within-split duplicates detected.")

    else:
        print("\nPASS: No exact duplicate images detected.")


if __name__ == "__main__":
    main()
