
"""
Praxis Capture Group Validation
Version: 0.7

Verify capture-event separation and digit crop
provenance across the field datasets.
"""

import argparse
import re
from pathlib import Path
from collections import defaultdict
from datetime import datetime


SPLITS = ["train", "val", "test"]

RESOLUTIONS = {
    "640x480",
    "1332x990",
    "2028x1520",
    "4056x3040"
}

BOARD_PATTERN = re.compile(
    r"(\d{4}-\d{2}-\d{2})_"
    r"(\d{2}-\d{2}-\d{2})_"
    r"(\d+x\d+)_roi"
)

CROP_PATTERN = re.compile(
    r"(.+)__cell(\d+)_d([0-9])"
)


def parse_board_filename(stem):

    match = BOARD_PATTERN.fullmatch(stem)

    if not match:
        raise ValueError(
            f"Unexpected board filename: {stem}"
        )

    date, time, resolution = match.groups()

    timestamp = datetime.strptime(
        f"{date}_{time}",
        "%Y-%m-%d_%H-%M-%S"
    )

    event_time = timestamp.replace(
        minute=(timestamp.minute // 15) * 15,
        second=0,
        microsecond=0
    )

    return event_time, resolution


def validate_capture_groups(board_path, crop_path):

    events = defaultdict(list)
    parents = {}
    parent_cells = defaultdict(list)
    errors = []

    # Index full-board images

    for split in SPLITS:

        image_dir = board_path / "images" / split

        if not image_dir.is_dir():
            raise FileNotFoundError(image_dir)

        for file in sorted(image_dir.glob("*.jpg")):

            event, resolution = parse_board_filename(
                file.stem
            )

            events[event].append({
                "split": split,
                "resolution": resolution,
                "file": file.name
            })

            if file.stem in parents:
                errors.append(
                    f"Duplicate parent ID: {file.stem}"
                )

            parents[file.stem] = split

    # Verify capture-event separation

    for event, images in events.items():

        event_splits = {
            image["split"] for image in images
        }

        event_resolutions = {
            image["resolution"] for image in images
        }

        if len(event_splits) != 1:
            errors.append(
                f"Cross-split capture event: "
                f"{event} {event_splits}"
            )

        if (
            len(images) != 4
            or event_resolutions != RESOLUTIONS
        ):
            errors.append(
                f"Incomplete capture event: {event}"
            )

    # Verify field digit crops

    crop_count = 0

    for split in SPLITS:

        image_dir = crop_path / "images" / split

        if not image_dir.is_dir():
            raise FileNotFoundError(image_dir)

        for file in sorted(image_dir.glob("*.jpg")):

            crop_count += 1

            match = CROP_PATTERN.fullmatch(file.stem)

            if not match:
                errors.append(
                    f"Unexpected crop filename: {file.name}"
                )
                continue

            parent, cell, digit = match.groups()

            if parent not in parents:
                errors.append(
                    f"Missing parent: {file.name}"
                )
                continue

            if parents[parent] != split:
                errors.append(
                    f"Crop split mismatch: {file.name}"
                )

            parent_cells[parent].append(int(cell))

            label_path = (
                crop_path / "labels" / split
                / f"{file.stem}.txt"
            )

            if not label_path.is_file():
                errors.append(
                    f"Missing crop label: {file.name}"
                )
                continue

            lines = [
                line for line in
                label_path.read_text(
                    encoding="utf-8-sig"
                ).splitlines()
                if line.strip()
            ]

            if (
                len(lines) != 1
                or lines[0].split()[0] != digit
            ):
                errors.append(
                    f"Crop class mismatch: {file.name}"
                )

    # Verify all 39 cells are represented

    for parent in parents:

        cells = parent_cells[parent]

        if (
            len(cells) != 39
            or set(cells) != set(range(1, 40))
        ):
            errors.append(
                f"Incomplete or duplicate cells: "
                f"{parent}"
            )

    # Generate report

    print("\nCAPTURE GROUP VALIDATION")
    print("=" * 60)

    print(
        f"{'Split':<10}"
        f"{'Events':>12}"
        f"{'Boards':>12}"
        f"{'Crops':>12}"
    )

    print("-" * 46)

    for split in SPLITS:

        event_count = sum(
            any(
                image["split"] == split
                for image in images
            )
            for images in events.values()
        )

        board_count = sum(
            parent_split == split
            for parent_split in parents.values()
        )

        split_crops = sum(
            len(parent_cells[parent])
            for parent in parents
            if parents[parent] == split
        )

        print(
            f"{split:<10}"
            f"{event_count:>12,}"
            f"{board_count:>12,}"
            f"{split_crops:>12,}"
        )

    print("-" * 46)

    print(f"Total capture events: {len(events):,}")
    print(f"Total board images:   {len(parents):,}")
    print(f"Total digit crops:    {crop_count:,}")
    print(f"Validation errors:    {len(errors):,}")

    for error in errors[:20]:
        print(f"  {error}")

    if errors:
        print("\nFAIL: Capture group validation.")
        raise SystemExit(1)

    print("\nPASS: Capture group validation.")


def main():

    parser = argparse.ArgumentParser(
        description="Validate Praxis capture groups"
    )

    parser.add_argument(
        "--board",
        type=Path,
        required=True
    )

    parser.add_argument(
        "--crops",
        type=Path,
        required=True
    )

    args = parser.parse_args()

    validate_capture_groups(
        args.board.resolve(),
        args.crops.resolve()
    )


if __name__ == "__main__":
    main()

