
"""
Praxis Dataset Archive Verification
Version: 1.0

Verify ZIP archive contents against a reference
dataset manifest without extracting the files.
"""

import argparse
import csv
import hashlib
import zipfile
from pathlib import Path
from collections import Counter


def verify_archive(archive_path, manifest_path):

    with manifest_path.open(
        "r", encoding="utf-8", newline=""
    ) as file:

        expected = {
            row["relative_path"]: row
            for row in csv.DictReader(file)
        }

    errors = []
    verified = 0

    with zipfile.ZipFile(archive_path, "r") as archive:

        members = [
            member for member in archive.infolist()
            if not member.is_dir()
        ]

        name_counts = Counter(
            member.filename for member in members
        )

        actual = set(name_counts)
        expected_names = set(expected)

        missing = expected_names - actual
        unexpected = actual - expected_names

        for name, count in name_counts.items():
            if count > 1:
                errors.append(
                    f"Duplicate archive entry: {name}"
                )

        for name in sorted(missing):
            errors.append(f"Missing file: {name}")

        for name in sorted(unexpected):
            errors.append(f"Unexpected file: {name}")

        for member in members:

            name = member.filename

            if name not in expected:
                continue

            reference = expected[name]

            if member.file_size != int(reference["bytes"]):

                errors.append(
                    f"File size mismatch: {name}"
                )
                continue

            sha256 = hashlib.sha256()

            with archive.open(member, "r") as file:

                while chunk := file.read(1024 * 1024):
                    sha256.update(chunk)

            if sha256.hexdigest() != reference["sha256"]:

                errors.append(
                    f"SHA-256 mismatch: {name}"
                )
                continue

            verified += 1

    print("\nDATASET ARCHIVE VERIFICATION")
    print("=" * 60)

    print(f"Archive: {archive_path.name}")
    print(f"Manifest: {manifest_path.name}")

    print(f"Expected files:   {len(expected):,}")
    print(f"Archived files:   {len(members):,}")
    print(f"Verified files:   {verified:,}")
    print(f"Missing files:    {len(missing):,}")
    print(f"Unexpected files: {len(unexpected):,}")
    print(f"Total errors:     {len(errors):,}")

    for error in errors[:20]:
        print(f"  {error}")

    if errors:
        print("\nFAIL: Archive verification.")
        raise SystemExit(1)

    print("\nPASS: Archive matches dataset manifest.")


def main():

    parser = argparse.ArgumentParser(
        description="Verify Praxis dataset archive"
    )

    parser.add_argument(
        "--archive",
        type=Path,
        required=True
    )

    parser.add_argument(
        "--manifest",
        type=Path,
        required=True
    )

    args = parser.parse_args()

    verify_archive(
        args.archive.resolve(),
        args.manifest.resolve()
    )


if __name__ == "__main__":
    main()
