
"""
GWU Praxis Experiment Logging

Version: 1.0
Date: 2026-12-13

Purpose:
    Record experiment configuration, computing
    environment, timing and checkpoint integrity.
"""

import hashlib
import json
import platform
import subprocess
import sys

from datetime import datetime, timezone
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def utc_now():

    return datetime.now(timezone.utc).isoformat()


def get_git_commit():

    try:

        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True
        )

        return result.stdout.strip()

    except (OSError, subprocess.SubprocessError):

        return None


def get_git_dirty():

    try:

        result = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True
        )

        return bool(result.stdout.strip())

    except (OSError, subprocess.SubprocessError):

        return None


def calculate_sha256(file_path):

    digest = hashlib.sha256()

    with Path(file_path).open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


def collect_environment():

    import torch
    import ultralytics

    environment = {
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "pytorch": torch.__version__,
        "ultralytics": ultralytics.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "git_commit": get_git_commit(),
        "git_dirty": get_git_dirty(),
        "gpus": []
    }

    if torch.cuda.is_available():

        for index in range(torch.cuda.device_count()):

            properties = torch.cuda.get_device_properties(
                index
            )

            environment["gpus"].append({
                "index": index,
                "name": properties.name,
                "memory_bytes": properties.total_memory,
                "memory_gib": round(
                    properties.total_memory / 1024**3,
                    2
                )
            })

    return environment


def checkpoint_metadata(file_path):

    path = Path(file_path).resolve()

    return {
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "sha256": calculate_sha256(path)
    }


def write_metadata(output_path, metadata):

    output_path = Path(output_path)

    temporary_path = output_path.with_suffix(".tmp")

    with temporary_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4,
            default=str
        )

    temporary_path.replace(output_path)


if __name__ == "__main__":

    print(
        json.dumps(
            collect_environment(),
            indent=4,
            default=str
        )
    )

