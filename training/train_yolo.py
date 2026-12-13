

"""
GWU Praxis YOLOv8 Training Pipeline

Version: 0.3
Date: 2026-12-13

Purpose:
    Configuration-driven training for
    YOLOv8n, YOLOv8s, YOLOv8m and YOLOv8l.
"""

import argparse
from pathlib import Path

import yaml

from generate_dataset_yaml import generate_dataset_yaml

from experiment_logging import (
    utc_now,
    collect_environment,
    checkpoint_metadata,
    write_metadata
)

import time


REPO_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_CONFIG = REPO_ROOT / "configs" / "training.yaml"


def load_config(config_path):

    with config_path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def resolve_stage_parameters(config, stage):

    stage_key = f"stage{stage}"

    stage_config = config["stages"][stage_key]

    metadata = {
        "name": stage_config["name"],
        "dataset": stage_config["dataset"]
    }

    stage_parameters = {
        key: value
        for key, value in stage_config.items()
        if key not in {"name", "dataset"}
    }

    parameters = {
        **config["common"],
        **stage_parameters
    }

    return metadata, parameters



def execute_training(weights, parameters, experiment):

    import torch
    from ultralytics import YOLO

    output_dir = Path(parameters["project"])
    metadata_path = output_dir / "experiment_metadata.json"

    # Resolve execution environment.

    if parameters["device"] == "cpu":
        parameters["amp"] = False

    elif not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is not available.")

    environment = collect_environment()

    # Initialize experiment record.

    metadata = {
        "experiment": experiment,
        "status": "running",
        "start_time_utc": utc_now(),
        "environment": environment,
        "initial_weights": str(weights),
        "training_parameters": parameters.copy()
    }

    start_time = time.perf_counter()

    write_metadata(metadata_path, metadata)

    try:

        print("\nTRAINING ENVIRONMENT")
        print("=" * 60)

        print(f"PyTorch: {environment['pytorch']}")
        print(f"Ultralytics: {environment['ultralytics']}")
        print(f"CUDA available: {environment['cuda_available']}")
        print(f"Initial weights: {weights}")

        model = YOLO(str(weights))

        parameter_count = sum(
            p.numel() for p in model.model.parameters()
        )

        metadata["initial_model_parameters"] = parameter_count

        initial_path = Path(model.ckpt_path)

        if initial_path.is_file():

            metadata["initial_checkpoint"] = (
                checkpoint_metadata(initial_path)
            )

        print(
            f"Initial model parameters: {parameter_count:,}"
        )

        write_metadata(metadata_path, metadata)

        print("\nSTARTING TRAINING")
        print("=" * 60)

        model.train(**parameters)

        save_dir = Path(model.trainer.save_dir)

        best_weights = save_dir / "weights" / "best.pt"
        last_weights = save_dir / "weights" / "last.pt"

        if not best_weights.is_file():
            raise FileNotFoundError(best_weights)

        if not last_weights.is_file():
            raise FileNotFoundError(last_weights)

        # Verify that the trained checkpoint can be loaded.

        verified_model = YOLO(str(best_weights))

        metadata["final_model_parameters"] = sum(
            p.numel()
            for p in verified_model.model.parameters()
        )

        metadata["final_model_classes"] = (
            verified_model.names
        )

        metadata["checkpoints"] = {
            "best": checkpoint_metadata(best_weights),
            "last": checkpoint_metadata(last_weights)
        }

        metadata["results_directory"] = str(save_dir)

        metadata["status"] = "completed"

        print("\nTRAINING COMPLETE")
        print("=" * 60)

        print(f"Results directory: {save_dir}")
        print(f"Best checkpoint: {best_weights}")
        print(f"Final checkpoint: {last_weights}")

        print("PASS: Training checkpoints verified.")

        return best_weights

    except BaseException as error:

        metadata["status"] = "failed"
        metadata["error_type"] = type(error).__name__
        metadata["error_message"] = str(error)

        raise

    finally:

        metadata["end_time_utc"] = utc_now()

        metadata["elapsed_seconds"] = round(
            time.perf_counter() - start_time,
            2
        )

        write_metadata(metadata_path, metadata)

        print(
            f"Experiment duration: "
            f"{metadata['elapsed_seconds']} seconds"
        )

        print(f"Experiment metadata: {metadata_path}")





def main():

    parser = argparse.ArgumentParser(
        description="GWU Praxis YOLOv8 training"
    )

    parser.add_argument(
        "--model",
        choices=["n", "s", "m", "l"],
        required=True
    )

    parser.add_argument(
        "--stage",
        choices=[1, 2, 3],
        type=int,
        required=True
    )

    parser.add_argument("--device", default="cpu")

    parser.add_argument(
        "--workers",
        type=int,
        default=0
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG
    )

    parser.add_argument(
        "--dataset-root",
        type=Path
    )

    parser.add_argument(
        "--weights",
        type=Path
    )

    parser.add_argument(
        "--output",
        type=Path
    )

    parser.add_argument(
        "--epochs",
        type=int
    )

    parser.add_argument(
        "--batch",
        type=int
    )

    parser.add_argument(
        "--imgsz",
        type=int
    )

    parser.add_argument(
        "--train",
        action="store_true"
    )

    args = parser.parse_args()

    config = load_config(args.config)

    metadata, parameters = resolve_stage_parameters(
        config, args.stage
    )

    parameters["device"] = args.device
    parameters["workers"] = args.workers

    # Apply optional command-line overrides.

    for key in ["epochs", "batch", "imgsz"]:

        value = getattr(args, key)

        if value is not None:

            if value <= 0:
                parser.error(f"--{key} must be positive")

            parameters[key] = value

    model_name = f"yolov8{args.model}"

    print("\nGWU PRAXIS TRAINING PIPELINE")
    print("=" * 60)

    print(f"Experiment: {config['experiment']['name']}")
    print(f"Dataset version: {config['experiment']['dataset_version']}")
    print(f"Model: {model_name}")
    print(f"Training stage: {args.stage}")
    print(f"Stage name: {metadata['name']}")
    print(f"Dataset: {metadata['dataset']}")

    print("\nRESOLVED TRAINING PARAMETERS")
    print("=" * 60)

    for key, value in sorted(parameters.items()):
        print(f"{key:<25} {value}")

    if not args.train:

        print("\nPASS: Training configuration resolved.")
        print("No training has been executed.")
        return

    # Verify required execution arguments.

    if args.dataset_root is None:
        parser.error("--dataset-root is required for training")

    if args.output is None:
        parser.error("--output is required for training")

    if args.stage > 1 and args.weights is None:
        parser.error(
            "--weights is required for stages 2 and 3"
        )

    # Resolve initial model weights.

    if args.weights is not None:

        weights = args.weights.resolve()

        if not weights.is_file():
            raise FileNotFoundError(weights)

    else:

        weights = f"{model_name}.pt"

    # Protect previous experiments.

    output_dir = args.output.resolve()

    output_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    dataset_yaml = generate_dataset_yaml(
        args.dataset_root,
        output_dir / "data.yaml"
    )

    parameters["data"] = str(dataset_yaml)
    parameters["project"] = str(output_dir)
    parameters["name"] = "training"
    parameters["exist_ok"] = False

    experiment = {
    "name": config["experiment"]["name"],
    "dataset_version": config["experiment"]["dataset_version"],
    "model": model_name,
    "stage": args.stage,
    "stage_name": metadata["name"],
    "dataset": metadata["dataset"],
    "dataset_root": str(args.dataset_root.resolve())
    }

    execute_training(weights, parameters, experiment)


if __name__ == "__main__":
    main()
