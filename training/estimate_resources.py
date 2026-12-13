
"""
GWU Praxis Training Resource Estimator

Version: 1.0
Date: 2026-12-13

Purpose:
    Estimate theoretical training resource requirements
    for all YOLOv8 model and training-stage combinations.

    Estimates must be validated using GPU pilot tests.
"""

import math
import csv
import argparse

from pathlib import Path

from train_yolo import (
    load_config,
    resolve_stage_parameters,
    DEFAULT_CONFIG
)


# Measured digit model parameter counts for n and l.
# Approximate pretrained parameter counts for s and m.

MODEL_PARAMETERS = {
    "n": 3_012_798,
    "s": 11_200_000,
    "m": 25_900_000,
    "l": 43_637_550
}

TRAIN_IMAGES = {
    "generic_digits": 11_000,
    "field_crops": 13_104,
    "full_board": 336
}

VAL_IMAGES = {
    "generic_digits": 2_200,
    "field_crops": 2_808,
    "full_board": 72
}

MIB = 1024 ** 2
GIB = 1024 ** 3


def estimate_resources(model, stage, config):

    metadata, parameters = resolve_stage_parameters(
        config, stage
    )

    dataset = metadata["dataset"]

    parameter_count = MODEL_PARAMETERS[model]

    train_images = TRAIN_IMAGES[dataset]
    val_images = VAL_IMAGES[dataset]

    batch = parameters["batch"]
    epochs = parameters["epochs"]
    imgsz = parameters["imgsz"]

    # Parameter-related GPU memory.
    # Assume FP32 weights, gradients and AdamW states.

    weights_bytes = parameter_count * 4
    gradients_bytes = parameter_count * 4
    optimizer_bytes = parameter_count * 8
    ema_bytes = parameter_count * 4

    parameter_memory = (
        weights_bytes
        + gradients_bytes
        + optimizer_bytes
        + ema_bytes
    )

    # FP32 input tensor with three RGB channels.

    input_bytes = batch * 3 * imgsz**2 * 4

    # Illustrative first-layer output tensor.
    # YOLOv8 first-layer channel widths by model size.

    first_layer_channels = {
        "n": 16,
        "s": 32,
        "m": 48,
        "l": 64
    }

    channels = first_layer_channels[model]

    feature_size = imgsz // 2

    activation_elements = (
        batch
        * channels
        * feature_size**2
    )

    activation_fp16 = activation_elements * 2
    activation_fp32 = activation_elements * 4

    # Maximum training workload.

    batches_per_epoch = math.ceil(
        train_images / batch
    )

    total_batches = batches_per_epoch * epochs

    image_presentations = train_images * epochs

    pixel_workload = (
        image_presentations * imgsz**2
    )

    return {
        "model": f"yolov8{model}",
        "stage": stage,
        "dataset": dataset,

        "parameters": parameter_count,

        "parameter_source": (
            "measured" if model in ["n", "l"]
            else "approximate"
        ),

        "train_images": train_images,
        "val_images": val_images,

        "epochs": epochs,
        "batch": batch,
        "imgsz": imgsz,

        "weights_mib": round(
            weights_bytes / MIB, 2
        ),

        "gradients_mib": round(
            gradients_bytes / MIB, 2
        ),

        "optimizer_mib": round(
            optimizer_bytes / MIB, 2
        ),

        "ema_mib": round(
            ema_bytes / MIB, 2
        ),

        "parameter_memory_mib": round(
            parameter_memory / MIB, 2
        ),

        "input_mib": round(
            input_bytes / MIB, 2
        ),

        "first_activation_fp16_mib": round(
            activation_fp16 / MIB, 2
        ),

        "first_activation_fp32_mib": round(
            activation_fp32 / MIB, 2
        ),

        "batches_per_epoch": batches_per_epoch,
        "total_batches": total_batches,

        "image_presentations": image_presentations,

        "pixels_per_batch": batch * imgsz**2,

        "total_pixel_workload": pixel_workload
    }


def main():

    parser = argparse.ArgumentParser(
        description="GWU Praxis resource estimator"
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG
    )

    parser.add_argument(
        "--output",
        type=Path
    )

    args = parser.parse_args()

    config = load_config(args.config)

    results = []

    print("\nGWU PRAXIS RESOURCE ESTIMATOR")
    print("=" * 80)

    print("\nPARAMETER-RELATED MEMORY")
    print("=" * 80)

    print(
        f"{'Model':<12}"
        f"{'Parameters':>14}"
        f"{'Weights MiB':>15}"
        f"{'AdamW + EMA MiB':>20}"
    )

    for model in config["models"]:

        result = estimate_resources(
            model, 1, config
        )

        print(
            f"{result['model']:<12}"
            f"{result['parameters']:>14,}"
            f"{result['weights_mib']:>15.2f}"
            f"{result['parameter_memory_mib']:>20.2f}"
        )

    print("\nTRAINING WORKLOAD")
    print("=" * 95)

    print(
        f"{'Model':<10}"
        f"{'Stage':>7}"
        f"{'Batch':>7}"
        f"{'Size':>7}"
        f"{'Epochs':>8}"
        f"{'Batches':>12}"
        f"{'Images':>14}"
        f"{'Pixels/Batch':>16}"
    )

    for model in config["models"]:

        for stage in [1, 2, 3]:

            result = estimate_resources(
                model, stage, config
            )

            results.append(result)

            print(
                f"{result['model']:<10}"
                f"{stage:>7}"
                f"{result['batch']:>7}"
                f"{result['imgsz']:>7}"
                f"{result['epochs']:>8}"
                f"{result['total_batches']:>12,}"
                f"{result['image_presentations']:>14,}"
                f"{result['pixels_per_batch']:>16,}"
            )

    print("\nINPUT AND FIRST-LAYER ACTIVATION MEMORY")
    print("=" * 80)

    print(
        f"{'Model':<12}"
        f"{'Stage':>8}"
        f"{'Input MiB':>15}"
        f"{'FP16 MiB':>15}"
        f"{'FP32 MiB':>15}"
    )

    for result in results:

        print(
            f"{result['model']:<12}"
            f"{result['stage']:>8}"
            f"{result['input_mib']:>15.2f}"
            f"{result['first_activation_fp16_mib']:>15.2f}"
            f"{result['first_activation_fp32_mib']:>15.2f}"
        )

    print("\nTOTAL MAXIMUM WORKLOAD")
    print("=" * 80)

    print(
        "Training batches: "
        f"{sum(r['total_batches'] for r in results):,}"
    )

    print(
        "Image presentations: "
        f"{sum(r['image_presentations'] for r in results):,}"
    )

    if args.output:

        output = args.output.resolve()

        output.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with output.open(
            "x",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=list(results[0].keys())
            )

            writer.writeheader()
            writer.writerows(results)

        print(f"\nResource report: {output}")

    print("\nPASS: Resource estimates calculated.")

    print(
        "NOTE: Total network activation memory, "
        "temporary tensors and CUDA overhead "
        "are not included."
    )


if __name__ == "__main__":
    main()
