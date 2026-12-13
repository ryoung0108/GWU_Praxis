
"""
GWU Praxis Smoke-Test Inference Verification

Version: 1.0
Date: 2026-12-13

Purpose:
    Verify that trained smoke-test models can
    load and execute inference on a test image.
"""

from pathlib import Path

from ultralytics import YOLO


RUN_ROOT = Path(r"C:\PraxisData\Training_Runs")

TEST_ROOT = Path(
    r"C:\PraxisData\Smoke_Test_Datasets\full_board\images\test"
)

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}


def main():

    images = sorted(
        path for path in TEST_ROOT.iterdir()
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    )

    if not images:
        raise FileNotFoundError("No test images found.")

    image = images[0]

    print("\nSMOKE-TEST INFERENCE VERIFICATION")
    print("=" * 60)
    print(f"Test image: {image}")

    for model_size in ["n", "l"]:

        weights = (
            RUN_ROOT
            / f"Smoke_YOLOv8{model_size}_001"
            / "stage3_full_board"
            / "training"
            / "weights"
            / "best.pt"
        )

        model = YOLO(str(weights))

        expected_classes = {
            digit: str(digit)
            for digit in range(10)
        }

        if model.names != expected_classes:
            raise ValueError("Unexpected class mapping.")

        results = model.predict(
            source=str(image),
            imgsz=256,
            conf=0.25,
            device="cpu",
            verbose=False
        )

        result = results[0]

        print(f"\nYOLOv8{model_size}")
        print("-" * 60)

        print(f"Classes: {model.names}")

        print(
            f"Model parameters: "
            f"{sum(p.numel() for p in model.model.parameters()):,}"
        )

        print(f"Detections: {len(result.boxes)}")

        print(
            f"Preprocessing: "
            f"{result.speed['preprocess']:.2f} ms"
        )

        print(
            f"Inference: "
            f"{result.speed['inference']:.2f} ms"
        )

        print(
            f"Postprocessing: "
            f"{result.speed['postprocess']:.2f} ms"
        )

        print("PASS: Model inference executed.")

    print("\nPASS: Both smoke-test models verified.")


if __name__ == "__main__":
    main()
