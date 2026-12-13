
"""
GWU Praxis GPU Compatibility Verification

Version: 1.0
Date: 2026-12-13

Purpose:
    Verify CUDA availability, GPU architecture,
    tensor operations, backpropagation and
    GPU memory measurement.
"""

import sys
import time

import torch


def main():

    print("\nGWU PRAXIS GPU VERIFICATION")
    print("=" * 60)

    print(f"Python: {sys.version}")
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA runtime: {torch.version.cuda}")
    print(f"CUDA available: {torch.cuda.is_available()}")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is not available.")

    device = torch.device("cuda:0")

    properties = torch.cuda.get_device_properties(device)

    print("\nGPU HARDWARE")
    print("=" * 60)

    print(f"GPU count: {torch.cuda.device_count()}")
    print(f"GPU name: {properties.name}")

    print(
        f"Compute capability: "
        f"{properties.major}.{properties.minor}"
    )

    print(
        f"Total GPU memory: "
        f"{properties.total_memory / 1024**3:.2f} GiB"
    )

    print(
        f"PyTorch architectures: "
        f"{torch.cuda.get_arch_list()}"
    )

    torch.cuda.reset_peak_memory_stats(device)

    # Create matrices directly on the GPU.

    matrix_size = 2048

    a = torch.randn(
        matrix_size,
        matrix_size,
        device=device,
        requires_grad=True
    )

    b = torch.randn(
        matrix_size,
        matrix_size,
        device=device,
        requires_grad=True
    )

    print("\nFORWARD PROPAGATION")
    print("=" * 60)

    torch.cuda.synchronize()

    start = time.perf_counter()

    c = a @ b

    loss = c.square().mean()

    torch.cuda.synchronize()

    forward_time = time.perf_counter() - start

    print(f"Matrix dimensions: {c.shape}")
    print(f"Tensor device: {c.device}")
    print(f"Loss: {loss.item():.6f}")
    print(f"Forward time: {forward_time * 1000:.2f} ms")

    print("\nBACKPROPAGATION")
    print("=" * 60)

    start = time.perf_counter()

    loss.backward()

    torch.cuda.synchronize()

    backward_time = time.perf_counter() - start

    assert a.grad is not None
    assert b.grad is not None
    assert torch.isfinite(a.grad).all().item()
    assert torch.isfinite(b.grad).all().item()

    print(f"Gradient dimensions: {a.grad.shape}")
    print(f"Gradient device: {a.grad.device}")

    print(
        f"Backward time: "
        f"{backward_time * 1000:.2f} ms"
    )

    print("\nGPU MEMORY")
    print("=" * 60)

    print(
        f"Peak allocated: "
        f"{torch.cuda.max_memory_allocated(device) / 1024**2:.2f} MiB"
    )

    print(
        f"Peak reserved: "
        f"{torch.cuda.max_memory_reserved(device) / 1024**2:.2f} MiB"
    )

    print("\nPASS: GPU computation verified.")


if __name__ == "__main__":
    main()

