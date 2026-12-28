"""Verify Python, PyTorch CUDA, GPU, OpenCV, YOLOv8, and Deep SORT setup."""

from __future__ import annotations

import importlib
import sys


def main() -> int:
    print(f"Python: {sys.version.split()[0]} ({sys.executable})")
    failures: list[str] = []

    for mod_name in ("pkg_resources", "numpy", "cv2", "torch", "torchvision", "ultralytics", "deep_sort_realtime"):
        try:
            mod = importlib.import_module(mod_name)
            version = getattr(mod, "__version__", "installed")
            print(f"[OK] {mod_name}: {version}")
        except Exception as exc:
            print(f"[FAIL] {mod_name}: {exc}")
            failures.append(mod_name)

    if "torch" not in failures:
        import torch

        cuda_available = torch.cuda.is_available()
        print(f"CUDA available: {cuda_available}")
        print(f"PyTorch CUDA build: {torch.version.cuda}")
        if cuda_available:
            device_name = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            vram_gb = props.total_memory / (1024**3)
            print(f"GPU: {device_name} ({vram_gb:.2f} GB VRAM, compute {props.major}.{props.minor})")
            print(f"cuDNN version: {torch.backends.cudnn.version()}")
            try:
                a = torch.randn((512, 512), device="cuda")
                b = torch.randn((512, 512), device="cuda")
                c = a @ b
                torch.cuda.synchronize()
                print(f"[OK] CUDA smoke test passed (result norm: {c.norm().item():.2f})")
            except Exception as exc:
                print(f"[FAIL] CUDA smoke test failed: {exc}")
                failures.append("cuda_smoke_test")
        else:
            print("[WARN] Running without CUDA. Inference will fall back to CPU.")

    if failures:
        print(f"\nSetup check failed for: {', '.join(failures)}")
        return 1

    print("\nAll checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
