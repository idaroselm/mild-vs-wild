"""
Phase 0: confirm the environment is ready.

Run:  python 00_check_env.py
Expect "MPS available: True" on an Apple-silicon Mac, and no MISSING packages.
"""
import importlib
import platform
import sys
import time

print(f"Python {sys.version.split()[0]} on {platform.platform()}")

PACKAGES = ["torch", "torchvision", "numpy", "pandas", "PIL", "sklearn",
            "matplotlib", "tqdm", "gradio", "pytorch_grad_cam", "open_clip"]
missing = []
for name in PACKAGES:
    try:
        mod = importlib.import_module(name)
        print(f"  ok       {name:18s} {getattr(mod, '__version__', '')}")
    except Exception as e:  # noqa: BLE001
        missing.append(name)
        print(f"  MISSING  {name:18s} ({type(e).__name__})")

try:
    import torch
    mps = torch.backends.mps.is_available()
    print(f"\nMPS available: {mps}")
    device = torch.device("mps" if mps else "cpu")
    x = torch.randn(2048, 2048, device=device)
    t0 = time.time()
    for _ in range(20):
        y = x @ x
    if mps:
        torch.mps.synchronize()
    print(f"20 matmuls (2048x2048) on {device}: {time.time() - t0:.2f}s")
except Exception as e:  # noqa: BLE001
    print(f"\nPyTorch check failed: {e}")

if missing:
    print("\nInstall what's missing with:  pip install -r requirements.txt")
    print("If torch will not install on this Python version, make a Python 3.12 venv instead.")
else:
    print("\nEnvironment looks ready.")
