"""
Copy a trained crop classifier into the app: keeps only the weights, architecture and class list.

Run from the app folder (app .venv active):
  python export_crop_model.py ../checkpoints/resnet50_weighted_bbox_scaleaug/best.pt
Writes models/crop.pt (the app loads it on the next start).
"""
import os
import sys

import torch

src = sys.argv[1] if len(sys.argv) > 1 else os.path.join("..", "checkpoints", "resnet50_weighted_bbox_scaleaug", "best.pt")
ck = torch.load(src, map_location="cpu", weights_only=False)
run = os.path.basename(os.path.dirname(os.path.abspath(src)))
if ck.get("crop") != "bbox":
    raise SystemExit(f"{src} is not a crop-trained model (crop = {ck.get('crop')})")
torch.save({"state_dict": ck["model"], "arch": ck["arch"], "classes": list(ck["classes"]), "epoch": ck["epoch"],
            "source_run": run}, os.path.join("models", "crop.pt"))
print(f"models/crop.pt <- {run} ({ck['arch']}, epoch {ck['epoch']})")
