"""
Phase 5d: does animal size/sharpness act as a species cue, and does capping crop size help?

Found while testing the app: a close-up house cat (crop about 140 px in the 256 px image) was called raccoon at
92%; shrinking the same crop to about 64 px made it "cat". In training, close-up crops (> 120 px) are mostly
coyotes, dogs and raccoons, so size may be a shortcut.

For each checkpoint and each size cap, crops are cut around MegaDetector's top animal box (as in
05_detector_eval.py), crops larger than the cap are shrunk to it, and macro-F1 is measured on the two
VALIDATION sets, overall and on close-up crops only. Test sets are not used.

Decision rule (written before running): the app uses the cap with the best unseen-location val macro-F1;
"no cap" wins ties within 0.005.

Run:  python 07_scale_check.py                       (crop model; about 5 min on the M4)
      python 07_scale_check.py --checkpoints checkpoints/efficientnet_b0_weighted_bbox/best.pt \
                               checkpoints/efficientnet_b0_weighted_bbox_scaleaug/best.pt
Writes reports/scale_check.md
"""
import argparse
import importlib
import os
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from common import CCTDataset, SPLIT_NAMES, df_to_md, eval_transform, get_device, load_manifest

ft = importlib.import_module("04_finetune")
CAPS = [None, 160, 128, 112, 96, 80, 64]
SPLITS = ["cis_val", "trans_val"]
CLOSE = 120  # crop side (px in the 256 px image) counted as a close-up


def macro_f1(y, p):
    f = []
    for c in sorted(set(y)):
        tp, fp, fn = ((y == c) & (p == c)).sum(), ((y != c) & (p == c)).sum(), ((y == c) & (p != c)).sum()
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))


@torch.no_grad()
def predict(model, frame, device, cap, bs, workers):
    ds = CCTDataset(frame, eval_transform(), crop="bbox", max_side=cap)
    out = [torch.softmax(model(x.to(device)), 1).float().cpu().numpy()
           for x, _ in DataLoader(ds, batch_size=bs, shuffle=False, num_workers=workers)]
    return np.concatenate(out).argmax(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", nargs="+",
                    default=[os.path.join("checkpoints", "efficientnet_b0_weighted_bbox", "best.pt")])
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    df, classes = load_manifest()
    md = pd.read_csv(os.path.join("data", "md_boxes.csv"))
    df = df.merge(md[["image_id", "md_conf", "md_x", "md_y", "md_w", "md_h"]], on="image_id", how="left")
    frames = {}
    for s in SPLITS:
        f = df[df.split == s].reset_index(drop=True).copy()
        f["bbox_x"], f["bbox_w"] = f.md_x * f.ann_width, f.md_w * f.ann_width   # MegaDetector box, original px
        f["bbox_y"], f["bbox_h"] = f.md_y * f.ann_height, f.md_h * f.ann_height
        side256 = np.maximum(f.md_w * f.ann_width, f.md_h * f.ann_height) * 256 / np.minimum(f.ann_width, f.ann_height) * 1.3
        f["close"] = (side256 > CLOSE).fillna(False)
        frames[s] = f

    device = get_device()
    rows = []
    for ckp in args.checkpoints:
        ck = torch.load(ckp, map_location="cpu", weights_only=False)
        model, _ = ft.build_model(ck["arch"], len(classes), pretrained=False)
        model.load_state_dict(ck["model"])
        model.to(device).eval()
        name = os.path.basename(os.path.dirname(ckp))
        for cap in CAPS:
            t0 = time.time()
            row = {"model": name, "cap (px)": "none" if cap is None else cap}
            for s in SPLITS:
                f = frames[s]
                y, p = f.y.to_numpy(), predict(model, f, device, cap, args.batch_size, args.workers)
                row[f"{SPLIT_NAMES[s]} macro-F1"] = round(macro_f1(y, p), 3)
                c = f.close.to_numpy()
                row[f"{SPLIT_NAMES[s]} close-up acc (n={c.sum()})"] = round(float((y[c] == p[c]).mean()), 3) if c.any() else np.nan
            rows.append(row)
            print(row, f"({time.time() - t0:.0f} s)")

    tab = pd.DataFrame(rows)
    key = f"{SPLIT_NAMES['trans_val']} macro-F1"
    lines = ["# Crop size check (validation only)", "",
             f"Close-up = crop side above {CLOSE} px in the 256 px image. Boxes from MegaDetector (top animal box).",
             "Decision rule (set before running): app cap = best unseen-location val macro-F1; no cap wins ties within 0.005.", "",
             df_to_md(tab), ""]
    for name, g in tab.groupby("model", sort=False):
        base = g[g["cap (px)"] == "none"][key].iloc[0]
        best = g.loc[g[key].idxmax()]
        choice = best["cap (px)"] if best[key] > base + 0.005 else "none"
        lines.append(f"- **{name}:** no cap {base:.3f}; best cap {best['cap (px)']} ({best[key]:.3f}) → app setting: **{choice}**")
        print(f"{name}: app setting -> cap {choice}")
    with open(os.path.join("reports", "scale_check.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("Wrote reports/scale_check.md")


if __name__ == "__main__":
    main()
