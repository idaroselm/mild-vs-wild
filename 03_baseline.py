"""
Phase 2: baseline = frozen ImageNet ResNet-50 features + logistic regression.

How it works
  1. ResNet-50 with ImageNet weights, final classification layer removed, so each image becomes a
     2,048-number feature vector. The network is NOT trained (frozen): this is transfer learning by
     feature extraction.
  2. Features for all five splits are saved to data/features/ (only computed once; re-runs reuse them).
  3. A multinomial logistic regression is trained on the training features, with class_weight="balanced"
     (same idea as the weighted loss later). Its regularization strength C is picked on the
     seen-location validation set by macro-F1.
  4. The chosen model is scored on all splits with the shared metrics in common.py.

Outputs
  reports/baseline_results.md                 summary table + per-class table + chosen C
  results/baseline_predictions.csv            per-image predictions and probabilities
  figures/cm_baseline_cis_test.png            confusion matrix, seen-location test
  figures/cm_baseline_trans_test.png          confusion matrix, unseen-location test

Run:  python 03_baseline.py            (feature extraction ~10-20 min the first time; fitting ~1-3 min)

Crop variant (added 2026-11-06, same procedure, nothing re-tuned): python 03_baseline.py --crop bbox
  Features come from the same square crops the fine-tuned crop models use. Training crops use the human boxes
  (as in fine-tuning); evaluation is reported twice, with human boxes (upper bound) and with MegaDetector's top
  animal box (realistic, frames without a detection use the full frame). C is chosen on seen-location
  validation as before. This makes "baseline -> fine-tuned" a clean comparison for the crop pipeline.
  Writes reports/baseline_bbox_results.md, results/baseline_bbox_mdv5a_predictions.csv,
  figures/cm_baseline_bbox_mdv5a_trans_test.png and two rows in reports/model_comparison.md.
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader
from torchvision.models import ResNet50_Weights, resnet50

from common import (SPLIT_NAMES, SPLITS, CCTDataset, df_to_md, eval_transform, evaluate, get_device,
                    load_manifest, plot_confusion, results_table)

FEAT_DIR = os.path.join("data", "features")


@torch.no_grad()
def extract(model, frame, device, batch_size, workers, crop="full"):
    loader = DataLoader(CCTDataset(frame, eval_transform(), crop=crop), batch_size=batch_size, shuffle=False,
                        num_workers=workers, persistent_workers=workers > 0)
    feats, t0, seen = [], time.time(), 0
    for i, (x, _) in enumerate(loader):
        feats.append(model(x.to(device)).float().cpu().numpy())
        seen += len(x)
        if i % 20 == 0:
            print(f"    {seen:,}/{len(frame):,} images  ({seen / (time.time() - t0):.0f} img/s)", end="\r")
    print(f"    {seen:,}/{len(frame):,} images in {time.time() - t0:.0f}s ({seen / (time.time() - t0):.0f} img/s)")
    return np.concatenate(feats)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-pretrained", action="store_true", help="testing only: random weights")
    ap.add_argument("--crop", choices=["full", "bbox"], default="full")
    args = ap.parse_args()
    if args.crop == "bbox":
        return main_bbox(args)

    os.makedirs(FEAT_DIR, exist_ok=True)
    os.makedirs("reports", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    os.makedirs("figures", exist_ok=True)

    df, classes = load_manifest()
    device = get_device()
    print(f"Device: {device}   classes: {len(classes)}   images: {len(df):,}")

    # 1-2. frozen features
    feats = {}
    model = None
    for split in SPLITS:
        path = os.path.join(FEAT_DIR, f"resnet50_{split}.npy")
        frame = df[df.split == split]
        if os.path.exists(path) and np.load(path, mmap_mode="r").shape[0] == len(frame):
            feats[split] = np.load(path)
            print(f"  {split}: loaded cached features {feats[split].shape}")
            continue
        if model is None:
            model = resnet50(weights=None if args.no_pretrained else ResNet50_Weights.IMAGENET1K_V2)
            model.fc = torch.nn.Identity()  # drop the 1,000-class ImageNet head -> 2,048-d features
            model.eval().to(device)
        print(f"  {split}: extracting features")
        feats[split] = extract(model, frame, device, args.batch_size, args.workers)
        np.save(path, feats[split])

    # 3. logistic regression, C chosen on seen-location validation
    tr = df[df.split == "train"]
    scaler = StandardScaler().fit(feats["train"])
    Xtr = scaler.transform(feats["train"])
    Xval = scaler.transform(feats["cis_val"])
    yval = df[df.split == "cis_val"].y.to_numpy()
    search = []
    for C in [0.001, 0.01, 0.1, 1.0]:
        t0 = time.time()
        clf = LogisticRegression(C=C, class_weight="balanced", max_iter=3000)
        clf.fit(Xtr, tr.y.to_numpy())
        f1 = f1_score(yval, clf.predict(Xval), labels=sorted(set(yval)), average="macro")
        search.append((C, f1, clf))
        print(f"  C={C:<6} seen-location val macro-F1 = {f1:.3f}   ({time.time() - t0:.0f}s)")
    best_C, best_f1, clf = max(search, key=lambda s: s[1])
    print(f"Chosen C = {best_C} (val macro-F1 {best_f1:.3f})")

    # 4. evaluate every split
    results, pred_rows = {}, []
    for split in SPLITS:
        frame = df[df.split == split].reset_index(drop=True)
        probs = clf.predict_proba(scaler.transform(feats[split]))
        results[split] = evaluate(frame, probs, classes)
        top = probs.argsort(1)[:, ::-1][:, :3]
        pred_rows.append(pd.DataFrame({
            "split": split, "image_id": frame.image_id, "label": frame.label,
            "pred": [classes[i] for i in top[:, 0]], "p_pred": probs.max(1).round(4),
            "pred2": [classes[i] for i in top[:, 1]], "pred3": [classes[i] for i in top[:, 2]],
            "is_ir": frame.is_ir, "location": frame.location, "seq_id": frame.seq_id}))
        r = results[split]
        print(f"  {SPLIT_NAMES[split]:22s} acc {r['accuracy']:.3f}  macro-F1 {r['macro_f1']:.3f}  "
              f"cat→bobcat {r['cat_as_bobcat']:.1%}  bobcat→cat {r['bobcat_as_cat']:.1%}")
    pd.concat(pred_rows).to_csv("results/baseline_predictions.csv", index=False)

    for split in ["cis_test", "trans_test"]:
        plot_confusion(results[split]["cm"], classes, f"Baseline (frozen ResNet-50 + LR): {SPLIT_NAMES[split]}",
                       f"figures/cm_baseline_{split}.png")

    L = ["# Baseline results: frozen ResNet-50 + logistic regression", "",
         f"- Features: ResNet-50 (ImageNet {'random weights - TEST ONLY' if args.no_pretrained else 'IMAGENET1K_V2'}), "
         "2,048-d, center crop 224 px, no fine-tuning",
         f"- Classifier: multinomial logistic regression, standardized features, class_weight='balanced', "
         f"C = {best_C} chosen on seen-location validation macro-F1 ({best_f1:.3f})",
         "- C search: " + ", ".join(f"C={c}: {f:.3f}" for c, f, _ in search),
         "- Confidence intervals: 500 bootstrap resamples of whole camera bursts", "",
         results_table(results, "All splits"), "",
         "## Per-class results, unseen-location test", "",
         df_to_md(results["trans_test"]["per_class"]), "",
         "## Per-class results, seen-location test", "",
         df_to_md(results["cis_test"]["per_class"]), ""]
    with open("reports/baseline_results.md", "w") as fh:
        fh.write("\n".join(L))
    print("\nWrote reports/baseline_results.md, results/baseline_predictions.csv, figures/cm_baseline_*.png")


def comparison_row(name, c, t, minutes="—"):
    return (f"| {name} | {c['macro_f1']:.3f} ({c['macro_f1_ci'][0]:.3f}–{c['macro_f1_ci'][1]:.3f}) | "
            f"{t['macro_f1']:.3f} ({t['macro_f1_ci'][0]:.3f}–{t['macro_f1_ci'][1]:.3f}) | {t['seq_macro_f1']:.3f} | "
            f"{t['cat_recall']:.3f} | {t['bobcat_recall']:.3f} | {t['cat_as_bobcat']:.1%} | {t['bobcat_as_cat']:.1%} | {minutes} |\n")


def main_bbox(args):
    """Same baseline on crops: human boxes for training; human and MegaDetector boxes for evaluation."""
    for d in [FEAT_DIR, "reports", "results", "figures"]:
        os.makedirs(d, exist_ok=True)
    df, classes = load_manifest()
    md_path = os.path.join("data", "md_boxes.csv")
    if not os.path.exists(md_path):
        raise SystemExit("data/md_boxes.csv not found: run 05_detector_eval.py first.")
    md = pd.read_csv(md_path).set_index("image_id")
    device = get_device()
    print(f"Device: {device}   classes: {len(classes)}   images: {len(df):,}   input: crops")

    model = None
    feats = {}
    jobs = [(s, "human") for s in SPLITS] + [(s, "md") for s in SPLITS if s != "train"]
    for split, boxes in jobs:
        tag = "bbox" if boxes == "human" else "bbox_md"
        path = os.path.join(FEAT_DIR, f"resnet50_{tag}_{split}.npy")
        frame = df[df.split == split].reset_index(drop=True)
        if boxes == "md":
            m = md.reindex(frame.image_id)
            frame = frame.copy()
            frame["bbox_x"], frame["bbox_w"] = m.md_x.to_numpy() * frame.ann_width, m.md_w.to_numpy() * frame.ann_width
            frame["bbox_y"], frame["bbox_h"] = m.md_y.to_numpy() * frame.ann_height, m.md_h.to_numpy() * frame.ann_height
        if os.path.exists(path) and np.load(path, mmap_mode="r").shape[0] == len(frame):
            feats[(split, boxes)] = np.load(path)
            print(f"  {split} ({boxes} boxes): loaded cached features")
            continue
        if model is None:
            model = resnet50(weights=None if args.no_pretrained else ResNet50_Weights.IMAGENET1K_V2)
            model.fc = torch.nn.Identity()
            model.eval().to(device)
        print(f"  {split} ({boxes} boxes): extracting crop features")
        feats[(split, boxes)] = extract(model, frame, device, args.batch_size, args.workers, crop="bbox")
        np.save(path, feats[(split, boxes)])

    tr = df[df.split == "train"]
    scaler = StandardScaler().fit(feats[("train", "human")])
    Xtr = scaler.transform(feats[("train", "human")])
    Xval = scaler.transform(feats[("cis_val", "human")])
    yval = df[df.split == "cis_val"].y.to_numpy()
    search = []
    for C in [0.001, 0.01, 0.1, 1.0]:
        t0 = time.time()
        clf = LogisticRegression(C=C, class_weight="balanced", max_iter=3000)
        clf.fit(Xtr, tr.y.to_numpy())
        f1 = f1_score(yval, clf.predict(Xval), labels=sorted(set(yval)), average="macro")
        search.append((C, f1, clf))
        print(f"  C={C:<6} seen-location val macro-F1 = {f1:.3f}   ({time.time() - t0:.0f}s)")
    best_C, best_f1, clf = max(search, key=lambda s: s[1])
    print(f"Chosen C = {best_C} (val macro-F1 {best_f1:.3f})")

    res = {"human": {}, "md": {}}
    pred_rows = []
    for split in SPLITS:
        frame = df[df.split == split].reset_index(drop=True)
        for boxes in ["human", "md"]:
            key = (split, "human" if split == "train" else boxes)
            probs = clf.predict_proba(scaler.transform(feats[key]))
            res[boxes][split] = evaluate(frame, probs, classes)
            if boxes == "md":
                top = probs.argsort(1)[:, ::-1][:, :3]
                pred_rows.append(pd.DataFrame({
                    "split": split, "image_id": frame.image_id, "label": frame.label,
                    "pred": [classes[i] for i in top[:, 0]], "p_pred": probs.max(1).round(4),
                    "pred2": [classes[i] for i in top[:, 1]], "pred3": [classes[i] for i in top[:, 2]],
                    "is_ir": frame.is_ir, "location": frame.location, "seq_id": frame.seq_id}))
        for boxes in ["human", "md"]:
            r = res[boxes][split]
            print(f"  {SPLIT_NAMES[split]:22s} {boxes:5s} boxes: macro-F1 {r['macro_f1']:.3f}  "
                  f"cat→bobcat {r['cat_as_bobcat']:.1%}  bobcat→cat {r['bobcat_as_cat']:.1%}")
    pd.concat(pred_rows).to_csv("results/baseline_bbox_mdv5a_predictions.csv", index=False)
    plot_confusion(res["md"]["trans_test"]["cm"], classes,
                   "Baseline on crops (frozen ResNet-50 + LR, MegaDetector boxes): unseen-location test",
                   "figures/cm_baseline_bbox_mdv5a_trans_test.png")

    L = ["# Baseline on crops: frozen ResNet-50 + logistic regression", "",
         "- Same procedure as `baseline_results.md` (nothing re-tuned); input = square crop around the animal, padded 15%",
         "- Training crops: human boxes. Evaluation: human boxes (upper bound) and MegaDetector v5a's top animal box "
         "(any confidence; no detection = full frame)",
         f"- C = {best_C} chosen on seen-location validation macro-F1 ({best_f1:.3f}); search: "
         + ", ".join(f"C={c}: {f:.3f}" for c, f, _ in search), "",
         results_table(res["md"], "MegaDetector boxes"), "",
         results_table(res["human"], "Human boxes (upper bound)"), "",
         "## Per-class results, unseen-location test (MegaDetector boxes)", "",
         df_to_md(res["md"]["trans_test"]["per_class"]), ""]
    with open("reports/baseline_bbox_results.md", "w") as fh:
        fh.write("\n".join(L))

    comp = os.path.join("reports", "model_comparison.md")
    if not args.no_pretrained and os.path.exists(comp):
        names = ["baseline on crops (frozen ResNet-50 + LR, human boxes)", "baseline on crops (frozen ResNet-50 + LR, MegaDetector boxes)"]
        keep = [ln for ln in open(comp) if not any(ln.startswith(f"| {n} |") for n in names)]
        keep.append(comparison_row(names[0], res["human"]["cis_test"], res["human"]["trans_test"]))
        keep.append(comparison_row(names[1], res["md"]["cis_test"], res["md"]["trans_test"]))
        open(comp, "w").writelines(keep)
    print("\nWrote reports/baseline_bbox_results.md, results/baseline_bbox_mdv5a_predictions.csv, "
          "figures/cm_baseline_bbox_mdv5a_trans_test.png" + ("" if args.no_pretrained else "; added 2 rows to reports/model_comparison.md"))


if __name__ == "__main__":
    main()
