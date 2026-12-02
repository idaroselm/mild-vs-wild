"""
Phase 5b: two-stage pipeline test. MegaDetector finds the animal, then the crop-trained classifier labels it.

Uses LILA's precomputed MegaDetector v5a results for Caltech Camera Traps (no detector run needed) and the
already-trained crop model (checkpoints/efficientnet_b0_weighted_bbox/best.pt). Nothing is retrained.

For every image, the highest-confidence "animal" detection is used as the crop box. If that confidence is
below a cutoff (or there is no animal detection), the image falls back to the full frame, classified either by
  (a) the crop model itself, or
  (b) the full-frame model (efficientnet_b0_weighted_full, from its saved predictions).
The fallback (a or b) and the cutoff are chosen together on the unseen-location VALIDATION set only;
the test sets are used just to report.

Rows reported side by side: full-frame model (current app) | crop model on full frames |
  MegaDetector box + fallback (a) | MegaDetector box + fallback (b) | human box (upper bound)

CAVEAT for the report: MegaDetector's training data included Caltech Camera Traps, so its boxes on these
images may be better than on truly new photos. Box agreement with the human boxes is reported for every split.

Download first (Mac Terminal, from this folder):
  cd data/raw
  curl -L -O https://lila.science/public/lila-md-results/caltech-camera-traps_mdv5a.0.0_results.json.zip
  unzip caltech-camera-traps_mdv5a.0.0_results.json.zip
  cd ../..

Run:  python 05_detector_eval.py            (about 10-15 min on the M4)
      python 05_detector_eval.py --smoke    (1-minute check of the whole pipeline)

Writes:
  data/md_boxes.csv                      top MegaDetector animal box per image (reusable by the app)
  reports/detector_eval.md               cutoff choice, box agreement, results table
  results/<run>_predictions.csv          predictions with MegaDetector crops
  figures/cm_<run>_trans_test.png        confusion matrix, unseen-location test
  a row in reports/model_comparison.md
"""
import argparse
import glob
import importlib
import json
import os
import time

import numpy as np
import pandas as pd
import torch

from common import (SPLIT_NAMES, df_to_md, evaluate, get_device, load_manifest, plot_confusion, results_table)

ft = importlib.import_module("04_finetune")  # reuse build_model() and predict()

EVAL_SPLITS = ["cis_val", "trans_val", "cis_test", "trans_test"]
CUTOFFS = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
BOX_COLS = ["bbox_x", "bbox_y", "bbox_w", "bbox_h"]


def find_md_file(path):
    if path:
        return path
    hits = sorted(glob.glob(os.path.join("data", "raw", "*caltech*mdv5a*.json")))
    if not hits:
        raise SystemExit("MegaDetector results not found in data/raw/. Download and unzip them first "
                         "(see the top of this script).")
    return hits[0]


def load_md(path):
    """image stem -> (confidence, [x, y, w, h] normalized 0-1) of the top 'animal' detection."""
    print(f"Reading {path} ...")
    md = json.load(open(path))
    cats = {k: v.lower() for k, v in md.get("detection_categories", {"1": "animal"}).items()}
    animal = {k for k, v in cats.items() if v == "animal"}
    top, n_fail = {}, 0
    for im in md["images"]:
        stem = os.path.splitext(os.path.basename(im["file"]))[0]
        if im.get("failure") or im.get("detections") is None:
            n_fail += 1
            continue
        best = None
        for d in im["detections"]:
            if str(d["category"]) in animal and (best is None or d["conf"] > best[0]):
                best = (float(d["conf"]), [float(v) for v in d["bbox"]])
        top[stem] = best  # None = processed, but no animal detected
    print(f"  {len(md['images']):,} images in the file ({n_fail:,} failed); detector version: "
          f"{md.get('info', {}).get('detector', 'not stated')}")
    return top


def iou(a, b):
    """a, b: (N, 4) arrays of [x, y, w, h], same units."""
    x1, y1 = np.maximum(a[:, 0], b[:, 0]), np.maximum(a[:, 1], b[:, 1])
    x2 = np.minimum(a[:, 0] + a[:, 2], b[:, 0] + b[:, 2])
    y2 = np.minimum(a[:, 1] + a[:, 3], b[:, 1] + b[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    return inter / (a[:, 2] * a[:, 3] + b[:, 2] * b[:, 3] - inter)


def macro_f1(y, p):
    labs = sorted(set(y))
    f = []
    for c in labs:
        tp, fp, fn = ((y == c) & (p == c)).sum(), ((y != c) & (p == c)).sum(), ((y == c) & (p != c)).sum()
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--md-results", help="path to the unzipped MegaDetector results .json")
    ap.add_argument("--checkpoint", default=os.path.join("checkpoints", "efficientnet_b0_weighted_bbox", "best.pt"))
    ap.add_argument("--fallback-preds", default=os.path.join("results", "efficientnet_b0_weighted_full_predictions.csv"),
                    help="saved predictions of the full-frame model, used for fallback (b)")
    ap.add_argument("--select-on", default="trans_val", choices=["trans_val", "cis_val"])
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--smoke", action="store_true", help="200 images per split, no report row")
    args = ap.parse_args()

    for d in ["reports", "results", "figures"]:
        os.makedirs(d, exist_ok=True)
    df, classes = load_manifest()
    top = load_md(find_md_file(args.md_results))

    # ---- match detections to our images
    stems = df.file_name.astype(str).map(lambda f: os.path.splitext(os.path.basename(f))[0])
    found = stems.map(lambda s: s in top)
    print(f"  matched {found.mean():.1%} of our {len(df):,} images")
    if found.mean() < 0.9:
        print("  examples of our names:", list(stems[:3]), "| examples in the MD file:", list(top)[:3])
        raise SystemExit("Too few images matched; check the file-name format before trusting any result.")
    det = stems.map(lambda s: top.get(s))
    df["md_conf"] = det.map(lambda d: d[0] if d else 0.0)
    for i, c in enumerate(["md_x", "md_y", "md_w", "md_h"]):  # normalized 0-1
        df[c] = det.map(lambda d: d[1][i] if d else np.nan)
    df[["image_id", "split", "md_conf", "md_x", "md_y", "md_w", "md_h"]].to_csv(
        os.path.join("data", "md_boxes.csv"), index=False)

    # ---- box agreement with the human boxes (no model needed)
    agree = []
    for split in ["train"] + EVAL_SPLITS:
        s = df[df.split == split]
        gt = s[BOX_COLS].apply(pd.to_numeric, errors="coerce")
        has_gt = gt.bbox_w.notna().to_numpy()
        has_md = s.md_w.notna().to_numpy()
        both = has_gt & has_md
        g = gt.to_numpy()[both] / np.c_[s.ann_width, s.ann_height, s.ann_width, s.ann_height][both]
        m = s[["md_x", "md_y", "md_w", "md_h"]].to_numpy()[both]
        ious = iou(g, m) if both.any() else np.array([np.nan])
        agree.append({"split": SPLIT_NAMES[split], "images": len(s),
                      "human box: MD found an animal": f"{has_md[has_gt].mean():.1%}",
                      "median IoU": round(float(np.nanmedian(ious)), 3),
                      "IoU ≥ 0.5": f"{np.mean(ious >= 0.5):.1%}",
                      "no human box: MD found an animal": f"{has_md[~has_gt].mean():.1%}" if (~has_gt).any() else "—"})
    agree = pd.DataFrame(agree)
    print("\nBox agreement with human boxes (any confidence):")
    print(agree.to_string(index=False))

    # ---- classifier passes: full frame, MegaDetector box, human box
    device = get_device()
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model, _ = ft.build_model(ck["arch"], len(classes), pretrained=False)
    model.load_state_dict(ck["model"])
    model.to(device)
    run = os.path.basename(os.path.dirname(args.checkpoint)) + "_mdv5a"
    print(f"\nModel {ck['arch']} from {args.checkpoint} (epoch {ck.get('epoch')}); device {device}")

    fb = pd.read_csv(args.fallback_preds)
    fb_pred = dict(zip(fb.split + "/" + fb.image_id.astype(str), fb.pred.map(classes.index)))
    print(f"Fallback (b): full-frame model predictions from {args.fallback_preds}")

    def onehot(f):
        idx = (f.split + "/" + f.image_id.astype(str)).map(fb_pred)
        if idx.isna().any():
            raise SystemExit(f"{int(idx.isna().sum())} images missing from {args.fallback_preds}")
        return np.eye(len(classes))[idx.astype(int).to_numpy()]

    frames, probs = {}, {}
    for split in EVAL_SPLITS:
        f = df[df.split == split].reset_index(drop=True)
        if args.smoke:
            f = f.head(200)
        md_f = f.copy()  # MD box in original-image pixels, the units CCTDataset expects
        md_f["bbox_x"], md_f["bbox_w"] = f.md_x * f.ann_width, f.md_w * f.ann_width
        md_f["bbox_y"], md_f["bbox_h"] = f.md_y * f.ann_height, f.md_h * f.ann_height
        t0 = time.time()
        probs[split] = {"full": ft.predict(model, f, device, "full", args.batch_size, args.workers),
                        "md": ft.predict(model, md_f, device, "bbox", args.batch_size, args.workers),
                        "gt": ft.predict(model, f, device, "bbox", args.batch_size, args.workers),
                        "fullmodel": onehot(f)}
        frames[split] = f
        print(f"  {SPLIT_NAMES[split]:22s} {len(f):,} images x 3 inputs ({3 * len(f) / (time.time() - t0):.0f} img/s)")

    FB = {"a": "full", "b": "fullmodel"}
    FB_NAME = {"a": "fallback: crop model on full frame", "b": "fallback: full-frame model"}

    def combine(split, cutoff, fbk):
        use_md = (frames[split].md_conf.to_numpy() >= cutoff) & frames[split].md_w.notna().to_numpy()
        return np.where(use_md[:, None], probs[split]["md"], probs[split][FB[fbk]]), use_md

    # ---- choose the fallback and cutoff together, on validation only
    sel = args.select_on
    ysel = frames[sel].y.to_numpy()
    rows = []
    for c in CUTOFFS:
        pa, use = combine(sel, c, "a")
        pb, _ = combine(sel, c, "b")
        rows.append({"cutoff": c, "images cropped": f"{use.mean():.1%}",
                     "macro-F1, fallback (a) crop model": round(macro_f1(ysel, pa.argmax(1)), 3),
                     "macro-F1, fallback (b) full-frame model": round(macro_f1(ysel, pb.argmax(1)), 3)})
    cut_tab = pd.DataFrame(rows)
    ca, cb = cut_tab.columns[2], cut_tab.columns[3]
    best = max([("a", r.cutoff, r[ca]) for _, r in cut_tab.iterrows()] +
               [("b", r.cutoff, r[cb]) for _, r in cut_tab.iterrows()], key=lambda t: (t[2], t[0] == "a"))
    best_fb, best_c = best[0], best[1]
    best_c_other = cut_tab.loc[cut_tab[cb if best_fb == "a" else ca].idxmax(), "cutoff"]
    cuts = {best_fb: best_c, ("b" if best_fb == "a" else "a"): best_c_other}
    print(f"\nChosen on {SPLIT_NAMES[sel]}: {FB_NAME[best_fb]}, cutoff {best_c}")
    print(cut_tab.to_string(index=False))

    # ---- evaluate
    res, pred_rows = {k: {} for k in ["fullmodel", "full", "md_a", "md_b", "gt"]}, []
    for split in EVAL_SPLITS:
        f = frames[split]
        for k in ["a", "b"]:
            res[f"md_{k}"][split] = evaluate(f, combine(split, cuts[k], k)[0], classes)
        p_md, use = combine(split, best_c, best_fb)
        for k in ["fullmodel", "full", "gt"]:
            res[k][split] = evaluate(f, probs[split][k], classes)
        top3 = p_md.argsort(1)[:, ::-1][:, :3]
        pred_rows.append(pd.DataFrame({
            "split": split, "image_id": f.image_id, "label": f.label,
            "pred": [classes[i] for i in top3[:, 0]], "p_pred": p_md.max(1).round(4),
            "pred2": [classes[i] for i in top3[:, 1]], "pred3": [classes[i] for i in top3[:, 2]],
            "cropped": use.astype(int), "md_conf": f.md_conf.round(3),
            "is_ir": f.is_ir, "location": f.location, "seq_id": f.seq_id}))

    labels = {"fullmodel": "Full-frame model (current app)", "full": "Crop model on full frames",
              "md_a": f"MD box, {FB_NAME['a']} (cutoff {cuts['a']})",
              "md_b": f"MD box, {FB_NAME['b']} (cutoff {cuts['b']})", "gt": "Crop model, human box (upper bound)"}
    print("\nMacro-F1 by input (* = chosen pipeline):")
    side = pd.DataFrame({SPLIT_NAMES[s]: {labels[k] + (" *" if k == f"md_{best_fb}" else ""): round(res[k][s]["macro_f1"], 3)
                                          for k in labels} for s in EVAL_SPLITS})
    print(side.to_string())
    res["md"] = res[f"md_{best_fb}"]

    sfx = "_smoke" if args.smoke else ""
    pd.concat(pred_rows).to_csv(os.path.join("results", f"{run}{sfx}_predictions.csv"), index=False)
    plot_confusion(res["md"]["trans_test"]["cm"], classes, f"{run}: {SPLIT_NAMES['trans_test']}",
                   os.path.join("figures", f"cm_{run}{sfx}_trans_test.png"))

    side_md = side.reset_index().rename(columns={"index": "Pipeline"})
    L = [f"# Two-stage pipeline: MegaDetector v5a → crop classifier{' (SMOKE TEST)' if args.smoke else ''}", "",
         f"- Classifier: `{args.checkpoint}` ({ck['arch']}, trained on human-box crops; not retrained)",
         "- Detector: LILA's precomputed MegaDetector v5a results; highest-confidence *animal* box per image, "
         "padded 15%, same cropping code as training",
         f"- Below the cutoff (or no animal found): full frame. Fallback and cutoff chosen together on "
         f"{SPLIT_NAMES[sel]} only: **{FB_NAME[best_fb]}, cutoff {best_c}** (rows marked *)",
         "- Fallback (b) uses the saved top-1 predictions of `efficientnet_b0_weighted_full`, so its burst-level "
         "scores average hard labels rather than probabilities",
         "- **Caveat:** MegaDetector's training data included Caltech Camera Traps, so these boxes may be better "
         "than on truly new photos; the scores below are likely optimistic.", "",
         "## Macro-F1 by input", "", df_to_md(side_md), "",
         f"## Fallback and cutoff choice ({SPLIT_NAMES[sel]} macro-F1)", "", df_to_md(cut_tab), "",
         "## MegaDetector boxes vs. human boxes", "",
         "IoU = overlap between the two boxes (1 = identical). Similar agreement on training and test splits is "
         "consistent with the detector having seen these images, though it does not prove it.", "",
         df_to_md(agree), "",
         results_table(res["md"], f"Full results, chosen pipeline ({FB_NAME[best_fb]}, cutoff {best_c})"), "",
         "## Per-class results, unseen-location test (MegaDetector boxes)", "",
         df_to_md(res["md"]["trans_test"]["per_class"]), ""]
    rep = "detector_eval" + ("" if run == "efficientnet_b0_weighted_bbox_mdv5a" else f"_{run}") + sfx + ".md"
    with open(os.path.join("reports", rep), "w") as fh:
        fh.write("\n".join(L))

    if args.smoke:
        print(f"\nSmoke test finished. Outputs: reports/detector_eval_smoke.md (not added to model_comparison.md)")
        return
    comp = os.path.join("reports", "model_comparison.md")
    name = f"{run} (fallback {best_fb}, cutoff {best_c})"
    keep = [ln for ln in open(comp) if not ln.startswith(f"| {run}")] if os.path.exists(comp) else []
    c, t = res["md"]["cis_test"], res["md"]["trans_test"]
    keep.append(f"| {name} | {c['macro_f1']:.3f} ({c['macro_f1_ci'][0]:.3f}–{c['macro_f1_ci'][1]:.3f}) | "
                f"{t['macro_f1']:.3f} ({t['macro_f1_ci'][0]:.3f}–{t['macro_f1_ci'][1]:.3f}) | {t['seq_macro_f1']:.3f} | "
                f"{t['cat_recall']:.3f} | {t['bobcat_recall']:.3f} | {t['cat_as_bobcat']:.1%} | {t['bobcat_as_cat']:.1%} | — |\n")
    open(comp, "w").writelines(keep)
    print(f"\nWrote reports/{rep}, data/md_boxes.csv, results/{run}_predictions.csv, "
          f"figures/cm_{run}_trans_test.png; added a row to reports/model_comparison.md")


if __name__ == "__main__":
    main()
