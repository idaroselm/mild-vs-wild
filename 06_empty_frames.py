"""
Phase 5c: choose the app's detection cutoff with data on both sides.

CCT-20 (our benchmark) contains no empty frames, so 05_detector_eval.py could only reward "always crop".
The full Caltech Camera Traps release labels about 70% of its images as empty, and LILA's MegaDetector v5a
results already cover all of them. For each cutoff this script measures:
  - false alarms:  share of truly empty frames where MegaDetector reports an animal at or above the cutoff
  - animals found: share of our 12-class animal images (cars excluded) with an animal at or above the cutoff
  - unseen-location val macro-F1 of the pipeline with the full-frame-model fallback (from detector_eval.md)
No model is run and no test-set number is used.

CAVEAT: MegaDetector was trained partly on Caltech Camera Traps, so both rates are likely better than on
new cameras.

Download first (Mac Terminal, from this folder; the zip unpacks to caltech_images_20210113.json):
  cd data/raw
  curl -L -O https://storage.googleapis.com/public-datasets-lila/caltechcameratraps/labels/caltech_camera_traps.json.zip
  unzip caltech_camera_traps.json.zip
  cd ../..

Run:  python 06_empty_frames.py      (under a minute)

Writes reports/empty_frames.md and figures/cutoff_tradeoff.png
"""
import glob
import json
import os
import re

import numpy as np
import pandas as pd



def df_to_md(frame):
    """Markdown table (same as common.df_to_md; copied so this script needs no torch)."""
    cols = list(frame.columns)
    L = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, row in frame.iterrows():
        L.append("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in row) + " |")
    return "\n".join(L)

CUTOFFS = [0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
SERIES = {"false": "#eb6834", "found": "#2a78d6"}  # validated categorical slots 2 and 1


def stem(f):
    return os.path.splitext(os.path.basename(str(f)))[0]


def first(pattern, hint):
    hits = sorted(glob.glob(pattern))
    if not hits:
        raise SystemExit(f"Not found: {pattern}\n{hint}")
    return hits[0]


def main():
    os.makedirs("reports", exist_ok=True)
    os.makedirs("figures", exist_ok=True)

    # ---- full CCT labels: which frames are empty
    meta_path = first(os.path.join("data", "raw", "caltech_*.json"),
                      "Download and unzip the full CCT labels first (see the top of this script).")
    print(f"Reading {meta_path} ...")
    meta = json.load(open(meta_path))
    cats = {c["id"]: c["name"].lower() for c in meta["categories"]}
    empty_ids = {k for k, v in cats.items() if v == "empty"}
    if not empty_ids:
        raise SystemExit(f"No 'empty' category found. Categories: {sorted(cats.values())}")
    per_img = {}
    for a in meta["annotations"]:
        per_img.setdefault(a["image_id"], set()).add(a["category_id"])
    imgs = pd.DataFrame(meta["images"])
    imgs["cats"] = imgs.id.map(per_img)
    imgs = imgs[imgs.cats.notna()]
    imgs["is_empty"] = imgs.cats.map(lambda s: s <= empty_ids)
    imgs["stem"] = imgs.file_name.map(stem)
    print(f"  {len(imgs):,} labeled images; {imgs.is_empty.mean():.1%} empty")

    # ---- MegaDetector: top animal confidence per image (0 if none)
    md_path = first(os.path.join("data", "raw", "*caltech*mdv5a*.json"), "MegaDetector results missing.")
    print(f"Reading {md_path} ...")
    md = json.load(open(md_path))
    animal = {k for k, v in md["detection_categories"].items() if v.lower() == "animal"}
    conf = {}
    for im in md["images"]:
        if im.get("failure") or im.get("detections") is None:
            continue
        conf[stem(im["file"])] = max([d["conf"] for d in im["detections"] if str(d["category"]) in animal],
                                     default=0.0)
    imgs = imgs[imgs.stem.isin(conf)].copy()
    imgs["md_conf"] = imgs.stem.map(conf)
    print(f"  matched {len(imgs):,} labeled images to MegaDetector results")

    man = pd.read_csv(os.path.join("data", "manifest.csv"))
    overlap = imgs.is_empty & imgs.stem.isin(man.file_name.map(stem))
    if overlap.any():
        print(f"  note: {int(overlap.sum())} empty frames are also in our manifest (unexpected)")
    train_cams = set(man[man.split == "train"].location.astype(str))
    empty = imgs[imgs.is_empty].copy()
    empty["cams"] = np.where(empty.location.astype(str).isin(train_cams), "our training cameras", "other cameras")

    # ---- our animal images (from 05_detector_eval.py)
    boxes = pd.read_csv(os.path.join("data", "md_boxes.csv")).merge(man[["image_id", "label"]], on="image_id")
    animals = boxes[boxes.label != "car"]

    # ---- validation macro-F1 per cutoff (fallback b), parsed from detector_eval.md
    val = {}
    rep = os.path.join("reports", "detector_eval.md")
    if os.path.exists(rep):
        for line in open(rep):
            m = re.match(r"\|\s*([\d.]+)\s*\|\s*[\d.]+%\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|", line)
            if m:
                val[round(float(m.group(1)), 3)] = float(m.group(3))

    rows = []
    for c in CUTOFFS:
        rows.append({
            "cutoff": c,
            "empty frames flagged as animal": (empty.md_conf >= c).mean(),
            "false alarms, our training cameras": (empty[empty.cams == "our training cameras"].md_conf >= c).mean(),
            "false alarms, other cameras": (empty[empty.cams == "other cameras"].md_conf >= c).mean(),
            "our animal images found": (animals.md_conf >= c).mean(),
            "animals found, unseen-location test": (animals[animals.split == "trans_test"].md_conf >= c).mean(),
            "unseen-location val macro-F1 (fallback b)": val.get(round(c, 3), np.nan),
        })
    tab = pd.DataFrame(rows)
    show = tab.copy()
    for col in show.columns[1:6]:
        show[col] = show[col].map(lambda v: f"{v:.1%}")
    show[show.columns[6]] = show[show.columns[6]].map(lambda v: "—" if np.isnan(v) else f"{v:.3f}")
    print("\n" + show.to_string(index=False))

    per_class = pd.DataFrame({f"found at {c}": animals.groupby("label").md_conf.apply(lambda s: (s >= c).mean())
                              for c in [0.05, 0.2, 0.5]})
    per_class = per_class.sort_values("found at 0.2").reset_index()
    for col in per_class.columns[1:]:
        per_class[col] = per_class[col].map(lambda v: f"{v:.1%}")

    # ---- figure: one axis, both series are percentages of images
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(tab.cutoff, tab["our animal images found"] * 100, color=SERIES["found"], lw=2, marker="o", ms=5,
            label="Animal images: animal found")
    ax.plot(tab.cutoff, tab["empty frames flagged as animal"] * 100, color=SERIES["false"], lw=2, marker="s", ms=5,
            label="Empty frames: false alarm")
    for key, col, dy in [("found", "our animal images found", 8), ("false", "empty frames flagged as animal", 8)]:
        y = tab.loc[tab.cutoff == 0.2, col].iloc[0] * 100
        ax.annotate(f"{y:.0f}%", (0.2, y), textcoords="offset points", xytext=(6, dy), fontsize=9, color="#3d3d3a")
    ax.axvline(0.2, color="#8a8a85", lw=1, ls="--")
    ax.text(0.205, 50, "MegaDetector's\ntypical cutoff", fontsize=8, color="#5f5f5a", va="center")
    ax.set_xlabel("Detection cutoff (MegaDetector animal confidence)")
    ax.set_ylabel("% of images")
    ax.set_ylim(0, 105)
    ax.grid(axis="y", color="#e6e6e2", lw=0.8)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc="center right")
    ax.set_title("Choosing the app's detection cutoff", loc="left", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join("figures", "cutoff_tradeoff.png"), dpi=150)
    plt.close(fig)

    L = ["# Choosing the app's detection cutoff: empty frames vs. animals found", "",
         f"- Empty frames: {len(empty):,} images labeled empty in the full Caltech Camera Traps release "
         f"({(empty.cams == 'our training cameras').sum():,} from our training cameras)",
         f"- Animal images: {len(animals):,} images from our 12 classes, cars excluded",
         "- Confidence = MegaDetector v5a's highest *animal* score in the image (LILA's precomputed results)",
         "- **Caveat:** MegaDetector was trained partly on Caltech Camera Traps, so both rates are likely better "
         "than on new cameras.", "",
         "## Trade-off by cutoff", "", df_to_md(show), "",
         "![Cutoff trade-off](../figures/cutoff_tradeoff.png)", "",
         "## Animals found by class (all splits)", "", df_to_md(per_class), ""]
    with open(os.path.join("reports", "empty_frames.md"), "w") as fh:
        fh.write("\n".join(L))
    print("\nWrote reports/empty_frames.md and figures/cutoff_tradeoff.png")


if __name__ == "__main__":
    main()
