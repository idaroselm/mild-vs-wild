"""
Phase 1: build the image manifest and pre-resized images for CCT-20.

What it does
  1. Reads the five official CCT-20 annotation files (train, cis_val, trans_val, cis_test, trans_test).
  2. Gives each image one label (images whose boxes disagree on the species are set aside and counted).
  3. Drops classes with fewer than 50 training images (fox, badger, deer) from every split.
  4. Resizes every kept image once so its shorter side is 256 px  ->  data/images_256/
  5. Flags infrared (grayscale) frames: color channels that are nearly identical.
  6. Writes:
       data/manifest.csv        one row per image: split, label, camera, burst, day/IR, box, paths
       data/classes.json        class name -> index (alphabetical, fixed for the whole project)
       data/class_weights.json  inverse-frequency weights from the training split
       reports/data_summary.md  counts you can paste into the report

Run (from the project folder, after downloading and extracting the data into data/raw/):
  python 01_prepare_data.py                 # full run, ~5-15 min on an M4
  python 01_prepare_data.py --limit 500     # quick smoke test on 500 images per split

Safe to re-run: images already resized are skipped.
"""
import argparse
import csv
import glob
import json
import os
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image

SPLITS = ["train", "cis_val", "trans_val", "cis_test", "trans_test"]
SPLIT_NAMES = {"train": "Train", "cis_val": "Seen-location val", "trans_val": "Unseen-location val",
               "cis_test": "Seen-location test", "trans_test": "Unseen-location test"}
IR_THRESHOLD = 2.0  # mean absolute difference between color channels, in 0-255 units


def find_annotation_files(raw_dir):
    found = {}
    for path in glob.glob(os.path.join(raw_dir, "**", "*.json"), recursive=True):
        base = os.path.basename(path)
        if base.startswith("._"):
            continue
        stem = base.replace("_annotations.json", "").replace(".json", "")
        if stem in SPLITS:
            found[stem] = path
    missing = [s for s in SPLITS if s not in found]
    if missing:
        raise SystemExit(f"Could not find annotation files for {missing} under {raw_dir}. "
                         "Did you extract eccv_18_annotations.tar.gz into data/raw/?")
    return found


def index_images(raw_dir, skip_dir):
    """Map every .jpg file name under raw_dir to its full path."""
    index = {}
    for root, _, files in os.walk(raw_dir):
        if os.path.abspath(root).startswith(os.path.abspath(skip_dir)):
            continue
        for f in files:
            if f.lower().endswith((".jpg", ".jpeg")) and not f.startswith("._"):
                index.setdefault(f, os.path.join(root, f))
    return index


def load_split(path):
    with open(path) as fh:
        d = json.load(fh)
    cats = {c["id"]: c["name"].lower() for c in d["categories"]}
    images = {im["id"]: im for im in d["images"]}
    per_image = defaultdict(list)
    for a in d["annotations"]:
        per_image[a["image_id"]].append(a)
    return cats, images, per_image


def resize_one(args):
    src, dst, size = args
    try:
        with Image.open(src) as im:
            raw_w, raw_h = im.size
            if not os.path.exists(dst):
                im.draft("RGB", (size * 2, size * 2))  # fast JPEG decode at reduced scale
                im = im.convert("RGB")
                w, h = im.size
                scale = size / min(w, h)
                im = im.resize((max(size, round(w * scale)), max(size, round(h * scale))), Image.BICUBIC)
                im.save(dst, quality=90)
        with Image.open(dst) as small:
            arr = np.asarray(small.convert("RGB").resize((64, 64)), dtype=np.int16)
        chan_diff = float((np.abs(arr[..., 0] - arr[..., 1]).mean() + np.abs(arr[..., 1] - arr[..., 2]).mean()) / 2)
        return dst, True, raw_w, raw_h, int(chan_diff < IR_THRESHOLD), round(chan_diff, 2), ""
    except Exception as e:  # noqa: BLE001
        return dst, False, 0, 0, 0, 0.0, str(e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw", help="folder with the extracted CCT-20 images and annotations")
    ap.add_argument("--out", default="data", help="where manifest and resized images go")
    ap.add_argument("--size", type=int, default=256, help="shorter side after resizing")
    ap.add_argument("--min-train", type=int, default=50, help="drop classes with fewer training images")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--limit", type=int, default=0, help="only this many images per split (smoke test)")
    args = ap.parse_args()

    img_out = os.path.join(args.out, f"images_{args.size}")
    os.makedirs(img_out, exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    ann_files = find_annotation_files(args.raw)
    print("Indexing image files ...")
    file_index = index_images(args.raw, img_out)
    print(f"  found {len(file_index):,} jpg files")

    rows, conflicts, missing_files = [], Counter(), Counter()
    for split in SPLITS:
        cats, images, per_image = load_split(ann_files[split])
        ids = sorted(per_image)
        if args.limit:
            ids = ids[: args.limit]
        for image_id in ids:
            anns = per_image[image_id]
            labels = {cats[a["category_id"]] for a in anns}
            if len(labels) != 1:
                conflicts[split] += 1
                continue
            im = images[image_id]
            fname = os.path.basename(im["file_name"])
            if fname not in file_index:
                missing_files[split] += 1
                continue
            boxes = [a["bbox"] for a in anns if a.get("bbox")]
            box = max(boxes, key=lambda b: b[2] * b[3]) if boxes else ["", "", "", ""]
            rows.append({
                "split": split, "image_id": image_id, "file_name": fname, "label": labels.pop(),
                "location": im.get("location", ""), "seq_id": im.get("seq_id", ""),
                "seq_num_frames": im.get("seq_num_frames", ""), "frame_num": im.get("frame_num", ""),
                "date_captured": im.get("date_captured", ""),
                "ann_width": im.get("width", ""), "ann_height": im.get("height", ""),
                "bbox_x": box[0], "bbox_y": box[1], "bbox_w": box[2], "bbox_h": box[3],
                "src_path": file_index[fname],
            })

    train_counts = Counter(r["label"] for r in rows if r["split"] == "train")
    keep = sorted(c for c, n in train_counts.items() if n >= args.min_train)
    dropped = {c: n for c, n in train_counts.items() if n < args.min_train}
    dropped_rows = Counter(r["split"] for r in rows if r["label"] not in keep)
    rows = [r for r in rows if r["label"] in keep]
    print(f"Keeping {len(keep)} classes; dropping {dropped} (train counts)")

    print(f"Resizing {len(rows):,} images to shorter side {args.size}px with {args.workers} workers ...")
    jobs = [(r["src_path"], os.path.join(img_out, r["file_name"]), args.size) for r in rows]
    results = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, res in enumerate(pool.map(resize_one, jobs, chunksize=64), 1):
            results[res[0]] = res
            if i % 2000 == 0 or i == len(jobs):
                print(f"  {i:,}/{len(jobs):,}")

    final, failed = [], Counter()
    for r, job in zip(rows, jobs):
        dst, ok, raw_w, raw_h, is_ir, diff, err = results[job[1]]
        if not ok:
            failed[r["split"]] += 1
            continue
        r.update({"path_256": os.path.relpath(dst, args.out), "raw_width": raw_w, "raw_height": raw_h,
                  "is_ir": is_ir, "chan_diff": diff})
        r.pop("src_path")
        final.append(r)

    cols = ["split", "image_id", "file_name", "path_256", "label", "location", "seq_id", "seq_num_frames",
            "frame_num", "date_captured", "is_ir", "chan_diff", "raw_width", "raw_height",
            "ann_width", "ann_height", "bbox_x", "bbox_y", "bbox_w", "bbox_h"]
    with open(os.path.join(args.out, "manifest.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(final)

    classes = {c: i for i, c in enumerate(keep)}
    with open(os.path.join(args.out, "classes.json"), "w") as fh:
        json.dump(classes, fh, indent=2)
    tr = Counter(r["label"] for r in final if r["split"] == "train")
    n, k = sum(tr.values()), len(keep)
    weights = {c: round(n / (k * tr[c]), 4) for c in keep}
    with open(os.path.join(args.out, "class_weights.json"), "w") as fh:
        json.dump(weights, fh, indent=2)

    write_summary(final, keep, dropped, dropped_rows, conflicts, missing_files, failed, weights, args)
    print(f"\nDone: {len(final):,} images in data/manifest.csv; summary in reports/data_summary.md")


def write_summary(rows, keep, dropped, dropped_rows, conflicts, missing_files, failed, weights, args):
    by = defaultdict(lambda: defaultdict(lambda: {"n": 0, "seq": set(), "loc": set(), "ir": 0}))
    for r in rows:
        cell = by[r["split"]][r["label"]]
        cell["n"] += 1
        cell["seq"].add(r["seq_id"])
        cell["loc"].add(r["location"])
        cell["ir"] += int(r["is_ir"])
    L = ["# CCT-20 data summary", "",
         f"Generated by `01_prepare_data.py`{' (SMOKE TEST: --limit ' + str(args.limit) + ')' if args.limit else ''}.", "",
         "## Images per class and split", "",
         "| Class | " + " | ".join(SPLIT_NAMES[s] for s in SPLITS) + " |",
         "|---|" + "---:|" * len(SPLITS)]
    for c in sorted(keep, key=lambda c: -by["train"][c]["n"]):
        L.append(f"| {c} | " + " | ".join(f"{by[s][c]['n']:,}" for s in SPLITS) + " |")
    L.append("| **Total** | " + " | ".join(f"**{sum(v['n'] for v in by[s].values()):,}**" for s in SPLITS) + " |")
    L += ["", "## Cat and bobcat: images / sequences / cameras", "",
          "| Split | Cat | Bobcat |", "|---|---|---|"]
    for s in SPLITS:
        cells = []
        for c in ("cat", "bobcat"):
            v = by[s][c]
            cells.append(f"{v['n']:,} / {len(v['seq']):,} / {len(v['loc'])}")
        L.append(f"| {SPLIT_NAMES[s]} | {cells[0]} | {cells[1]} |")
    L += ["", "## Infrared (grayscale) share by split", "", "| Split | Images | Infrared | Share |", "|---|---:|---:|---:|"]
    for s in SPLITS:
        n = sum(v["n"] for v in by[s].values())
        ir = sum(v["ir"] for v in by[s].values())
        L.append(f"| {SPLIT_NAMES[s]} | {n:,} | {ir:,} | {ir / max(n, 1):.0%} |")
    L += ["", "## Class weights (training split, inverse frequency)", "", "| Class | Weight |", "|---|---:|"]
    L += [f"| {c} | {w} |" for c, w in sorted(weights.items(), key=lambda kv: -kv[1])]
    L += ["", "## Housekeeping", "",
          f"- Dropped classes (fewer than {args.min_train} training images): "
          + ", ".join(f"{c} ({n})" for c, n in sorted(dropped.items())),
          f"- Rows removed with dropped classes, by split: {dict(dropped_rows)}",
          f"- Images skipped because their boxes disagreed on species: {dict(conflicts)}",
          f"- Annotated images with no file found: {dict(missing_files)}",
          f"- Images that failed to resize: {dict(failed)}",
          f"- Infrared rule: mean channel difference < {IR_THRESHOLD} (0-255 scale) on a 64x64 thumbnail. "
          "Spot-check a few flagged images before relying on it."]
    with open("reports/data_summary.md", "w") as fh:
        fh.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
