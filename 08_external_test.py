"""
Phase 6: external test on the Felidae Conservation Fund camera traps (LILA BC, released March 2026).

Why this set: new cameras (216, San Francisco Bay Area), new photographers, labeled, open license
(CDLA-Permissive 1.0), and released after MegaDetector v5 (2022), so neither our classifiers nor the detector
can have seen it. It is a TEST set only: nothing is tuned on it.
Cite: Granados, McDonald, McPherson & Stoner (2024), Wildlife Biology, e01290.

Three steps, run from the mild_vs_wild folder with the APP's .venv (it has MegaDetector):
  source app/.venv/bin/activate
  python 08_external_test.py prepare      # downloads metadata (~MBs), writes the category map, prints it
  python 08_external_test.py download     # samples photos for our 12 classes and downloads them
  python 08_external_test.py evaluate     # runs the app pipeline (live MegaDetector + classifiers) and scores it

Second external set (added 2026-11-06, for house cats): add --dataset ena24 to all three steps.
ENA24-detection (eastern North America, CDLA-Permissive 1.0; cite Yousif, Kays & He 2019, IEEE TCSVT) has
house cats and bobcats. Our classifiers never saw it, but MegaDetector's training data included it, so its
detection rate there is optimistic.

Sampling (download step): at most one photo per camera burst (bursts = same camera, under 60 s apart, since
this release has no burst ids), spread across cameras, up to --per-class photos
per class (bobcat and cat: --spotlight, default 300). Fixed seed, so the sample is reproducible.
Writes: data/external/<dataset>/ (metadata, category_map.csv, sample.csv, images/),
        reports/external_<dataset>.md, results/external_<dataset>_predictions.csv
"""
import argparse
import json
import os
import re
import sys
import time
import urllib.request
import zipfile

import numpy as np
import pandas as pd

ROOT = os.path.join("data", "external", "felidae")
META_URL = ("https://lilawildlife.blob.core.windows.net/lila-wildlife/felidae-conservation-fund/"
            "felidae_conservation_fund_2020_2025.zip")
IMG_BASE = "https://storage.googleapis.com/public-datasets-lila/felidae-conservation-fund/"
DS = "felidae"
DATASETS = {
    "felidae": dict(
        meta_url=META_URL, img_base=IMG_BASE,
        title="Felidae Conservation Fund camera traps (LILA, released March 2026)",
        detector_note="Never used for training or tuning; MegaDetector v5 (2022) predates the release, so the detector "
                      "has not seen it either",
        source="Felidae Conservation Fund 2020-2025, LILA BC (CDLA-Permissive 1.0); Granados et al. (2024), "
               "Wildlife Biology e01290."),
    "ena24": dict(
        meta_url="https://storage.googleapis.com/public-datasets-lila/ena24/ena24.json",
        img_base="https://storage.googleapis.com/public-datasets-lila/ena24/images/",
        title="ENA24-detection camera traps (eastern North America, LILA)",
        detector_note="Never used for training or tuning our classifiers. MegaDetector's training data included ENA24, "
                      "so the detection rate here is optimistic",
        source="ENA24-detection, LILA BC (CDLA-Permissive 1.0); Yousif, Kays & He (2019), IEEE Transactions on "
               "Circuits and Systems for Video Technology."),
}


def configure(name):
    global DS, ROOT, META_URL, IMG_BASE
    DS = name
    ROOT = os.path.join("data", "external", name)
    META_URL, IMG_BASE = DATASETS[name]["meta_url"], DATASETS[name]["img_base"]
CLASSES = ["bird", "bobcat", "car", "cat", "coyote", "dog", "opossum", "rabbit", "raccoon", "rodent", "skunk", "squirrel"]
SPOTLIGHT = ("cat", "bobcat")

# keyword rules: first match wins; category names are lower-cased. Unmatched = out of scope (not sampled).
RULES = [
    (r"^prey-", ""),  # "prey-bird", "prey-mammal": prey items, not the animal photographed
    (r"\bbobcat\b|\blynx rufus\b", "bobcat"),
    (r"domestic cat|house cat|feral cat|\bfelis catus\b|^cat$", "cat"),
    (r"\bcoyote\b", "coyote"),
    (r"domestic dog|^dog$|\bcanis familiaris\b", "dog"),
    (r"opossum", "opossum"),
    (r"rabbit|jackrabbit|cottontail|\bhare\b", "rabbit"),
    (r"raccoon", "raccoon"),
    (r"skunk", "skunk"),
    (r"squirrel", "squirrel"),  # chipmunks left out: not a CCT-20 class
    (r"\brat\b|\bmouse\b|\bmice\b|woodrat|vole|rodent|gopher|kangaroo rat", "rodent"),
    (r"\bvehicle\b|\bcar\b|truck", "car"),
    (r"\bbird\b|quail|turkey|jay|sparrow|towhee|thrush|robin|owl|hawk|crow|raven|dove|pigeon|wren|heron|egret|"
     r"duck|goose|woodpecker|flicker|junco|vulture|roadrunner|thrasher|nightjar|egret|bluebird|blue bird", "bird"),
]


def get(url, dst):
    tmp = dst + ".part"
    req = urllib.request.Request(url, headers={"User-Agent": "mild-vs-wild-course-project"})
    with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as fh:
        fh.write(r.read())
    os.replace(tmp, dst)


def load_meta():
    js = [os.path.join(ROOT, f) for f in os.listdir(ROOT) if f.endswith(".json")]
    if not js:
        raise SystemExit("Metadata not found: run `python 08_external_test.py prepare` first.")
    return json.load(open(js[0]))


def prepare(args):
    os.makedirs(ROOT, exist_ok=True)
    if META_URL.endswith(".zip"):
        z = os.path.join(ROOT, "metadata.zip")
        if not os.path.exists(z):
            print(f"Downloading metadata from {META_URL} ...")
            get(META_URL, z)
        with zipfile.ZipFile(z) as zf:
            zf.extractall(ROOT)
    else:
        j = os.path.join(ROOT, os.path.basename(META_URL))
        if not os.path.exists(j):
            print(f"Downloading metadata from {META_URL} ...")
            get(META_URL, j)
    meta = load_meta()
    cats = {c["id"]: c["name"] for c in meta["categories"]}
    counts = pd.Series([a["category_id"] for a in meta["annotations"]]).value_counts()
    rows = []
    for cid, name in cats.items():
        ours = next((c for pat, c in RULES if re.search(pat, name.lower())), "")
        rows.append({"category_id": cid, "name": name, "images": int(counts.get(cid, 0)), "our_class": ours})
    cmap = pd.DataFrame(rows).sort_values("images", ascending=False)
    cmap.to_csv(os.path.join(ROOT, "category_map.csv"), index=False)
    print(f"{len(meta['images']):,} images, {len(cats)} categories. Map written to {ROOT}/category_map.csv")
    print(cmap.to_string(index=False))
    print("\nCheck the our_class column (edit the CSV if a name is mapped wrongly), then run: download")


def download(args):
    meta = load_meta()
    cmap = pd.read_csv(os.path.join(ROOT, "category_map.csv")).fillna({"our_class": ""})
    to_ours = {r.category_id: r.our_class for r in cmap.itertuples() if r.our_class in CLASSES}
    per_img = {}
    for a in meta["annotations"]:
        per_img.setdefault(a["image_id"], set()).add(a["category_id"])
    imgs = pd.DataFrame(meta["images"])
    imgs["cats"] = imgs.id.map(per_img)
    imgs = imgs[imgs.cats.notna()]
    # one label per image: all annotations must map to the same one of our classes
    imgs["label"] = imgs.cats.map(lambda s: next(iter({to_ours.get(c, "") for c in s})) if len({to_ours.get(c, "") for c in s}) == 1 else "")
    imgs = imgs[imgs.label.isin(CLASSES)].copy()
    imgs["location"] = imgs["location"].astype(str) if "location" in imgs else "unknown"
    if "seq_id" not in imgs and "datetime" not in imgs:
        imgs["seq_id"] = imgs["id"].astype(str)  # no burst or time information: each photo stands alone
        print("  note: no burst ids or timestamps in this release, so near-duplicate frames cannot be removed")
    elif "seq_id" not in imgs:
        # no burst ids in this release: photos from the same camera less than 60 s apart count as one burst
        imgs["_t"] = pd.to_datetime(imgs["datetime"], errors="coerce", utc=True)
        imgs = imgs.sort_values(["location", "_t"])
        new = imgs.location.ne(imgs.location.shift()) | (imgs._t.diff().dt.total_seconds().fillna(1e9) > 60)
        imgs["seq_id"] = imgs.location + "_" + new.cumsum().astype(str)
    seq, loc = "seq_id", "location"
    rng = np.random.default_rng(5660)
    picks = []
    for lab, g in imgs.groupby("label"):
        g = g.sample(frac=1, random_state=int(rng.integers(1e9))).drop_duplicates(seq)  # one photo per burst
        cap = args.spotlight if lab in SPOTLIGHT else args.per_class
        # round-robin across cameras so no single camera dominates
        g = g.assign(_r=g.groupby(loc).cumcount()).sort_values(["_r"]).head(cap)
        picks.append(g)
    sample = pd.concat(picks)[["id", "file_name", "label", "location", "seq_id"]]
    os.makedirs(os.path.join(ROOT, "images"), exist_ok=True)
    sample["local"] = sample.file_name.map(lambda f: os.path.join(ROOT, "images", f.replace("/", "__")))
    sample.to_csv(os.path.join(ROOT, "sample.csv"), index=False)
    print("Sample per class:", sample.label.value_counts().to_dict(), f"from {sample.location.nunique()} cameras")
    t0, done, failed = time.time(), 0, 0
    for i, r in enumerate(sample.itertuples(), 1):
        if os.path.exists(r.local):
            done += 1
            continue
        try:
            get(IMG_BASE + r.file_name, r.local)
            done += 1
        except Exception as e:  # noqa: BLE001 - report and continue
            failed += 1
            if failed <= 5:
                print(f"  failed: {r.file_name} ({e})")
        if i % 50 == 0:
            print(f"  {i:,}/{len(sample):,} downloaded ({time.time() - t0:.0f} s)")
    print(f"Done: {done:,} images ready, {failed} failed. Next: evaluate")


def load_any(path, app):
    """A crop model from a training checkpoint (checkpoints/<run>/best.pt) or an app export (app/models/*.pt)."""
    import torch
    import torch.nn as nn
    from torchvision.models import efficientnet_b0, resnet50
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck["arch"] == "resnet50":
        m = resnet50(weights=None)
        m.fc = nn.Linear(m.fc.in_features, len(CLASSES))
    else:
        m = efficientnet_b0(weights=None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, len(CLASSES))
    m.load_state_dict(ck.get("state_dict", ck.get("model")))
    return m.eval().to(app.DEVICE)


def evaluate(args):
    sys.path.insert(0, os.path.abspath("app"))
    import torch
    import app  # loads MegaDetector and the app's two classifiers exactly as deployed
    from PIL import Image, ImageOps

    sample = pd.read_csv(os.path.join(ROOT, "sample.csv"))
    sample = sample[sample.local.map(os.path.exists)].reset_index(drop=True)
    models = {"app crop model (" + torch.load(os.path.join("app", "models", "crop.pt"), weights_only=True)["source_run"] + ")": app.CROP_MODEL}
    for extra in args.also:
        if not os.path.exists(extra):
            print(f"  skipping {extra} (not found)")
            continue
        models[os.path.basename(os.path.dirname(os.path.abspath(extra)))] = load_any(extra, app)
    rows, unreadable = [], []
    t0 = time.time()
    for i, r in enumerate(sample.itertuples(), 1):
        try:
            with Image.open(r.local) as im:
                full = ImageOps.exif_transpose(im).convert("RGB")
        except Exception:  # noqa: BLE001 - a few source files are not valid images
            unreadable.append(r.file_name)
            continue
        det = app.DETECTOR.generate_detections_one_image(full, r.id, detection_threshold=0.01)
        animals = sorted([d for d in det.get("detections", []) if str(d["category"]) == "1"], key=lambda d: -d["conf"])
        best = animals[0] if animals else None
        im256 = app.load_256(r.local)
        crop = app.crop_box(im256, best["bbox"]) if best is not None else None
        p_full = app.classify(app.FULL_MODEL, im256)
        row = {"id": r.id, "label": r.label, "location": r.location, "seq_id": r.seq_id,
               "md_conf": round(float(best["conf"]), 3) if best else 0.0,
               "full_frame_model": app.CLASSES[int(p_full.argmax())]}
        for name, m in models.items():
            if best is not None and best["conf"] >= app.CUTOFF:
                p = app.classify(m, crop)
            else:
                p = p_full
            row[name] = app.CLASSES[int(p.argmax())]
            row[name + " p"] = round(float(p.max()), 3)
        rows.append(row)
        if i % 50 == 0:
            print(f"  {i:,}/{len(sample):,} ({(time.time() - t0) / i:.1f} s per photo)")
    res = pd.DataFrame(rows)
    os.makedirs("results", exist_ok=True)
    res.to_csv(os.path.join("results", f"external_{DS}_predictions.csv"), index=False)

    def macro_f1(y, p):
        f = []
        for c in sorted(set(y)):
            tp, fp, fn = ((y == c) & (p == c)).sum(), ((y != c) & (p == c)).sum(), ((y == c) & (p != c)).sum()
            f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
        return float(np.mean(f))

    def ci(y, p, groups, n=500):
        rng = np.random.default_rng(0)
        u = np.unique(groups)
        idx = {g: np.where(groups == g)[0] for g in u}
        stats = [macro_f1(y[s], p[s]) for s in
                 (np.concatenate([idx[g] for g in rng.choice(u, len(u))]) for _ in range(n))]
        return np.percentile(stats, [2.5, 97.5])

    by_camera = res.location.astype(str).nunique() >= 5
    y = res.label.to_numpy()
    g = (res.location if by_camera else res.seq_id).astype(str).to_numpy()
    ci_name = f"macro-F1 (95% CI, {'camera' if by_camera else 'photo'} bootstrap)"
    summary = []
    for name in ["full_frame_model"] + list(models):
        p = res[name].to_numpy()
        lo, hi = ci(y, p, g)
        cats, bobs = y == "cat", y == "bobcat"
        summary.append({"pipeline": "full-frame model only" if name == "full_frame_model" else f"MegaDetector + {name}",
                        ci_name: f"{macro_f1(y, p):.3f} ({lo:.3f}–{hi:.3f})",
                        "accuracy": f"{(y == p).mean():.3f}",
                        "bobcat recall": f"{(p[bobs] == 'bobcat').mean():.3f}" if bobs.any() else "—",
                        "cat recall": f"{(p[cats] == 'cat').mean():.3f}" if cats.any() else "—",
                        "bobcat→cat": f"{(p[bobs] == 'cat').mean():.1%}" if bobs.any() else "—",
                        "cat→bobcat": f"{(p[cats] == 'bobcat').mean():.1%}" if cats.any() else "—"})
    summ = pd.DataFrame(summary)
    main = list(models)[0]
    per = pd.DataFrame({"n": res.label.value_counts(),
                        "animal found (MD ≥ 0.2)": res.groupby("label").md_conf.apply(lambda s: f"{(s >= app.CUTOFF).mean():.1%}"),
                        "recall (app)": res.assign(ok=res[main] == res.label).groupby("label").ok.mean().map(lambda v: f"{v:.3f}")})
    per = per.rename_axis("class").reset_index()

    sys.path.insert(0, os.path.abspath("."))
    from common import df_to_md
    cams = ("camera ids not provided" if set(res.location.astype(str)) == {"unknown"}
            else f"{res.location.nunique()} cameras")
    bursts = ("one photo per burst" if (res.seq_id.astype(str) != res.id.astype(str)).any()
              else "no burst ids or timestamps, so near-duplicate frames are possible")
    L = [f"# External test: {DATASETS[DS]['title']}", "",
         f"- {len(res):,} photos ({len(unreadable)} sampled files skipped as unreadable), {cams}, {bursts}; classes present: "
         + ", ".join(f"{k} {v}" for k, v in res.label.value_counts().items()),
         f"- {DATASETS[DS]['detector_note']}",
         f"- App pipeline exactly as deployed: MegaDetector v5a live, cutoff {app.CUTOFF}, crop model, full-frame fallback",
         f"- MegaDetector found an animal (≥ {app.CUTOFF}) in {(res.md_conf >= app.CUTOFF).mean():.1%} of photos", "",
         "## Results", "", df_to_md(summ), "", "## By class (app pipeline)", "", df_to_md(per), "",
         f"Source: {DATASETS[DS]['source']}", ""]
    os.makedirs("reports", exist_ok=True)
    with open(os.path.join("reports", f"external_{DS}.md"), "w") as fh:
        fh.write("\n".join(L))
    print(summ.to_string(index=False))
    print(f"\nWrote reports/external_{DS}.md and results/external_{DS}_predictions.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["prepare", "download", "evaluate"])
    ap.add_argument("--dataset", choices=list(DATASETS), default="felidae")
    ap.add_argument("--per-class", type=int, default=100)
    ap.add_argument("--spotlight", type=int, default=300, help="photos per class for cat and bobcat")
    ap.add_argument("--also", nargs="*",
                    default=[os.path.join("checkpoints", "efficientnet_b0_weighted_bbox_scaleaug", "best.pt")],
                    help="extra crop models to score alongside the app's (default: Proposed B)")
    a = ap.parse_args()
    configure(a.dataset)
    {"prepare": prepare, "download": download, "evaluate": evaluate}[a.step](a)
