"""
Shared pieces for every model script: data loading, transforms, device, and evaluation metrics.
Keeping these in one place means the baseline and both fine-tuned models are scored identically.
"""
import json
import os
import random

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from torch.utils.data import Dataset
from torchvision import transforms

DATA = "data"
SPLITS = ["train", "cis_val", "trans_val", "cis_test", "trans_test"]
SPLIT_NAMES = {"train": "Train", "cis_val": "Seen-location val", "trans_val": "Unseen-location val",
               "cis_test": "Seen-location test", "trans_test": "Unseen-location test"}
IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_manifest():
    df = pd.read_csv(os.path.join(DATA, "manifest.csv"))
    classes = json.load(open(os.path.join(DATA, "classes.json")))
    df["y"] = df.label.map(classes)
    return df, list(classes)


def eval_transform(size=224):
    """Deterministic: images are already 256 px on the shorter side, so center-crop to 224."""
    return transforms.Compose([transforms.CenterCrop(size), transforms.ToTensor(),
                               transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


def train_transform(size=224, p_gray=0.2):
    """Random crop/flip/color jitter, plus random grayscale so color vs. infrared is less of a shortcut."""
    return transforms.Compose([transforms.RandomResizedCrop(size, scale=(0.5, 1.0)),
                               transforms.RandomHorizontalFlip(),
                               transforms.ColorJitter(0.2, 0.2, 0.1),
                               transforms.RandomGrayscale(p=p_gray),
                               transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


class CCTDataset(Dataset):
    """
    crop="full": the whole frame (already 256 px on the shorter side).
    crop="bbox": a square crop around the annotated animal box, padded by `pad` on each side, resized so its
                 shorter side is 256 px. Frames without a box fall back to the full frame.
                 Note: this uses ground-truth boxes, so at test time it is an upper bound ("oracle" localization).
    scale_aug:   training only. With probability 0.5, shrink the cut-out crop to a random shorter side between
                 32 px and its own size before enlarging it to 256 px, so animal size and sharpness stop being a
                 species cue (close-up crops in training were mostly coyotes, dogs and raccoons).
    max_side:    evaluation option. Crops whose shorter side exceeds this are shrunk to it first, so close-up
                 animals look like typical training crops (median about 80 px).
    """

    def __init__(self, frame, transform, crop="full", pad=0.15, size=256, scale_aug=False, max_side=None):
        self.paths = [os.path.join(DATA, p) for p in frame.path_256]
        self.y = frame.y.to_numpy()
        self.transform = transform
        self.crop, self.pad, self.size = crop, pad, size
        self.scale_aug, self.max_side = scale_aug, max_side
        if crop == "bbox":
            cols = ["bbox_x", "bbox_y", "bbox_w", "bbox_h", "ann_width"]
            self.boxes = frame[cols].apply(pd.to_numeric, errors="coerce").to_numpy()

    def __len__(self):
        return len(self.paths)

    def _bbox_crop(self, im, i):
        x, y, w, h, ann_w = self.boxes[i]
        if not np.isfinite([x, y, w, h, ann_w]).all() or w <= 0 or h <= 0:
            return im
        s = im.width / ann_w  # box coordinates are in original-image pixels
        cx, cy = (x + w / 2) * s, (y + h / 2) * s
        side = max(w, h) * s * (1 + 2 * self.pad)
        side = max(side, 32)
        l, t = max(0, cx - side / 2), max(0, cy - side / 2)
        r, b = min(im.width, cx + side / 2), min(im.height, cy + side / 2)
        im = im.crop((int(l), int(t), int(r), int(b)))
        im = shrink_crop(im, self.max_side, self.scale_aug)
        scale = self.size / min(im.size)
        return im.resize((max(self.size, round(im.width * scale)), max(self.size, round(im.height * scale))),
                         Image.BICUBIC)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            im = im.convert("RGB")
            if self.crop == "bbox":
                im = self._bbox_crop(im, i)
            x = self.transform(im)
        return x, int(self.y[i])


def shrink_crop(im, max_side=None, scale_aug=False):
    """Shared by training, evaluation and the app: optional size cap and random down-scaling of a crop."""
    short = min(im.size)
    target = short
    if max_side and short > max_side:
        target = max_side
    if scale_aug and short > 32 and random.random() < 0.5:
        target = min(target, random.uniform(32, short))
    if target < short:
        f = target / short
        im = im.resize((max(1, round(im.width * f)), max(1, round(im.height * f))), Image.BICUBIC)
    return im


# ---------------------------------------------------------------- metrics

def _macro_f1_from_cm(cm):
    tp = np.diag(cm).astype(float)
    prec = np.divide(tp, cm.sum(0), out=np.zeros_like(tp), where=cm.sum(0) > 0)
    rec = np.divide(tp, cm.sum(1), out=np.zeros_like(tp), where=cm.sum(1) > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(tp), where=(prec + rec) > 0)
    present = cm.sum(1) > 0  # only classes that appear in this split
    return f1[present].mean()


def bootstrap_macro_f1(y, p, groups, k, n_boot=500, seed=0):
    """95% CI for macro-F1, resampling whole camera bursts (frames in a burst are not independent)."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(groups, return_inverse=True)
    cms = np.zeros((len(uniq), k, k), dtype=np.int64)
    np.add.at(cms, (inv, y, p), 1)
    stats = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        stats.append(_macro_f1_from_cm(cms[pick].sum(0)))
    return np.percentile(stats, [2.5, 97.5])


def evaluate(frame, probs, classes, n_boot=500):
    """frame: manifest rows for one split (same order as probs). probs: (N, K) class probabilities."""
    k = len(classes)
    y = frame.y.to_numpy()
    p = probs.argmax(1)
    labels = list(range(k))
    present = sorted(set(y))
    out = {
        "n": len(y),
        "accuracy": accuracy_score(y, p),
        "macro_f1": f1_score(y, p, labels=present, average="macro", zero_division=0),
        "cm": confusion_matrix(y, p, labels=labels),
    }
    out["macro_f1_ci"] = bootstrap_macro_f1(y, p, frame.seq_id.astype(str).to_numpy(), k, n_boot)
    pr, rc, f1, sup = precision_recall_fscore_support(y, p, labels=labels, zero_division=0)
    out["per_class"] = pd.DataFrame({"class": classes, "precision": pr, "recall": rc, "f1": f1, "support": sup})

    ci, bi = classes.index("cat"), classes.index("bobcat")
    cats, bobs = y == ci, y == bi
    out["cat_as_bobcat"] = (p[cats] == bi).mean() if cats.any() else np.nan
    out["bobcat_as_cat"] = (p[bobs] == ci).mean() if bobs.any() else np.nan
    out["cat_recall"] = (p[cats] == ci).mean() if cats.any() else np.nan
    out["bobcat_recall"] = (p[bobs] == bi).mean() if bobs.any() else np.nan

    for name, mask in [("day", frame.is_ir.to_numpy() == 0), ("ir", frame.is_ir.to_numpy() == 1)]:
        if mask.any():
            yy, pp = y[mask], p[mask]
            out[f"macro_f1_{name}"] = f1_score(yy, pp, labels=sorted(set(yy)), average="macro", zero_division=0)
            out[f"n_{name}"] = int(mask.sum())

    # sequence-level: average probabilities over each burst, compare with the burst's majority label
    seq = pd.DataFrame(probs, columns=range(k))
    seq["seq"] = frame.seq_id.astype(str).to_numpy()
    seq["y"] = y
    mean_p = seq.groupby("seq")[list(range(k))].mean()
    seq_y = seq.groupby("seq").y.agg(lambda s: s.value_counts().idxmax())
    sp = mean_p.to_numpy().argmax(1)
    sy = seq_y.loc[mean_p.index].to_numpy()
    out["seq_accuracy"] = accuracy_score(sy, sp)
    out["seq_macro_f1"] = f1_score(sy, sp, labels=sorted(set(sy)), average="macro", zero_division=0)
    out["n_seq"] = len(sy)
    return out


def results_table(results, model_name):
    """Markdown summary table across splits."""
    L = [f"| Split | N | Accuracy | Macro-F1 (95% CI) | Color F1 | IR (grayscale) F1 | Burst-level F1 | Cat→bobcat | Bobcat→cat |",
         "|---|---:|---:|---|---:|---:|---:|---:|---:|"]
    for split, r in results.items():
        lo, hi = r["macro_f1_ci"]
        L.append(f"| {SPLIT_NAMES[split]} | {r['n']:,} | {r['accuracy']:.3f} | {r['macro_f1']:.3f} ({lo:.3f}–{hi:.3f}) | "
                 f"{r.get('macro_f1_day', float('nan')):.3f} | {r.get('macro_f1_ir', float('nan')):.3f} | "
                 f"{r['seq_macro_f1']:.3f} | {r['cat_as_bobcat']:.1%} | {r['bobcat_as_cat']:.1%} |")
    return f"### {model_name}\n\n" + "\n".join(L) + "\n"


def df_to_md(frame):
    """Markdown table without needing the 'tabulate' package."""
    cols = list(frame.columns)
    L = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, row in frame.iterrows():
        L.append("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in row) + " |")
    return "\n".join(L)


def plot_confusion(cm, classes, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("forest", ["#FFFFFF", "#1F3B2D"])
    norm = cm / np.clip(cm.sum(1, keepdims=True), 1, None)
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    ax.imshow(norm, cmap=cmap, vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)))
    ax.set_yticklabels(classes)
    for i in range(len(classes)):
        for j in range(len(classes)):
            if cm[i].sum() and norm[i, j] >= 0.01:
                ax.text(j, i, f"{norm[i, j]:.0%}".replace("%", ""), ha="center", va="center", fontsize=7,
                        color="white" if norm[i, j] > 0.5 else "#1B1F1C")
    for t in ax.get_xticklabels() + ax.get_yticklabels():
        if t.get_text() in ("cat", "bobcat"):
            t.set_color("#C98A1C")
            t.set_fontweight("bold")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title + "\n(row-normalized, % of true class)", loc="left", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
