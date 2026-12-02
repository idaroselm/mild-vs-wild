"""
Phase 3: fine-tune an ImageNet-pretrained CNN (Proposed A = ResNet-50, Proposed B = EfficientNet-B0).

Training recipe (same for both architectures)
  Phase 1 ("head"):  replace the 1,000-class ImageNet layer with a new 12-class layer; freeze everything
                     else and train only the new layer for --epochs-head epochs (lr --lr-head).
  Phase 2 ("full"):  unfreeze all layers and train end to end at a lower learning rate (--lr) with a cosine
                     schedule, for up to --epochs epochs, stopping early if seen-location validation
                     macro-F1 has not improved for --patience epochs.
  Loss:              cross-entropy weighted by data/class_weights.json (turn off with --no-weighted).
  Augmentation:      random resized 224 crop, horizontal flip, color jitter, random grayscale (20%).
  Checkpoints:       checkpoints/<run>/last.pt after every epoch (resume with --resume) and best.pt.

After training, the best checkpoint is scored on all five splits with common.evaluate (same metrics as
the baseline) and the run is added to reports/model_comparison.md.

Examples (from the project folder, with .venv active):
  python 04_finetune.py --arch efficientnet_b0 --smoke          # 2-minute end-to-end test on a tiny subset
  python 04_finetune.py --arch efficientnet_b0                  # Proposed B
  python 04_finetune.py --arch resnet50 --batch-size 32         # Proposed A
  python 04_finetune.py --arch efficientnet_b0 --resume         # continue an interrupted run
  python 04_finetune.py --arch efficientnet_b0 --no-weighted    # ablation: unweighted loss
  python 04_finetune.py --arch efficientnet_b0 --crop bbox      # ablation: crop around the animal box
  python 04_finetune.py --arch efficientnet_b0 --crop bbox --preview-crops   # just save a crop preview
  python 04_finetune.py --arch efficientnet_b0 --crop bbox --scale-aug       # crops randomly shrunk in training
"""
import argparse
import csv
import json
import os
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from torchvision.models import EfficientNet_B0_Weights, ResNet50_Weights, efficientnet_b0, resnet50

from common import (SPLIT_NAMES, SPLITS, CCTDataset, df_to_md, eval_transform, evaluate, get_device,
                    load_manifest, plot_confusion, results_table, train_transform)

DEFAULTS = {  # per-architecture defaults; any can be overridden on the command line
    "resnet50": {"batch_size": 32, "lr_head": 1e-3, "lr": 1e-4},
    "efficientnet_b0": {"batch_size": 64, "lr_head": 1e-3, "lr": 3e-4},
}


def build_model(arch, n_classes, pretrained=True):
    if arch == "resnet50":
        m = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, n_classes)
        head = m.fc
    elif arch == "efficientnet_b0":
        m = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, n_classes)
        head = m.classifier
    else:
        raise ValueError(arch)
    return m, head


def set_trainable(model, head, full):
    for p in model.parameters():
        p.requires_grad = full
    for p in head.parameters():
        p.requires_grad = True


def make_optimizer(model, lr, total_epochs):
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_epochs))
    return opt, sched


@torch.no_grad()
def predict(model, frame, device, crop, batch_size, workers):
    model.eval()
    loader = DataLoader(CCTDataset(frame, eval_transform(), crop=crop), batch_size=batch_size,
                        shuffle=False, num_workers=workers)
    out = []
    for x, _ in loader:
        out.append(torch.softmax(model(x.to(device)), 1).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, len(frame)))


def val_macro_f1(model, frame, device, crop, batch_size, workers):
    probs = predict(model, frame, device, crop, batch_size, workers)
    y = frame.y.to_numpy()
    return f1_score(y, probs.argmax(1), labels=sorted(set(y)), average="macro", zero_division=0)


def preview_crops(df, path, n=12, seed=0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    pool = df[(df.split == "train") & df.bbox_w.notna()]
    sub = pool.sample(n=min(n, len(pool)), random_state=seed)
    ds = CCTDataset(sub, transform=lambda im: im, crop="bbox")
    fig, axes = plt.subplots(2, n // 2 if n > 1 else 1, figsize=(2.2 * (n // 2), 4.6))
    for ax, i in zip(axes.flat, range(len(sub))):
        im, _ = ds[i]
        ax.imshow(im)
        ax.set_title(sub.iloc[i].label, fontsize=9)
        ax.axis("off")
    fig.suptitle("Bounding-box crops (padded 15%, from ground-truth boxes)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_history(hist, path, title, val_label="Seen-location val"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    h = pd.DataFrame(hist)
    fig, ax1 = plt.subplots(figsize=(7, 3.4))
    ax1.plot(h.epoch, h.train_loss, color="#1F3B2D", lw=2, marker="o", ms=4, label="Training loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Training loss")
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.grid(axis="y", color="#E3E8E0")
    ax1.set_title(title, loc="left", fontsize=11, fontweight="bold")
    n_head = int((h.phase == "head").sum())
    if n_head:
        ax1.axvline(n_head + 0.5, color="#5F6B66", lw=1, ls="--")
        ax1.text(n_head + 0.6, ax1.get_ylim()[1], " unfreeze all layers", va="top", fontsize=8, color="#5F6B66")
    fig.tight_layout()
    fig.savefig(path.replace(".png", "_loss.png"), dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.plot(h.epoch, h.val_macro_f1, color="#C98A1C", lw=2, marker="o", ms=4)
    ax.set_xlabel("Epoch")
    ax.set_ylabel(f"{val_label} macro-F1")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#E3E8E0")
    ax.set_title(title + ": validation macro-F1", loc="left", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path.replace(".png", "_val.png"), dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=list(DEFAULTS), required=True)
    ap.add_argument("--epochs-head", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=12, help="max epochs for the full fine-tuning phase")
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--lr-head", type=float)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--no-weighted", action="store_true", help="ablation: plain (unweighted) cross-entropy")
    ap.add_argument("--crop", choices=["full", "bbox"], default="full")
    ap.add_argument("--scale-aug", action="store_true",
                    help="bbox only: randomly shrink crops in training so animal size is not a species cue")
    ap.add_argument("--val-cameras", default="",
                    help="comma-separated training camera IDs to hold out as validation instead of the official "
                         "seen-location val set, e.g. 51,90,108")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=5660)
    ap.add_argument("--run-name")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="tiny subset, 1+1 epochs: checks the pipeline end to end")
    ap.add_argument("--preview-crops", action="store_true", help="save figures/bbox_crop_preview.png and exit")
    ap.add_argument("--no-pretrained", action="store_true", help="testing only")
    args = ap.parse_args()
    for k, v in DEFAULTS[args.arch].items():
        if getattr(args, k) is None:
            setattr(args, k, v)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    for d in ["checkpoints", "reports", "results", "figures"]:
        os.makedirs(d, exist_ok=True)

    df, classes = load_manifest()
    if args.preview_crops:
        preview_crops(df, "figures/bbox_crop_preview.png")
        print("Saved figures/bbox_crop_preview.png")
        return

    val_cams = [c.strip() for c in args.val_cameras.split(",") if c.strip()]
    run = args.run_name or f"{args.arch}_{'unweighted' if args.no_weighted else 'weighted'}_{args.crop}" + \
        (f"_valcams{'-'.join(val_cams)}" if val_cams else "") + ("_scaleaug" if args.scale_aug else "") + \
        ("_smoke" if args.smoke else "")
    ck_dir = os.path.join("checkpoints", run)
    os.makedirs(ck_dir, exist_ok=True)
    device = get_device()

    train_df = df[df.split == "train"].reset_index(drop=True)
    val_df = df[df.split == "cis_val"].reset_index(drop=True)
    val_name = "seen-location val"
    if val_cams:
        # Validation = every training-split image from the held-out cameras; those cameras are removed from training.
        loc = train_df.location.astype(str)
        unknown = sorted(set(val_cams) - set(loc))
        if unknown:
            raise SystemExit(f"Camera(s) {unknown} are not in the training split. Training cameras: {sorted(set(loc))}")
        val_df = train_df[loc.isin(val_cams)].reset_index(drop=True)
        train_df = train_df[~loc.isin(val_cams)].reset_index(drop=True)
        val_name = f"held-out-camera val ({', '.join(val_cams)})"
        missing = sorted(set(classes) - set(train_df.label))
        if missing:
            raise SystemExit(f"Holding out {val_cams} removes every training image of {missing}; choose other cameras.")
        print(f"Holding out cameras {val_cams} for validation: {len(val_df):,} images; "
              f"training keeps {len(train_df):,} images from {train_df.location.nunique()} cameras.")
        print("  validation images per class: " +
              ", ".join(f"{c} {n}" for c, n in val_df.label.value_counts().items()))
    if args.smoke:
        train_df = train_df.groupby("label").head(20).reset_index(drop=True)
        val_df = val_df.sample(min(len(val_df), 200), random_state=0).reset_index(drop=True)
        args.epochs_head, args.epochs = 1, 1
    print(f"Run {run} | device {device} | train {len(train_df):,} | val {len(val_df):,} | "
          f"batch {args.batch_size} | lr_head {args.lr_head} | lr {args.lr}")

    model, head = build_model(args.arch, len(classes), pretrained=not args.no_pretrained)
    model.to(device)
    weights = json.load(open("data/class_weights.json"))
    if val_cams:  # recompute inverse-frequency weights for the reduced training set
        cnt = train_df.label.value_counts()
        weights = {c: len(train_df) / (len(classes) * cnt[c]) for c in classes}
    w = torch.tensor([weights[c] for c in classes], dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=None if args.no_weighted else w)
    if args.scale_aug and args.crop != "bbox":
        raise SystemExit("--scale-aug only applies with --crop bbox")
    loader = DataLoader(CCTDataset(train_df, train_transform(), crop=args.crop, scale_aug=args.scale_aug),
                        batch_size=args.batch_size,
                        shuffle=True, num_workers=args.workers, drop_last=False,
                        persistent_workers=args.workers > 0)

    total = args.epochs_head + args.epochs
    hist, best_f1, bad, start = [], -1.0, 0, 1
    phase = None
    opt = sched = None
    last_path, best_path = os.path.join(ck_dir, "last.pt"), os.path.join(ck_dir, "best.pt")
    if args.resume and os.path.exists(last_path):
        ck = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        hist, best_f1, bad, start = ck["hist"], ck["best_f1"], ck["bad"], ck["epoch"] + 1
        phase = ck["phase"]
        full = phase == "full"
        set_trainable(model, head, full)
        opt, sched = make_optimizer(model, args.lr if full else args.lr_head, args.epochs if full else args.epochs_head)
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        print(f"Resumed from epoch {ck['epoch']} (best val macro-F1 {best_f1:.3f})")

    for epoch in range(start, total + 1):
        want = "head" if epoch <= args.epochs_head else "full"
        if want != phase:
            phase = want
            set_trainable(model, head, full=phase == "full")
            opt, sched = make_optimizer(model, args.lr if phase == "full" else args.lr_head,
                                        args.epochs if phase == "full" else args.epochs_head)
            print(f"--- phase: {'train new 12-class layer only' if phase == 'head' else 'fine-tune all layers'} "
                  f"({sum(p.numel() for p in model.parameters() if p.requires_grad):,} trainable parameters)")
        model.train()
        if phase == "head":
            model.eval()       # keep pretrained batch-norm statistics fixed while the body is frozen
            head.train()
        t0, seen, loss_sum = time.time(), 0, 0.0
        for i, (x, y) in enumerate(loader):
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            opt.step()
            seen += len(y)
            loss_sum += loss.item() * len(y)
            if i % 25 == 0:
                rate = seen / (time.time() - t0)
                eta = (len(loader.dataset) - seen) / max(rate, 1e-9)
                print(f"  epoch {epoch}/{total} [{phase}] {seen:,}/{len(loader.dataset):,} "
                      f"loss {loss_sum / seen:.3f}  {rate:.0f} img/s  ~{eta / 60:.1f} min left", end="\r")
        sched.step()
        train_secs = time.time() - t0
        f1 = val_macro_f1(model, val_df, device, args.crop, args.batch_size * 2, args.workers)
        hist.append({"epoch": epoch, "phase": phase, "train_loss": loss_sum / seen, "val_macro_f1": f1,
                     "lr": opt.param_groups[0]["lr"], "train_minutes": train_secs / 60})
        improved = f1 > best_f1
        if improved:
            best_f1, bad = f1, 0
            torch.save({"model": model.state_dict(), "arch": args.arch, "classes": classes, "epoch": epoch,
                        "val_macro_f1": f1, "crop": args.crop}, best_path)
        elif phase == "full":
            bad += 1
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "epoch": epoch, "phase": phase, "hist": hist, "best_f1": best_f1, "bad": bad}, last_path)
        print(f"  epoch {epoch}/{total} [{phase}] loss {loss_sum / seen:.3f} | val macro-F1 {f1:.3f}"
              f"{' (best)' if improved else ''} | {train_secs / 60:.1f} min ({seen / train_secs:.0f} img/s)        ")
        if epoch == 1 and args.epochs_head > 0:
            print(f"  -> a head-only epoch takes about {train_secs / 60:.1f} min. Full fine-tuning epochs are "
                  f"several times slower; a better estimate prints after the first full epoch.")
        if phase == "full" and epoch == args.epochs_head + 1:
            print(f"  -> one full fine-tuning epoch takes about {train_secs / 60:.1f} min; the remaining "
                  f"{args.epochs - 1} would take at most about {(args.epochs - 1) * train_secs / 3600:.1f} h "
                  f"(less if early stopping kicks in), plus ~5-15 min for the final evaluation")
        if phase == "full" and bad >= args.patience:
            print(f"Early stop: no improvement for {args.patience} epochs.")
            break

    pd.DataFrame(hist).to_csv(os.path.join("results", f"{run}_history.csv"), index=False)
    plot_history(hist, os.path.join("figures", f"curve_{run}.png"), run, val_name.capitalize())

    # ---- final evaluation with the best checkpoint
    best = torch.load(best_path, map_location="cpu", weights_only=False)
    model.load_state_dict(best["model"])
    model.to(device)
    print(f"Evaluating best checkpoint (epoch {best['epoch']}, val macro-F1 {best['val_macro_f1']:.3f})")
    results, pred_rows = {}, []
    eval_sets = {s: df[df.split == s].reset_index(drop=True) for s in SPLITS}
    if val_cams:
        tr = eval_sets["train"]
        eval_sets["train"] = tr[~tr.location.astype(str).isin(val_cams)].reset_index(drop=True)
        eval_sets["heldout_cam_val"] = tr[tr.location.astype(str).isin(val_cams)].reset_index(drop=True)
        SPLIT_NAMES["heldout_cam_val"] = "Held-out-camera val"
    for split, frame in eval_sets.items():
        if args.smoke:
            frame = frame.head(150)
        t0 = time.time()
        probs = predict(model, frame, device, args.crop, args.batch_size * 2, args.workers)
        results[split] = evaluate(frame, probs, classes)
        top = probs.argsort(1)[:, ::-1][:, :3]
        pred_rows.append(pd.DataFrame({
            "split": split, "image_id": frame.image_id, "label": frame.label,
            "pred": [classes[i] for i in top[:, 0]], "p_pred": probs.max(1).round(4),
            "pred2": [classes[i] for i in top[:, 1]], "pred3": [classes[i] for i in top[:, 2]],
            "is_ir": frame.is_ir, "location": frame.location, "seq_id": frame.seq_id}))
        r = results[split]
        print(f"  {SPLIT_NAMES[split]:22s} acc {r['accuracy']:.3f}  macro-F1 {r['macro_f1']:.3f}  "
              f"cat→bobcat {r['cat_as_bobcat']:.1%}  bobcat→cat {r['bobcat_as_cat']:.1%}  "
              f"({len(frame) / (time.time() - t0):.0f} img/s)")
    pd.concat(pred_rows).to_csv(os.path.join("results", f"{run}_predictions.csv"), index=False)
    for split in ["cis_test", "trans_test"]:
        plot_confusion(results[split]["cm"], classes, f"{run}: {SPLIT_NAMES[split]}",
                       os.path.join("figures", f"cm_{run}_{split}.png"))

    L = [f"# Results: {run}", "",
         f"- Architecture: {args.arch} (ImageNet-pretrained{'; RANDOM WEIGHTS - TEST ONLY' if args.no_pretrained else ''})",
         f"- Input: {'full frame' if args.crop == 'full' else 'square crop around the ground-truth box (+15% padding)'}, 224 px",
         f"- Phase 1: new 12-class layer only, {args.epochs_head} epoch(s), lr {args.lr_head}",
         f"- Phase 2: all layers, up to {args.epochs} epochs, lr {args.lr}, cosine schedule, AdamW (wd 1e-4), "
         f"early stopping patience {args.patience}",
         f"- Loss: cross-entropy, {'unweighted' if args.no_weighted else 'class-weighted (inverse frequency)'}",
         "- Augmentation: random resized crop 224 (scale 0.5-1), horizontal flip, color jitter, random grayscale 20%"
         + ("; crops randomly shrunk (p 0.5, shorter side 32 px to full) before enlarging" if args.scale_aug else ""),
         f"- Batch size {args.batch_size}; seed {args.seed}; device {device}",
         f"- Model selection / early stopping on: {val_name}"
         + (f"; these cameras were removed from training ({len(train_df):,} training images remain)" if val_cams else ""),
         f"- Best epoch: {best['epoch']} ({val_name} macro-F1 {best['val_macro_f1']:.3f}); "
         f"total training time {sum(h['train_minutes'] for h in hist):.0f} min", "",
         results_table(results, "All splits"), "",
         "## Per-class results, unseen-location test", "", df_to_md(results["trans_test"]["per_class"]), "",
         "## Per-class results, seen-location test", "", df_to_md(results["cis_test"]["per_class"]), ""]
    with open(os.path.join("reports", f"{run}_results.md"), "w") as fh:
        fh.write("\n".join(L))

    comp = os.path.join("reports", "model_comparison.md")
    if args.smoke:
        print(f"\nSmoke test finished (not added to model_comparison.md). Outputs: reports/{run}_results.md")
        return
    if os.path.exists(comp):  # re-running a configuration replaces its old row
        keep = [ln for ln in open(comp) if not ln.startswith(f"| {run} |")]
        open(comp, "w").writelines(keep)
    new = not os.path.exists(comp)
    with open(comp, "a") as fh:
        if new:
            fh.write("# Model comparison (macro-F1, 95% CI from burst bootstrap)\n\n"
                     "| Run | Seen-location test | Unseen-location test | Unseen burst-level | Cat recall (unseen) | "
                     "Bobcat recall (unseen) | Cat→bobcat | Bobcat→cat | Train min |\n"
                     "|---|---|---|---:|---:|---:|---:|---:|---:|\n"
                     "| baseline (frozen ResNet-50 + LR) | 0.562 (0.548–0.576) | 0.330 (0.321–0.338) | 0.362 | "
                     "0.189 | 0.266 | 5.1% | 8.7% | — |\n")
        c, t = results["cis_test"], results["trans_test"]
        fh.write(f"| {run} | {c['macro_f1']:.3f} ({c['macro_f1_ci'][0]:.3f}–{c['macro_f1_ci'][1]:.3f}) | "
                 f"{t['macro_f1']:.3f} ({t['macro_f1_ci'][0]:.3f}–{t['macro_f1_ci'][1]:.3f}) | {t['seq_macro_f1']:.3f} | "
                 f"{t['cat_recall']:.3f} | {t['bobcat_recall']:.3f} | {t['cat_as_bobcat']:.1%} | {t['bobcat_as_cat']:.1%} | "
                 f"{sum(h['train_minutes'] for h in hist):.0f} |\n")
    print(f"\nWrote reports/{run}_results.md, results/{run}_predictions.csv, figures/cm_{run}_*.png, "
          f"figures/curve_{run}_*.png; added a row to reports/model_comparison.md")


if __name__ == "__main__":
    main()
