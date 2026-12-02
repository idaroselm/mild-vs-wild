"""
Mild vs. Wild: camera-trap species classifier (DS 5660 final project, Ida Metiam).

Pipeline per upload:
  1. MegaDetector v5a finds animals in the full-resolution photo.
  2. If the best animal box has confidence >= 0.2 (MegaDetector's documented typical cutoff), a square crop
     around it (padded 15%) goes to the crop-trained ResNet-50.
  3. Otherwise the app says "No confident animal detected" and shows the full-frame EfficientNet-B0's guess.
  4. Top-3 species, a cat/bobcat lookalike alert, a Grad-CAM heatmap, and an optional "Was this right?"
     feedback form (prediction and correction only; the photo is never stored).
  5. Chonk-O-meter (novelty, not part of the graded model): zero-shot CLIP ViT-B/32 (OpenAI weights, Radford et al.
     2021) compares the animal crop with "chubby <species>" vs. "skinny <species>" prompts. Not trained or evaluated.

Preprocessing matches training exactly (01_prepare_data.py + common.CCTDataset): fast JPEG draft decode,
bicubic resize so the shorter side is 256 px, JPEG re-encode at quality 90, then the crop is cut from that
256 px image, resized to 256 px and center-cropped to 224 px. The JPEG step matters: without it, predictions
on some photos flip (found while testing this app; see README).

Run locally:  python app.py   (first start downloads MegaDetector weights, about 280 MB)
"""
import csv
import datetime
import io
import os
import threading
import time
import urllib.request
import uuid

import gradio as gr
import numpy as np
from matplotlib import colormaps
import torch
import torch.nn as nn
from PIL import Image, ImageDraw, ImageOps
from torchvision import transforms
from torchvision.models import efficientnet_b0, resnet50

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(HERE, "models")
MD_PATH = os.path.join(MODELS, "md_v5a.0.0.pt")
MD_URL = "https://github.com/agentmorris/MegaDetector/releases/download/v5.0/md_v5a.0.0.pt"
CUTOFF = 0.2          # MegaDetector animal confidence needed to crop (see README: app detection cutoff)
PAD, SIZE = 0.15, 256  # same as training (common.CCTDataset)
ALERT_MIN = 0.10      # show the lookalike alert when the other member of the pair gets at least 10%
UNSURE = 0.60         # below this top probability, say "Not sure" instead of a confident label
MAX_SIDE = None       # crop size cap in px (set from reports/scale_check.md; None = no cap)
APP_VERSION = "prototype-7.2"
PAIR = ("cat", "bobcat")
CMAP = colormaps["inferno"]
CHONK_NAMES = {"bird": "bird", "bobcat": "bobcat", "cat": "house cat", "coyote": "coyote", "dog": "dog",
               "opossum": "opossum", "rabbit": "rabbit", "raccoon": "raccoon", "rodent": "rodent", "skunk": "skunk",
               "squirrel": "squirrel"}  # no Chonk-O-meter for cars
CHUBBY = ["a photo of a chubby {}", "a photo of an overweight {}", "a photo of a round, heavyset {}"]
SKINNY = ["a photo of a skinny {}", "a photo of a thin {}", "a photo of a lean, slender {}"]  # perceptually uniform: dark = little influence, bright = strong influence

torch.set_num_threads(max(1, os.cpu_count() or 1))

# Hugging Face ZeroGPU: a GPU is attached only while a @spaces.GPU function runs. Locally (no `spaces`
# package, or not on ZeroGPU) the decorator does nothing and everything runs on the CPU.
try:
    import spaces
    ON_ZEROGPU = os.environ.get("SPACES_ZERO_GPU", "").lower() in ("1", "t", "true")
except ImportError:
    spaces, ON_ZEROGPU = None, False
DEVICE = "cuda" if ON_ZEROGPU else ("mps" if torch.backends.mps.is_available() else "cpu")  # mps = Apple GPU
GPU = spaces.GPU(duration=20) if ON_ZEROGPU else (lambda f: f)


# ------------------------------------------------------------------ models
def load_classifier(path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck["arch"] == "resnet50":
        m = resnet50(weights=None)
        m.fc = nn.Linear(m.fc.in_features, len(ck["classes"]))
    else:
        m = efficientnet_b0(weights=None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, len(ck["classes"]))
    m.load_state_dict(ck["state_dict"])
    m.eval().to(DEVICE)
    return m, ck["classes"]


def load_megadetector():
    if not os.path.exists(MD_PATH):
        os.makedirs(MODELS, exist_ok=True)
        print(f"Downloading MegaDetector v5a weights (about 280 MB) from {MD_URL} ...")
        tmp = MD_PATH + ".part"
        urllib.request.urlretrieve(MD_URL, tmp)
        os.replace(tmp, MD_PATH)
    from megadetector.detection.run_detector import load_detector
    return load_detector(MD_PATH, detector_options={"device": DEVICE})


CROP_MODEL, CLASSES = load_classifier(os.path.join(MODELS, "crop.pt"))
FULL_MODEL, _ = load_classifier(os.path.join(MODELS, "full.pt"))
DETECTOR = load_megadetector()


def load_clip():
    """Chonk-O-meter model. Optional: if it cannot load (no network, package missing), the app runs without it."""
    try:
        import open_clip
        # OpenAI's weights were trained with QuickGELU activations, so the matching "-quickgelu" config is required
        model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32-quickgelu", pretrained="openai")
        return model.eval().to(DEVICE), preprocess, open_clip.get_tokenizer("ViT-B-32-quickgelu")
    except Exception as e:  # noqa: BLE001
        print(f"Chonk-O-meter disabled ({e})")
        return None, None, None


CLIP, CLIP_PRE, CLIP_TOK = load_clip()
_TEXT = {}
TO_TENSOR = transforms.Compose([transforms.CenterCrop(224), transforms.ToTensor(),
                                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])


# ------------------------------------------------------------------ preprocessing (matches training)
def load_256(path):
    """Exactly the training images' recipe (01_prepare_data.resize_one), plus EXIF rotation for phone photos."""
    with Image.open(path) as im:
        im.draft("RGB", (SIZE * 2, SIZE * 2))
        im = ImageOps.exif_transpose(im).convert("RGB")
    w, h = im.size
    s = SIZE / min(w, h)
    im = im.resize((max(SIZE, round(w * s)), max(SIZE, round(h * s))), Image.BICUBIC)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=90)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def crop_box(im256, box):
    """box = MegaDetector [x, y, w, h], normalized 0-1. Same square, padded crop as training."""
    x, y, w, h = box
    W, H = im256.size
    cx, cy = (x + w / 2) * W, (y + h / 2) * H
    side = max(max(w * W, h * H) * (1 + 2 * PAD), 32)
    l, t = max(0, cx - side / 2), max(0, cy - side / 2)
    r, b = min(W, cx + side / 2), min(H, cy + side / 2)
    c = im256.crop((int(l), int(t), int(r), int(b)))
    if MAX_SIDE and min(c.size) > MAX_SIDE:  # same as common.shrink_crop: close-ups shrunk to typical size
        f = MAX_SIDE / min(c.size)
        c = c.resize((max(1, round(c.width * f)), max(1, round(c.height * f))), Image.BICUBIC)
    s = SIZE / min(c.size)
    return c.resize((max(SIZE, round(c.width * s)), max(SIZE, round(c.height * s))), Image.BICUBIC)


@torch.no_grad()
def classify(model, im):
    return torch.softmax(model(TO_TENSOR(im).unsqueeze(0).to(DEVICE)), 1)[0].float().cpu().numpy()


def target_layer(model):
    """Last convolutional block: ResNet-50 layer4, EfficientNet-B0 features[-1]."""
    return model.layer4[-1] if hasattr(model, "layer4") else model.features[-1]


def grad_cam(model, im, cls_idx):
    """Grad-CAM (Selvaraju et al. 2017) for class cls_idx on the same 224 px input the classifier saw.
    Returns that input with the heatmap blended on top (brighter = pushed the model toward that class)."""
    store = {}

    def keep(module, inputs, output):
        store["act"] = output
        output.register_hook(lambda g: store.__setitem__("grad", g))

    handle = target_layer(model).register_forward_hook(keep)
    try:
        with torch.enable_grad():
            x = TO_TENSOR(im).unsqueeze(0).to(DEVICE)
            out = model(x)
            model.zero_grad(set_to_none=True)
            out[0, cls_idx].backward()
    finally:
        handle.remove()
    act, grad = store["act"][0].detach(), store["grad"][0].detach()          # C x h x w
    cam = torch.relu((grad.mean((1, 2))[:, None, None] * act).sum(0))
    cam = (cam / (cam.max() + 1e-8)).float().cpu().numpy()
    base = transforms.CenterCrop(224)(im).convert("RGB")
    heat = Image.fromarray(np.uint8(cam * 255)).resize(base.size, Image.BICUBIC)
    colored = Image.fromarray(np.uint8(CMAP(np.asarray(heat) / 255.0)[..., :3] * 255))
    return Image.blend(base, colored, 0.45).resize((336, 336), Image.BICUBIC)


@torch.no_grad()
def chonk_score(crop, species):
    """0 = skinny, 100 = chubby, from CLIP's similarity to the two prompt sets (averaged text embeddings)."""
    if CLIP is None or species not in CHONK_NAMES:
        return None
    if species not in _TEXT:
        feats = []
        for group in (CHUBBY, SKINNY):
            t = CLIP.encode_text(CLIP_TOK([p.format(CHONK_NAMES[species]) for p in group]).to(DEVICE)).float()
            t = (t / t.norm(dim=-1, keepdim=True)).mean(0)
            feats.append(t / t.norm())
        _TEXT[species] = torch.stack(feats)
    img = CLIP.encode_image(CLIP_PRE(crop).unsqueeze(0).to(DEVICE)).float()
    img = img / img.norm(dim=-1, keepdim=True)
    p = torch.softmax(100 * img @ _TEXT[species].T, dim=-1)[0]
    return round(float(p[0]) * 100)


def draw_boxes(im, animals, used):
    out = im.copy()
    out.thumbnail((1024, 1024))
    d = ImageDraw.Draw(out)
    W, H = out.size
    lw = max(2, W // 300)
    for det in animals:
        x, y, w, h = det["bbox"]
        is_used = det is used
        color = "#E0A53B" if is_used else "#B5C9A5"
        d.rectangle([x * W, y * H, (x + w) * W, (y + h) * H], outline=color, width=lw * (2 if is_used else 1))
        d.text((x * W + 4, max(0, y * H - 14)), f"animal {det['conf']:.2f}", fill=color)
    return out


# ------------------------------------------------------------------ inference
@GPU
def predict(path):
    if not path:
        return None, None, None, "Upload a camera-trap photo or pick a sample below.", "", gr.update(visible=False), None
    t0 = time.time()
    with Image.open(path) as image:
        im = ImageOps.exif_transpose(image).convert("RGB")  # full resolution for MegaDetector
    result = DETECTOR.generate_detections_one_image(im, "upload", detection_threshold=0.01)
    animals = [d for d in result.get("detections", []) if str(d["category"]) == "1"]
    animals.sort(key=lambda d: d["conf"], reverse=True)
    best = animals[0] if animals else None
    im256 = load_256(path)

    if best is not None and best["conf"] >= CUTOFF:
        model_used, model_input = CROP_MODEL, crop_box(im256, best["bbox"])
        probs = classify(model_used, model_input)
        mode = "crop"
        shown = [d for d in animals if d["conf"] >= CUTOFF]
        n = len(shown)
        status = (f"**Animal detected** (MegaDetector confidence {best['conf']:.2f}). "
                  "Species classified from the highlighted crop.")
        if n > 1:
            status += f" {n} animals found; the most confident one is classified."
    else:
        model_used, model_input = FULL_MODEL, im256
        probs = classify(model_used, model_input)
        mode = "full"
        shown = []
        conf = best["conf"] if best else 0.0
        status = (f"**No confident animal detected** (best animal score {conf:.2f}, below {CUTOFF}). "
                  "The photo may be empty, or the animal is too small or hidden. Showing the full-frame "
                  "model's guess; treat it with caution.")

    order = probs.argsort()[::-1]
    top3 = {CLASSES[i]: float(probs[i]) for i in order[:3]}
    top = CLASSES[order[0]]
    p = dict(zip(CLASSES, probs.tolist()))
    alert = ""
    if p[top] < UNSURE:
        alert += (f"### Not sure\nBest guesses: **{top} {p[top]:.0%}** or {CLASSES[order[1]]} "
                  f"{probs[order[1]]:.0%}. Photos from new cameras are much harder for this model.\n\n")
    if top in PAIR:
        other = PAIR[1] if top == PAIR[0] else PAIR[0]
        if p[other] >= ALERT_MIN:
            alert += (f"### Lookalike alert: cat vs. bobcat\n"
                     f"The model is torn: **{top} {p[top]:.0%}**, {other} {p[other]:.0%}. "
                     "Check by eye: bobcats have a short, bobbed tail, ear tufts, longer legs and a spotted coat; "
                     "house cats have a long tail and are smaller. In infrared photos the two can look alike.")
    cam = grad_cam(model_used, model_input, int(order[0]))
    chonk = chonk_score(crop_box(im, best["bbox"]), top) if mode == "crop" else None  # sharper crop from the full photo
    chonk_out = (gr.update(visible=False) if chonk is None else
                 gr.update(visible=True, value=chonk, label=f"Chonk-O-meter: {CHONK_NAMES[top]} "
                                                            f"(0 = skinny, 100 = chubby) · novelty, not graded"))
    status += f"  \n<small>{time.time() - t0:.1f} s · app {APP_VERSION}</small>"
    state = {"prediction": top, "p_top": round(float(probs[order[0]]), 4), "second": CLASSES[order[1]],
             "md_conf": round(float(best["conf"]), 3) if best else 0.0, "mode": mode}
    state["chonk"] = chonk
    return draw_boxes(im, shown, best if mode == "crop" else None), cam, top3, status, alert, chonk_out, state


# ------------------------------------------------------------------ feedback (no photos stored)
FEEDBACK_DIR = os.path.join(HERE, "feedback")
FEEDBACK_REPO = os.environ.get("FEEDBACK_DATASET")  # e.g. "your-username/mild-vs-wild-feedback" (private)
SCHEDULER = None
if FEEDBACK_REPO and os.environ.get("HF_TOKEN"):
    from huggingface_hub import CommitScheduler
    SCHEDULER = CommitScheduler(repo_id=FEEDBACK_REPO, repo_type="dataset", folder_path=FEEDBACK_DIR,
                                path_in_repo="data", every=5, private=True)
LOCK = SCHEDULER.lock if SCHEDULER else threading.Lock()
FEEDBACK_FILE = f"feedback_{uuid.uuid4().hex[:8]}.csv"  # one file per app start, so restarts never overwrite
FIELDS = ["time_utc", "app_version", "prediction", "p_top", "second", "md_conf", "mode", "was_right", "correct_label"]


def save_feedback(state, was_right, correct_label):
    if not state:
        return "Classify a photo first."
    if was_right is None:
        return "Choose Yes or No."
    if was_right == "No" and not correct_label:
        return "Pick the correct label (or 'Not sure')."
    row = dict(state, time_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
               app_version=APP_VERSION, was_right=was_right,
               correct_label=state["prediction"] if was_right == "Yes" else correct_label)
    os.makedirs(FEEDBACK_DIR, exist_ok=True)
    path = os.path.join(FEEDBACK_DIR, FEEDBACK_FILE)
    with LOCK:
        new = not os.path.exists(path)
        with open(path, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS)
            if new:
                w.writeheader()
            w.writerow({k: row.get(k) for k in FIELDS})
    return "Thanks! Saved (prediction and your answer only; the photo is not stored)."


# ------------------------------------------------------------------ UI
EXAMPLES_DIR = os.path.join(HERE, "examples")
EXAMPLES = [[os.path.join(EXAMPLES_DIR, f)] for f in sorted(os.listdir(EXAMPLES_DIR)) if f.lower().endswith(".jpg")]

with gr.Blocks(title="Mild vs. Wild") as demo:
    gr.Markdown("# Mild vs. Wild\nWhat visited the camera trap? Upload a trail-camera photo; MegaDetector finds the "
                "animal and a fine-tuned ResNet-50 names one of 12 classes, with **house cat vs. bobcat** "
                "as the spotlight pair.")
    state = gr.State(None)
    with gr.Row():
        with gr.Column(scale=1):
            inp = gr.Image(type="filepath", label="Camera-trap photo", height=300)
            btn = gr.Button("Classify", variant="primary")
            gr.Examples(EXAMPLES, inputs=inp, examples_per_page=8,
                        label="Samples from cameras the model never saw in training (it gets some of them wrong)")
            out_chonk = gr.Slider(0, 100, value=50, step=1, interactive=False, visible=False,
                                  label="Chonk-O-meter (0 = skinny, 100 = chubby) · novelty, not graded")
        with gr.Column(scale=1):
            with gr.Row(equal_height=True):
                out_img = gr.Image(label="Detected animal", height=230)
                out_cam = gr.Image(label="Where it looked (Grad-CAM)", height=230)
            out_lbl = gr.Label(num_top_classes=3, label="Top-3 species")
            out_status = gr.Markdown()
            out_alert = gr.Markdown()
            with gr.Group():
                gr.Markdown("**Was this right?**")
                with gr.Row():
                    right = gr.Radio(["Yes", "No"], show_label=False, scale=1)
                    fix = gr.Dropdown(CLASSES + ["no animal", "other animal", "not sure"], show_label=False,
                                      scale=2, info="If not, what is it?")
                send = gr.Button("Send feedback", size="sm")
                fb_msg = gr.Markdown()
    gr.Markdown(
        "<small>Classes: bird, bobcat, car, cat, coyote, dog, opossum, rabbit, raccoon, rodent, skunk, squirrel. "
        "Trained on Caltech Camera Traps (CCT-20, Beery et al. 2018, CDLA-Permissive 1.0); detector: MegaDetector "
        "v5a. Macro-F1 on cameras the model never saw: 0.59 on Caltech (likely optimistic), 0.55 on 204 new cameras "
        "in the SF Bay Area (Felidae Conservation Fund) and 0.63 in eastern North America (ENA24). Heatmaps: "
        "Grad-CAM (Selvaraju et al. 2017). Chonk-O-meter: zero-shot CLIP (Radford et al. 2021), untrained and "
        "unevaluated, easily fooled by fluffy fur and camera angle. Pet photos are out of scope. Research prototype, not for management "
        "decisions.</small>")

    outs = [out_img, out_cam, out_lbl, out_status, out_alert, out_chonk, state]
    reset = lambda: (None, None, "")  # clear the feedback form for each new photo
    btn.click(predict, inp, outs)
    inp.change(predict, inp, outs).then(reset, None, [right, fix, fb_msg])
    send.click(save_feedback, [state, right, fix], fb_msg)

if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft(primary_hue="green"))
