---
title: Mild vs. Wild
emoji: 🐾
colorFrom: green
colorTo: yellow
sdk: gradio
sdk_version: 6.31.0
app_file: app.py
pinned: false
license: mit
short_description: Camera-trap species classifier (house cat vs. bobcat)
---

# Mild vs. Wild

DS 5660 Deep Learning final project (Vanderbilt), Ida Metiam. Upload a camera-trap photo: MegaDetector v5a finds
the animal, and a fine-tuned ResNet-50 names one of 12 classes (bird, bobcat, car, cat, coyote, dog,
opossum, rabbit, raccoon, rodent, skunk, squirrel), with house cat vs. bobcat as the spotlight pair.

**How it works**
1. MegaDetector v5a scores animal boxes on the full-resolution photo.
2. Best animal box ≥ 0.2 confidence: a padded square crop goes to the crop-trained ResNet-50.
3. Otherwise: "No confident animal detected", plus the full-frame EfficientNet-B0's guess.
4. Top-3 species, a cat/bobcat lookalike alert, and an optional "Was this right?" form.

**Results** (Caltech Camera Traps CCT-20, cameras not seen in training): macro-F1 0.59 for the detector +
classifier pipeline vs. 0.40 for full-frame fine-tuning and 0.33 for the frozen-feature baseline. Likely
optimistic, because MegaDetector's own training data included Caltech Camera Traps.

**Hardware:** runs on Hugging Face ZeroGPU (a GPU is attached per request) or any CPU.

**Privacy:** feedback stores the prediction and your answer only, never the photo.

**Data and models:** Beery, Van Horn & Perona (2018), *Recognition in Terra Incognita*, ECCV; images under
CDLA-Permissive 1.0 via LILA BC. MegaDetector: Beery, Morris & Yang (2019), weights downloaded at startup from
the MegaDetector GitHub release. Sample images are CCT-20 test photos from cameras the model never saw.

Research prototype; not for wildlife-management decisions.
