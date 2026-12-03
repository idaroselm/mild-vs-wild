# Mild vs. Wild: Telling House Cats from Bobcats in Camera-Trap Photos

**DS 5660 Deep Learning · Final Project Report · Ida Metiam**

**Live app:** https://huggingface.co/spaces/idaroselm/mild-vs-wild

**Code:** https://github.com/idaroselm/mild-vs-wild

**Individual project:** all work described here is my own; AI assistance is documented in Section 10.

---

## 1. Problem and users

This project started with a meme. The "chihuahua or muffin?" grid, in which dog faces and blueberry muffins are hard to tell apart at a glance, became a popular shorthand for how easily image classifiers can be fooled by lookalikes. I wanted to build a lookalike classifier of my own, and house cat vs. bobcat was a natural pair: similar size and shape, and in infrared night frames both are grey and often half-hidden in brush.

Reading into the problem turned it from a novelty into something with a practical use. Camera traps produce more photos than people can review, and much of wildlife monitoring comes down to one question: what walked past this camera? (Norouzzadeh et al., 2018). Free-ranging house cats are among the largest human-linked causes of bird and small-mammal deaths in the United States (Loss et al., 2013), so telling them apart from native bobcats matters to the researchers, land managers and volunteers who run trail cameras. The name Mild vs. Wild keeps the playful origin; the rest of this report treats it as the practical problem it turned out to be.

Mild vs. Wild takes a trail-camera photo, finds the animal and names it as one of 12 classes, with house cat vs. bobcat as the spotlight pair. Alongside the label it shows the detected box, the top three guesses, a Grad-CAM heatmap, a lookalike alert and a "Not sure" note when confidence is low. The intended user is someone sorting their own trail-camera photos who wants a fast first pass and an honest signal of when to look closer.

The central challenge is that a model that does well on the cameras it trained on can fail on a camera it has never seen. Every result below is therefore reported on **unseen cameras**, with macro-F1 on the official unseen-location test set as the headline metric.

## 2. Data

### 2.1 Caltech Camera Traps (CCT-20)

I used CCT-20, the 20-camera benchmark subset of Caltech Camera Traps from the American Southwest (Beery et al., 2018; LILA BC, CDLA-Permissive 1.0), with its official splits. Training and the seen-location validation and test sets share 10 cameras; the unseen-location validation set is one other camera and the unseen-location test set nine more. Bursts never cross splits, so keeping the official splits prevents near-duplicate frames from leaking into the test sets. I dropped badger, deer and fox (fewer than 50 training images each) and 78 images whose boxes disagreed on species, leaving 12 classes and 53,535 images, each resized once to 256 px on the shorter side and saved as JPEG (quality 90).

| Class | Train | Seen-loc. val | Unseen-loc. val | Seen-loc. test | Unseen-loc. test |
|---|---:|---:|---:|---:|---:|
| opossum | 2,726 | 490 | 444 | 4,524 | 5,504 |
| rabbit | 2,443 | 493 | 9 | 1,757 | 843 |
| coyote | 1,403 | 285 | 49 | 1,326 | 2,249 |
| **cat** | **1,287** | 192 | 72 | 1,632 | 1,418 |
| squirrel | 1,249 | 222 | 0 | 659 | 1,050 |
| raccoon | 1,027 | 169 | 129 | 1,047 | 5,469 |
| dog | 820 | 139 | 96 | 845 | 888 |
| **bobcat** | **785** | 154 | 734 | 897 | 2,329 |
| car | 668 | 41 | 0 | 791 | 1,113 |
| bird | 484 | 114 | 7 | 573 | 224 |
| rodent | 375 | 143 | 0 | 233 | 58 |
| skunk | 229 | 43 | 63 | 194 | 328 |
| **Total** | **13,496** | **2,485** | **1,603** | **14,478** | **21,473** |

![Random training images per class from CCT-20, showing how many are dark infrared frames](figures/fig4_sample_grid.jpg)
*Figure 1. Random training images per class. Most frames are infrared, and many animals are small, dark and partly hidden.*

### 2.2 What the data makes hard

**Imbalance.** Opossums outnumber skunks 12 to 1 in training, so I use macro-F1, where every class counts equally, and a class-weighted loss (weights N / (K × n_c), from 0.41 for opossum to 4.91 for skunk).

**Narrow cat coverage.** The 1,287 training cats come from five cameras, and 74% of them from one (camera 38). This is the most important bias in the project: the model learns what a house cat looks like mostly from one place.

![Cat and bobcat training images by camera; camera 38 holds most cats](figures/fig3_cat_bobcat_cameras.png)
*Figure 2. Cat and bobcat training images by camera.*

**Infrared.** 60–72% of each split is infrared. I flag these frames when the three color channels are nearly identical and report "color vs. IR" rather than "day vs. night", since two cameras use a white flash at night.

**A small unseen validation set.** The unseen-location validation set is a single camera (1,603 images, 734 of them bobcats), so decisions made on it carry wide confidence intervals.

### 2.3 External test sets

Both come from LILA BC and are used for evaluation only, with no retraining or tuning:

- **Felidae Conservation Fund** (Granados et al., 2024): 1,109 photos from 204 San Francisco Bay Area cameras, one per burst. Released after MegaDetector v5, so no part of the pipeline could have seen it.
- **ENA24-detection** (Yousif et al., 2019): 1,499 photos from eastern North America, including the 300 house cats that Felidae lacks. MegaDetector was trained on it, so detection there is optimistic.

## 3. Model and pipeline

![Pipeline: photo, MegaDetector, crop, ResNet-50, outputs; full-frame fallback below 0.2](figures/pipeline.png)
*Figure 3. The deployed pipeline.*

The system has two stages because finding the animal first turned out to be the largest single gain in the project; Section 5.1 discusses this in detail.

**Stage 1: find the animal.** MegaDetector v5a (Beery, Morris & Yang, 2019), a pretrained YOLOv5-based camera-trap detector, runs on the full-resolution photo; I used it as released and did not train it. If its best *animal* box scores at least 0.2, the app cuts a square crop around the box with 15% padding. Below 0.2 it reports "No confident animal detected" and falls back to a full-frame EfficientNet-B0. How the 0.2 cutoff was chosen is discussed in Section 5.4.

**Stage 2: name the animal.** A ResNet-50 (He et al., 2016), pretrained on ImageNet and fine-tuned on animal crops, classifies the crop into 12 classes. An EfficientNet-B0 (Tan & Le, 2019) trained the same way was the comparison model (Section 5.2).

**Preprocessing parity.** The app repeats the training preprocessing exactly: resize to 256 px on the shorter side, **re-encode as JPEG at quality 90**, crop, resize to 256 and center-crop 224. The JPEG step looks cosmetic but is not. Skipping it changed pixels by only about 2.4 levels on average (0–255 scale), yet flipped predictions: one unseen-camera cat went from cat 0.98 to dog 0.93. Section 6 discusses this sensitivity as a robustness limit.

**What the user sees.** A Grad-CAM heatmap (Selvaraju et al., 2017) from ResNet-50's last convolutional block, computed with a forward hook for the activations and a tensor hook for their gradients. It weights each feature map by how strongly it pushes the predicted class up and keeps only the positive evidence; Section 6 uses it to examine correct and incorrect predictions. A lookalike alert when the top class is cat or bobcat and the other gets at least 10%, and a "Not sure" note when the top probability is below 60%.

**Chonk-O-meter (novelty, not graded).** Zero-shot CLIP ViT-B/32 (Radford et al., 2021) compares the crop with three "chubby {species}" and three "skinny {species}" prompts and reports the chubby share × 100. It is not trained or evaluated.

## 4. Training methodology

### 4.1 Baseline

The baseline is a frozen ImageNet ResNet-50 used as a feature extractor (2,048-d features) with a class-balanced multinomial logistic regression on top. Its regularization strength C was chosen on seen-location validation macro-F1. I froze the baseline after its first run, then re-ran the same procedure on detector crops with nothing re-tuned, so baseline and fine-tuned models can be compared on the same input.

### 4.2 Fine-tuning

Both proposed models share one two-phase transfer-learning recipe:

| Setting | Value |
|---|---|
| Initialization | ImageNet weights (torchvision) |
| Phase 1 | new 12-class head only, 2 epochs, lr 1e-3 |
| Phase 2 | all layers, up to 12 epochs, lr 1e-4, cosine schedule |
| Optimizer | AdamW (Loshchilov & Hutter, 2019), weight decay 1e-4 |
| Loss | cross-entropy with inverse-frequency class weights |
| Early stopping | patience 3 on seen-location validation macro-F1 |
| Input | square crop around the human-drawn box, padded 15%, 224 px; batch 32; seed 5660 |
| Augmentation | random resized crop (scale 0.5–1), horizontal flip, color jitter, random grayscale 20%, random crop shrinking (p = 0.5) |
| Hardware | Apple M4 MacBook Air (MPS); ResNet-50 86 min, EfficientNet-B0 46 min |

Training the head first keeps large, random gradients from the new layer from disturbing the pretrained features before all layers are unfrozen. The ResNet-50 reached macro-F1 0.971 on training data and 0.821 on seen-location validation at its best epoch (12), so weight decay, augmentation and early stopping all act as regularization against that gap.

Two augmentations target shortcuts I found while testing. **Random grayscale** was added after the baseline used "dark grayscale frame" as a cue for opossum. **Random crop shrinking** was added after the app called a close-up house cat a raccoon: large crops in training are mostly coyotes, raccoons and dogs, so animal size had become a species cue. Section 5.3 reports whether these and the class-weighted loss helped.

Training crops use the dataset's human-drawn boxes; evaluation and the app use MegaDetector's boxes.

### 4.3 Metrics

The headline metric is **macro-F1 on the unseen-location test set**. I also report color and IR macro-F1, burst-level F1 (probabilities averaged over a camera burst), and the two spotlight error rates: true cats called bobcat and true bobcats called cat. 95% confidence intervals come from 500 bootstrap resamples of **whole bursts**, because frames within a burst are near-duplicates.

### 4.4 Keeping the test sets honest

Before each experiment I wrote a decision rule in the project README and then applied it as written: which model to deploy, what would count as support for a hypothesis, and whether to switch models. Choices were made on validation data; the test sets were used only to report. I also recorded where I fell short of that. The held-out-camera experiment and the grayscale augmentation were added after seeing the baseline's test results, and the final ResNet-50 vs. EfficientNet-B0 choice was made on validation evidence but after the test numbers were already visible.

## 5. Results

### 5.1 Main results

| Model | Seen-loc. test | **Unseen-loc. test (95% CI)** | Bobcat→cat | Cat→bobcat |
|---|---:|---|---:|---:|
| Baseline: frozen ResNet-50 + LR, full frame | 0.562 | 0.330 (0.321–0.338) | 8.7% | 5.1% |
| EfficientNet-B0 fine-tuned, full frame | 0.626 | 0.397 (0.388–0.407) | 19.5% | 7.8% |
| Baseline: frozen ResNet-50 + LR, MegaDetector crops | 0.702 | 0.498 (0.488–0.509) | 12.7% | 3.9% |
| EfficientNet-B0 fine-tuned, MegaDetector crops | 0.814 | 0.585 (0.576–0.595) | 10.2% | 3.9% |
| **ResNet-50 fine-tuned, MegaDetector crops (deployed)** | **0.798** | **0.587 (0.576–0.596)** | **5.8%** | 5.2% |

![Dumbbell chart of seen vs unseen macro-F1 for five models](figures/results_dumbbell.png)
*Figure 4. Seen-camera vs. unseen-camera macro-F1. Each step helps on both, but the gap of about 0.21 does not close.*

For the crop rows, the detection cutoff and fallback were chosen on unseen-location validation for each model, as in an offline benchmark. The deployed app uses a fixed cutoff of 0.2 instead (Section 5.4), and the external tests in Section 5.5 are scored exactly as deployed.

The results separate into four findings.

**Finding the animal is the biggest single gain.** Moving from full frames to detector crops raised the frozen baseline from 0.330 to 0.498 and the fine-tuned EfficientNet-B0 from 0.397 to 0.585. Most CCT frames show a small animal in a large scene, and cropping lets the classifier spend its 224 pixels on the animal.

**Fine-tuning adds a further, separate gain.** With the input held fixed (MegaDetector crops, same ResNet-50 backbone), fine-tuning raised unseen-test macro-F1 from 0.498 to 0.587 and cut bobcat→cat errors from 12.7% to 5.8%.

**Fine-tuning on full frames made the lookalike problem worse before cropping fixed it.** The full-frame EfficientNet-B0 beat the baseline overall (0.397 vs. 0.330) but called 19.5% of unseen-camera bobcats house cats, up from 8.7%. Once the model saw the animal instead of the scene, that rate fell to 10.2% for EfficientNet-B0 and 5.8% for ResNet-50.

**The camera gap remains.** Every model scores about 0.21 lower on unseen cameras than on seen ones. Cropping raised both sides almost equally. I had pre-registered the crop experiment as a test of whether the gap comes from background; by the rule as written the result counted as "supported," but the gap shrank only from 0.229 to 0.216, so I read it as "finding the animal helps everywhere" rather than "removing background closes the gap." The rule set no minimum size for the reduction, and I reported that weakness rather than rewriting the rule afterward.

### 5.2 ResNet-50 vs. EfficientNet-B0

The two proposed models tie on overall unseen-test macro-F1 (0.587 vs. 0.585, overlapping intervals). They differ on the spotlight pair, and the difference is consistent everywhere I measured it:

| Evaluation | ResNet-50 macro-F1 | EfficientNet-B0 macro-F1 | ResNet-50 bobcat→cat | EfficientNet-B0 bobcat→cat |
|---|---|---|---:|---:|
| CCT unseen-location val (decision set) | 0.550 (0.478–0.608) | 0.511 (0.456–0.568) | 6.0% | 9.0% |
| CCT unseen-location test | 0.587 | 0.585 | 5.8% | 10.2% |
| Felidae (external, unseen by all models) | 0.549 (0.522–0.628) | 0.539 (0.510–0.618) | 8.4% | 13.7% |
| ENA24 (external) | 0.633 (0.608–0.657) | 0.611 (0.585–0.632) | 7.3% | 8.3% |

The app first shipped with EfficientNet-B0, following a deployment rule I had set in advance. After both crop models finished, I moved the app to ResNet-50 on validation evidence: fewer bobcats called house cats (6.0% vs. 9.0%) and higher macro-F1, at a cost of about 36 ms more CPU time per crop (57 vs. 21 ms), which is small next to MegaDetector's ~2 s. ResNet-50 is never behind EfficientNet-B0 overall on any set and always has the lower bobcat→cat rate. Its cost shows up on ENA24, where it calls more house cats bobcats (14.3% vs. 11.7%).

### 5.3 Ablations and checks

| Experiment (rule written before running) | Result | Decision |
|---|---|---|
| Held-out-camera validation (cameras 51, 90, 108) instead of official seen-camera validation | 0.298 vs. 0.307 unseen val; test 0.374 vs. 0.397 | No switch: better model selection did not close the gap |
| Crop to the human-drawn box (upper bound for localization) | 0.579 unseen test vs. 0.397 full frame | Add a detector stage |
| MegaDetector boxes vs. human boxes | 0.587 vs. 0.587 unseen test | Detector is as good as human boxes here (optimistic; it saw CCT in training) |
| Crop-size cap at inference, none to 64 px (EfficientNet-B0) | Best cap 0.510 vs. 0.505 none, unseen val | Tie: no cap |
| Random crop-shrink augmentation (EfficientNet-B0) | 0.511 vs. 0.505 unseen val (CI 0.456–0.568) | Kept; within noise, modestly better on close-ups |
| Unweighted vs. weighted loss (ResNet-50) | 0.552 vs. 0.550 unseen val; 0.593 vs. 0.587 unseen test | Tie overall; kept weighted |

The loss ablation behaved as I predicted in writing beforehand: without class weights, rare classes lost recall and gained precision (bird recall 0.31 vs. 0.43, rodent 0.02 vs. 0.09) while common classes gained recall (opossum 0.88 vs. 0.81). Weighting trades errors between common and rare classes rather than improving the total. I kept the weighted model because it finds more rare animals and makes fewer bobcat→cat mistakes (5.8% vs. 7.6%).

### 5.4 Choosing the detection cutoff

The CCT-20 benchmark has no empty frames, so it cannot reward a "no animal" answer: on validation, cropping every frame (cutoff 0.05) scored best. A real user will upload empty frames, so I measured the trade-off on 125,745 frames labeled empty in the full Caltech release. At MegaDetector's documented typical cutoff of 0.2, 7.4% of empty frames are flagged as animals and 88.6% of animal images are found; raising it to 0.5 cuts false alarms to 2.2% but loses rodents first (68% found at 0.2, 56% at 0.5). I set the app at 0.2. On unseen-location validation this costs a little against "always crop" (0.523 vs. 0.550 macro-F1), which I accept in exchange for an honest "no confident animal" answer on empty frames.

![Line chart of animals found and empty-frame false alarms by detection cutoff](figures/cutoff_tradeoff.png)
*Figure 5. Animals found vs. false alarms on empty frames, by MegaDetector cutoff.*

### 5.5 External tests

Both external sets were scored with the app pipeline exactly as deployed (MegaDetector live, cutoff 0.2, full-frame fallback). On Felidae, which no model in the pipeline had seen, it scored 0.549 macro-F1, close to its 0.587 on unseen CCT cameras, and far above the full-frame model alone (0.273). MegaDetector found an animal in 97.6% of photos. Bobcat recall was 0.61. On ENA24 it scored 0.633 (full-frame model alone: 0.322), with house-cat recall of 0.47 and bobcat recall of 0.56. The pipeline transfers to new regions at about the level it reaches on new CCT cameras, which suggests the unseen-camera test is a fair estimate of real-world performance.

## 6. Failure analysis

![Row-normalized confusion matrix for the deployed model on the unseen-location test set](figures/cm_resnet50_unseen_test.png)
*Figure 6. Confusion matrix of the deployed pipeline on the unseen-location test set (row-normalized, % of true class).*

The failures fall into two groups: systematic errors that show up across thousands of test images, and robustness or scope limits that I found by testing the app directly.

### 6.1 Systematic errors

**New cameras are the largest failure.** Every model loses about 0.21 macro-F1 moving from seen to unseen cameras (Section 5.1). Cropping, augmentation and a held-out-camera validation scheme (Section 5.3) each failed to close the gap, which points to the training data: 10 cameras cannot show a model the full range of backgrounds, angles and lighting it will meet.

**House cats from new cameras are the weakest spotlight class.** Cat recall on unseen CCT cameras is 0.51, and on ENA24 0.47; ENA24 cats are most often called bobcat (43), dog (31) or skunk (23). Size augmentation did not fix this. The most likely cause is the training data itself: five cameras, three-quarters from one. More cameras with cats would help more than any change to the model.

**Squirrel acts as a catch-all.** On unseen cameras, 34% of birds and 17% of cats are called squirrel, and squirrel precision is 0.51 against recall 0.84. It appears to absorb crops the model cannot place.

**Rodents are close to unlearnable here.** Rodent F1 on the unseen test is 0.014 (58 images); on Felidae rodent recall is 0.36, usually confused with rabbit. Rodents are often tiny in frame, MegaDetector misses about a third of them, and the unweighted ablation showed the problem is data, not the loss.

**Infrared is harder than color.** On the unseen test, IR macro-F1 is 0.495 vs. 0.539 for color frames.

**When detection fails, the fallback is weak.** At the app's 0.2 cutoff MegaDetector finds about 89% of CCT animals, and fewer for small classes (rodents 68%, birds 82%). The remaining photos go to the full-frame model, which scored only 0.273 on Felidae and 0.322 on ENA24.

**Optimistic detection numbers.** MegaDetector was trained on data that included Caltech Camera Traps and ENA24, and its boxes agree with the human boxes about equally well on training and test splits (median IoU 0.86–0.92). The detection results on those sets are therefore optimistic. Felidae, which postdates the detector, is the clean check, and it held up (97.6% of animals found).

### 6.2 Robustness and scope limits found by testing the app

**Grad-CAM shows both good and bad reasoning.** On correct bobcats the heatmap sits on the body, including a bobcat mostly hidden in rocks. On an infrared house cat from camera 78 that the model calls dog (82%), the heat splits into two separate patches instead of covering the animal's body, a sign that the model is not keying on the cat's shape.

![Three Grad-CAM heatmaps: two correct bobcats and an infrared house cat misclassified as dog](figures/gradcam_examples.jpg)
*Figure 7. Grad-CAM from the app on unseen-camera photos.*

**Out-of-scope inputs.** The model was trained only on outdoor trail-camera photos, and indoor phone photos show how it behaves outside that world. A fluffy house cat on a wood floor was boxed correctly (MegaDetector 0.87), but the classifier spread its probability across raccoon (39%), bobcat (27%) and bird (25%), and the Grad-CAM heat fell beside the cat rather than on it. Because the top probability was below 60%, the app showed its "Not sure" note instead of a confident label, which is the behavior I want for an unfamiliar photo.

![App screenshot: indoor house cat photo; top guesses raccoon 39%, bobcat 27%, bird 25%, and a Not sure note](figures/app_out_of_scope.jpg)
*Figure 8. An indoor house cat in the deployed app: no class stands out, so the app answers "Not sure."*

The safeguard does not always fire. A second indoor photo, of a black-and-white house cat on a rug, was boxed correctly (0.96) but called dog at 100%, with Grad-CAM on the coat patches rather than the face; the Chonk-O-meter rated it a "chubby dog" at 96, because it scores whatever species the classifier predicts. Softmax confidence does not reliably signal when an input falls outside the training data, so I kept these as a documented scope limit; a CLIP check for "is this a trail-camera photo?" is a natural next step.

**Sensitivity to low-level image statistics.** The JPEG finding in Section 3 is a robustness limit in its own right: a change invisible to a person can flip a prediction. Photos from other camera brands, with different compression and sharpening, will be affected in ways the test sets do not fully capture.

**Close-ups from one camera.** In the crop-size check, the EfficientNet-B0 crop models classified close-up crops (larger than 120 px) on unseen-location validation correctly only 13–21% of the time, compared with about 81% on seen-camera close-ups. All 228 come from a single camera, so this is as much a property of that camera as of animal size.

## 7. Deployment

The app is a Gradio interface hosted on a Hugging Face Space: **https://huggingface.co/spaces/idaroselm/mild-vs-wild**.

**What is in the Space.** `app.py` (the full pipeline and interface), `requirements.txt` (torch, torchvision, `megadetector==10.0.28`, `open_clip_torch`, `spaces`, `huggingface_hub`), a README header that pins the Gradio SDK (6.31.0), `models/` with the two classifiers, and `examples/` with eight photos from unseen CCT cameras. The ResNet-50 is exported from its training checkpoint to a weights-only file without optimizer state (`crop.pt`, about 95 MB); the full-frame EfficientNet-B0 (`full.pt`) is 16 MB. MegaDetector's weights (about 280 MB) download from its official release on first start. I upload changes with the Hugging Face CLI (`hf upload`), and each upload rebuilds the Space.

**Hardware.** The Space runs on ZeroGPU. CPU Basic was not available to select when I created it, so the prediction function is wrapped in `spaces.GPU(duration=20)`, which attaches a GPU only while a prediction runs. Outside the Space, the same code falls back to Apple MPS or CPU automatically, so one `app.py` serves both cases.

**What runs on each request.** MegaDetector runs live on the full-resolution upload. If it finds an animal at 0.2 or above, the crop goes to the ResNet-50, then Grad-CAM and the Chonk-O-meter run on that crop. Otherwise the full-frame EfficientNet-B0 gives its guess with a "No confident animal detected" note. The status line reports the detector confidence, which model answered, and the time taken.

**Latency.** On the Space a typical photo takes about 0.4 s once the GPU is attached. The first request after the Space has been idle takes longer while it wakes and loads the models. On a 2-core CPU, MegaDetector takes about 2.2 s per photo and the ResNet-50 about 57 ms per crop, so a CPU-only deployment stays usable at roughly 2–3 s per photo.

**Interface.** The left column holds the upload box, the eight sample photos (labeled "it gets some of them wrong") and the Chonk-O-meter; the right column shows the detected box, the Grad-CAM heatmap, the top-3 species, the status line, the lookalike or "Not sure" alert and a "Was this right?" form. The layout is designed to fit on one laptop screen.

**Feedback and privacy.** The feedback form saves the prediction, its probability, the second guess, the detector confidence, whether the user said it was right and their correction, but never the photo. On the deployed Space these rows are written to its temporary disk and are lost when it restarts, so the form currently demonstrates the feedback loop rather than collecting data. `app.py` can already commit the rows to a private Hugging Face dataset every few minutes once a dataset name and token are added to the Space's settings.

**Running locally (backup).**

```bash
cd app
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt gradio   # the Space supplies Gradio; install it locally
python app.py                            # opens at http://127.0.0.1:7860
```

## 8. Limitations and future work

The model is trained on 10 cameras from one region and inherits their habits: one camera supplies most of its house cats, and the unseen-validation decisions rest on a single camera. The clearest next step is more cat data from more places, for example by fine-tuning on a labeled subset of ENA24 and evaluating on Felidae, which would keep a clean external test. An out-of-scope check (CLIP or an energy-based score) would let the app decline indoor and non-trail-camera photos instead of answering with 100% confidence. Burst-level prediction, which already scores higher than single frames (0.653 vs. 0.587 on the unseen test), would suit real users who upload sequences. Finally, connecting the feedback form to a private dataset (already supported in `app.py`) would let user corrections become a source of new labeled data.

## 9. My contribution

This was an individual project. I chose the topic and the cat-vs-bobcat framing, chose CCT-20 for its seen/unseen camera splits, and set the overall approach: transfer learning from ImageNet, measured against a frozen-feature baseline, with two architectures of different size and design (ResNet-50 and EfficientNet-B0) compared on the same recipe. I also designed the Chonk-O-meter and decided its scope as a labeled novelty.

The approach changed twice, both times from questions I raised. After the first fine-tuning results, I asked whether cropping to the animal's bounding box should be part of the pipeline and whether the system should become detector-then-classifier. I chose to wait for the crop experiment before deciding, and added the MegaDetector stage only once validation supported it. Later, I asked where to find other trail-camera data, which became the Felidae and ENA24 external tests; I confirmed they would be used for evaluation only. I also proposed testing a second data-splitting strategy, which became the held-out-camera experiment.

I ran every experiment on my own laptop, close to six hours of fine-tuning across six runs, and checked each output against the proposal and the earlier runs, including catching a one-image discrepancy in the bobcat count. Before each experiment I settled on a written decision rule, drafted with Claude and recorded in the README, and applied it as written, including when it told me not to switch models. I chose the 0.2 detection cutoff after reviewing the empty-frame trade-off, and I made the final decision to move the app from EfficientNet-B0 to ResNet-50 on validation evidence.

Several findings came from testing the app myself. Comparing app predictions with the offline evaluation led to the JPEG re-encoding finding. Running the app on trail-camera photos of house cats from the internet led to the size-shortcut diagnosis and the crop-shrink augmentation. Uploading a photo of a house cat at home produced the out-of-scope example. I created and deployed the Hugging Face Space and directed the one-screen layout.

## 10. Use of generative AI

Claude (Anthropic) was the only AI tool I used. The project's code was written with AI assistance: Claude wrote the scripts and the app from my specifications and decisions, and I ran, tested and reviewed them. I kept a dated log of every use with three columns: what I asked for, what it produced, and what I did myself.

**What Claude produced.** Python scripts for the data pipeline, baseline, fine-tuning, detector evaluation, empty-frame analysis, crop-size check and external tests; the Gradio app, including Grad-CAM and the Chonk-O-meter; first drafts of analysis of my results; the README decision notes; the figures added for this report; and a first draft of this report, which I then edited.

**What I did myself.** I made every design and model decision listed in Section 9, ran all code on my machine, and checked results against the source reports before accepting any interpretation. I reported errors back when scripts failed (a device-transfer error in the shared training code, missing ids and unreadable files in the external datasets, a CLIP weight mismatch), and those reports led to the fixes. Not every AI claim held up. An early estimate that ResNet-50 would be about ten times slower than EfficientNet-B0 was based on raw compute; measured CPU time was 57 vs. 21 ms per crop, which changed the deployment trade-off. That is why I treated AI interpretations as drafts to check, not conclusions.

**How I kept it honest.** The pre-registered rules were the main safeguard: writing the decision before the result existed meant neither I nor the assistant could shape a conclusion to fit the numbers. Every number in this report comes from a report file generated by my own runs.

## References

- Beery, S., Van Horn, G., & Perona, P. (2018). Recognition in terra incognita. *ECCV 2018*.
- Beery, S., Morris, D., & Yang, S. (2019). Efficient pipeline for camera trap image review. *arXiv:1907.06772*.
- Granados et al. (2024). *Wildlife Biology*, e01290 (Felidae Conservation Fund camera traps). Data: LILA BC, CDLA-Permissive 1.0.
- He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. *CVPR 2016*.
- Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. *ICLR 2019*.
- Loss, S. R., Will, T., & Marra, P. P. (2013). The impact of free-ranging domestic cats on wildlife of the United States. *Nature Communications*, 4, 1396.
- Norouzzadeh, M. S., et al. (2018). Automatically identifying, counting, and describing wild animals in camera-trap images with deep learning. *PNAS*, 115(25), E5716–E5725.
- Radford, A., et al. (2021). Learning transferable visual models from natural language supervision. *ICML 2021*.
- Selvaraju, R. R., et al. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. *ICCV 2017*.
- Tan, M., & Le, Q. V. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. *ICML 2019*.
- Yousif, H., Kays, R., & He, Z. (2019). Dynamic programming selection of object proposals for sequence-level animal species classification in the wild. *IEEE Transactions on Circuits and Systems for Video Technology*.

