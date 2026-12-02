# Mild vs. Wild: Camera-Trap Species Classification with Transfer Learning

DS 5660 Deep Learning final project, Ida Metiam. A 12-class species classifier for camera-trap images
(Caltech Camera Traps, CCT-20), with house cat vs. bobcat as the spotlight pair, deployed as a Gradio app.

**Try it:** https://huggingface.co/spaces/idaroselm/mild-vs-wild  ·  **Report:** [report/Mild_vs_Wild_Report.md](report/Mild_vs_Wild_Report.md)

![Pipeline](report/figures/pipeline.png)

MegaDetector v5a finds the animal, a fine-tuned ResNet-50 names it from the crop, and the app shows the top-3 species,
a Grad-CAM heatmap and a cat/bobcat lookalike alert. On cameras never seen in training the pipeline reaches macro-F1
0.587 (0.576–0.596), up from 0.330 for a frozen-feature baseline, and 0.549 on an independent Felidae Conservation Fund
test set. Data, checkpoints and model weights are not in this repository (see `.gitignore`); the deployed weights live
on the Hugging Face Space.

## Project status

| Phase | Script | Status |
|---|---|---|
| 0. Environment | `00_check_env.py` | done |
| 1. Data pipeline | `01_prepare_data.py` | done: 53,535 images, 12 classes |
| 1b. Exploratory figures | `02_eda.py` | done |
| 2. Baseline: frozen ResNet-50 + logistic regression | `03_baseline.py` | done: unseen-location test macro-F1 0.330 |
| 3. Proposed A: fine-tuned ResNet-50 | `04_finetune.py --arch resnet50 --crop bbox --scale-aug` | done: unseen-location test macro-F1 0.587 with MegaDetector boxes (86 min) |
| 4. Proposed B: fine-tuned EfficientNet-B0 | `04_finetune.py --arch efficientnet_b0 [--crop bbox --scale-aug]` | done: full frame 0.397; crops + size aug 0.585 unseen-location test with MegaDetector boxes |
| 5. Ablations | `--val-cameras 51,90,108` done (unseen test 0.374); `--crop bbox` done (0.579, human boxes); `--scale-aug` done; crop baseline done (0.498); `--no-weighted` done (tie: 0.552 vs. 0.550 unseen val) | done |
| 5b. Detector + classifier (MegaDetector v5a boxes) | `05_detector_eval.py` | done: unseen test 0.581 (optimistic; detector saw CCT) |
| 6. Evaluation and error analysis | `08_external_test.py`, Grad-CAM in app | done: external tests Felidae 0.549, ENA24 0.633; out-of-scope pet-photo example |
| 7. Gradio app on Hugging Face Spaces | `app/app.py` | prototype-7.2 live (ZeroGPU, private): detector → ResNet-50 crop model, top-3, Grad-CAM, lookalike alert, not-sure note, Chonk-O-meter, feedback; make public before the demo |
| 8. Report (.md) and video (.mp4) | `report/` | report drafted; video to do |

## Step 0: environment (about 10 min)

From this folder in Terminal:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python 00_check_env.py          # want: "MPS available: True" and no MISSING
```

If `torch` won't install on your Python version, install Python 3.12 (`brew install python@3.12`)
and use `python3.12 -m venv .venv` instead.

## Step 1: download the data (6 GB; let it run in the background)

```bash
mkdir -p data/raw && cd data/raw
curl -L -C - -O https://storage.googleapis.com/public-datasets-lila/caltechcameratraps/eccv_18_annotations.tar.gz
curl -L -C - -O https://storage.googleapis.com/public-datasets-lila/caltechcameratraps/eccv_18_all_images_sm.tar.gz
tar -xzf eccv_18_annotations.tar.gz
tar -xzf eccv_18_all_images_sm.tar.gz
cd ../..
```

`-C -` resumes an interrupted download. After extracting, you can delete the two `.tar.gz` files.
Source: https://lila.science/datasets/caltech-camera-traps (CDLA-Permissive 1.0; cite Beery et al., ECCV 2018).

## Step 2: build the manifest and resized images

```bash
python 01_prepare_data.py --limit 300   # 1-minute smoke test first
python 01_prepare_data.py               # full run (about 5-15 min)
```

Outputs: `data/manifest.csv`, `data/images_256/`, `data/classes.json`, `data/class_weights.json`,
`reports/data_summary.md`.

**Check before moving on:** the cat and bobcat rows in `reports/data_summary.md` should match the
proposal (train: cat 1,287 / 430 / 5, bobcat 786 / 324 / 8). Small differences can come from images
whose boxes disagree on species; the summary lists how many were set aside.

## Step 3: exploratory figures

```bash
python 02_eda.py
```

Saves four figures to `figures/` for the report: class counts, infrared share by class,
cat and bobcat images by camera, and a sample grid.

## Step 4: baseline (frozen ResNet-50 + logistic regression)

```bash
python 03_baseline.py
```

Downloads the ImageNet ResNet-50 weights once (about 100 MB), turns every image into a 2,048-number
feature vector (about 10-20 min the first time, cached in `data/features/`), then fits logistic
regression and picks its regularization strength on the seen-location validation set (a few minutes).

Outputs: `reports/baseline_results.md` (summary and per-class tables), `results/baseline_predictions.csv`,
`figures/cm_baseline_cis_test.png`, `figures/cm_baseline_trans_test.png`.

Shared code lives in `common.py` (data loading, transforms, metrics) so every model is scored the same way.

## Step 5: fine-tuning (Proposed B first, then Proposed A)

```bash
python 04_finetune.py --arch efficientnet_b0 --smoke      # ~2-5 min end-to-end check on a tiny subset
python 04_finetune.py --arch efficientnet_b0              # Proposed B (the model we plan to deploy)
python 04_finetune.py --arch resnet50                     # Proposed A (slower: check the timing line first)
```

- Two phases: the new 12-class layer alone for 2 epochs, then all layers for up to 12 epochs with early stopping
  (patience 3) on seen-location validation macro-F1.
- After epoch 1 it prints how long an epoch takes and the worst-case total. Plug the laptop in and keep it awake
  (`caffeinate -i python 04_finetune.py ...` stops the Mac from sleeping during a run).
- Interrupted? Rerun the same command with `--resume`; it continues from `checkpoints/<run>/last.pt`.
- Outputs per run: `reports/<run>_results.md`, `results/<run>_predictions.csv`, `results/<run>_history.csv`,
  `figures/cm_<run>_*.png`, `figures/curve_<run>_loss.png` and `_val.png`, plus a row in `reports/model_comparison.md`.
- The best weights are in `checkpoints/<run>/best.pt` (this is what the app will load).

Ablations (run on the better of the two models, after both main runs):

```bash
python 04_finetune.py --arch efficientnet_b0 --no-weighted          # loss weighting on/off
python 04_finetune.py --arch efficientnet_b0 --crop bbox --preview-crops   # look at the crops first
python 04_finetune.py --arch efficientnet_b0 --crop bbox            # crop around the animal box
```

Validation-split experiment (held-out cameras instead of the official seen-location validation set):

```bash
caffeinate -i python 04_finetune.py --arch efficientnet_b0 --val-cameras 51,90,108
```

Cameras 51, 90 and 108 (1,538 training images, 11% of training; 174 cats, 195 bobcats, 11 of 12 classes,
no cars) are removed from training and used for validation and early stopping. Camera 38 (74% of training
cats) and camera 120 (all training cars) cannot be held out. Class weights are recomputed for the reduced
training set. Compare with `efficientnet_b0_weighted_full` on the same two test sets; note the two runs differ in
both training data (10 vs. 7 cameras) and validation set.

The box crop uses the dataset's ground-truth boxes, also at test time, so it is an upper bound on what
better localization could give (the app would need a detector to do this on new photos).
7,797 images have no box and fall back to the full frame.

## Decisions fixed before seeing results (recorded 2026-10-15, 15:00 UTC)

Written while `efficientnet_b0_weighted_full_valcams51-90-108` was still training, before any of its
results existed, so the comparison cannot be tuned to the outcome.

1. **Deployed model (rule chosen in advance).** The app uses `efficientnet_b0_weighted_full` by default.
   It switches to `efficientnet_b0_weighted_full_valcams51-90-108` **only if** the held-out-camera run's
   macro-F1 on the official **unseen-location validation** set has a 95% confidence interval (burst bootstrap)
   lying entirely above the default model's interval, which is 0.307 (0.274–0.351). Overlapping intervals
   mean no switch. The unseen-location validation set had not been used for any decision before this;
   the default model's score on it was already visible in its printed output.
2. **Both runs are reported** on both test sets, whichever turns out better.
3. **Headline metric:** macro-F1 on the unseen-location test set. From here on the test sets are used only
   to report results, never to choose models, settings or further experiments.
4. **Disclosure:** the held-out-camera experiment and the random-grayscale augmentation were added after
   seeing the baseline's test results (the seen-vs-unseen gap and the "opossum default guess").
5. **Caveat:** for the held-out-camera run, cameras 51, 90 and 108 appear in the seen-location test set but
   not in its training data, so its seen-location test score is not directly comparable with the other runs.
   The unseen-location test set is clean for every run.

**Outcome of rule 1 (applied 2026-10-15 after the run finished):** the held-out-camera run scored 0.298
(0.261–0.340) on the unseen-location validation set vs. 0.307 (0.274–0.351) for the default. Lower, with
overlapping intervals, so **no switch: the app uses `efficientnet_b0_weighted_full`.**

### Bounding-box crop ablation (recorded 2026-10-15, before the run)

Question: is the seen-vs-unseen camera gap caused by the model using backgrounds? Cropping to the animal
removes most of the background, so it tests that directly. Default run for comparison
(`efficientnet_b0_weighted_full`): unseen-location test 0.397 (0.388–0.407), seen-location test 0.626,
gap 0.229.

6. **What counts as support.** The background explanation is *supported* if the crop run's unseen-location
   test macro-F1 interval lies entirely above 0.407 **and** its gap (seen test minus unseen test) is below
   0.229. It is *not supported* if the unseen-location score does not rise (interval overlaps or is lower)
   and the gap stays at 0.229 or more. Anything else is reported as mixed.
7. **Not a deployment candidate.** The crops use the dataset's own boxes, also at test time, so the result
   is an upper bound ("oracle" localization). The app cannot use it without an animal detector, so the
   deployed model stays `efficientnet_b0_weighted_full` whatever this run scores.
8. **Known limits, reported with the result.** About 15% of images (7,797) have no box and use the full
   frame. Crops are cut from the 256 px images, so very small animals are enlarged and blurry
   (checked in `figures/bbox_crop_preview.png`).

**Outcome of rule 6 (applied 2026-10-15 after the run finished):** `efficientnet_b0_weighted_bbox` scored
0.579 (0.568–0.588) on the unseen-location test set and 0.795 on the seen-location test set, a gap of 0.216.
By the rule as written this counts as **supported** (interval above 0.407, gap below 0.229). But the gap
shrank by only 0.013, which is small next to the intervals: crops raised *both* test sets by about 0.17–0.18.
On images that have a box, the gap is 0.234 (full frame) vs. 0.226 (crops). So the main finding is that
**finding the animal helps everywhere**, more than that removing background closes the camera gap. The
rule set no minimum size for the gap reduction; that weakness is reported, not fixed after the fact.
Other notes: best epoch was the last one (14), so the run may still have been improving; images without a
box score poorly for every model (unseen-location test accuracy 0.19 full frame, 0.22 crops).

### Detector decision (recorded 2026-10-15, after the crop results)

9. **Decision: add a detector stage (MegaDetector v5a → crop classifier).** Made *after* seeing the crop
   run, based on validation only: unseen-location val macro-F1 0.492 (0.438–0.552) with human-box crops vs.
   0.307 (0.274–0.351) full frame. The test sets played no part.
10. **How it is tested.** `05_detector_eval.py` reuses the crop model unchanged and swaps human boxes for
    LILA's precomputed MegaDetector v5a boxes. The confidence cutoff (below it: full frame) is chosen on
    unseen-location val only. Reported side by side: full frame / MegaDetector box / human box.
11. **Contamination caveat.** MegaDetector's training data included Caltech Camera Traps (listed for MDv3
    and carried into v4/v5), so its boxes on our test images may be better than on new photos. The script
    reports box agreement (IoU) with the human boxes on every split; the result is treated as optimistic.

**Outcome of the detector test (`05_detector_eval.py`, 2026-10-15).** Chosen on unseen-location val: cutoff
0.0, fallback (a); fallbacks (a) and (b) tied at 0.505, and every cutoff from 0 to 0.4 is within 0.012.
Unseen-location test macro-F1: full-frame model 0.397 → **MegaDetector + crop model 0.581 (0.570–0.592)**,
the same as human boxes (0.579). Seen-location test 0.802, so the seen-vs-unseen gap stays at about 0.22.
MegaDetector boxes match the human boxes about equally well on training and test splits (median IoU
0.86–0.92), consistent with it having seen these images, so the 0.581 is treated as optimistic. It also
finds an animal in 53–100% of frames that have no human box (unseen-location test accuracy on those frames:
0.22 with human-box fallback, 0.28 with MegaDetector). The crop model must not be used on whole frames
(unseen-location test 0.268 that way). **Limit:** our 12 classes contain no empty frames, so this benchmark
cannot reward a "no animal found" answer; the app's cutoff is a separate deployment choice (see below).

### App detection cutoff (decided 2026-10-20)

12. **App setting: MegaDetector animal confidence ≥ 0.2 → crop + crop model; below 0.2 → "No confident animal
    detected" plus the full-frame model's guess.** 0.2 is MegaDetector's documented typical cutoff, not a value
    tuned here. Checked with `06_empty_frames.py` on the full Caltech Camera Traps release (125,745 frames
    labeled empty, 50,922 animal images from our classes): at 0.2, 7.4% of empty frames are flagged as an
    animal and 88.6% of animal images are found (87.8% on the unseen-location test set); unseen-location val
    macro-F1 0.491 vs. 0.505 for "always crop". Higher cutoffs cut false alarms further (0.5: 2.2%) but lose
    rodents first (68% found at 0.2, 56% at 0.5) and cost validation score (0.472). Caveats: MegaDetector saw
    these images in training, and empty frames on our 10 training cameras are flagged more often (17.7% at
    0.2, 2,130 frames), possibly label noise in sequence-level "empty" labels. See `reports/empty_frames.md`.

### App prototype notes (2026-11-05)

13. **The app must reproduce the training preprocessing exactly, including a JPEG re-encode.** Training images were
    resized to 256 px and saved as JPEG (quality 90) by `01_prepare_data.py`. Skipping that save changes pixels by
    only about 2.4 levels on average (0-255 scale), yet it flipped predictions while testing: one unseen-camera cat
    went from cat 0.98 to dog 0.93, and the two "tricky" bobcats changed rank order. The app now re-encodes at
    quality 90 and matches the evaluation predictions. Report point: the classifier is sensitive to low-level
    image statistics (compression artifacts), a robustness limit worth one test in the error analysis.
14. **App detector runs live** (MegaDetector v5a, about 2.2 s per photo on a 2-core CPU), not from precomputed
    results. Its boxes on the sample photos match LILA's precomputed boxes closely (coordinates within about 0.005).

### Close-up animals and crop size (recorded 2026-11-05, before running 07_scale_check.py and the --scale-aug run)

15. **Finding.** A close-up trail-camera house cat (from the internet, a different camera brand) was boxed correctly
    by MegaDetector (0.96) but classified as raccoon (92%). Shrinking the same crop to about 64 px made it "cat".
    In training, crops larger than 120 px (in the 256 px image) are mostly coyotes (30% of close-up infrared crops),
    raccoons (19%) and dogs (14%), and only 10% of cat crops are that large: animal size and sharpness are a likely
    species shortcut.
16. **Quick test (no retraining):** `07_scale_check.py` shrinks crops above a size cap (none, 160, 128, 112, 96,
    80, 64 px). Rule set before running: the app uses the cap with the best unseen-location val macro-F1; "no cap"
    wins ties within 0.005. Validation sets only.
17. **Proper fix:** `04_finetune.py --crop bbox --scale-aug` randomly shrinks training crops (probability 0.5,
    shorter side 32 px to full size) so size stops being a cue. It replaces the app's crop model only if its
    unseen-location val macro-F1 (with MegaDetector boxes) is at least as good as the current model's 0.505.
18. **Internet photos are development photos, not a test set.** Before the report, collect a fresh set of
    trail-camera photos that are only evaluated, never used to tune anything.

**Outcome of rule 16 (07_scale_check.py, 2026-11-06):** best cap 112 px scored 0.510 on unseen-location val vs.
0.505 with no cap, a tie under the rule, so **the app uses no cap** (`MAX_SIDE = None`). Seen-location val barely
moves (0.816-0.831). Close-ups on unseen-location val are classified badly (12.7% accuracy, n = 228, vs. 81.9% on
seen-location val close-ups), but all 228 come from a single camera (125) and the errors are scattered (bobcats
called rabbit or squirrel, dogs called cat or rabbit), so this is a camera-125 problem as much as a size problem.
Capping lifts that subset only to 14-18%. The size question is left to the `--scale-aug` retraining.

**Outcome of rule 17 (2026-11-06): the app's crop model is now `efficientnet_b0_weighted_bbox_scaleaug`.**
With MegaDetector boxes, unseen-location val macro-F1 is 0.511 at its best setting (vs. 0.505 for the original
crop model) and 0.498 at the app's setting (cutoff 0.2, full-frame fallback; vs. 0.491), so the rule says switch.
The gain is within noise (95% interval 0.456-0.568). Unseen-location test, reported only: 0.585 (0.576-0.595) vs.
0.581. On the app's sample photos the switch is mixed: one infrared cat (camera 78) changed from cat 97% to
squirrel 75%, the two bobcats it calls cat became more confident, and the internet close-up cat moved from
raccoon 92% / cat 5% to raccoon 77% / cat 16%. Conclusion for the report: size augmentation does not fix cats
from new cameras; the likely cause is the narrow cat training data (5 cameras, about 74% from camera 38).
`07_scale_check.py` with both models (top MegaDetector box, no cutoff): unseen-location val 0.498 (new) vs. 0.505
(original), seen-location val 0.814 vs. 0.828, close-ups on unseen-location val 17.5% vs. 12.7% (n = 228, one
camera). No cap for either model. Taken together the two models are indistinguishable overall; the new one is
modestly better on close-ups.

### Proposed A vs. B (recorded 2026-11-06)

19. **ResNet-50 vs. EfficientNet-B0, same recipe** (crops, size augmentation, class weights; MegaDetector boxes):
    unseen-location val macro-F1 0.550 (0.478-0.608) vs. 0.511 (0.456-0.568); at the app setting (cutoff 0.2,
    full-frame fallback) 0.523 vs. 0.498; bobcat→cat on unseen-location val 6.0% vs. 9.0%. Test sets, reported
    only: unseen 0.587 vs. 0.585, seen 0.798 vs. 0.814, unseen bobcat→cat 5.8% vs. 10.2%. Training 86 vs. 46 min;
    CPU inference about 57 vs. 21 ms per crop (2 threads), small next to MegaDetector's ~2 s; weights about 98 vs.
    16 MB. No switching rule was set in advance and the test results were already visible when this was recorded,
    so any change of the app's model must be justified on validation and disclosed as such.

20. **Decision (2026-11-06, Ida): the app's crop model is now ResNet-50** (`resnet50_weighted_bbox_scaleaug`).
    Overall accuracy is a tie; the choice rests on validation: bobcat→cat 6.0% vs. 9.0% on unseen-location val,
    macro-F1 0.550 vs. 0.511 (0.523 vs. 0.498 at the app setting), at about 36 ms extra per photo next to
    MegaDetector's ~2 s. Disclosed: no switching rule was set in advance and test results were already visible.
    The full-frame fallback stays EfficientNet-B0. Talking points: the Claude Doc "Mild vs. Wild: Model Choice
    Talking Points". On the app's samples ResNet-50 gets both "tricky" bobcats right (one with the lookalike alert)
    and misreads the camera-78 infrared cat as dog (82%); on the internet close-up cat (a development photo, not a
    test) it says cat 93%.

21. **Baseline on crops** (`03_baseline.py --crop bbox`, added 2026-11-06 for a clean baseline → fine-tuned
    comparison in the crop pipeline): same frozen ResNet-50 + logistic regression procedure, C chosen on
    seen-location val, nothing re-tuned. Evaluated with human boxes and with MegaDetector's top box.
    **Result (2026-11-06):** with MegaDetector boxes, unseen-location val 0.365 vs. 0.550 for fine-tuned ResNet-50;
    unseen-location test 0.498 (0.488-0.509) vs. 0.587; seen-location test 0.702 vs. 0.798; bobcat→cat on
    unseen-location test 12.7% vs. 5.8%. Same backbone and same input, so the gap is the gain from fine-tuning.

22. **External test set: Felidae Conservation Fund camera traps** (LILA BC, released March 2026; 216 cameras in the
    San Francisco Bay Area; CDLA-Permissive 1.0; cite Granados et al. 2024, Wildlife Biology e01290). Chosen
    because it is labeled, open, from new cameras, and newer than MegaDetector v5, so neither the detector nor the
    classifiers can have seen it. Rules set before downloading: test only, nothing tuned on it; one photo per burst,
    spread across cameras, fixed seed (this release has no burst ids, so bursts = same camera under 60 s apart); scored with the app pipeline exactly as deployed (`08_external_test.py`),
    with Proposed B scored alongside. It replaces hand-collected internet photos as the real-world test.
    **Result (2026-11-06; 1,109 photos, 204 cameras; 2 unreadable source files skipped):** MegaDetector found an
    animal in 97.6% of photos. Macro-F1 (camera bootstrap): app pipeline with ResNet-50 0.549 (0.522-0.628),
    EfficientNet-B0 0.539 (0.510-0.618), full-frame model alone 0.273 (0.252-0.318). Bobcats (n = 299): recall 0.61
    vs. 0.52, bobcat→cat 8.4% vs. 13.7%; the ResNet-50 bobcat advantage seen on CCT validation holds on a fully
    independent set. Bobcat errors: dog 27, coyote 26, cat 25, rabbit 17. Weakest class: rodent (0.36, often called
    rabbit). Only 1 house cat and 12 dogs in the sample (cat counts as 1 of 11 classes in macro-F1), so cat recall
    needs a second external set (ENA24).

23. **Second external test set: ENA24-detection** (eastern North America, LILA, CDLA-Permissive 1.0; cite Yousif,
    Kays & He 2019, IEEE TCSVT), for house cats, which Felidae lacks. Same rules: test only, nothing tuned, fixed
    seed, app pipeline as deployed (`08_external_test.py ... --dataset ena24`). Caveats set before running: the
    classifiers never saw it, but MegaDetector's training data included ENA24 (detection optimistic); the
    metadata has no camera or burst ids, so near-duplicate frames are possible and intervals bootstrap photos.
    **External sets are evaluation only: no retraining or fine-tuning on them.**
    **Result (2026-11-06; 1,499 photos):** MegaDetector found an animal in 93.4% (cars correctly not: 2%, so cars
    go to the full-frame model, 0.71 recall). Macro-F1 (photo bootstrap): ResNet-50 app 0.633 (0.608-0.657),
    EfficientNet-B0 0.611 (0.585-0.632), full-frame model alone 0.322 (0.301-0.342). House cats (n = 300): recall
    0.467 vs. 0.367, cat→bobcat 14.3% vs. 11.7%, cat precision 0.77 vs. 0.70; bobcats (n = 300): recall 0.563 vs.
    0.513, bobcat→cat 7.3% vs. 8.3%. Cats are most often called bobcat (43), dog (31), skunk (23). Full-frame alone
    calls 37% of cats "bobcat". Across CCT validation, Felidae and ENA24, ResNet-50 is never behind EfficientNet-B0
    overall and always has the lower bobcat→cat rate; its cost on ENA24 is a higher cat→bobcat rate.

24. **Chonk-O-meter (novelty, not graded; 2026-11-06).** Zero-shot CLIP ViT-B/32 (OpenAI weights, `-quickgelu`
    config to match them) compares the animal crop, cut from the full-resolution photo, with three "chubby" vs.
    three "skinny" prompts naming the predicted species; score = softmax share for "chubby" x 100. Not trained or
    evaluated. Scores on the 8 app samples: 1-47 (raccoon highest at 47, bobcats 10-40); a frontal bobcat close-up
    scored 79, likely from cheek fur and framing. It scores the predicted species, so a misclassified photo gets a
    score for the wrong animal.

25. **Out-of-scope example for the demo and report (2026-11-06):** an indoor phone photo of a black-and-white house
    cat lying on a rug. MegaDetector found it (0.96), but ResNet-50 said dog at 100%; Grad-CAM sits on the coat
    patches, not the face, and the Chonk-O-meter scored "chubby dog" 96. Shows the scope limit (trained only on
    outdoor trail-camera photos), overconfidence on unfamiliar inputs (the "Not sure" note never fires), and the
    feedback loop (answered No → cat). Decision: keep the app as is and use this as the out-of-scope example; a
    CLIP "is this a trail-camera photo?" warning is a possible later addition.

26. **Weighted vs. unweighted loss ablation (recorded 2026-11-17, before the run).** Run: `04_finetune.py --arch
    resnet50 --crop bbox --scale-aug --no-weighted`, scored with `05_detector_eval.py` (MegaDetector boxes),
    compared with the app's weighted ResNet-50 on unseen-location val (0.550 macro-F1, bobcat→cat 6.0%).
    It is an ablation only: the app keeps the weighted model. Expectation stated in advance: unweighted training
    raises accuracy on common classes (opossum, rabbit) and lowers recall on rare ones (rodent, skunk, bird), so
    macro-F1 should not rise; per-class recall and precision are reported for both.
    **Result (2026-11-18):** a tie overall. With MegaDetector boxes, unseen-location val macro-F1 0.552 unweighted
    vs. 0.550 weighted (app setting: 0.525 vs. 0.523); test, reported only: unseen 0.593 vs. 0.587, seen 0.813 vs.
    0.798. The class-level shift matched the expectation: without weights, rare classes lose recall and gain
    precision (unseen test, human boxes: bird recall 0.31 vs. 0.43, rodent 0.02 vs. 0.09, skunk precision 0.57
    vs. 0.36) and common ones gain recall (opossum 0.88 vs. 0.81, rabbit 0.63 vs. 0.57). Unseen-test bobcat→cat
    7.6% vs. 5.8% (human boxes). Training 67 vs. 86 min. Conclusion: weighting trades errors between common and
    rare classes rather than improving the total; the app keeps the weighted model, which finds more rare animals
    and makes fewer bobcat→cat mistakes. Rodents are poor either way (a data limit, not a loss-function one).

## Design decisions so far (for the report)

- **Official splits, used as released.** Bursts never cross splits, so reshuffling would leak near-duplicates.
- **12 classes.** Fox (5), badger (9) and deer (42) are dropped for having fewer than 50 training images.
- **One label per image.** Images whose boxes disagree on species are set aside (counted in the summary).
- **Resize once to 256 px** on the shorter side; training will take random 224 px crops.
- **Infrared flag** = color channels nearly identical (mean difference < 2 on a 0-255 scale). The scores are
  sharply split (35,146 images below 0.5, only 4 between 0.5 and 2.5), so the threshold is robust. It marks
  *infrared (grayscale)* frames, not "night": two cameras (120 and 0) use a white flash and take color photos
  at night, and some shaded daytime frames are grayscale. Reports therefore say "color vs. IR", not "day vs. night".
  The `date_captured` hours are not reliable for this either: midnight-hour photos are stored as "12"
  (4,525 at hour 12 vs. 197 at hour 00). See `reports/qa/ir_flag_spotcheck.jpg`.
- **Class weights** = N / (K × n_c) from the training split, for the weighted cross-entropy loss.
- **Confidence intervals** resample whole camera bursts, not single frames, because frames in a burst are near-duplicates.
- **Burst-level score**: average the model's probabilities over each burst, then compare with the burst's label.
- **Baseline is frozen** after its first run (no re-tuning after seeing test results).
- **Random grayscale augmentation (20%)** during fine-tuning, so color vs. infrared is less useful as a shortcut
  (the baseline used "dark grayscale frame" as a cue for opossum).

## Files that stay out of git

`data/`, `checkpoints/`, `.venv/` (see `.gitignore`).
