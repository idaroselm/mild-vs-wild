# Baseline notes: frozen ResNet-50 + logistic regression

Working notes for the report's results and failure-analysis sections. Numbers come from
`reports/baseline_results.md` and `results/baseline_predictions.csv` (run of 2026-10-14).
The baseline is now frozen: it will not be re-tuned after seeing test results.

## Setup in one line

ImageNet ResNet-50 (IMAGENET1K_V2) with the classification layer removed turns each image into a
2,048-number feature vector; a class-balanced multinomial logistic regression is trained on top.
C = 0.1 was chosen on the seen-location validation set (search: 0.001 → 0.737, 0.01 → 0.772,
0.1 → 0.779, 1.0 → 0.769). No network weights are updated.

## Headline numbers

| Split | Accuracy | Macro-F1 (95% CI) | Burst-level macro-F1 |
|---|---:|---|---:|
| Train | 0.996 | 0.996 | 0.999 |
| Seen-location validation | 0.797 | 0.779 (0.753–0.800) | 0.827 |
| Seen-location test | 0.587 | 0.562 (0.548–0.576) | 0.619 |
| **Unseen-location test** | **0.409** | **0.330 (0.321–0.338)** | **0.362** |

**Number to beat: unseen-location test macro-F1 = 0.330.** Chance level for 12 classes is about 0.08.
Confidence intervals resample whole camera bursts (500 resamples), since frames in a burst are near-duplicates.

## What the results say

1. **Heavy overfitting to familiar scenes.** Macro-F1 falls from 0.996 (train) to 0.562 (seen cameras,
   new days) to 0.330 (new cameras). The 0.23 seen-vs-unseen gap measures how much the model relies on
   camera backgrounds, the risk flagged by the camera chart (about 950 of 1,287 training cats come from
   camera 38; bobcats mostly from camera 43).
2. **The seen-location validation set is optimistic.** It scores 0.779 but the seen-location test only
   0.562. In CCT-20, validation frames are interleaved with training days while test frames come from
   other days, so validation rewards scene memorization. Model selection on it should be treated with care.
3. **Cats are mostly missed, not mistaken for bobcats.** On unseen cameras the model finds 19% of cats.
   Wrong answers for cats: opossum 22%, dog 13%, squirrel 11%, rabbit 9%, bobcat only 5%. For bobcats:
   correct 27%, opossum 21%, raccoon 13%, cat 9%. The lookalike confusion exists (bobcat→cat 8.7%,
   cat→bobcat 5.1%) but is smaller than the "can't find the animal" problem at this stage.
4. **Opossum is the default guess.** When unsure, the model says opossum: 22% of cats, 21% of bobcats,
   36% of skunks, 31% of rodents, 24% of raccoons on unseen cameras. Opossum is the largest class and
   about 99% infrared, so "dark grayscale frame with a blurry animal" maps to opossum.
5. **Big objects are easy, small animals are not.** Unseen-location F1: car 0.90, opossum 0.51, dog 0.49,
   raccoon 0.48 versus rodent 0.01, rabbit 0.08, skunk 0.15, bird 0.12. Rodents are called bobcat 41% of
   the time. Supports the bounding-box crop ablation.
6. **Color vs. infrared.** On seen cameras color frames score higher (0.533 vs. 0.453); on unseen cameras
   both are poor (0.282 vs. 0.274), so the background problem dominates there.
7. **Averaging over bursts helps.** Burst-level macro-F1 is 3 to 6 points higher on the seen-location
   validation and both test sets (unseen test 0.330 → 0.362); it is flat on the single-camera
   unseen-location validation set (0.137 → 0.133). Cheap and honest; worth using in the app when bursts are available.

## Data-quality checks done

- **Infrared flag spot-check** (`reports/qa/ir_flag_spotcheck.jpg`): scores are sharply split (35,146
  images below 0.5, only 4 between 0.5 and 2.5), and borderline color frames were all correctly left as
  color. The flag means *infrared (grayscale)*, not *night*: cameras 120 and 0 use a white flash and take
  color photos at night, and some shaded daytime frames are grayscale. Reports say "color vs. IR".
- **Timestamps are not reliable for day/night**: midnight-hour photos are stored as hour "12"
  (4,525 at hour 12 vs. 197 at hour 00).

## Compute measured

Frozen ResNet-50 forward pass on the M4 (MPS, batch 64, 4 loader workers): about 75 images/s,
53,535 images in about 12 minutes. Training also needs a backward pass, so expect roughly a third of that
speed: about 8-10 minutes per ResNet-50 epoch, faster for EfficientNet-B0. Time the first epoch to confirm.

## Implications for Phase 3

- Fine-tuning has to beat 0.330 on unseen cameras; watching the seen-vs-unseen gap matters as much as the
  headline number.
- Stronger augmentation (random crops, color jitter, possibly grayscale conversion of color frames) may
  reduce reliance on backgrounds and on color vs. IR.
- Track per-class recall for cat and bobcat, and the opossum "default guess" rate, as fine-tuning progresses.

## Questions for office hours

1. Validation (0.779) is much more optimistic than the seen-location test (0.562). Is selecting models on
   it acceptable if I report this caveat, or would you prefer holding out some training cameras instead?
2. Is a frozen ResNet-50 + logistic regression an acceptable "standard baseline"?
3. Fox, badger and deer were dropped (fewer than 50 training images). OK, or merge them into "other"?
4. Should the headline metric be unseen-location test macro-F1, since that is the realistic deployment case?
5. Is the Chonk-O-meter fine as a labeled, unevaluated extra in the app?
