# Two-stage pipeline: MegaDetector v5a → crop classifier

- Classifier: `checkpoints/resnet50_weighted_bbox_scaleaug/best.pt` (resnet50, trained on human-box crops; not retrained)
- Detector: LILA's precomputed MegaDetector v5a results; highest-confidence *animal* box per image, padded 15%, same cropping code as training
- Below the cutoff (or no animal found): full frame. Fallback and cutoff chosen together on Unseen-location val only: **fallback: crop model on full frame, cutoff 0.05** (rows marked *)
- Fallback (b) uses the saved top-1 predictions of `efficientnet_b0_weighted_full`, so its burst-level scores average hard labels rather than probabilities
- **Caveat:** MegaDetector's training data included Caltech Camera Traps, so these boxes may be better than on truly new photos; the scores below are likely optimistic.

## Macro-F1 by input

| Pipeline | Seen-location val | Unseen-location val | Seen-location test | Unseen-location test |
|---|---|---|---|---|
| Full-frame model (current app) | 0.838 | 0.307 | 0.626 | 0.397 |
| Crop model on full frames | 0.602 | 0.172 | 0.438 | 0.297 |
| MD box, fallback: crop model on full frame (cutoff 0.05) * | 0.821 | 0.550 | 0.798 | 0.587 |
| MD box, fallback: full-frame model (cutoff 0.0) | 0.830 | 0.539 | 0.797 | 0.582 |
| Crop model, human box (upper bound) | 0.821 | 0.552 | 0.786 | 0.587 |

## Fallback and cutoff choice (Unseen-location val macro-F1)

| cutoff | images cropped | macro-F1, fallback (a) crop model | macro-F1, fallback (b) full-frame model |
|---|---|---|---|
| 0.000 | 100.0% | 0.539 | 0.539 |
| 0.050 | 99.4% | 0.550 | 0.538 |
| 0.100 | 97.9% | 0.550 | 0.532 |
| 0.150 | 97.2% | 0.549 | 0.528 |
| 0.200 | 96.4% | 0.549 | 0.523 |
| 0.300 | 93.9% | 0.548 | 0.517 |
| 0.400 | 92.7% | 0.548 | 0.514 |
| 0.500 | 90.6% | 0.536 | 0.497 |
| 0.600 | 88.1% | 0.535 | 0.496 |
| 0.700 | 83.8% | 0.527 | 0.483 |
| 0.800 | 74.4% | 0.506 | 0.447 |

## MegaDetector boxes vs. human boxes

IoU = overlap between the two boxes (1 = identical). Similar agreement on training and test splits is consistent with the detector having seen these images, though it does not prove it.

| split | images | human box: MD found an animal | median IoU | IoU ≥ 0.5 | no human box: MD found an animal |
|---|---|---|---|---|---|
| Train | 13496 | 94.4% | 0.865 | 98.0% | 61.2% |
| Seen-location val | 2485 | 97.4% | 0.882 | 98.3% | 53.0% |
| Unseen-location val | 1603 | 100.0% | 0.919 | 96.9% | 100.0% |
| Seen-location test | 14478 | 93.7% | 0.859 | 97.5% | 65.9% |
| Unseen-location test | 21473 | 93.9% | 0.859 | 97.0% | 68.0% |

### Full results, chosen pipeline (fallback: crop model on full frame, cutoff 0.05)

| Split | N | Accuracy | Macro-F1 (95% CI) | Color F1 | IR (grayscale) F1 | Burst-level F1 | Cat→bobcat | Bobcat→cat |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| Seen-location val | 2,485 | 0.841 | 0.821 (0.794–0.846) | 0.820 | 0.747 | 0.849 | 2.1% | 1.3% |
| Unseen-location val | 1,603 | 0.702 | 0.550 (0.478–0.608) | 0.430 | 0.537 | 0.682 | 4.2% | 6.0% |
| Seen-location test | 14,478 | 0.833 | 0.798 (0.786–0.810) | 0.710 | 0.668 | 0.867 | 1.9% | 1.2% |
| Unseen-location test | 21,473 | 0.720 | 0.587 (0.576–0.596) | 0.539 | 0.495 | 0.653 | 5.2% | 5.8% |


## Per-class results, unseen-location test (MegaDetector boxes)

| class | precision | recall | f1 | support |
|---|---|---|---|---|
| bird | 0.188 | 0.424 | 0.261 | 224 |
| bobcat | 0.678 | 0.664 | 0.671 | 2329 |
| car | 0.927 | 0.960 | 0.944 | 1113 |
| cat | 0.589 | 0.514 | 0.549 | 1418 |
| coyote | 0.681 | 0.657 | 0.668 | 2249 |
| dog | 0.679 | 0.698 | 0.689 | 888 |
| opossum | 0.870 | 0.825 | 0.847 | 5504 |
| rabbit | 0.523 | 0.598 | 0.558 | 843 |
| raccoon | 0.894 | 0.684 | 0.775 | 5469 |
| rodent | 0.009 | 0.034 | 0.014 | 58 |
| skunk | 0.294 | 0.814 | 0.432 | 328 |
| squirrel | 0.513 | 0.836 | 0.636 | 1050 |
