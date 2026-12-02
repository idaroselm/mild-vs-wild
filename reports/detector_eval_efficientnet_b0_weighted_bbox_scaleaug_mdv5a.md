# Two-stage pipeline: MegaDetector v5a → crop classifier

- Classifier: `checkpoints/efficientnet_b0_weighted_bbox_scaleaug/best.pt` (efficientnet_b0, trained on human-box crops; not retrained)
- Detector: LILA's precomputed MegaDetector v5a results; highest-confidence *animal* box per image, padded 15%, same cropping code as training
- Below the cutoff (or no animal found): full frame. Fallback and cutoff chosen together on Unseen-location val only: **fallback: crop model on full frame, cutoff 0.2** (rows marked *)
- Fallback (b) uses the saved top-1 predictions of `efficientnet_b0_weighted_full`, so its burst-level scores average hard labels rather than probabilities
- **Caveat:** MegaDetector's training data included Caltech Camera Traps, so these boxes may be better than on truly new photos; the scores below are likely optimistic.

## Macro-F1 by input

| Pipeline | Seen-location val | Unseen-location val | Seen-location test | Unseen-location test |
|---|---|---|---|---|
| Full-frame model (current app) | 0.838 | 0.307 | 0.626 | 0.397 |
| Crop model on full frames | 0.603 | 0.132 | 0.431 | 0.262 |
| MD box, fallback: crop model on full frame (cutoff 0.2) * | 0.837 | 0.511 | 0.814 | 0.585 |
| MD box, fallback: full-frame model (cutoff 0.05) | 0.860 | 0.499 | 0.813 | 0.581 |
| Crop model, human box (upper bound) | 0.833 | 0.514 | 0.799 | 0.584 |

## Fallback and cutoff choice (Unseen-location val macro-F1)

| cutoff | images cropped | macro-F1, fallback (a) crop model | macro-F1, fallback (b) full-frame model |
|---|---|---|---|
| 0.000 | 100.0% | 0.498 | 0.498 |
| 0.050 | 99.4% | 0.510 | 0.499 |
| 0.100 | 97.9% | 0.510 | 0.498 |
| 0.150 | 97.2% | 0.510 | 0.498 |
| 0.200 | 96.4% | 0.511 | 0.498 |
| 0.300 | 93.9% | 0.511 | 0.495 |
| 0.400 | 92.7% | 0.510 | 0.494 |
| 0.500 | 90.6% | 0.499 | 0.480 |
| 0.600 | 88.1% | 0.496 | 0.479 |
| 0.700 | 83.8% | 0.478 | 0.463 |
| 0.800 | 74.4% | 0.430 | 0.421 |

## MegaDetector boxes vs. human boxes

IoU = overlap between the two boxes (1 = identical). Similar agreement on training and test splits is consistent with the detector having seen these images, though it does not prove it.

| split | images | human box: MD found an animal | median IoU | IoU ≥ 0.5 | no human box: MD found an animal |
|---|---|---|---|---|---|
| Train | 13496 | 94.4% | 0.865 | 98.0% | 61.2% |
| Seen-location val | 2485 | 97.4% | 0.882 | 98.3% | 53.0% |
| Unseen-location val | 1603 | 100.0% | 0.919 | 96.9% | 100.0% |
| Seen-location test | 14478 | 93.7% | 0.859 | 97.5% | 65.9% |
| Unseen-location test | 21473 | 93.9% | 0.859 | 97.0% | 68.0% |

### Full results, chosen pipeline (fallback: crop model on full frame, cutoff 0.2)

| Split | N | Accuracy | Macro-F1 (95% CI) | Color F1 | IR (grayscale) F1 | Burst-level F1 | Cat→bobcat | Bobcat→cat |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| Seen-location val | 2,485 | 0.851 | 0.837 (0.811–0.860) | 0.828 | 0.788 | 0.861 | 0.0% | 0.0% |
| Unseen-location val | 1,603 | 0.667 | 0.511 (0.456–0.568) | 0.450 | 0.505 | 0.624 | 0.0% | 9.0% |
| Seen-location test | 14,478 | 0.838 | 0.814 (0.802–0.825) | 0.725 | 0.709 | 0.874 | 0.9% | 1.4% |
| Unseen-location test | 21,473 | 0.718 | 0.585 (0.576–0.595) | 0.541 | 0.484 | 0.653 | 3.9% | 10.2% |


## Per-class results, unseen-location test (MegaDetector boxes)

| class | precision | recall | f1 | support |
|---|---|---|---|---|
| bird | 0.194 | 0.509 | 0.281 | 224 |
| bobcat | 0.720 | 0.553 | 0.625 | 2329 |
| car | 0.949 | 0.972 | 0.960 | 1113 |
| cat | 0.491 | 0.563 | 0.524 | 1418 |
| coyote | 0.636 | 0.650 | 0.643 | 2249 |
| dog | 0.657 | 0.682 | 0.669 | 888 |
| opossum | 0.880 | 0.820 | 0.848 | 5504 |
| rabbit | 0.558 | 0.647 | 0.599 | 843 |
| raccoon | 0.881 | 0.712 | 0.788 | 5469 |
| rodent | 0.000 | 0.000 | 0.000 | 58 |
| skunk | 0.320 | 0.802 | 0.458 | 328 |
| squirrel | 0.510 | 0.813 | 0.627 | 1050 |
