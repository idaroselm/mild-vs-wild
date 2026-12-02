# Two-stage pipeline: MegaDetector v5a → crop classifier

- Classifier: `checkpoints/efficientnet_b0_weighted_bbox/best.pt` (efficientnet_b0, trained on human-box crops; not retrained)
- Detector: LILA's precomputed MegaDetector v5a results; highest-confidence *animal* box per image, padded 15%, same cropping code as training
- Below the cutoff (or no animal found): full frame. Fallback and cutoff chosen together on Unseen-location val only: **fallback: crop model on full frame, cutoff 0.0** (rows marked *)
- Fallback (b) uses the saved top-1 predictions of `efficientnet_b0_weighted_full`, so its burst-level scores average hard labels rather than probabilities
- **Caveat:** MegaDetector's training data included Caltech Camera Traps, so these boxes may be better than on truly new photos; the scores below are likely optimistic.

## Macro-F1 by input

| Pipeline | Seen-location val | Unseen-location val | Seen-location test | Unseen-location test |
|---|---|---|---|---|
| Full-frame model (current app) | 0.838 | 0.307 | 0.626 | 0.397 |
| Crop model on full frames | 0.612 | 0.093 | 0.456 | 0.268 |
| MD box, fallback: crop model on full frame (cutoff 0.0) * | 0.828 | 0.505 | 0.802 | 0.581 |
| MD box, fallback: full-frame model (cutoff 0.0) | 0.845 | 0.505 | 0.798 | 0.582 |
| Crop model, human box (upper bound) | 0.833 | 0.492 | 0.795 | 0.579 |

## Fallback and cutoff choice (Unseen-location val macro-F1)

| cutoff | images cropped | macro-F1, fallback (a) crop model | macro-F1, fallback (b) full-frame model |
|---|---|---|---|
| 0.000 | 100.0% | 0.505 | 0.505 |
| 0.050 | 99.4% | 0.494 | 0.494 |
| 0.100 | 97.9% | 0.494 | 0.493 |
| 0.150 | 97.2% | 0.493 | 0.493 |
| 0.200 | 96.4% | 0.495 | 0.491 |
| 0.300 | 93.9% | 0.495 | 0.487 |
| 0.400 | 92.7% | 0.494 | 0.485 |
| 0.500 | 90.6% | 0.479 | 0.472 |
| 0.600 | 88.1% | 0.478 | 0.474 |
| 0.700 | 83.8% | 0.455 | 0.458 |
| 0.800 | 74.4% | 0.390 | 0.418 |

## MegaDetector boxes vs. human boxes

IoU = overlap between the two boxes (1 = identical). Similar agreement on training and test splits is consistent with the detector having seen these images, though it does not prove it.

| split | images | human box: MD found an animal | median IoU | IoU ≥ 0.5 | no human box: MD found an animal |
|---|---|---|---|---|---|
| Train | 13496 | 94.4% | 0.865 | 98.0% | 61.2% |
| Seen-location val | 2485 | 97.4% | 0.882 | 98.3% | 53.0% |
| Unseen-location val | 1603 | 100.0% | 0.919 | 96.9% | 100.0% |
| Seen-location test | 14478 | 93.7% | 0.859 | 97.5% | 65.9% |
| Unseen-location test | 21473 | 93.9% | 0.859 | 97.0% | 68.0% |

### Full results, chosen pipeline (fallback: crop model on full frame, cutoff 0.0)

| Split | N | Accuracy | Macro-F1 (95% CI) | Color F1 | IR (grayscale) F1 | Burst-level F1 | Cat→bobcat | Bobcat→cat |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| Seen-location val | 2,485 | 0.844 | 0.828 (0.802–0.851) | 0.798 | 0.764 | 0.858 | 0.0% | 0.6% |
| Unseen-location val | 1,603 | 0.653 | 0.505 (0.450–0.559) | 0.428 | 0.494 | 0.606 | 2.8% | 9.4% |
| Seen-location test | 14,478 | 0.837 | 0.802 (0.790–0.813) | 0.716 | 0.718 | 0.865 | 1.1% | 1.4% |
| Unseen-location test | 21,473 | 0.710 | 0.581 (0.570–0.592) | 0.513 | 0.500 | 0.651 | 4.4% | 11.1% |


## Per-class results, unseen-location test (MegaDetector boxes)

| class | precision | recall | f1 | support |
|---|---|---|---|---|
| bird | 0.203 | 0.442 | 0.278 | 224 |
| bobcat | 0.703 | 0.562 | 0.625 | 2329 |
| car | 0.961 | 0.942 | 0.951 | 1113 |
| cat | 0.517 | 0.543 | 0.530 | 1418 |
| coyote | 0.639 | 0.677 | 0.657 | 2249 |
| dog | 0.711 | 0.667 | 0.688 | 888 |
| opossum | 0.849 | 0.830 | 0.839 | 5504 |
| rabbit | 0.505 | 0.654 | 0.570 | 843 |
| raccoon | 0.919 | 0.669 | 0.775 | 5469 |
| rodent | 0.038 | 0.086 | 0.052 | 58 |
| skunk | 0.267 | 0.799 | 0.401 | 328 |
| squirrel | 0.487 | 0.816 | 0.610 | 1050 |
