# Two-stage pipeline: MegaDetector v5a → crop classifier

- Classifier: `checkpoints/resnet50_unweighted_bbox_scaleaug/best.pt` (resnet50, trained on human-box crops; not retrained)
- Detector: LILA's precomputed MegaDetector v5a results; highest-confidence *animal* box per image, padded 15%, same cropping code as training
- Below the cutoff (or no animal found): full frame. Fallback and cutoff chosen together on Unseen-location val only: **fallback: crop model on full frame, cutoff 0.05** (rows marked *)
- Fallback (b) uses the saved top-1 predictions of `efficientnet_b0_weighted_full`, so its burst-level scores average hard labels rather than probabilities
- **Caveat:** MegaDetector's training data included Caltech Camera Traps, so these boxes may be better than on truly new photos; the scores below are likely optimistic.

## Macro-F1 by input

| Pipeline | Seen-location val | Unseen-location val | Seen-location test | Unseen-location test |
|---|---|---|---|---|
| Full-frame model (current app) | 0.838 | 0.307 | 0.626 | 0.397 |
| Crop model on full frames | 0.630 | 0.172 | 0.496 | 0.315 |
| MD box, fallback: crop model on full frame (cutoff 0.05) * | 0.837 | 0.552 | 0.813 | 0.593 |
| MD box, fallback: full-frame model (cutoff 0.0) | 0.834 | 0.538 | 0.806 | 0.584 |
| Crop model, human box (upper bound) | 0.834 | 0.545 | 0.802 | 0.595 |

## Fallback and cutoff choice (Unseen-location val macro-F1)

| cutoff | images cropped | macro-F1, fallback (a) crop model | macro-F1, fallback (b) full-frame model |
|---|---|---|---|
| 0.000 | 100.0% | 0.538 | 0.538 |
| 0.050 | 99.4% | 0.552 | 0.537 |
| 0.100 | 97.9% | 0.552 | 0.534 |
| 0.150 | 97.2% | 0.551 | 0.530 |
| 0.200 | 96.4% | 0.550 | 0.525 |
| 0.300 | 93.9% | 0.550 | 0.517 |
| 0.400 | 92.7% | 0.551 | 0.514 |
| 0.500 | 90.6% | 0.538 | 0.494 |
| 0.600 | 88.1% | 0.536 | 0.492 |
| 0.700 | 83.8% | 0.531 | 0.475 |
| 0.800 | 74.4% | 0.493 | 0.434 |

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
| Seen-location val | 2,485 | 0.853 | 0.837 (0.813–0.858) | 0.828 | 0.773 | 0.864 | 2.1% | 0.6% |
| Unseen-location val | 1,603 | 0.692 | 0.552 (0.484–0.606) | 0.463 | 0.536 | 0.644 | 0.0% | 7.1% |
| Seen-location test | 14,478 | 0.845 | 0.813 (0.803–0.824) | 0.713 | 0.704 | 0.877 | 2.1% | 1.4% |
| Unseen-location test | 21,473 | 0.720 | 0.593 (0.582–0.603) | 0.559 | 0.520 | 0.653 | 4.1% | 7.6% |


## Per-class results, unseen-location test (MegaDetector boxes)

| class | precision | recall | f1 | support |
|---|---|---|---|---|
| bird | 0.195 | 0.321 | 0.243 | 224 |
| bobcat | 0.733 | 0.636 | 0.681 | 2329 |
| car | 0.968 | 0.933 | 0.950 | 1113 |
| cat | 0.555 | 0.520 | 0.537 | 1418 |
| coyote | 0.621 | 0.638 | 0.629 | 2249 |
| dog | 0.655 | 0.740 | 0.695 | 888 |
| opossum | 0.800 | 0.880 | 0.838 | 5504 |
| rabbit | 0.496 | 0.663 | 0.567 | 843 |
| raccoon | 0.943 | 0.636 | 0.760 | 5469 |
| rodent | 0.008 | 0.017 | 0.011 | 58 |
| skunk | 0.443 | 0.799 | 0.570 | 328 |
| squirrel | 0.504 | 0.854 | 0.634 | 1050 |
