# Two-stage pipeline: MegaDetector v5a → crop classifier (SMOKE TEST)

- Classifier: `checkpoints/efficientnet_b0_weighted_bbox/best.pt` (efficientnet_b0, trained on human-box crops; not retrained)
- Detector: LILA's precomputed MegaDetector v5a results; highest-confidence *animal* box per image, padded 15%, same cropping code as training
- Below the cutoff (or no animal found): full frame. Cutoff 0.3, chosen on Unseen-location val only
- **Caveat:** MegaDetector's training data included Caltech Camera Traps, so these boxes may be better than on truly new photos; the scores below are likely optimistic.

## Same model, three inputs (macro-F1)

| Input to the crop model | Seen-location val | Unseen-location val | Seen-location test | Unseen-location test |
|---|---|---|---|---|
| Full frame | 0.506 | 0.102 | 0.462 | 0.215 |
| MegaDetector box (cutoff 0.3) | 0.797 | 0.509 | 0.904 | 0.659 |
| Human box (upper bound) | 0.751 | 0.514 | 0.900 | 0.627 |

## Cutoff choice (Unseen-location val)

| cutoff | images cropped | Unseen-location val macro-F1 |
|---|---|---|
| 0.000 | 100.0% | 0.508 |
| 0.050 | 99.5% | 0.508 |
| 0.100 | 98.0% | 0.508 |
| 0.150 | 97.5% | 0.508 |
| 0.200 | 97.0% | 0.508 |
| 0.300 | 95.0% | 0.509 |
| 0.400 | 94.5% | 0.509 |
| 0.500 | 93.5% | 0.505 |
| 0.600 | 91.5% | 0.499 |
| 0.700 | 87.0% | 0.469 |
| 0.800 | 78.5% | 0.422 |

## MegaDetector boxes vs. human boxes

IoU = overlap between the two boxes (1 = identical). Similar agreement on training and test splits is consistent with the detector having seen these images, though it does not prove it.

| split | images | human box: MD found an animal | median IoU | IoU ≥ 0.5 | no human box: MD found an animal |
|---|---|---|---|---|---|
| Train | 13496 | 94.4% | 0.865 | 98.0% | 61.2% |
| Seen-location val | 2485 | 97.4% | 0.882 | 98.3% | 53.0% |
| Unseen-location val | 1603 | 100.0% | 0.919 | 96.9% | 100.0% |
| Seen-location test | 14478 | 93.7% | 0.859 | 97.5% | 65.9% |
| Unseen-location test | 21473 | 93.9% | 0.859 | 97.0% | 68.0% |

### Full results with MegaDetector boxes (cutoff 0.3)

| Split | N | Accuracy | Macro-F1 (95% CI) | Color F1 | IR (grayscale) F1 | Burst-level F1 | Cat→bobcat | Bobcat→cat |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| Seen-location val | 200 | 0.850 | 0.797 (0.703–0.865) | 0.810 | 0.801 | 0.783 | 0.0% | 0.0% |
| Unseen-location val | 200 | 0.625 | 0.509 (0.419–0.592) | 0.407 | 0.480 | 0.532 | 18.2% | 9.1% |
| Seen-location test | 200 | 0.945 | 0.904 (0.825–0.958) | 0.939 | 0.791 | 0.904 | 0.0% | 25.0% |
| Unseen-location test | 200 | 0.800 | 0.659 (0.558–0.746) | 0.533 | 0.649 | 0.657 | 0.0% | 14.3% |


## Per-class results, unseen-location test (MegaDetector boxes)

| class | precision | recall | f1 | support |
|---|---|---|---|---|
| bird | 0.250 | 0.333 | 0.286 | 3 |
| bobcat | 0.750 | 0.429 | 0.545 | 14 |
| car | 0.000 | 0.000 | 0.000 | 0 |
| cat | 0.706 | 0.462 | 0.558 | 26 |
| coyote | 0.143 | 0.333 | 0.200 | 3 |
| dog | 0.857 | 0.750 | 0.800 | 8 |
| opossum | 0.917 | 0.957 | 0.936 | 46 |
| rabbit | 0.500 | 0.800 | 0.615 | 5 |
| raccoon | 0.985 | 0.928 | 0.955 | 69 |
| rodent | 0.000 | 0.000 | 0.000 | 0 |
| skunk | 1.000 | 1.000 | 1.000 | 2 |
| squirrel | 0.588 | 0.833 | 0.690 | 24 |
