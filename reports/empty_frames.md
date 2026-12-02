# Choosing the app's detection cutoff: empty frames vs. animals found

- Empty frames: 125,745 images labeled empty in the full Caltech Camera Traps release (2,130 from our training cameras)
- Animal images: 50,922 images from our 12 classes, cars excluded
- Confidence = MegaDetector v5a's highest *animal* score in the image (LILA's precomputed results)
- **Caveat:** MegaDetector was trained partly on Caltech Camera Traps, so both rates are likely better than on new cameras.

## Trade-off by cutoff

| cutoff | empty frames flagged as animal | false alarms, our training cameras | false alarms, other cameras | our animal images found | animals found, unseen-location test | unseen-location val macro-F1 (fallback b) |
|---|---|---|---|---|---|---|
| 0.050 | 20.8% | 26.3% | 20.7% | 90.5% | 89.9% | 0.494 |
| 0.100 | 13.2% | 20.3% | 13.1% | 89.5% | 88.9% | 0.493 |
| 0.150 | 9.7% | 18.4% | 9.5% | 89.0% | 88.2% | 0.493 |
| 0.200 | 7.4% | 17.7% | 7.3% | 88.6% | 87.8% | 0.491 |
| 0.300 | 4.8% | 15.4% | 4.6% | 88.0% | 87.2% | 0.487 |
| 0.400 | 3.2% | 12.7% | 3.0% | 87.4% | 86.5% | 0.485 |
| 0.500 | 2.2% | 10.7% | 2.0% | 86.4% | 85.5% | 0.472 |
| 0.600 | 1.4% | 8.6% | 1.3% | 84.7% | 83.8% | 0.474 |
| 0.700 | 0.9% | 3.8% | 0.9% | 79.4% | 78.5% | 0.458 |
| 0.800 | 0.5% | 0.6% | 0.5% | 57.7% | 55.0% | 0.418 |

![Cutoff trade-off](../figures/cutoff_tradeoff.png)

## Animals found by class (all splits)

| label | found at 0.05 | found at 0.2 | found at 0.5 |
|---|---|---|---|
| rodent | 71.7% | 68.0% | 55.6% |
| bird | 85.2% | 81.5% | 77.5% |
| squirrel | 84.5% | 81.9% | 78.8% |
| dog | 87.4% | 84.8% | 83.1% |
| bobcat | 89.8% | 87.9% | 85.6% |
| raccoon | 89.7% | 88.3% | 86.3% |
| skunk | 91.9% | 88.4% | 86.0% |
| coyote | 90.1% | 88.5% | 86.9% |
| rabbit | 91.5% | 89.9% | 88.0% |
| opossum | 93.5% | 91.6% | 89.6% |
| cat | 93.9% | 92.3% | 90.6% |
