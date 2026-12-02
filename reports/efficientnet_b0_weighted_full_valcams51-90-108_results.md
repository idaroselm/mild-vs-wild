# Results: efficientnet_b0_weighted_full_valcams51-90-108

- Architecture: efficientnet_b0 (ImageNet-pretrained)
- Input: full frame, 224 px
- Phase 1: new 12-class layer only, 2 epoch(s), lr 0.001
- Phase 2: all layers, up to 12 epochs, lr 0.0003, cosine schedule, AdamW (wd 1e-4), early stopping patience 3
- Loss: cross-entropy, class-weighted (inverse frequency)
- Augmentation: random resized crop 224 (scale 0.5-1), horizontal flip, color jitter, random grayscale 20%
- Batch size 64; seed 5660; device mps
- Model selection / early stopping on: held-out-camera val (51, 90, 108); these cameras were removed from training (11,958 training images remain)
- Best epoch: 8 (held-out-camera val (51, 90, 108) macro-F1 0.360); total training time 35 min

### All splits

| Split | N | Accuracy | Macro-F1 (95% CI) | Color F1 | IR (grayscale) F1 | Burst-level F1 | Cat→bobcat | Bobcat→cat |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| Train | 11,958 | 0.914 | 0.912 (0.903–0.921) | 0.950 | 0.885 | 0.934 | 0.2% | 0.0% |
| Seen-location val | 2,485 | 0.771 | 0.760 (0.727–0.787) | 0.828 | 0.689 | 0.785 | 1.6% | 2.6% |
| Unseen-location val | 1,603 | 0.410 | 0.298 (0.261–0.340) | 0.251 | 0.289 | 0.374 | 1.4% | 10.1% |
| Seen-location test | 14,478 | 0.650 | 0.620 (0.606–0.636) | 0.529 | 0.554 | 0.669 | 0.6% | 1.1% |
| Unseen-location test | 21,473 | 0.493 | 0.374 (0.365–0.382) | 0.316 | 0.290 | 0.427 | 4.3% | 15.5% |
| Held-out-camera val | 1,538 | 0.455 | 0.360 (0.321–0.401) | 0.257 | 0.365 | 0.397 | 8.0% | 10.8% |


## Per-class results, unseen-location test

| class | precision | recall | f1 | support |
|---|---|---|---|---|
| bird | 0.066 | 0.442 | 0.115 | 224 |
| bobcat | 0.402 | 0.287 | 0.335 | 2329 |
| car | 0.880 | 0.993 | 0.933 | 1113 |
| cat | 0.227 | 0.300 | 0.259 | 1418 |
| coyote | 0.598 | 0.291 | 0.391 | 2249 |
| dog | 0.419 | 0.564 | 0.481 | 888 |
| opossum | 0.625 | 0.653 | 0.639 | 5504 |
| rabbit | 0.140 | 0.134 | 0.137 | 843 |
| raccoon | 0.748 | 0.521 | 0.614 | 5469 |
| rodent | 0.000 | 0.000 | 0.000 | 58 |
| skunk | 0.125 | 0.576 | 0.206 | 328 |
| squirrel | 0.380 | 0.368 | 0.374 | 1050 |

## Per-class results, seen-location test

| class | precision | recall | f1 | support |
|---|---|---|---|---|
| bird | 0.485 | 0.654 | 0.557 | 573 |
| bobcat | 0.481 | 0.776 | 0.594 | 897 |
| car | 0.906 | 0.991 | 0.947 | 791 |
| cat | 0.524 | 0.667 | 0.587 | 1632 |
| coyote | 0.789 | 0.574 | 0.664 | 1326 |
| dog | 0.675 | 0.639 | 0.657 | 845 |
| opossum | 0.894 | 0.638 | 0.745 | 4524 |
| rabbit | 0.746 | 0.508 | 0.604 | 1757 |
| raccoon | 0.418 | 0.803 | 0.550 | 1047 |
| rodent | 0.575 | 0.524 | 0.548 | 233 |
| skunk | 0.409 | 0.763 | 0.532 | 194 |
| squirrel | 0.513 | 0.417 | 0.460 | 659 |
