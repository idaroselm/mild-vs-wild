# Results: efficientnet_b0_weighted_full

- Architecture: efficientnet_b0 (ImageNet-pretrained)
- Input: full frame, 224 px
- Phase 1: new 12-class layer only, 2 epoch(s), lr 0.001
- Phase 2: all layers, up to 12 epochs, lr 0.0003, cosine schedule, AdamW (wd 1e-4), early stopping patience 3
- Loss: cross-entropy, class-weighted (inverse frequency)
- Augmentation: random resized crop 224 (scale 0.5-1), horizontal flip, color jitter, random grayscale 20%
- Batch size 64; seed 5660; device mps
- Best epoch: 11 (seen-location val macro-F1 0.838); total training time 61 min

### All splits

| Split | N | Accuracy | Macro-F1 (95% CI) | Color F1 | IR (grayscale) F1 | Burst-level F1 | Cat→bobcat | Bobcat→cat |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| Train | 13,496 | 0.955 | 0.951 (0.946–0.958) | 0.975 | 0.943 | 0.966 | 0.2% | 0.1% |
| Seen-location val | 2,485 | 0.847 | 0.838 (0.814–0.859) | 0.839 | 0.804 | 0.857 | 1.6% | 1.3% |
| Unseen-location val | 1,603 | 0.401 | 0.307 (0.274–0.351) | 0.245 | 0.306 | 0.346 | 1.4% | 12.4% |
| Seen-location test | 14,478 | 0.671 | 0.626 (0.611–0.641) | 0.539 | 0.540 | 0.676 | 0.2% | 0.8% |
| Unseen-location test | 21,473 | 0.499 | 0.397 (0.388–0.407) | 0.349 | 0.290 | 0.443 | 7.8% | 19.5% |


## Per-class results, unseen-location test

| class | precision | recall | f1 | support |
|---|---|---|---|---|
| bird | 0.098 | 0.469 | 0.162 | 224 |
| bobcat | 0.320 | 0.358 | 0.338 | 2329 |
| car | 0.877 | 0.989 | 0.930 | 1113 |
| cat | 0.182 | 0.334 | 0.235 | 1418 |
| coyote | 0.585 | 0.300 | 0.397 | 2249 |
| dog | 0.571 | 0.541 | 0.555 | 888 |
| opossum | 0.736 | 0.598 | 0.660 | 5504 |
| rabbit | 0.160 | 0.221 | 0.185 | 843 |
| raccoon | 0.807 | 0.522 | 0.634 | 5469 |
| rodent | 0.000 | 0.000 | 0.000 | 58 |
| skunk | 0.154 | 0.713 | 0.254 | 328 |
| squirrel | 0.390 | 0.453 | 0.420 | 1050 |

## Per-class results, seen-location test

| class | precision | recall | f1 | support |
|---|---|---|---|---|
| bird | 0.511 | 0.579 | 0.543 | 573 |
| bobcat | 0.469 | 0.677 | 0.554 | 897 |
| car | 0.924 | 0.987 | 0.955 | 791 |
| cat | 0.596 | 0.681 | 0.635 | 1632 |
| coyote | 0.664 | 0.630 | 0.647 | 1326 |
| dog | 0.725 | 0.517 | 0.604 | 845 |
| opossum | 0.891 | 0.701 | 0.784 | 4524 |
| rabbit | 0.709 | 0.574 | 0.634 | 1757 |
| raccoon | 0.507 | 0.817 | 0.625 | 1047 |
| rodent | 0.539 | 0.588 | 0.563 | 233 |
| skunk | 0.422 | 0.686 | 0.523 | 194 |
| squirrel | 0.425 | 0.467 | 0.445 | 659 |
