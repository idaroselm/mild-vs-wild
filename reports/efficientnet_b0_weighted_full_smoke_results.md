# Results: efficientnet_b0_weighted_full_smoke

- Architecture: efficientnet_b0 (ImageNet-pretrained)
- Input: full frame, 224 px
- Phase 1: new 12-class layer only, 1 epoch(s), lr 0.001
- Phase 2: all layers, up to 1 epochs, lr 0.0003, cosine schedule, AdamW (wd 1e-4), early stopping patience 3
- Loss: cross-entropy, class-weighted (inverse frequency)
- Augmentation: random resized crop 224 (scale 0.5-1), horizontal flip, color jitter, random grayscale 20%
- Batch size 64; seed 5660; device mps
- Best epoch: 2 (seen-location val macro-F1 0.239); total training time 0 min

### All splits

| Split | N | Accuracy | Macro-F1 (95% CI) | Color F1 | IR (grayscale) F1 | Burst-level F1 | Cat→bobcat | Bobcat→cat |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| Train | 150 | 0.380 | 0.294 (0.235–0.354) | 0.414 | 0.186 | 0.299 | 0.0% | 0.0% |
| Seen-location val | 150 | 0.147 | 0.164 (0.126–0.199) | 0.276 | 0.005 | 0.171 | 0.0% | 0.0% |
| Unseen-location val | 150 | 0.100 | 0.041 (0.024–0.059) | 0.056 | 0.022 | 0.043 | 0.0% | 1.3% |
| Seen-location test | 150 | 0.387 | 0.236 (0.183–0.319) | 0.383 | 0.078 | 0.236 | 0.0% | 0.0% |
| Unseen-location test | 150 | 0.120 | 0.116 (0.068–0.173) | 0.162 | 0.058 | 0.115 | 0.0% | 0.0% |


## Per-class results, unseen-location test

| class | precision | recall | f1 | support |
|---|---|---|---|---|
| bird | 0.000 | 0.000 | 0.000 | 3 |
| bobcat | 0.000 | 0.000 | 0.000 | 8 |
| car | 0.000 | 0.000 | 0.000 | 0 |
| cat | 0.000 | 0.000 | 0.000 | 20 |
| coyote | 0.000 | 0.000 | 0.000 | 3 |
| dog | 1.000 | 0.286 | 0.444 | 7 |
| opossum | 0.000 | 0.000 | 0.000 | 35 |
| rabbit | 0.000 | 0.000 | 0.000 | 4 |
| raccoon | 0.000 | 0.000 | 0.000 | 53 |
| rodent | 0.000 | 0.000 | 0.000 | 0 |
| skunk | 0.009 | 1.000 | 0.018 | 1 |
| squirrel | 0.556 | 0.938 | 0.698 | 16 |

## Per-class results, seen-location test

| class | precision | recall | f1 | support |
|---|---|---|---|---|
| bird | 0.429 | 0.667 | 0.522 | 9 |
| bobcat | 0.125 | 0.500 | 0.200 | 2 |
| car | 0.976 | 0.889 | 0.930 | 45 |
| cat | 0.000 | 0.000 | 0.000 | 4 |
| coyote | 1.000 | 0.269 | 0.424 | 26 |
| dog | 1.000 | 0.182 | 0.308 | 11 |
| opossum | 0.000 | 0.000 | 0.000 | 20 |
| rabbit | 0.000 | 0.000 | 0.000 | 24 |
| raccoon | 0.000 | 0.000 | 0.000 | 5 |
| rodent | 0.000 | 0.000 | 0.000 | 0 |
| skunk | 0.015 | 1.000 | 0.029 | 1 |
| squirrel | 0.125 | 0.333 | 0.182 | 3 |
