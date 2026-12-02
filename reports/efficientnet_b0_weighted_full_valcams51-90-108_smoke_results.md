# Results: efficientnet_b0_weighted_full_valcams51-90-108_smoke

- Architecture: efficientnet_b0 (ImageNet-pretrained)
- Input: full frame, 224 px
- Phase 1: new 12-class layer only, 1 epoch(s), lr 0.001
- Phase 2: all layers, up to 1 epochs, lr 0.0003, cosine schedule, AdamW (wd 1e-4), early stopping patience 3
- Loss: cross-entropy, class-weighted (inverse frequency)
- Augmentation: random resized crop 224 (scale 0.5-1), horizontal flip, color jitter, random grayscale 20%
- Batch size 64; seed 5660; device mps
- Model selection / early stopping on: held-out-camera val (51, 90, 108); these cameras were removed from training (240 training images remain)
- Best epoch: 2 (held-out-camera val (51, 90, 108) macro-F1 0.174); total training time 0 min

### All splits

| Split | N | Accuracy | Macro-F1 (95% CI) | Color F1 | IR (grayscale) F1 | Burst-level F1 | Cat→bobcat | Bobcat→cat |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| Train | 150 | 0.500 | 0.411 (0.321–0.505) | 0.555 | 0.319 | 0.410 | 0.0% | 0.0% |
| Seen-location val | 150 | 0.327 | 0.310 (0.229–0.389) | 0.416 | 0.159 | 0.309 | 0.0% | 0.0% |
| Unseen-location val | 150 | 0.280 | 0.164 (0.107–0.233) | 0.113 | 0.166 | 0.167 | 0.0% | 1.3% |
| Seen-location test | 150 | 0.587 | 0.451 (0.348–0.553) | 0.612 | 0.290 | 0.453 | 0.0% | 0.0% |
| Unseen-location test | 150 | 0.480 | 0.237 (0.196–0.313) | 0.138 | 0.207 | 0.235 | 15.0% | 12.5% |
| Held-out-camera val | 150 | 0.420 | 0.241 (0.153–0.312) | 0.306 | 0.179 | 0.228 | 6.2% | 16.7% |


## Per-class results, unseen-location test

| class | precision | recall | f1 | support |
|---|---|---|---|---|
| bird | 0.000 | 0.000 | 0.000 | 3 |
| bobcat | 0.000 | 0.000 | 0.000 | 8 |
| car | 0.000 | 0.000 | 0.000 | 0 |
| cat | 0.100 | 0.050 | 0.067 | 20 |
| coyote | 0.000 | 0.000 | 0.000 | 3 |
| dog | 0.364 | 0.571 | 0.444 | 7 |
| opossum | 0.525 | 0.600 | 0.560 | 35 |
| rabbit | 0.000 | 0.000 | 0.000 | 4 |
| raccoon | 0.620 | 0.585 | 0.602 | 53 |
| rodent | 0.000 | 0.000 | 0.000 | 0 |
| skunk | 0.000 | 0.000 | 0.000 | 1 |
| squirrel | 0.556 | 0.938 | 0.698 | 16 |

## Per-class results, seen-location test

| class | precision | recall | f1 | support |
|---|---|---|---|---|
| bird | 1.000 | 0.111 | 0.200 | 9 |
| bobcat | 0.250 | 0.500 | 0.333 | 2 |
| car | 1.000 | 0.933 | 0.966 | 45 |
| cat | 0.167 | 0.250 | 0.200 | 4 |
| coyote | 0.941 | 0.615 | 0.744 | 26 |
| dog | 0.583 | 0.636 | 0.609 | 11 |
| opossum | 0.391 | 0.450 | 0.419 | 20 |
| rabbit | 0.571 | 0.167 | 0.258 | 24 |
| raccoon | 0.154 | 0.800 | 0.258 | 5 |
| rodent | 0.000 | 0.000 | 0.000 | 0 |
| skunk | 0.500 | 1.000 | 0.667 | 1 |
| squirrel | 0.200 | 0.667 | 0.308 | 3 |
