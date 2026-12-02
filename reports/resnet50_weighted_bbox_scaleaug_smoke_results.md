# Results: resnet50_weighted_bbox_scaleaug_smoke

- Architecture: resnet50 (ImageNet-pretrained)
- Input: square crop around the ground-truth box (+15% padding), 224 px
- Phase 1: new 12-class layer only, 1 epoch(s), lr 0.001
- Phase 2: all layers, up to 1 epochs, lr 0.0001, cosine schedule, AdamW (wd 1e-4), early stopping patience 3
- Loss: cross-entropy, class-weighted (inverse frequency)
- Augmentation: random resized crop 224 (scale 0.5-1), horizontal flip, color jitter, random grayscale 20%; crops randomly shrunk (p 0.5, shorter side 32 px to full) before enlarging
- Batch size 32; seed 5660; device mps
- Model selection / early stopping on: seen-location val
- Best epoch: 2 (seen-location val macro-F1 0.190); total training time 0 min

### All splits

| Split | N | Accuracy | Macro-F1 (95% CI) | Color F1 | IR (grayscale) F1 | Burst-level F1 | Cat→bobcat | Bobcat→cat |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| Train | 150 | 0.340 | 0.255 (0.201–0.298) | 0.346 | 0.194 | 0.246 | 0.0% | 0.0% |
| Seen-location val | 150 | 0.107 | 0.135 (0.099–0.172) | 0.233 | 0.005 | 0.126 | 0.0% | 0.0% |
| Unseen-location val | 150 | 0.187 | 0.067 (0.048–0.089) | 0.097 | 0.040 | 0.068 | 14.3% | 0.0% |
| Seen-location test | 150 | 0.387 | 0.191 (0.156–0.249) | 0.338 | 0.000 | 0.191 | 25.0% | 0.0% |
| Unseen-location test | 150 | 0.033 | 0.034 (0.009–0.063) | 0.055 | 0.018 | 0.035 | 30.0% | 0.0% |


## Per-class results, unseen-location test

| class | precision | recall | f1 | support |
|---|---|---|---|---|
| bird | 0.087 | 0.667 | 0.154 | 3 |
| bobcat | 0.125 | 0.250 | 0.167 | 8 |
| car | 0.000 | 0.000 | 0.000 | 0 |
| cat | 0.000 | 0.000 | 0.000 | 20 |
| coyote | 0.000 | 0.000 | 0.000 | 3 |
| dog | 0.000 | 0.000 | 0.000 | 7 |
| opossum | 0.000 | 0.000 | 0.000 | 35 |
| rabbit | 0.000 | 0.000 | 0.000 | 4 |
| raccoon | 0.000 | 0.000 | 0.000 | 53 |
| rodent | 0.000 | 0.000 | 0.000 | 0 |
| skunk | 0.009 | 1.000 | 0.018 | 1 |
| squirrel | 0.000 | 0.000 | 0.000 | 16 |

## Per-class results, seen-location test

| class | precision | recall | f1 | support |
|---|---|---|---|---|
| bird | 0.286 | 0.444 | 0.348 | 9 |
| bobcat | 0.118 | 1.000 | 0.211 | 2 |
| car | 1.000 | 0.911 | 0.953 | 45 |
| cat | 0.000 | 0.000 | 0.000 | 4 |
| coyote | 1.000 | 0.385 | 0.556 | 26 |
| dog | 0.000 | 0.000 | 0.000 | 11 |
| opossum | 0.000 | 0.000 | 0.000 | 20 |
| rabbit | 0.000 | 0.000 | 0.000 | 24 |
| raccoon | 0.000 | 0.000 | 0.000 | 5 |
| rodent | 0.000 | 0.000 | 0.000 | 0 |
| skunk | 0.015 | 1.000 | 0.030 | 1 |
| squirrel | 0.000 | 0.000 | 0.000 | 3 |
