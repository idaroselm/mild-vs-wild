# Results: resnet50_unweighted_bbox_scaleaug

- Architecture: resnet50 (ImageNet-pretrained)
- Input: square crop around the ground-truth box (+15% padding), 224 px
- Phase 1: new 12-class layer only, 2 epoch(s), lr 0.001
- Phase 2: all layers, up to 12 epochs, lr 0.0001, cosine schedule, AdamW (wd 1e-4), early stopping patience 3
- Loss: cross-entropy, unweighted
- Augmentation: random resized crop 224 (scale 0.5-1), horizontal flip, color jitter, random grayscale 20%; crops randomly shrunk (p 0.5, shorter side 32 px to full) before enlarging
- Batch size 32; seed 5660; device mps
- Model selection / early stopping on: seen-location val
- Best epoch: 10 (seen-location val macro-F1 0.834); total training time 67 min

### All splits

| Split | N | Accuracy | Macro-F1 (95% CI) | Color F1 | IR (grayscale) F1 | Burst-level F1 | Cat→bobcat | Bobcat→cat |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| Train | 13,496 | 0.977 | 0.976 (0.972–0.979) | 0.988 | 0.967 | 0.994 | 0.1% | 0.3% |
| Seen-location val | 2,485 | 0.854 | 0.834 (0.807–0.856) | 0.876 | 0.726 | 0.852 | 2.1% | 0.6% |
| Unseen-location val | 1,603 | 0.691 | 0.545 (0.485–0.597) | 0.458 | 0.542 | 0.620 | 0.0% | 6.1% |
| Seen-location test | 14,478 | 0.837 | 0.802 (0.790–0.813) | 0.712 | 0.690 | 0.871 | 1.8% | 1.4% |
| Unseen-location test | 21,473 | 0.712 | 0.595 (0.583–0.606) | 0.545 | 0.516 | 0.652 | 3.2% | 7.6% |


## Per-class results, unseen-location test

| class | precision | recall | f1 | support |
|---|---|---|---|---|
| bird | 0.260 | 0.308 | 0.282 | 224 |
| bobcat | 0.723 | 0.625 | 0.670 | 2329 |
| car | 0.968 | 0.937 | 0.952 | 1113 |
| cat | 0.524 | 0.518 | 0.521 | 1418 |
| coyote | 0.628 | 0.620 | 0.624 | 2249 |
| dog | 0.651 | 0.736 | 0.691 | 888 |
| opossum | 0.765 | 0.876 | 0.817 | 5504 |
| rabbit | 0.455 | 0.635 | 0.530 | 843 |
| raccoon | 0.932 | 0.624 | 0.747 | 5469 |
| rodent | 0.008 | 0.017 | 0.011 | 58 |
| skunk | 0.569 | 0.780 | 0.658 | 328 |
| squirrel | 0.509 | 0.861 | 0.640 | 1050 |

## Per-class results, seen-location test

| class | precision | recall | f1 | support |
|---|---|---|---|---|
| bird | 0.737 | 0.654 | 0.693 | 573 |
| bobcat | 0.706 | 0.872 | 0.780 | 897 |
| car | 0.914 | 0.999 | 0.955 | 791 |
| cat | 0.837 | 0.803 | 0.819 | 1632 |
| coyote | 0.847 | 0.824 | 0.836 | 1326 |
| dog | 0.777 | 0.736 | 0.756 | 845 |
| opossum | 0.931 | 0.880 | 0.905 | 4524 |
| rabbit | 0.811 | 0.833 | 0.822 | 1757 |
| raccoon | 0.771 | 0.869 | 0.817 | 1047 |
| rodent | 0.708 | 0.657 | 0.682 | 233 |
| skunk | 0.933 | 0.789 | 0.855 | 194 |
| squirrel | 0.682 | 0.727 | 0.704 | 659 |
