# Results: efficientnet_b0_weighted_bbox_scaleaug

- Architecture: efficientnet_b0 (ImageNet-pretrained)
- Input: square crop around the ground-truth box (+15% padding), 224 px
- Phase 1: new 12-class layer only, 2 epoch(s), lr 0.001
- Phase 2: all layers, up to 12 epochs, lr 0.0003, cosine schedule, AdamW (wd 1e-4), early stopping patience 3
- Loss: cross-entropy, class-weighted (inverse frequency)
- Augmentation: random resized crop 224 (scale 0.5-1), horizontal flip, color jitter, random grayscale 20%; crops randomly shrunk (p 0.5, shorter side 32 px to full) before enlarging
- Batch size 64; seed 5660; device mps
- Model selection / early stopping on: seen-location val
- Best epoch: 14 (seen-location val macro-F1 0.833); total training time 46 min

### All splits

| Split | N | Accuracy | Macro-F1 (95% CI) | Color F1 | IR (grayscale) F1 | Burst-level F1 | Cat→bobcat | Bobcat→cat |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| Train | 13,496 | 0.974 | 0.972 (0.968–0.977) | 0.988 | 0.965 | 0.990 | 0.2% | 0.1% |
| Seen-location val | 2,485 | 0.848 | 0.833 (0.806–0.855) | 0.869 | 0.776 | 0.854 | 1.0% | 0.0% |
| Unseen-location val | 1,603 | 0.672 | 0.514 (0.463–0.572) | 0.433 | 0.527 | 0.613 | 0.0% | 9.5% |
| Seen-location test | 14,478 | 0.826 | 0.799 (0.787–0.810) | 0.723 | 0.692 | 0.859 | 0.8% | 1.2% |
| Unseen-location test | 21,473 | 0.707 | 0.584 (0.575–0.595) | 0.544 | 0.482 | 0.652 | 3.8% | 10.3% |


## Per-class results, unseen-location test

| class | precision | recall | f1 | support |
|---|---|---|---|---|
| bird | 0.188 | 0.531 | 0.278 | 224 |
| bobcat | 0.710 | 0.534 | 0.609 | 2329 |
| car | 0.948 | 0.975 | 0.961 | 1113 |
| cat | 0.470 | 0.545 | 0.505 | 1418 |
| coyote | 0.610 | 0.638 | 0.624 | 2249 |
| dog | 0.664 | 0.684 | 0.674 | 888 |
| opossum | 0.860 | 0.806 | 0.832 | 5504 |
| rabbit | 0.565 | 0.629 | 0.595 | 843 |
| raccoon | 0.864 | 0.706 | 0.777 | 5469 |
| rodent | 0.032 | 0.052 | 0.039 | 58 |
| skunk | 0.368 | 0.784 | 0.501 | 328 |
| squirrel | 0.500 | 0.802 | 0.616 | 1050 |

## Per-class results, seen-location test

| class | precision | recall | f1 | support |
|---|---|---|---|---|
| bird | 0.689 | 0.728 | 0.708 | 573 |
| bobcat | 0.659 | 0.875 | 0.752 | 897 |
| car | 0.912 | 0.997 | 0.953 | 791 |
| cat | 0.780 | 0.827 | 0.803 | 1632 |
| coyote | 0.816 | 0.825 | 0.821 | 1326 |
| dog | 0.787 | 0.736 | 0.761 | 845 |
| opossum | 0.975 | 0.826 | 0.894 | 4524 |
| rabbit | 0.854 | 0.809 | 0.831 | 1757 |
| raccoon | 0.683 | 0.883 | 0.771 | 1047 |
| rodent | 0.725 | 0.760 | 0.742 | 233 |
| skunk | 0.818 | 0.856 | 0.836 | 194 |
| squirrel | 0.720 | 0.722 | 0.721 | 659 |
