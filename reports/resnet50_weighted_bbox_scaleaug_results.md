# Results: resnet50_weighted_bbox_scaleaug

- Architecture: resnet50 (ImageNet-pretrained)
- Input: square crop around the ground-truth box (+15% padding), 224 px
- Phase 1: new 12-class layer only, 2 epoch(s), lr 0.001
- Phase 2: all layers, up to 12 epochs, lr 0.0001, cosine schedule, AdamW (wd 1e-4), early stopping patience 3
- Loss: cross-entropy, class-weighted (inverse frequency)
- Augmentation: random resized crop 224 (scale 0.5-1), horizontal flip, color jitter, random grayscale 20%; crops randomly shrunk (p 0.5, shorter side 32 px to full) before enlarging
- Batch size 32; seed 5660; device mps
- Model selection / early stopping on: seen-location val
- Best epoch: 12 (seen-location val macro-F1 0.821); total training time 86 min

### All splits

| Split | N | Accuracy | Macro-F1 (95% CI) | Color F1 | IR (grayscale) F1 | Burst-level F1 | Cat→bobcat | Bobcat→cat |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| Train | 13,496 | 0.973 | 0.971 (0.966–0.975) | 0.986 | 0.958 | 0.991 | 0.1% | 0.1% |
| Seen-location val | 2,485 | 0.839 | 0.821 (0.794–0.846) | 0.864 | 0.757 | 0.841 | 2.6% | 0.6% |
| Unseen-location val | 1,603 | 0.704 | 0.552 (0.485–0.610) | 0.425 | 0.548 | 0.681 | 4.2% | 5.6% |
| Seen-location test | 14,478 | 0.823 | 0.786 (0.774–0.799) | 0.703 | 0.655 | 0.852 | 1.5% | 1.0% |
| Unseen-location test | 21,473 | 0.709 | 0.587 (0.576–0.596) | 0.538 | 0.486 | 0.652 | 5.8% | 6.2% |


## Per-class results, unseen-location test

| class | precision | recall | f1 | support |
|---|---|---|---|---|
| bird | 0.216 | 0.433 | 0.288 | 224 |
| bobcat | 0.649 | 0.661 | 0.655 | 2329 |
| car | 0.928 | 0.967 | 0.947 | 1113 |
| cat | 0.528 | 0.507 | 0.517 | 1418 |
| coyote | 0.680 | 0.645 | 0.662 | 2249 |
| dog | 0.687 | 0.696 | 0.691 | 888 |
| opossum | 0.841 | 0.805 | 0.823 | 5504 |
| rabbit | 0.483 | 0.573 | 0.524 | 843 |
| raccoon | 0.876 | 0.669 | 0.758 | 5469 |
| rodent | 0.022 | 0.086 | 0.035 | 58 |
| skunk | 0.362 | 0.787 | 0.496 | 328 |
| squirrel | 0.522 | 0.850 | 0.647 | 1050 |

## Per-class results, seen-location test

| class | precision | recall | f1 | support |
|---|---|---|---|---|
| bird | 0.655 | 0.745 | 0.697 | 573 |
| bobcat | 0.661 | 0.876 | 0.753 | 897 |
| car | 0.890 | 0.999 | 0.941 | 791 |
| cat | 0.786 | 0.814 | 0.800 | 1632 |
| coyote | 0.842 | 0.811 | 0.826 | 1326 |
| dog | 0.749 | 0.736 | 0.743 | 845 |
| opossum | 0.970 | 0.823 | 0.890 | 4524 |
| rabbit | 0.862 | 0.803 | 0.831 | 1757 |
| raccoon | 0.756 | 0.886 | 0.816 | 1047 |
| rodent | 0.559 | 0.777 | 0.650 | 233 |
| skunk | 0.739 | 0.804 | 0.770 | 194 |
| squirrel | 0.688 | 0.747 | 0.716 | 659 |
