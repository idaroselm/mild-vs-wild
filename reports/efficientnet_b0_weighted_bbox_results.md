# Results: efficientnet_b0_weighted_bbox

- Architecture: efficientnet_b0 (ImageNet-pretrained)
- Input: square crop around the ground-truth box (+15% padding), 224 px
- Phase 1: new 12-class layer only, 2 epoch(s), lr 0.001
- Phase 2: all layers, up to 12 epochs, lr 0.0003, cosine schedule, AdamW (wd 1e-4), early stopping patience 3
- Loss: cross-entropy, class-weighted (inverse frequency)
- Augmentation: random resized crop 224 (scale 0.5-1), horizontal flip, color jitter, random grayscale 20%
- Batch size 64; seed 5660; device mps
- Model selection / early stopping on: seen-location val
- Best epoch: 14 (seen-location val macro-F1 0.833); total training time 51 min

### All splits

| Split | N | Accuracy | Macro-F1 (95% CI) | Color F1 | IR (grayscale) F1 | Burst-level F1 | Cat→bobcat | Bobcat→cat |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| Train | 13,496 | 0.975 | 0.973 (0.969–0.978) | 0.987 | 0.969 | 0.992 | 0.1% | 0.1% |
| Seen-location val | 2,485 | 0.848 | 0.833 (0.807–0.856) | 0.876 | 0.776 | 0.855 | 0.5% | 0.6% |
| Unseen-location val | 1,603 | 0.651 | 0.492 (0.438–0.552) | 0.398 | 0.495 | 0.578 | 5.6% | 8.9% |
| Seen-location test | 14,478 | 0.828 | 0.795 (0.782–0.806) | 0.716 | 0.705 | 0.852 | 1.1% | 1.9% |
| Unseen-location test | 21,473 | 0.700 | 0.579 (0.568–0.588) | 0.507 | 0.493 | 0.643 | 4.1% | 10.2% |


## Per-class results, unseen-location test

| class | precision | recall | f1 | support |
|---|---|---|---|---|
| bird | 0.202 | 0.469 | 0.282 | 224 |
| bobcat | 0.670 | 0.556 | 0.608 | 2329 |
| car | 0.958 | 0.965 | 0.962 | 1113 |
| cat | 0.468 | 0.530 | 0.497 | 1418 |
| coyote | 0.619 | 0.661 | 0.639 | 2249 |
| dog | 0.713 | 0.675 | 0.693 | 888 |
| opossum | 0.814 | 0.810 | 0.812 | 5504 |
| rabbit | 0.512 | 0.631 | 0.565 | 843 |
| raccoon | 0.915 | 0.660 | 0.767 | 5469 |
| rodent | 0.018 | 0.034 | 0.024 | 58 |
| skunk | 0.339 | 0.774 | 0.472 | 328 |
| squirrel | 0.501 | 0.827 | 0.624 | 1050 |

## Per-class results, seen-location test

| class | precision | recall | f1 | support |
|---|---|---|---|---|
| bird | 0.743 | 0.752 | 0.748 | 573 |
| bobcat | 0.616 | 0.882 | 0.725 | 897 |
| car | 0.924 | 0.999 | 0.960 | 791 |
| cat | 0.784 | 0.827 | 0.805 | 1632 |
| coyote | 0.819 | 0.827 | 0.823 | 1326 |
| dog | 0.783 | 0.682 | 0.729 | 845 |
| opossum | 0.973 | 0.835 | 0.899 | 4524 |
| rabbit | 0.842 | 0.817 | 0.829 | 1757 |
| raccoon | 0.747 | 0.879 | 0.807 | 1047 |
| rodent | 0.739 | 0.803 | 0.770 | 233 |
| skunk | 0.617 | 0.840 | 0.712 | 194 |
| squirrel | 0.747 | 0.713 | 0.730 | 659 |
