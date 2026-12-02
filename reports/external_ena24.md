# External test: ENA24-detection camera traps (eastern North America, LILA)

- 1,499 photos (0 sampled files skipped as unreadable), camera ids not provided, no burst ids or timestamps, so near-duplicate frames are possible; classes present: bobcat 300, cat 300, bird 100, coyote 100, dog 100, opossum 100, rabbit 100, raccoon 100, skunk 100, squirrel 100, car 99
- Never used for training or tuning our classifiers. MegaDetector's training data included ENA24, so the detection rate here is optimistic
- App pipeline exactly as deployed: MegaDetector v5a live, cutoff 0.2, crop model, full-frame fallback
- MegaDetector found an animal (≥ 0.2) in 93.4% of photos

## Results

| pipeline | macro-F1 (95% CI, photo bootstrap) | accuracy | bobcat recall | cat recall | bobcat→cat | cat→bobcat |
|---|---|---|---|---|---|---|
| full-frame model only | 0.322 (0.301–0.342) | 0.328 | 0.490 | 0.027 | 3.3% | 37.3% |
| MegaDetector + app crop model (resnet50_weighted_bbox_scaleaug) | 0.633 (0.608–0.657) | 0.625 | 0.563 | 0.467 | 7.3% | 14.3% |
| MegaDetector + efficientnet_b0_weighted_bbox_scaleaug | 0.611 (0.585–0.632) | 0.594 | 0.513 | 0.367 | 8.3% | 11.7% |

## By class (app pipeline)

| class | n | animal found (MD ≥ 0.2) | recall (app) |
|---|---|---|---|
| bird | 100 | 100.0% | 0.720 |
| bobcat | 300 | 100.0% | 0.563 |
| car | 99 | 2.0% | 0.707 |
| cat | 300 | 99.7% | 0.467 |
| coyote | 100 | 100.0% | 0.820 |
| dog | 100 | 100.0% | 0.570 |
| opossum | 100 | 100.0% | 0.710 |
| rabbit | 100 | 99.0% | 0.940 |
| raccoon | 100 | 100.0% | 0.690 |
| skunk | 100 | 100.0% | 0.520 |
| squirrel | 100 | 100.0% | 0.610 |

Source: ENA24-detection, LILA BC (CDLA-Permissive 1.0); Yousif, Kays & He (2019), IEEE Transactions on Circuits and Systems for Video Technology.
