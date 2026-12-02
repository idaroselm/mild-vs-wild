# External test: Felidae Conservation Fund camera traps (LILA, released March 2026)

- 1,109 photos (2 sampled files skipped as unreadable), 204 cameras, one photo per burst; classes present: bobcat 299, coyote 100, rabbit 100, raccoon 100, rodent 100, skunk 100, squirrel 100, opossum 99, bird 98, dog 12, cat 1
- Never used for training or tuning; MegaDetector v5 (2022) predates the release, so the detector has not seen it either
- App pipeline exactly as deployed: MegaDetector v5a live, cutoff 0.2, crop model, full-frame fallback
- MegaDetector found an animal (≥ 0.2) in 97.6% of photos

## Results

| pipeline | macro-F1 (95% CI, camera bootstrap) | accuracy | bobcat recall | cat recall | bobcat→cat | cat→bobcat |
|---|---|---|---|---|---|---|
| full-frame model only | 0.273 (0.252–0.318) | 0.352 | 0.425 | 0.000 | 4.0% | 0.0% |
| MegaDetector + app crop model (resnet50_weighted_bbox_scaleaug) | 0.549 (0.522–0.628) | 0.628 | 0.612 | 0.000 | 8.4% | 0.0% |
| MegaDetector + efficientnet_b0_weighted_bbox_scaleaug | 0.539 (0.510–0.618) | 0.608 | 0.522 | 0.000 | 13.7% | 0.0% |

## By class (app pipeline)

| class | n | animal found (MD ≥ 0.2) | recall (app) |
|---|---|---|---|
| bird | 98 | 92.9% | 0.622 |
| bobcat | 299 | 99.7% | 0.612 |
| cat | 1 | 100.0% | 0.000 |
| coyote | 100 | 100.0% | 0.800 |
| dog | 12 | 100.0% | 0.417 |
| opossum | 99 | 99.0% | 0.667 |
| rabbit | 100 | 100.0% | 0.670 |
| raccoon | 100 | 100.0% | 0.650 |
| rodent | 100 | 95.0% | 0.360 |
| skunk | 100 | 94.0% | 0.800 |
| squirrel | 100 | 93.0% | 0.530 |

Source: Felidae Conservation Fund 2020-2025, LILA BC (CDLA-Permissive 1.0); Granados et al. (2024), Wildlife Biology e01290.
