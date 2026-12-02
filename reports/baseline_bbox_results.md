# Baseline on crops: frozen ResNet-50 + logistic regression

- Same procedure as `baseline_results.md` (nothing re-tuned); input = square crop around the animal, padded 15%
- Training crops: human boxes. Evaluation: human boxes (upper bound) and MegaDetector v5a's top animal box (any confidence; no detection = full frame)
- C = 0.01 chosen on seen-location validation macro-F1 (0.773); search: C=0.001: 0.765, C=0.01: 0.773, C=0.1: 0.760, C=1.0: 0.757

### MegaDetector boxes

| Split | N | Accuracy | Macro-F1 (95% CI) | Color F1 | IR (grayscale) F1 | Burst-level F1 | Cat→bobcat | Bobcat→cat |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| Train | 13,496 | 0.971 | 0.975 (0.972–0.978) | 0.981 | 0.966 | 0.995 | 0.2% | 0.1% |
| Seen-location val | 2,485 | 0.754 | 0.739 (0.711–0.765) | 0.760 | 0.665 | 0.781 | 2.6% | 4.5% |
| Unseen-location val | 1,603 | 0.438 | 0.365 (0.326–0.408) | 0.297 | 0.344 | 0.417 | 8.3% | 14.0% |
| Seen-location test | 14,478 | 0.738 | 0.702 (0.690–0.714) | 0.658 | 0.585 | 0.785 | 2.3% | 3.6% |
| Unseen-location test | 21,473 | 0.606 | 0.498 (0.488–0.509) | 0.445 | 0.441 | 0.573 | 3.9% | 12.7% |


### Human boxes (upper bound)

| Split | N | Accuracy | Macro-F1 (95% CI) | Color F1 | IR (grayscale) F1 | Burst-level F1 | Cat→bobcat | Bobcat→cat |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| Train | 13,496 | 0.971 | 0.975 (0.972–0.978) | 0.981 | 0.966 | 0.995 | 0.2% | 0.1% |
| Seen-location val | 2,485 | 0.785 | 0.773 (0.745–0.800) | 0.805 | 0.698 | 0.802 | 5.2% | 3.2% |
| Unseen-location val | 1,603 | 0.443 | 0.368 (0.328–0.417) | 0.285 | 0.355 | 0.409 | 4.2% | 13.4% |
| Seen-location test | 14,478 | 0.733 | 0.700 (0.686–0.713) | 0.658 | 0.581 | 0.782 | 2.0% | 3.2% |
| Unseen-location test | 21,473 | 0.603 | 0.501 (0.490–0.511) | 0.442 | 0.439 | 0.573 | 3.2% | 12.8% |


## Per-class results, unseen-location test (MegaDetector boxes)

| class | precision | recall | f1 | support |
|---|---|---|---|---|
| bird | 0.168 | 0.375 | 0.232 | 224 |
| bobcat | 0.496 | 0.392 | 0.438 | 2329 |
| car | 0.993 | 0.939 | 0.965 | 1113 |
| cat | 0.396 | 0.462 | 0.426 | 1418 |
| coyote | 0.560 | 0.550 | 0.555 | 2249 |
| dog | 0.600 | 0.653 | 0.626 | 888 |
| opossum | 0.741 | 0.728 | 0.735 | 5504 |
| rabbit | 0.245 | 0.359 | 0.291 | 843 |
| raccoon | 0.811 | 0.582 | 0.678 | 5469 |
| rodent | 0.017 | 0.103 | 0.029 | 58 |
| skunk | 0.329 | 0.640 | 0.434 | 328 |
| squirrel | 0.465 | 0.745 | 0.572 | 1050 |
