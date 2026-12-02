# Baseline results: frozen ResNet-50 + logistic regression

- Features: ResNet-50 (ImageNet IMAGENET1K_V2), 2,048-d, center crop 224 px, no fine-tuning
- Classifier: multinomial logistic regression, standardized features, class_weight='balanced', C = 0.1 chosen on seen-location validation macro-F1 (0.779)
- C search: C=0.001: 0.737, C=0.01: 0.772, C=0.1: 0.779, C=1.0: 0.769
- Confidence intervals: 500 bootstrap resamples of whole camera bursts

### All splits

| Split | N | Accuracy | Macro-F1 (95% CI) | Color F1 | IR (grayscale) F1 | Burst-level F1 | Cat→bobcat | Bobcat→cat |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| Train | 13,496 | 0.996 | 0.996 (0.995–0.997) | 1.000 | 0.995 | 0.999 | 0.0% | 0.0% |
| Seen-location val | 2,485 | 0.797 | 0.779 (0.753–0.800) | 0.812 | 0.670 | 0.827 | 0.5% | 0.0% |
| Unseen-location val | 1,603 | 0.195 | 0.137 (0.104–0.170) | 0.151 | 0.117 | 0.133 | 2.8% | 16.8% |
| Seen-location test | 14,478 | 0.587 | 0.562 (0.548–0.576) | 0.533 | 0.453 | 0.619 | 1.8% | 1.8% |
| Unseen-location test | 21,473 | 0.409 | 0.330 (0.321–0.338) | 0.282 | 0.274 | 0.362 | 5.1% | 8.7% |


## Per-class results, unseen-location test

| class | precision | recall | f1 | support |
|---|---|---|---|---|
| bird | 0.094 | 0.147 | 0.115 | 224 |
| bobcat | 0.253 | 0.266 | 0.259 | 2329 |
| car | 0.880 | 0.927 | 0.903 | 1113 |
| cat | 0.205 | 0.189 | 0.197 | 1418 |
| coyote | 0.343 | 0.308 | 0.325 | 2249 |
| dog | 0.476 | 0.500 | 0.488 | 888 |
| opossum | 0.503 | 0.525 | 0.513 | 5504 |
| rabbit | 0.058 | 0.130 | 0.081 | 843 |
| raccoon | 0.640 | 0.384 | 0.480 | 5469 |
| rodent | 0.004 | 0.017 | 0.007 | 58 |
| skunk | 0.098 | 0.277 | 0.145 | 328 |
| squirrel | 0.431 | 0.478 | 0.453 | 1050 |

## Per-class results, seen-location test

| class | precision | recall | f1 | support |
|---|---|---|---|---|
| bird | 0.501 | 0.550 | 0.524 | 573 |
| bobcat | 0.499 | 0.645 | 0.563 | 897 |
| car | 0.967 | 0.976 | 0.972 | 791 |
| cat | 0.507 | 0.501 | 0.504 | 1632 |
| coyote | 0.630 | 0.664 | 0.646 | 1326 |
| dog | 0.586 | 0.454 | 0.512 | 845 |
| opossum | 0.786 | 0.588 | 0.673 | 4524 |
| rabbit | 0.555 | 0.517 | 0.535 | 1757 |
| raccoon | 0.332 | 0.630 | 0.435 | 1047 |
| rodent | 0.457 | 0.481 | 0.469 | 233 |
| skunk | 0.351 | 0.686 | 0.464 | 194 |
| squirrel | 0.475 | 0.425 | 0.448 | 659 |
