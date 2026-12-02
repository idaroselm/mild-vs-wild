# Model comparison (macro-F1, 95% CI from burst bootstrap)

| Run | Seen-location test | Unseen-location test | Unseen burst-level | Cat recall (unseen) | Bobcat recall (unseen) | Cat→bobcat | Bobcat→cat | Train min |
|---|---|---|---:|---:|---:|---:|---:|---:|
| baseline (frozen ResNet-50 + LR) | 0.562 (0.548–0.576) | 0.330 (0.321–0.338) | 0.362 | 0.189 | 0.266 | 5.1% | 8.7% | — |
| efficientnet_b0_weighted_full | 0.626 (0.611–0.641) | 0.397 (0.388–0.407) | 0.443 | 0.334 | 0.358 | 7.8% | 19.5% | 61 |
| efficientnet_b0_weighted_full_valcams51-90-108 | 0.620 (0.606–0.636) | 0.374 (0.365–0.382) | 0.427 | 0.300 | 0.287 | 4.3% | 15.5% | 35 |
| efficientnet_b0_weighted_bbox | 0.795 (0.782–0.806) | 0.579 (0.568–0.588) | 0.643 | 0.530 | 0.556 | 4.1% | 10.2% | 51 |
| efficientnet_b0_weighted_bbox_mdv5a (fallback a, cutoff 0.0) | 0.802 (0.790–0.813) | 0.581 (0.570–0.592) | 0.651 | 0.543 | 0.562 | 4.4% | 11.1% | — |
| efficientnet_b0_weighted_bbox_scaleaug | 0.799 (0.787–0.810) | 0.584 (0.575–0.595) | 0.652 | 0.545 | 0.534 | 3.8% | 10.3% | 46 |
| efficientnet_b0_weighted_bbox_scaleaug_mdv5a (fallback a, cutoff 0.2) | 0.814 (0.802–0.825) | 0.585 (0.576–0.595) | 0.653 | 0.563 | 0.553 | 3.9% | 10.2% | — |
| resnet50_weighted_bbox_scaleaug | 0.786 (0.774–0.799) | 0.587 (0.576–0.596) | 0.652 | 0.507 | 0.661 | 5.8% | 6.2% | 86 |
| resnet50_weighted_bbox_scaleaug_mdv5a (fallback a, cutoff 0.05) | 0.798 (0.786–0.810) | 0.587 (0.576–0.596) | 0.653 | 0.514 | 0.664 | 5.2% | 5.8% | — |
| baseline on crops (frozen ResNet-50 + LR, human boxes) | 0.700 (0.686–0.713) | 0.501 (0.490–0.511) | 0.573 | 0.462 | 0.401 | 3.2% | 12.8% | — |
| baseline on crops (frozen ResNet-50 + LR, MegaDetector boxes) | 0.702 (0.690–0.714) | 0.498 (0.488–0.509) | 0.573 | 0.462 | 0.392 | 3.9% | 12.7% | — |
| resnet50_unweighted_bbox_scaleaug | 0.802 (0.790–0.813) | 0.595 (0.583–0.606) | 0.652 | 0.518 | 0.625 | 3.2% | 7.6% | 67 |
| resnet50_unweighted_bbox_scaleaug_mdv5a (fallback a, cutoff 0.05) | 0.813 (0.803–0.824) | 0.593 (0.582–0.603) | 0.653 | 0.520 | 0.636 | 4.1% | 7.6% | — |
