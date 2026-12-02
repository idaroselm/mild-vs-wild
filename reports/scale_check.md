# Crop size check (validation only)

Close-up = crop side above 120 px in the 256 px image. Boxes from MegaDetector (top animal box).
Decision rule (set before running): app cap = best unseen-location val macro-F1; no cap wins ties within 0.005.

| model | cap (px) | Seen-location val macro-F1 | Seen-location val close-up acc (n=354) | Unseen-location val macro-F1 | Unseen-location val close-up acc (n=228) |
|---|---|---|---|---|---|
| efficientnet_b0_weighted_bbox | none | 0.828 | 0.819 | 0.505 | 0.127 |
| efficientnet_b0_weighted_bbox | 160 | 0.829 | 0.819 | 0.506 | 0.145 |
| efficientnet_b0_weighted_bbox | 128 | 0.831 | 0.825 | 0.509 | 0.154 |
| efficientnet_b0_weighted_bbox | 112 | 0.827 | 0.811 | 0.510 | 0.158 |
| efficientnet_b0_weighted_bbox | 96 | 0.825 | 0.799 | 0.504 | 0.154 |
| efficientnet_b0_weighted_bbox | 80 | 0.822 | 0.788 | 0.509 | 0.180 |
| efficientnet_b0_weighted_bbox | 64 | 0.816 | 0.782 | 0.487 | 0.132 |
| efficientnet_b0_weighted_bbox_scaleaug | none | 0.814 | 0.808 | 0.498 | 0.175 |
| efficientnet_b0_weighted_bbox_scaleaug | 160 | 0.814 | 0.814 | 0.497 | 0.154 |
| efficientnet_b0_weighted_bbox_scaleaug | 128 | 0.815 | 0.825 | 0.497 | 0.167 |
| efficientnet_b0_weighted_bbox_scaleaug | 112 | 0.816 | 0.822 | 0.500 | 0.189 |
| efficientnet_b0_weighted_bbox_scaleaug | 96 | 0.816 | 0.828 | 0.497 | 0.211 |
| efficientnet_b0_weighted_bbox_scaleaug | 80 | 0.815 | 0.816 | 0.493 | 0.206 |
| efficientnet_b0_weighted_bbox_scaleaug | 64 | 0.813 | 0.794 | 0.481 | 0.189 |

- **efficientnet_b0_weighted_bbox:** no cap 0.505; best cap 112 (0.510) → app setting: **none**
- **efficientnet_b0_weighted_bbox_scaleaug:** no cap 0.498; best cap 112 (0.500) → app setting: **none**
