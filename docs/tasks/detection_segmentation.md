# Object detection (Outline, 40 PPM) and instance segmentation (Discern, 80 PPM)

**Models:** Faster R-CNN and Mask R-CNN with ResNet-50-FPN, COCO weights from torchvision, without fine-tuning.

**Reference:** 488 boxes and masks (person, car, motorcycle). **Criterion:** same class, confidence ≥ 0.5, and IoU ≥ 0.5, calculated between boxes for detection and between masks for segmentation. **Metrics:** AP, recall, and precision.

```bash
bash scripts/reproduce.sh detseg
```

| Script | Function |
|:--|:--|
| `src/inference/run_det_seg_inference.py` | inference with three input sizes |
| `src/evaluation/evaluate_det_seg.py` | AP, recall, precision, and logistic fit of recall versus PPM |
| `src/evaluation/false_positive_types.py` | classification of the false positives |
| `src/visualization/plots_det_seg.py` | figures |

The option `--size` is the maximum side accepted by torchvision. Values 500, 1333, and 2560 result in a longer side of 483, 1207, and 2560 pixels.

| PPM for 90% recall | 483 px | 1207 px | 2560 px |
|:--|--:|--:|--:|
| Detection | 735\* | 272 | 204 |
| Segmentation | 608\* | 253 | 165 |

\* Extrapolated by the fitted curve: no PPM range reached 90% recall with this input.

Results: `outputs/metrics/det_seg_*.csv` and `per_image_det_seg_metrics.csv`. `gradcam_detection.py` is an exploratory analysis that is not used in the paper.
