# Robustness analyses

These analyses verify which conclusions depend on the model, on the confidence threshold, or on factors other than PPM.

```bash
R=/path/to/weights bash scripts/reproduce.sh robustness
```

| Script | Function | Output in `outputs/metrics/` |
|:--|:--|:--|
| `src/evaluation/evaluate_uncertainty.py` | 95% confidence intervals (bootstrap over images), removal of one distance at a time, and aperture | `threshold_uncertainty.csv`, `aperture.csv` |
| `src/inference/run_robustness_inference.py` | other architectures, tiles, reduced density with fixed framing, and replaced surroundings | predictions, not versioned |
| `src/evaluation/evaluate_robustness.py` | evaluation of the previous step | `architectures.csv`, `threshold_vs_confidence.csv`, `resampled_fixed_framing.csv`, `context_same_pixels.csv` |
| `src/inference/run_ocr_resampled.py` | reading of the poster in photographs of reduced density | `ocr_resampled.csv` |
| `src/evaluation/evaluate_face_aligned.py` | SCRFD, face alignment, and a second recognition model | `face_aligned.csv` (and `per_face_aligned.csv`, generated locally) |

In `architectures.csv`, `ppm90` is an extrapolation when `max_bin_recall` is below 0.9 and should not be interpreted.

**Additional weights** (folder `R`): `yolo11m.pt`, `yolo11m-seg.pt`, `yolo11m-pose.pt`, and `rtdetr-l.pt` from the Ultralytics assets (AGPL-3.0); `scrfd.onnx` and `w600k.onnx` are `det_10g.onnx` and `w600k_r50.onnx` from the InsightFace `buffalo_l` package, licensed for non-commercial research only. Face embeddings are not saved.
