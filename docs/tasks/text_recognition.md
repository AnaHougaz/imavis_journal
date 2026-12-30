# Text recognition (Scrutinize, 1500 PPM)

**Model:** EasyOCR (CRAFT detector and CRNN reader), Portuguese and English, without fine-tuning. Detector inputs of 1280, 2560, and 4928 pixels.

**Reference:** 108 word boxes of a handwritten poster with letters of approximately 10 cm. **Criterion:** IoU ≥ 0.5 and character accuracy rate (CAR) ≥ 0.7.

```bash
bash scripts/reproduce.sh ocr
```

| Script | Function |
|:--|:--|
| `src/data/prepare_ocr_annotations.py` | reference boxes and transcription |
| `src/inference/run_ocr_inference.py` | complete pipeline and reading from the reference boxes |
| `src/evaluation/evaluate_ocr.py` | detection, reading, and logistic fit |
| `src/visualization/plots_ocr.py` | figures |

**Main result:** 90% of the words at 302 PPM with the default input of 2560 pixels. Smaller letters would require higher densities.

Results: `outputs/metrics/ocr_*.csv` and `per_word_ocr_metrics.csv`.
