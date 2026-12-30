# Face recognition (Validate, 500 PPM)

**Models:** Haar cascade (OpenCV 4) for detection and ArcFace (ONNX weights of DeepFace) for identification.

**Reference:** 346 face boxes with ten anonymous identities. **Metrics:** detection recall, rank-1, CMC, AUC, and false accept rate at the default threshold of 0.68.

```bash
bash scripts/reproduce.sh face
```

| Script | Function |
|:--|:--|
| `src/inference/run_face_inference.py` | detection and embeddings |
| `src/evaluation/evaluate_face.py` | detection, identification, and verification |
| `src/visualization/plots_face.py` | figures |

**Main result:** rank-1 of 66.7% above 500 PPM with reference boxes, and 30.0% in the complete pipeline. Even in this range, 74.3% of the pairs of different people were accepted at the default threshold.

Face embeddings are biometric data and are not distributed. They are generated locally in `outputs/predictions/`, which is ignored by git.

Results: `outputs/metrics/face_*.csv` and `per_face_metrics.csv`.

This result refers to the default pipeline. With SCRFD, aligned faces, and ArcFace trained on WebFace600K, rank-1 above 500 PPM is 96.7%. See [robustness.md](robustness.md).
