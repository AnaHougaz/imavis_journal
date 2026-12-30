# Pose estimation (Perceive, 125 PPM)

**Model:** YOLO11m-pose, COCO keypoints, without fine-tuning. Inputs of 640, 1280, and 2560 pixels.

**Reference:** 17 keypoints of 344 people, initialized with the same model on enlarged crops and corrected manually; localization scores are therefore optimistic. **Metrics:** OKS-AP, recall (OKS ≥ 0.5), and PCK.

```bash
bash scripts/reproduce.sh pose
```

| Script | Function |
|:--|:--|
| `src/data/prepare_pose_face_annotations.py` | converts the Roboflow exports to the format of the project |
| `src/inference/run_pose_inference.py` | inference with three input sizes |
| `src/evaluation/evaluate_pose.py` | metrics and logistic fit |
| `src/visualization/plots_pose.py` | figures |

**Main result:** 90% recall at 423, 289, and 186 PPM for inputs of 640, 1280, and 2560 pixels.

Results: `outputs/metrics/pose_*.csv` and `per_image_pose_metrics.csv`.
