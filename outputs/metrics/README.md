# Results

CSV files behind the tables and figures of the paper. `python -m scripts.verify_results` compares the main values with the text.

| Files | Task | Content |
|:--|:--|:--|
| `scene_*.csv`, `per_image_scene_metrics.csv` | Scene | Top-k per PPM range; FOV and resampling controls |
| `det_seg_*.csv`, `per_image_det_seg_metrics.csv` | Detection and segmentation | AP, recall, and precision for inputs of 483, 1207, and 2560 px (`size` 500, 1333, 2560); PPM for 50% and 90% recall |
| `pose_*.csv`, `per_image_pose_metrics.csv` | Pose | OKS-AP, recall, and PCK |
| `par_*.csv`, `per_person_par.csv` | Fine-grained | mA, recall, and specificity per PPM range, attribute, and configuration |
| `face_*.csv`, `per_face_metrics.csv` | Face | detection, rank-1, CMC, and verification |
| `ocr_*.csv`, `per_word_ocr_metrics.csv` | Text | detection, reading, and complete pipeline |
| `fov_by_task.csv`, `fov_limits.csv` | All | correct results per field-of-view range; widest field of view for 90% recall |
| `threshold_uncertainty.csv`, `architectures.csv`, and others | Robustness | see [docs/tasks/robustness.md](../../docs/tasks/robustness.md) |
| `runtime.csv` | All | inference time and GPU memory |

`coco_summary*`, `per_image_metrics_bbox_*`, and `per_image_segmentation_metrics.csv` belong to an earlier evaluation of detection and segmentation. They are kept for the record and are **not** used in the paper.
