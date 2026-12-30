# Scene classification (Overview, 20 PPM)

**Model:** ResNet-18 pretrained on Places365, without fine-tuning. Input of 224 × 224 pixels after the official resizing and central crop.

**Reference:** a fixed set of accepted categories, since all photographs show the same place. **Metric:** Top-k accuracy.

```bash
bash scripts/reproduce.sh scene
```

| Script | Function |
|:--|:--|
| `src/inference/run_scene_inference.py` | full photographs, resampling to fixed PPM values, and crops with controlled field of view |
| `src/evaluation/evaluate_scene.py` | Top-k accuracy and comparison between PPM and field of view |
| `src/visualization/plots_scene.py` | figures |

**Main result:** resampling to 20 PPM maintained Top-1 at 58.3%. Changing the field of view had a larger effect than changing PPM. Because there is a single scene, the result measures the stability of the prediction and not general accuracy.

Results: `outputs/metrics/scene_*.csv` and `per_image_scene_metrics.csv`.
