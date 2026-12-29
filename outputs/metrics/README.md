# Métricas — Detecção e Segmentação

Três configurações de inferência foram rodadas para o estudo:

| Config | Modelo | min_size | max_size | det_per_img | Arquivo de resumo |
|---|---|---|---|---|---|
| Baseline | Faster R-CNN | 800 | 1333 | 100 | `coco_summary_bbox_ms800.csv` |
| Reduzido | Faster R-CNN | 320 | 500 | 20 | `coco_summary_bbox_ms320.csv` |
| Reduzido | Mask R-CNN | 320 | 500 | 20 | `coco_summary_segm.csv` |

- **Baseline (ms800):** AP@0.5 = 0.622 (referência original, executado em CPU)
- **Reduzido (ms320):** bbox AP@0.5 = 0.304, mask AP@0.5 = 0.279
- A diferença de ~51% no bbox entre ms800 e ms320 mostra que a **resolução interna** é o fator dominante; a diferença bbox × mask no mesmo setting (ms320) é de apenas 0.025, mostrando que a segmentação herda o erro de localização, não adiciona erro próprio.

## Per-image

- `per_image_metrics_bbox_ms800.csv` — detecção, ms800
- `per_image_metrics_bbox_ms320.csv` — detecção, ms320
- `per_image_segmentation_metrics.csv` — segmentação, ms320

## Predições

- `outputs/predictions/predictions_bbox_ms800.json` — bbox baseline
- `outputs/predictions/predictions_bbox_ms320.json` — bbox reduzido
- `outputs/predictions/predictions_segmentation.json` — mask