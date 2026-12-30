# Fine-grained recognition (Characterize, 250 PPM)

**Task:** pedestrian attribute recognition. **Model:** PromptPAR (CLIP ViT-L/14), official PA-100K weights, without fine-tuning.

**Input:** crop of each person from the reference boxes, with original proportions and black borders to 224 × 224 pixels. **Reference:** attributes of the ten participants. **Metric:** mean accuracy (mA), the average between recall and specificity of each attribute; a constant answer results in 50%.

```bash
bash scripts/reproduce.sh par
```

| Script | Function |
|:--|:--|
| `src/inference/run_par_inference.py` | scores of 26 attributes for 348 people |
| `src/evaluation/evaluate_par.py` | mA, recall, and specificity per PPM range |
| `src/visualization/plots_par.py` | figures |

| PPM | < 50 | 50–75 | 75–100 | 100–150 | 150–200 | 200–300 | 300–500 | > 500 |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| mA (%) | 55.2 | 54.2 | 59.0 | 59.7 | 67.9 | 71.4 | 72.9 | 77.6 |

The six main attributes are gender, hat, glasses, long coat, logo, and plaid. The errors in gender were concentrated in the participants recorded as women (recall of 56.9%, compared with 97.7% for men). Therefore, this attribute should not be used for decisions about people.

Results: `outputs/metrics/par_*.csv` and `per_person_par.csv`.
