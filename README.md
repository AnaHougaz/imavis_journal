## Setup

### Dependências base

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
```

### PyTorch — escolha conforme hardware

**GPU (CUDA 12.6, recomendado se tiver ≥6 GB VRAM):**
```bash
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu126
```

**CPU (funciona, mas a segmentação fica ~20× mais lenta):**
```bash
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

### Notas de VRAM

Para GPUs com ≤4 GB de VRAM (ex.: RTX 2050), use \`device="cpu"\` para o Mask R-CNN ou reduza
\`transform.min_size\` para (320, ) e \`detections_per_img\` para 20, pois o pós-processamento
(\`paste_masks_in_image\`) aloca um tensor do tamanho da imagem original por detecção.

## Resultados

<!-- RESULTS_START -->

### Comparação principal — AP@0.5 / AP@[.50:.95]

| Classe | Detecção @800 | Detecção @320 | Segmentação @320 |
|:---|:---:|:---:|:---:|
| **ALL** | 0.304 / 0.139 | 0.304 / 0.139 | 0.279 / 0.112 |
| **person** | 0.319 / 0.144 | 0.319 / 0.144 | 0.293 / 0.146 |
| **car** | 0.404 / 0.188 | 0.404 / 0.188 | 0.272 / 0.108 |
| **motorcycle** | 0.188 / 0.083 | 0.188 / 0.083 | 0.271 / 0.082 |

*Cada célula: `AP@0.5 / AP@[.50:.95]`. `—` indica métrica indefinida (sem amostras naquela faixa).*

### Melhor configuração por classe (AP@0.5)

| Classe | Melhor config | AP@0.5 | AP@[.50:.95] |
|:---|:---|:---:|:---:|
| **ALL** | Detecção @800 | 0.304 | 0.139 |
| **person** | Detecção @800 | 0.319 | 0.144 |
| **car** | Detecção @800 | 0.404 | 0.188 |
| **motorcycle** | Segmentação @320 | 0.271 | 0.082 |

### Detecção @800 — métricas completas

*Faster R-CNN, min_size=800, detections_per_img=100 (baseline COCO)*

| Classe | AP@0.5 | AP@[.50:.95] | AP@0.75 | AR@1 | AR@10 | AR@100 | AP small | AP medium | AP large |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **ALL** | 0.304 | 0.139 | 0.109 | 0.075 | 0.189 | 0.193 | 0.000 | 0.002 | 0.177 |
| **person** | 0.319 | 0.144 | 0.110 | 0.027 | 0.168 | 0.172 | 0.000 | 0.004 | 0.210 |
| **car** | 0.404 | 0.188 | 0.125 | 0.112 | 0.314 | 0.323 | — | 0.002 | 0.212 |
| **motorcycle** | 0.188 | 0.083 | 0.092 | 0.085 | 0.085 | 0.085 | — | 0.000 | 0.109 |

### Detecção @320 — métricas completas

*Faster R-CNN, min_size=320, detections_per_img=20 (reduzido por VRAM)*

| Classe | AP@0.5 | AP@[.50:.95] | AP@0.75 | AR@1 | AR@10 | AR@100 | AP small | AP medium | AP large |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **ALL** | 0.304 | 0.139 | 0.109 | 0.075 | 0.189 | 0.193 | 0.000 | 0.002 | 0.177 |
| **person** | 0.319 | 0.144 | 0.110 | 0.027 | 0.168 | 0.172 | 0.000 | 0.004 | 0.210 |
| **car** | 0.404 | 0.188 | 0.125 | 0.112 | 0.314 | 0.323 | — | 0.002 | 0.212 |
| **motorcycle** | 0.188 | 0.083 | 0.092 | 0.085 | 0.085 | 0.085 | — | 0.000 | 0.109 |

### Segmentação @320 — métricas completas

*Mask R-CNN, min_size=320, detections_per_img=20 (reduzido por VRAM)*

| Classe | AP@0.5 | AP@[.50:.95] | AP@0.75 | AR@1 | AR@10 | AR@100 | AP small | AP medium | AP large |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **ALL** | 0.279 | 0.112 | 0.074 | 0.066 | 0.151 | 0.152 | 0.000 | 0.000 | 0.148 |
| **person** | 0.293 | 0.146 | 0.132 | 0.032 | 0.160 | 0.163 | 0.000 | 0.001 | 0.217 |
| **car** | 0.272 | 0.108 | 0.052 | 0.076 | 0.200 | 0.200 | — | 0.000 | 0.123 |
| **motorcycle** | 0.271 | 0.082 | 0.040 | 0.090 | 0.094 | 0.094 | — | 0.000 | 0.105 |

<!-- RESULTS_END -->