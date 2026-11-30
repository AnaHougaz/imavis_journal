## Setup

### Dependências base

\`\`\`bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
\`\`\`

### PyTorch — escolha conforme hardware

**GPU (CUDA 12.6, recomendado se tiver ≥6 GB VRAM):**
\`\`\`bash
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu126
\`\`\`

**CPU (funciona, mas a segmentação fica ~20× mais lenta):**
\`\`\`bash
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
\`\`\`

### Notas de VRAM

Para GPUs com ≤4 GB de VRAM (ex.: RTX 2050), use \`device="cpu"\` para o Mask R-CNN ou reduza
\`transform.min_size\` para (320, ) e \`detections_per_img\` para 20, pois o pós-processamento
(\`paste_masks_in_image\`) aloca um tensor do tamanho da imagem original por detecção.