# data/ — Anotações e imagens

## Estrutura
```text
data/
├── images/ # 36 imagens (shot_<n>d<dist>f<focal>.JPG)
├── labels_yolo/ # 36 .txt em formato YOLO (origem da detecção)
└── labels_coco/
├── annotations_detection_coco.json # ground truth da DETECÇÃO (fonte: yolo_to_coco.py)
├── annotations_detection.csv # visão achatada do anterior
├── annotations_segmentation_coco.json # ground truth da SEGMENTAÇÃO (fonte: merge)
├── annotations_segmentation.csv # visão achatada do anterior
└── _annotations_formatado.json # export bruto do Roboflow (fonte da segmentação)
```

## Formatos

**YOLO** (`.txt`): `<classe> <x_center> <y_center> <w> <h>`, normalizado em [0,1]. Só bbox, sem máscara. Não foi usado pra detecção. Usamos yolo_to_coco e usamos as anotações padrão COCO.

**COCO** (`.json`): estrutura `{images, annotations, categories}`. Bbox em pixels `[x,y,w,h]`; na segmentação, `segmentation` com lista de polígonos em pixels. Formato exigido pelo `pycocotools`/`COCOeval`.

## Pipelines

### Detecção — `annotations_detection_coco.json`

Gerado por `src/data/yolo_to_coco.py`. Mapeamento de classes para os IDs COCO pré-treinados: `person→1`, `car→3`, `motorcycle→4`. Usado pelo `evaluate.py` com `iouType="bbox"`.

### Segmentação — `annotations_segmentation_coco.json`

Gerado por `src/data/merge_segmentation_annotations.py` a partir de `_annotations_formatado.json` + `annotations_detection_coco.json`. Faz:

1. **Remapeia categorias** do Roboflow (`{1:car, 2:motorcycle, 3:person}`) para COCO (`{3:car, 4:motorcycle, 1:person}`).
2. **Normaliza filenames**: o Roboflow exporta `shot_X_JPG.rf.<hash>.JPG`; o merge remove o sufixo `_JPG.rf.<hash>` e volta para `shot_X.JPG`.
3. **Funde fragmentos de oclusão**: quando uma pessoa cobre parte de um carro, o carro foi anotado em 2–3 polígonos separados. O merge une esses polígonos numa única anotação multi-polígono (`segmentation: [poly1, poly2, ...]`), que é o formato oficial do COCO para oclusão.

Sem o merge, o `COCOeval(iouType="segm")` compararia a máscara prevista com cada fragmento isolado e marcaria tudo como miss. Com o merge, a máscara unificada casa com a predição e o mAP de máscara fica **comparável ao de bbox** (mesmos ~488 objetos físicos).

## CSV

`src/data/export_annotations_csv.py` achata os JSONs em CSV (uma linha por anotação) para inspeção. Fonte de verdade continua sendo o JSON; o CSV é **derivado**. Se editar o CSV, o pipeline não vê. Regenere sempre após mudanças:

```bash
python -m src.data.export_annotations_csv
```

## Ordem de execução agora

```bash
# 1. Renomear JSON de detecção
git mv data/labels_coco/annotations_coco.json data/labels_coco/annotations_detection_coco.json
```
# 2. Atualizar paths nos scripts
grep -rl "data/labels_coco/annotations_coco.json" src/ | \
  xargs sed -i 's|data/labels_coco/annotations_coco.json|data/labels_coco/annotations_detection_coco.json|g'

# 3. Substituir merge_segmentation_annotations.py (versão nova, com normalize_fname)

# 4. Rodar o merge
python -m src.data.merge_segmentation_annotations

# 5. Exportar CSVs
python -m src.data.export_annotations_csv

# 6. Colar data/README.md

# 7. Sanity check: detecção continua funcionando?
python -u -m src.evaluation.evaluate ; echo "exit: $?"
```