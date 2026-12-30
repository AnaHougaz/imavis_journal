# Pré-anotações para o Roboflow

Sugestões automáticas. **Não são ground truth até alguém revisar.**
Base: caixas e máscaras de `data/labels_coco/`.

| Pasta | Tipo de projeto no Roboflow | Classes | Origem |
|---|---|---|---|
| `ocr/` | Instance Segmentation | poster, SENAi, CiMATEC, UNIVERSIDADE | EasyOCR; sem leitura, posição copiada da foto de 140 mm da mesma distância |
| `roupas/` | Object Detection | 4 categorias Fashionpedia | Geometria (pose + máscara). NÃO é o Attribute-Mask R-CNN |
| `cena/` | Multi-Label Classification | field_road, forest_road em todas as fotos (mesmo local) | Definido pela descrição do local, não pelo modelo. Top-5 da ResNet-18 em `top5_places365.csv` |

Pose e face já foram revisadas: ver `data/labels_coco/annotations_pose_coco.json` e `annotations_face_coco.json`.

## Importar
Um projeto por tarefa. Arraste as 36 fotos de `data/images/` junto com o arquivo da pasta
(`_annotations.coco.json` ou `_classes.csv`).

## Arquivos de apoio
- `revisao.csv`: o que conferir primeiro, com motivo e PPM (Nikon D7000, sensor de 23,6 mm).
- `pessoas.csv`: ID anônimo de cada caixa de pessoa, atribuído pela roupa.

## Regras de revisão
- Keypoints: visibilidade 2 = confiança > 0,5; 1 = entre 0,2 e 0,5; 0 = não proposto.
  O valor 1 aqui significa "incerto", não "ocluso": corrigir na revisão.
- Ilegível a olho nu: apagar e registrar como não anotável; não adivinhar.
- As sugestões vêm de modelos avaliados no artigo. Declarar isso e a correção humana no texto,
  para o ground truth não favorecer esses modelos.
