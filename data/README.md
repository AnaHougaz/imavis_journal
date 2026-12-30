# Data

## Photographs

The 36 photographs show identifiable people and are not distributed in this repository. They are available upon request to the corresponding author of the paper. After receiving them, copy the files to `data/images/`.

File names follow the pattern `shot_<n>_d_<distance in m>_f_<focal length in mm>.JPG`. PPM is calculated from the focal length recorded in the EXIF metadata (Nikon D7000, 4928 × 3264 pixels, pixel pitch of 4.79 µm), so the metadata must be preserved.

## Reference annotations (`labels_coco/`)

| File | Content |
|:--|:--|
| `annotations_detection_coco.json` | boxes of 488 objects: 348 people, 107 cars, 33 motorcycles |
| `annotations_segmentation_coco.json` | instance masks of the same classes |
| `annotations_pose_coco.json` | 17 COCO keypoints for 344 people |
| `annotations_face_coco.json` | 346 face boxes; `category_id` is the anonymous identity (1–10) |
| `annotations_ocr_coco.json` | poster and 108 word boxes with transcription |

Boxes are `[x, y, width, height]` in pixels of the original photograph. Categories follow COCO: person 1, car 3, motorcycle 4. Files that begin with `_` are the original Roboflow exports used by the scripts in `src/data/`.

## Person attributes (`preannotations/atributos_pessoa/`)

- `atributos_por_pessoa.csv`: one row per participant (P01–P10); 1 = present, 0 = absent.
- `por_foto.csv`: attributes that change between photographs (the hat of P03); an empty value means that it could not be determined and is excluded from the evaluation.

The other folders in `preannotations/` contain initial suggestions used during the annotation and are not reference data, except `pessoas.csv`, which associates each person box with an anonymous code.
