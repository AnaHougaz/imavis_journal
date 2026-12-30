# IEC 62676-4 pixel density levels and deep neural networks

[![tests](https://github.com/AnaHougaz/imavis_journal/actions/workflows/tests.yml/badge.svg)](https://github.com/AnaHougaz/imavis_journal/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Code, reference annotations, and results of the paper:

> A. Hougaz, L. Oliveira, G. Reis, G. Reis, L. Amparo. **Evaluating the Applicability of IEC 62676-4 Pixel Density Levels to Deep Neural Networks Across Seven Computer Vision Tasks Using Photogrammetry Criteria.** Manuscript in preparation, 2026.

The IEC 62676-4 standard defines image quality levels in pixels per meter (PPM) for human operators. This work measures how pretrained networks respond to the same quantity. One scene was photographed at six distances (20 to 120 m) with six focal lengths (18 to 140 mm), which results in 36 images from 31 to 1462 PPM, and one pretrained pipeline was evaluated for the task mapped to each IEC level.

![Recall versus pixel density for detection and segmentation](docs/assets/recall_vs_ppm.png)

## Main results

| IEC level | PPM | Task | Model | Result |
|:--|--:|:--|:--|:--|
| Overview | 20 | [Scene classification](docs/tasks/scene_classification.md) | ResNet-18 (Places365) | Top-1 maintained at 58.3% when resampled to 20 PPM |
| Outline | 40 | [Object detection](docs/tasks/detection_segmentation.md) | Faster R-CNN R50-FPN | 90% recall at 272 PPM (input 1207 px) |
| Discern | 80 | [Instance segmentation](docs/tasks/detection_segmentation.md) | Mask R-CNN R50-FPN | 90% recall at 253 PPM (input 1207 px) |
| Perceive | 125 | [Pose estimation](docs/tasks/pose_estimation.md) | YOLO11m-pose | 90% recall at 289 PPM (input 1280 px) |
| Characterize | 250 | [Fine-grained recognition](docs/tasks/fine_grained_recognition.md) | PromptPAR (PA-100K) | mA of 71.4% at 200–300 PPM (constant answer = 50%) |
| Validate | 500 | [Face recognition](docs/tasks/face_recognition.md) | Haar + ArcFace | Rank-1 of 66.7% above 500 PPM, with reference boxes |
| Scrutinize | 1500 | [Text recognition](docs/tasks/text_recognition.md) | EasyOCR | 90% of the words at 302 PPM (10 cm letters) |

The numbers can be checked without the photographs:

```bash
python -m scripts.verify_results
```

## Repository structure

```text
src/camera.py          acquisition geometry: PPM and FOV from the EXIF focal length
src/data/              preparation of the reference annotations
src/inference/         one inference script per task
src/evaluation/        metrics per task and runtime benchmark
src/visualization/     figures of the paper
scripts/               weight download, complete pipeline, and verification of results
data/                  reference annotations (data/README.md)
outputs/metrics/       results in CSV (outputs/metrics/README.md)
docs/tasks/            one document per task
docs/environment.md    hardware, software versions, and weights
tests/                 tests that require neither photographs nor weights
```

## Installation

Python 3.12 or later. A GPU with 4 GB of memory is sufficient for all tasks.

```bash
git clone https://github.com/AnaHougaz/imavis_journal.git
cd imavis_journal
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu126
bash scripts/download_weights.sh
```

The PromptPAR checkpoint is hosted on Google Drive by its authors and must be downloaded manually; the script indicates the location and verifies the file.

## Reproducing the paper

Place the 36 photographs in `data/images/` ([how to request them](data/README.md#photographs)) and run:

```bash
bash scripts/reproduce.sh          # all tasks, figures, and verification
bash scripts/reproduce.sh pose     # a single stage
```

| Part of the paper | Stage | Results | Figures |
|:--|:--|:--|:--|
| Methodology overview, camera model, dataset | `figures` | – | `outputs/figures/{overview,dataset}/` |
| Scene classification | `scene` | `scene_*.csv` | `outputs/figures/scene/` |
| Detection and segmentation | `detseg` | `*det_seg*.csv` | `outputs/figures/det_seg/` |
| Pose estimation | `pose` | `pose_*.csv` | `outputs/figures/pose/` |
| Fine-grained recognition | `par` | `par_*.csv` | `outputs/figures/par/` |
| Face recognition | `face` | `face_*.csv` | `outputs/figures/face/` |
| Text recognition | `ocr` | `ocr_*.csv` | `outputs/figures/ocr/` |
| Inference time (appendix) | `runtime` | `runtime.csv` | – |

The `figures` stage uses the results of the other tasks and must be executed last. Small numerical differences may occur with other versions of the libraries or of the GPU driver.

## Scope and responsible use

The results describe one scene, ten participants, and one pretrained pipeline per task; they are not normative thresholds. The participants are identified only by codes (P01–P10). Neither the photographs nor the face embeddings are distributed in this repository. Attribute and face recognition showed systematic errors for part of the participants, and the code is intended for research on image quality, not for the identification of people.

## Citation

Citation metadata is available in [CITATION.cff](CITATION.cff) (button *Cite this repository* on GitHub).

```bibtex
@unpublished{hougaz2026iec62676,
  author = {Hougaz, Ana and Oliveira, Laurinne and Reis, Gabriel and Reis, Giselly and Amparo, Lucas},
  title  = {Evaluating the Applicability of {IEC} 62676-4 Pixel Density Levels to Deep Neural Networks Across Seven Computer Vision Tasks Using Photogrammetry Criteria},
  year   = {2026},
  note   = {Manuscript in preparation}
}
```

## License

The content of this repository is distributed under the [MIT License](LICENSE). The photographs are not part of the repository and are not covered by it. Third-party components keep their own licenses, as described below.

## Third-party components

The networks and weights belong to their authors and follow their own licenses: [torchvision](https://github.com/pytorch/vision), [Places365](https://github.com/CSAILVision/places365), [Ultralytics](https://github.com/ultralytics/ultralytics) (AGPL-3.0), [OpenPAR/PromptPAR](https://github.com/Event-AHU/OpenPAR), [DeepFace](https://github.com/serengil/deepface), and [EasyOCR](https://github.com/JaidedAI/EasyOCR).
