# Environment used in the paper

| Component | Version |
|:--|:--|
| CPU / RAM | Intel Core i5-12450H / 8 GB |
| GPU | NVIDIA GeForce RTX 2050, 4 GB, driver 595.112.07 |
| Operating system | Ubuntu 26.04.1 LTS |
| Python | 3.14.4 |
| PyTorch / torchvision / CUDA | 2.10.0 / 0.25.0 / 12.6 |
| Ultralytics | 8.4.265 |
| EasyOCR | 1.7.2 |
| ONNX Runtime | 1.32.0 |
| OpenCV (headless) | 4.12.0 for the Haar detector; 5.1.0 for the other tasks |
| pycocotools | 2.0.11 |
| NumPy / pandas / SciPy | 2.5.5 / 2.3.3 / 1.18.1 |
| scikit-learn / statsmodels | 1.9.1 / 0.15.0 |
| Matplotlib / seaborn | 3.11.2 / 0.13.2 |

`requirements.txt` keeps a single environment with OpenCV 4, which includes the Haar detector.

## Weights

| Task | Weights | SHA-256 (first 16 digits) |
|:--|:--|:--|
| Scene | `resnet18_places365.pth.tar` | `2f4759217d470da2` |
| Detection | torchvision `FasterRCNN_ResNet50_FPN_Weights.COCO_V1` | `258fb6c6` (in the file name) |
| Segmentation | torchvision `MaskRCNN_ResNet50_FPN_Weights.COCO_V1` | `bf2d0c1e` (in the file name) |
| Pose | `yolo11m-pose.pt` | `29b17eaf3a3117cb` |
| Attributes | `PA100k_Checkpoint.pth` (OpenPAR, commit `34c775f`) | `2876b2024709f388` |
| Face | `arcface_weights.onnx` (DeepFace) | `a897e00dcf6f15e9` |
| OCR | `craft_mlt_25k.pth`, `latin_g2.pth` (EasyOCR) | `4a5efbfb48b40811`, `aaa95be1c4a9cb34` |

## Notes on PromptPAR

- Each person crop keeps its proportions and is completed with black borders to 224 × 224 pixels, as in the official training data.
- The layer `visual_embed` of the current official code is omitted: in the published checkpoint, its values remain those of the initialization.
