import torch
from torchvision.models.detection import (
    fasterrcnn_resnet50_fpn,
    FasterRCNN_ResNet50_FPN_Weights,
)

def load_detector(device=None):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Carregando Faster R-CNN em: {device}")
    weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
    model = fasterrcnn_resnet50_fpn(weights=weights, box_score_thresh=0.05)
    model.transform.min_size = (320,)
    model.transform.max_size = 500
    model.roi_heads.detections_per_img = 20
    model.eval()
    model.to(device)
    return model