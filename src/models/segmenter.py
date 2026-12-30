import torch
from torchvision.models.detection import (
    maskrcnn_resnet50_fpn,
    MaskRCNN_ResNet50_FPN_Weights,
)

def load_segmenter(device=None):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Carregando Mask R-CNN em: {device}")

    weights = MaskRCNN_ResNet50_FPN_Weights.DEFAULT
    model = maskrcnn_resnet50_fpn(weights=weights, box_score_thresh=0.05)

    # Reduz resolução interna (economiza VRAM nas ativações)
    model.transform.min_size = (320,)
    model.transform.max_size = 500

    # Limita o número de detecções por imagem (cada máscara no paste
    # aloca ~60 MB na resolução original)
    model.roi_heads.detections_per_img = 20

    model.eval()
    model.to(device)
    return model