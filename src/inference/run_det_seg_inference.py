"""Detecção (Faster R-CNN R50-FPN) e segmentação (Mask R-CNN R50-FPN), pesos COCO do torchvision, sem fine-tuning.

--size: lado maior da entrada da rede. 1333 é o padrão do torchvision (min 800); 500 é a configuração reduzida.
As máscaras são coladas na resolução da rede, e não na da foto, para caber em 4 GB de VRAM.
"""
import argparse
import json
import os
import numpy as np
import pycocotools.mask as mu
import torch
from PIL import Image
from torchvision.models.detection import (FasterRCNN_ResNet50_FPN_Weights, MaskRCNN_ResNet50_FPN_Weights,
                                          fasterrcnn_resnet50_fpn, maskrcnn_resnet50_fpn)
from torchvision.models.detection.roi_heads import paste_masks_in_image
from torchvision.transforms.functional import to_tensor

GT = "data/labels_coco/annotations_detection_coco.json"
MIN = {500: 320, 1333: 800, 2560: 1700}
TARGET = {1, 3, 4}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--task", nargs="+", default=["det", "seg"]); ap.add_argument("--size", type=int, nargs="+", default=[500, 1333, 2560])
    a = ap.parse_args(); dev = "cuda" if torch.cuda.is_available() else "cpu"; os.makedirs("outputs/predictions", exist_ok=True)
    images = json.load(open(GT))["images"]
    for task in a.task:
        net = (fasterrcnn_resnet50_fpn(weights=FasterRCNN_ResNet50_FPN_Weights.COCO_V1) if task == "det"
               else maskrcnn_resnet50_fpn(weights=MaskRCNN_ResNet50_FPN_Weights.COCO_V1)).eval().to(dev)
        shape = {}
        net.transform.postprocess = lambda r, s, o: (shape.update(s=s[0]), r)[1]  # mantém a escala da rede
        for size in a.size:
            net.transform.min_size, net.transform.max_size = (MIN[size],), size; out = []
            for im in images:
                x = to_tensor(Image.open(f"data/images/{im['file_name']}").convert("RGB")).to(dev)
                with torch.inference_mode():
                    r = net([x])[0]; h, w = shape["s"]; k = im["width"] / w
                    keep = [i for i, l in enumerate(r["labels"].tolist()) if l in TARGET]
                    m = (paste_masks_in_image(r["masks"][keep], r["boxes"][keep], (h, w)) >= .5)[:, 0].cpu().numpy().astype(np.uint8) if task == "seg" and keep else None
                for j, i in enumerate(keep):
                    b = r["boxes"][i].tolist(); d = dict(image_id=im["id"], category_id=int(r["labels"][i]), score=float(r["scores"][i]),
                                                         bbox=[b[0] * k, b[1] * k, (b[2] - b[0]) * k, (b[3] - b[1]) * k])
                    if task == "seg":
                        d["segmentation"] = mu.encode(np.asfortranarray(m[j])); d["segmentation"]["counts"] = d["segmentation"]["counts"].decode()
                    out.append(d)
                del x, r
            json.dump(out, open(f"outputs/predictions/predictions_{task}_{size}.json", "w")); print(f"[OK] {task} {size}: {len(out)}", (h, w), flush=True)


if __name__ == "__main__":
    main()
