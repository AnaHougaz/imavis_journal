import os, json, torch
import numpy as np
from PIL import Image
from torchvision import transforms
import pycocotools.mask as mask_util
from src.models.segmenter import load_segmenter


def run_segmentation_inference(image_dir, output_dir, device=None):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Rodando segmentação em: {device}")

    model = load_segmenter(device)
    preprocess = transforms.Compose([transforms.ToTensor()])

    results = {}
    files = sorted(f for f in os.listdir(image_dir)
                   if f.lower().endswith((".jpg", ".jpeg", ".png")))

    for i, fname in enumerate(files, 1):
        img = Image.open(os.path.join(image_dir, fname)).convert("RGB")
        tensor = preprocess(img).unsqueeze(0).to(device)

        with torch.no_grad():
            preds = model(tensor)[0]

        # Filtra detecções de baixo score antes de converter para RLE
        keep = preds["scores"] > 0.10
        masks  = preds["masks"][keep]
        boxes  = preds["boxes"][keep].cpu().tolist()
        labels = preds["labels"][keep].cpu().tolist()
        scores = preds["scores"][keep].cpu().tolist()

        binary = (masks >= 0.5).squeeze(1).cpu().numpy().astype(np.uint8)

        rles = []
        for m in binary:
            rle = mask_util.encode(np.asfortranarray(m))
            rle["counts"] = rle["counts"].decode("utf-8")
            rles.append(rle)

        results[fname] = {
            "boxes": boxes, "labels": labels,
            "scores": scores, "masks_rle": rles,
        }
        print(f"[{i:02d}/{len(files)}] {fname}: {len(boxes)} instâncias")

        # Libera cache CUDA entre imagens (importante com 4 GB de VRAM)
        if device == "cuda":
            torch.cuda.empty_cache()

    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, "predictions_segmentation.json")
    with open(out_path, "w") as f:
        json.dump(results, f)
    print(f"[OK] Predições salvas em {out_path}")


if __name__ == "__main__":
    run_segmentation_inference("data/images", "outputs/predictions", device="cpu")