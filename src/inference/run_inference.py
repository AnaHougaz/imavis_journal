import os
import json
import torch
from PIL import Image
from torchvision import transforms
from src.models.detector import load_detector

def run_inference(image_dir, output_dir, device=None):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Rodando em: {device}")

    model = load_detector(device)
    preprocess = transforms.Compose([transforms.ToTensor()])

    results = {}
    files = sorted(f for f in os.listdir(image_dir)
                   if f.lower().endswith((".jpg", ".jpeg", ".png")))

    for i, fname in enumerate(files, 1):
        img_path = os.path.join(image_dir, fname)
        img = Image.open(img_path).convert("RGB")
        tensor = preprocess(img).unsqueeze(0).to(device)

        with torch.no_grad():
            preds = model(tensor)[0]

        results[fname] = {
            "boxes": preds["boxes"].cpu().tolist(),
            "labels": preds["labels"].cpu().tolist(),
            "scores": preds["scores"].cpu().tolist(),
        }
        print(f"[{i:02d}/{len(files)}] {fname}: {len(preds['boxes'])} detecções")

    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, "predictions.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[OK] Predições salvas em {out_path}")

if __name__ == "__main__":
    run_inference("data/images", "outputs/predictions")

# Depois roda no terminal pra verificar o run_inference.py
# python -c "
# import json
# from collections import Counter
# p = json.load(open('outputs/predictions/predictions.json'))
# print('imagens:', len(p))
# print('detecções:', sum(len(v['boxes']) for v in p.values()))
# c = Counter()
# for v in p.values(): c.update(v['labels'])
# print('labels:', dict(c))
# "