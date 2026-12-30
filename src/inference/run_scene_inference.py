"""Classificação de cena: ResNet-18 Places365, sem fine-tuning.

Pré-processamento oficial do Places365: 256x256 e recorte central de 224x224.
'full': foto inteira. 'crop18': foto de 18 mm da mesma distância recortada para o FOV da lente f
(mesmo enquadramento, PPM menor), alinhada pelo centro das pessoas e veículos anotados.
'ppmN': foto inteira reamostrada para N PPM (mesmo conteúdo e FOV; só a densidade muda).
"""
import argparse
import json
import os
import numpy as np
import torch
from PIL import Image
from torchvision import transforms as T
from torchvision.models import resnet18
from src.camera import geometry

PPM_TARGETS = (20, 40, 80, 125)
DET = "data/labels_coco/annotations_detection_coco.json"


def main():
    ap = argparse.ArgumentParser(); home = os.path.expanduser("~/.cache/places365/")
    ap.add_argument("--weights", default=home + "resnet18_places365.pth.tar")
    ap.add_argument("--categories", default=home + "categories_places365.txt")
    a = ap.parse_args()
    ck = torch.load(a.weights, map_location="cpu", weights_only=False)["state_dict"]
    net = resnet18(num_classes=365); net.load_state_dict({k.replace("module.", ""): v for k, v in ck.items()}); net.eval()
    names = [l.split(" ")[0][3:] for l in open(a.categories)]
    prep = T.Compose([T.Resize((256, 256)), T.CenterCrop(224), T.ToTensor(),
                      T.Normalize([.485, .456, .406], [.229, .224, .225])])
    det = json.load(open(DET)); files = [i["file_name"] for i in det["images"]]
    geo = {n: geometry(n) for n in files}; center = {}
    for i in det["images"]:
        b = np.array([x["bbox"] for x in det["annotations"] if x["image_id"] == i["id"]])
        center[i["file_name"]] = ((b[:, :2].min(0) + (b[:, :2] + b[:, 2:]).max(0)) / 2)
    wide = {geo[n]["distance"]: n for n in files if geo[n]["focal"] == 18}
    rows, probs = [], []

    def run(img, n, kind):
        with torch.no_grad():
            probs.append(net(prep(img)[None]).softmax(1)[0].numpy()); rows.append((n, kind))

    for n in files:
        img = Image.open(f"data/images/{n}").convert("RGB"); run(img, n, "full"); g = geo[n]
        for t in PPM_TARGETS:
            if t < g["ppm"]:
                run(img.resize([max(1, round(v * t / g["ppm"])) for v in img.size], Image.LANCZOS), n, f"ppm{t}")
        if g["focal"] == 18:
            continue
        w = wide[g["distance"]]; r = g["ppm"] / geo[w]["ppm"]; size = np.array([4928, 3264]) / r
        o = np.clip(center[w] - center[n] / r, 0, np.array([4928, 3264]) - size)
        run(Image.open(f"data/images/{w}").convert("RGB").crop((*o, *(o + size))), n, "crop18")
    os.makedirs("outputs/predictions", exist_ok=True)
    np.savez_compressed("outputs/predictions/scene_places365.npz", probs=np.array(probs), names=np.array(names),
                        files=np.array([r[0] for r in rows]), kind=np.array([r[1] for r in rows]))
    print(f"[OK] {len(rows)} inferências")


if __name__ == "__main__":
    main()
