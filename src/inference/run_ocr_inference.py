"""OCR com EasyOCR (CRAFT + CRNN), português e inglês, sem fine-tuning. Parâmetros do artigo.

O EasyOCR reduz a foto para o lado maior = canvas só na detecção; o CRNN lê o recorte na resolução original.
--canvas: 2560 é o padrão da biblioteca; 4928 é a densidade nativa, processada em uma janela de 2560x1760
em torno do cartaz (só as palavras do cartaz são avaliadas).
'gtbox': só o CRNN, com a caixa de referência (isola reconhecimento de detecção).
"""
import argparse
import json
import os
import cv2
import easyocr
import numpy as np

GT = "data/labels_coco/annotations_ocr_coco.json"
ALLOW = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
TILE, W, H = (2560, 1760), 4928, 3264


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--canvas", type=int, nargs="+", default=[1280, 2560, 4928])
    ap.add_argument("--models", default=os.path.expanduser("~/.EasyOCR/model")); a = ap.parse_args()
    rd = easyocr.Reader(["pt", "en"], gpu=True, model_storage_directory=a.models, verbose=False)
    gt = json.load(open(GT)); os.makedirs("outputs/predictions", exist_ok=True)
    P = {c: {} for c in a.canvas}; G = {}
    for im in gt["images"]:
        n = im["file_name"]; img = cv2.imread(f"data/images/{n}")

        def read(x, canvas, mag, ox=0, oy=0):
            r = rd.readtext(x, text_threshold=.5, mag_ratio=mag, canvas_size=canvas, allowlist=ALLOW)
            return [dict(poly=[[float(u) + ox, float(v) + oy] for u, v in q], text=t, conf=float(c)) for q, t, c in r]
        for c in a.canvas:
            if c < W:
                P[c][n] = read(img, c, 1.3); continue
            q = next(g["bbox"] for g in gt["annotations"] if g["image_id"] == im["id"] and g["category_id"] == 0)
            x = int(np.clip(q[0] + q[2] / 2 - TILE[0] / 2, 0, W - TILE[0])); y = int(np.clip(q[1] + q[3] / 2 - TILE[1] / 2, 0, H - TILE[1]))
            P[c][n] = read(img[y:y + TILE[1], x:x + TILE[0]], TILE[0], 1., x, y)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY); G[n] = {}
        for g in gt["annotations"]:
            if g["image_id"] == im["id"] and "text" in g:
                q = np.array(g["segmentation"][0]).reshape(-1, 2).tolist()
                _, t, s = rd.recognize(gray, horizontal_list=[], free_list=[q], allowlist=ALLOW)[0]; G[n][g["text"]] = dict(text=t, conf=float(s))
        print(n, {c: [w["text"] for w in P[c][n]] for c in P}, G[n], flush=True)
    for c in a.canvas: json.dump(P[c], open(f"outputs/predictions/predictions_ocr_{c}.json", "w"))
    json.dump(G, open("outputs/predictions/predictions_ocr_gtbox.json", "w")); print("[OK]", {c: sum(map(len, P[c].values())) for c in P})


if __name__ == "__main__":
    main()
