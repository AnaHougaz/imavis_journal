"""Leitura do cartaz (CRNN com a caixa de referência) em fotos nítidas reduzidas ao mesmo PPM de fotos distantes.

Serve de controle para a abertura do diafragma: as fotos originais perto de 185 PPM usam f/22, f/29 e f/32.
"""
import argparse
import json
import os
import cv2
import easyocr
import numpy as np
import pandas as pd
from src.camera import geometry
from src.evaluation.evaluate_ocr import lev
from src.inference.run_ocr_inference import ALLOW, GT


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--models", default=os.path.expanduser("~/.EasyOCR/model")); a = ap.parse_args()
    rd = easyocr.Reader(["pt", "en"], gpu=False, model_storage_directory=a.models, verbose=False, detector=False); g = json.load(open(GT)); rows = []
    for im in g["images"]:
        n = im["file_name"]; ppm = geometry(n)["ppm"]
        if ppm < 300: continue
        img = cv2.imread(f"data/images/{n}", 0)
        for t in (100, 125, 150, 185, 250, 300):
            s = t / ppm; x = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            for q in g["annotations"]:
                if q["image_id"] == im["id"] and "text" in q:
                    r = rd.recognize(x, horizontal_list=[], free_list=[(np.array(q["segmentation"][0]).reshape(-1, 2) * s).tolist()], allowlist=ALLOW)[0]
                    w = q["text"]; rows.append(dict(filename=n, source_ppm=ppm, target=t, word=w, text=r[1], conf=float(r[2]), car=max(0, 1 - lev(r[1].upper(), w) / len(w))))
    d = pd.DataFrame(rows); d["hit"] = (d.car >= .7).astype(int); d.round(3).to_csv("outputs/metrics/ocr_resampled.csv", index=False)
    print(d.groupby("target")[["car", "hit"]].agg(["mean", "std"]).round(2)); print(d[d.target == 185].groupby("filename").car.mean().round(2))


if __name__ == "__main__":
    main()
