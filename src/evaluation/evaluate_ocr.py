"""Avaliação de OCR no protocolo ICDAR: detecção, reconhecimento com caixa de referência e ponta a ponta.

Detecção: IoU >= 0.5 entre polígonos, um para um. Leitura: sem distinguir maiúsculas; CAR = max(0, 1 - Levenshtein/n).
'hit' exige CAR >= 0.7 e, no pipeline, confiança >= 0.2 (parâmetro do artigo); 'hit_any' ignora a confiança.
'exact_i1' aceita o dígito 1 no lugar da letra I. Precisão não é reportada: os outros textos da cena (placas, camisetas) não estão anotados.
"""
import json
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.optimize import linear_sum_assignment
from shapely.geometry import MultiPoint
from sklearn.metrics import roc_auc_score
from src.camera import PPM_BINS, PPM_LABELS, geometry

CONF, IOU, HIT, LETTER_M = .2, .5, .7, .10
CANVAS = (1280, 2560, 4928)
O = "outputs/metrics/"


def lev(a, b):
    p = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        q = [i]
        for j, y in enumerate(b, 1): q.append(min(p[j] + 1, q[-1] + 1, p[j - 1] + (x != y)))
        p = q
    return p[-1]


def main():
    gt = json.load(open("data/labels_coco/annotations_ocr_coco.json")); name = {i["id"]: i["file_name"] for i in gt["images"]}; W = {}
    for a in gt["annotations"]:
        if "text" in a: W.setdefault(name[a["image_id"]], []).append((a["text"], MultiPoint(np.reshape(a["segmentation"][0], (-1, 2))).convex_hull))
    rows = []

    def add(n, mode, w, t, conf, iou):
        g = geometry(n); t = t or ""; car = max(0, 1 - lev(t.upper(), w) / len(w))
        acc = mode == "gtbox" or (conf is not None and conf >= CONF)  # detecção não depende da confiança de leitura
        rows.append(dict(filename=n, mode=str(mode), word=w, **g, letter_px=LETTER_M * g["ppm"], detected=int(iou >= IOU), iou=iou, text=t, conf=conf,
                         car=car * acc, exact=int(acc and t.upper() == w), exact_i1=int(acc and t.upper().replace("1", "I") == w),
                         hit=int(acc and car >= HIT), hit_any=int(car >= HIT)))
    R = json.load(open("outputs/predictions/predictions_ocr_gtbox.json"))
    for n in W:
        for w, _ in W[n]: add(n, "gtbox", w, R[n][w]["text"], R[n][w]["conf"], 1.)
    for c in CANVAS:
        P = json.load(open(f"outputs/predictions/predictions_ocr_{c}.json"))
        for n in W:
            p = P[n]; H = [MultiPoint(d["poly"]).convex_hull for d in p]
            M = np.array([[g.intersection(h).area / g.union(h).area for h in H] for _, g in W[n]]).reshape(len(W[n]), len(p))
            m = dict(zip(*linear_sum_assignment(-np.where(M >= IOU, M, 0)))) if p else {}
            for i, (w, _) in enumerate(W[n]):
                j = m.get(i); ok = j is not None and M[i, j] >= IOU
                add(n, c, w, p[j]["text"] if ok else "", p[j]["conf"] if ok else np.nan, M[i, j] if ok else 0.)
    d = pd.DataFrame(rows); d["ppm_bin"] = pd.cut(d.ppm, PPM_BINS, labels=PPM_LABELS, right=False).astype(str)
    d.to_csv(O + "per_word_ocr_metrics.csv", index=False)
    ag = dict(words=("word", "size"), detected=("detected", "mean"), car=("car", "mean"), hit=("hit", "mean"), exact=("exact", "mean"), exact_i1=("exact_i1", "mean"), hit_any=("hit_any", "mean"))
    b = pd.concat([d.assign(ppm_bin="All").groupby(["mode", "ppm_bin"]).agg(**ag), d.groupby(["mode", "ppm_bin"]).agg(**ag)]).reset_index()
    b.to_csv(O + "ocr_by_ppm.csv", index=False)
    bw = d.groupby(["mode", "word", "ppm_bin"]).agg(**ag).reset_index(); bw.to_csv(O + "ocr_by_word.csv", index=False)

    T = []
    for m, q in d.groupby("mode"):
        for v in ("detected", "hit", "hit_any"):
            if m == "gtbox" and v != "hit": continue
            z = sm.GLM(q[v], sm.add_constant(np.log(q.ppm)), family=sm.families.Binomial()).fit().params.values
            T.append(dict(mode=m, metric=v, b0=z[0], b1=z[1], ppm50=np.exp(-z[0] / z[1]), ppm90=np.exp((np.log(9) - z[0]) / z[1])))
    T = pd.DataFrame(T); T["letter_px50"], T["letter_px90"] = T.ppm50 * LETTER_M, T.ppm90 * LETTER_M; T.to_csv(O + "ocr_ppm_thresholds.csv", index=False)

    pd.set_option("display.width", 220, "display.max_columns", 30, "display.max_rows", 200)
    for m in ("detected", "hit", "hit_any", "exact", "exact_i1", "car"): print(m); print(b.pivot(index="ppm_bin", columns="mode", values=m).reindex(PPM_LABELS + ["All"]).round(3).to_string())
    print(T.round(1).to_string(index=False)); print(d.groupby(["mode", "word"])[["detected", "car", "hit", "exact"]].mean().round(3).to_string())
    for m in ("gtbox", "2560", "4928"):
        q = d[(d["mode"] == m) & (d.text != "")]; print(m, "textos", q.groupby("word").text.value_counts().to_dict())
        print("AUC conf -> CAR>=0.7", round(roc_auc_score(q.hit_any, q.conf), 3), "mediana", q.groupby("hit_any").conf.median().round(2).to_dict(),
              "certas com conf<0.2:", int((q.hit_any.eq(1) & (q.conf < CONF)).sum()), "de", int(q.hit_any.sum()))
    print(d[d["mode"] == "2560"].pivot_table(index="distance", columns="focal", values="hit").round(2).to_string())
    print(d[d["mode"] == "4928"].pivot_table(index="distance", columns="focal", values="hit").round(2).to_string())
    print(d[d.ppm >= 200].groupby(["mode", "word"]).car.agg(["mean", "min", "size"]).round(2).to_string())


if __name__ == "__main__":
    main()
