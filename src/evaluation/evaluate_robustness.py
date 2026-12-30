"""Avalia as análises de robustez: confiança mínima, outras arquiteturas, blocos e reamostragem com enquadramento fixo.

As previsões vêm de src.inference.run_robustness_inference e das inferências principais. Critério de acerto igual ao do artigo:
mesma classe e IoU (caixa ou máscara) >= 0,5, ou OKS >= 0,5, um para um.
F1: ponto de operação com a confiança que maximiza F1 em todo o conjunto, para comparar modelos cujas confianças têm escalas diferentes.
max_bin_recall < 0,9 indica que nenhuma faixa chegou a 90%; nesse caso ppm90 é extrapolação e não deve ser interpretado.
"""
import copy
import glob
import json
import os
import numpy as np
import pandas as pd
import pycocotools.mask as mu
from src.camera import PPM_BINS, geometry
from src.evaluation.evaluate_pose import AREA_FACTOR, oks
from src.evaluation.robustness import bootstrap, count

O, P, CLS, W, H = "outputs/metrics/", "outputs/predictions/", (1, 3, 4), 4928, 3264
TAUS = np.round(np.arange(.05, .96, .05), 2)
MAIN = [("det", "Faster R-CNN", "predictions_det_500", 483), ("det", "Faster R-CNN", "predictions_det_1333", 1207), ("det", "Faster R-CNN", "predictions_det_2560", 2560),
        ("det", "YOLO11m", "robustness_det_yolo11m_1280", 1280), ("det", "YOLO11m", "robustness_det_yolo11m_2560", 2560), ("det", "RT-DETR-l", "robustness_det_rtdetr_1280", 1280),
        ("det", "Faster R-CNN + tiles", "robustness_det_tiles", 4928),
        ("seg", "Mask R-CNN", "predictions_seg_500", 483), ("seg", "Mask R-CNN", "predictions_seg_1333", 1207), ("seg", "Mask R-CNN", "predictions_seg_2560", 2560),
        ("seg", "YOLO11m-seg", "robustness_seg_yolo11m_1280", 1280), ("seg", "YOLO11m-seg", "robustness_seg_yolo11m_2560", 2560),
        ("pose", "YOLO11m-pose", "predictions_pose_640", 640), ("pose", "YOLO11m-pose", "predictions_pose_1280", 1280), ("pose", "YOLO11m-pose", "predictions_pose_2560", 2560),
        ("pose", "Keypoint R-CNN", "robustness_pose_krcnn_1207", 1207)]


def load_gt(task):
    g = json.load(open(f"data/labels_coco/annotations_{dict(det='detection', seg='segmentation', pose='pose')[task]}_coco.json")); n = {i["id"]: i["file_name"] for i in g["images"]}
    r = {v: [] for v in n.values()}
    for a in g["annotations"]:
        if a["category_id"] in CLS: a["area"] = a["bbox"][2] * a["bbox"][3] * AREA_FACTOR; r[n[a["image_id"]]].append(a)
    return r, n


def rle(a, h, w, s=None, dx=0, dy=0):
    s = s or w / W; k = lambda p: ((np.array(p).reshape(-1, 2) * s + [dx, dy]).flatten()).tolist()
    return mu.merge(mu.frPyObjects([k(p) for p in a["segmentation"] if len(p) >= 6], h, w))


def similarity(task, gt, pred, gt_rle=None):
    if not gt or not pred: return np.zeros((len(pred), len(gt)))
    if task == "pose": S = np.array([[oks(g, p) for g in gt] for p in pred])
    elif task == "det": S = np.array(mu.iou([p["bbox"] for p in pred], [g["bbox"] for g in gt], [0] * len(gt)))
    else: S = np.array(mu.iou([p["segmentation"] for p in pred], gt_rle, [0] * len(gt)))
    return S * np.array([[p["category_id"] == g["category_id"] for g in gt] for p in pred])


def moved(a, s, dx, dy):
    """Referência levada para as coordenadas da foto reamostrada."""
    b = copy.copy(a); x, y, w, h = a["bbox"]; b["bbox"] = [x * s + dx, y * s + dy, w * s, h * s]; b["area"] = a["area"] * s * s
    if "keypoints" in a: k = np.array(a["keypoints"], float).reshape(-1, 3); k[:, :2] = k[:, :2] * s + [dx, dy]; b["keypoints"] = k.flatten().tolist()
    return b


def main():
    GT = {t: load_gt(t) for t in ("det", "seg", "pose")}; rows = []
    for task, model, f, size in MAIN:
        if not os.path.exists(f"{P}{f}.json"): print("[falta]", f); continue
        gt, names = GT[task]; J = json.load(open(f"{P}{f}.json"))
        if isinstance(J, list):
            D = {n: [] for n in gt}
            for d in J: D[names[d["image_id"]]].append(d)
            J = D
        for n, g in gt.items():
            p = J[n]; R = [rle(a, *p[0]["segmentation"]["size"]) for a in g] if task == "seg" and p else None; S = similarity(task, g, p, R)
            for t in TAUS: tp, fp = count(g, p, S, t); rows.append(dict(task=task, model=model, input=size, filename=n, ppm=geometry(n)["ppm"], tau=t, n_gt=len(g), tp=tp, fp=fp))
    d = pd.DataFrame(rows); A, T = [], []
    for (task, model, size), q in d.groupby(["task", "model", "input"], sort=False):
        s = q.groupby("tau")[["tp", "fp", "n_gt"]].sum(); f1 = 2 * s.tp / (s.tp + s.fp + s.n_gt); best = f1.idxmax()
        for rule, t in (("0.5", .5), ("F1", best)):
            u = q[q.tau == t]; low = lambda a, b: u[(u.ppm >= a) & (u.ppm < b)]; k = lambda v: v.tp.sum() / max(v.n_gt.sum(), 1)
            A.append(dict(task=task, model=model, input=size, rule=rule, tau=t, recall=k(u), precision=u.tp.sum() / (u.tp + u.fp).sum(), recall_lt50=k(low(0, 50)), recall_75_100=k(low(75, 100)), recall_100_150=k(low(100, 150)), recall_200_300=k(low(200, 300)), recall_300_500=k(low(300, 500)),
                          max_bin_recall=max(k(low(a, b)) for a, b in zip(PPM_BINS, PPM_BINS[1:])), **bootstrap(u)))
        for t in (.3, .4, .5, .6, .7):
            u = q[q.tau == t]; T.append(dict(task=task, model=model, input=size, tau=t, recall=u.tp.sum() / u.n_gt.sum(), precision=u.tp.sum() / max((u.tp + u.fp).sum(), 1), ppm90=bootstrap(u, reps=2)["ppm90"]))
    A, T = pd.DataFrame(A), pd.DataFrame(T); A.round(3).to_csv(O + "architectures.csv", index=False); T.round(3).to_csv(O + "threshold_vs_confidence.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 200); print(A.round(2).to_string(index=False)); print(T.pivot_table(index=["task", "model", "input"], columns="tau", values="ppm90").round(0))
    rows = []
    for task in ("det", "seg", "pose"):
        f = f"{P}robustness_context_{task}.json"
        if not os.path.exists(f): print("[falta]", f); continue
        for r in json.load(open(f)):
            g, p = GT[task][0][r["filename"]], r["pred"]; R = [rle(a, *p[0]["segmentation"]["size"]) for a in g] if task == "seg" and p else None
            tp, fp = count(g, p, similarity(task, g, p, R), .5); rows.append(dict(task=task, filename=r["filename"], fill=r["fill"], ppm=geometry(r["filename"])["ppm"], n_gt=len(g), tp=tp, fp=fp))
    if rows:
        r = pd.DataFrame(rows); r.round(2).to_csv(O + "context_same_pixels.csv", index=False); r["bin"] = pd.cut(r.ppm, [0, 50, 75, 100, 150, 200, 300], right=False)
        z = r.groupby(["task", "fill", "bin"], observed=True)[["tp", "n_gt", "fp"]].sum(); z["recall"] = z.tp / z.n_gt; print(z.recall.unstack().round(2)); print(z.fp.unstack())
    rows = []
    for task in ("det", "seg", "pose"):
        f = f"{P}robustness_resampled_{task}.json"
        if not os.path.exists(f): print("[falta]", f); continue
        for r in json.load(open(f)):
            g0 = GT[task][0][r["filename"]]; g = [moved(a, r["scale"], r["dx"], r["dy"]) for a in g0]; p = r["pred"]; R = None
            if task == "seg" and p: h, w = p[0]["segmentation"]["size"]; k = w / W; R = [rle(a, h, w, r["scale"] * k, r["dx"] * k, r["dy"] * k) for a in g0]
            tp, fp = count(g, p, similarity(task, g, p, R), .5); rows.append(dict(task=task, filename=r["filename"], target=r["target"], fill=r["fill"], n_gt=len(g), tp=tp, fp=fp))
    if rows:
        r = pd.DataFrame(rows); r.to_csv(O + "resampled_fixed_framing.csv", index=False); r["ppm"] = r.target
        print(r.groupby(["task", "fill", "target"])[["tp", "n_gt"]].sum().assign(recall=lambda x: x.tp / x.n_gt).recall.unstack().round(2))
        for t, q in r.groupby(["task", "fill"]):
            from src.evaluation.robustness import fit
            z = q.groupby("target")[["tp", "n_gt"]].sum(); print(t, "PPM50/90 reamostrado", np.round(fit(z.index, z.tp, z.n_gt)))


if __name__ == "__main__":
    main()
