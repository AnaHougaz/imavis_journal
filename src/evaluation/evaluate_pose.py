"""Avaliação de pose.

- AP/AR por OKS (protocolo COCO keypoints), geral e por faixa de PPM.
- Ponto de operação (conf >= 0.5): recall, precisão e F1 com OKS >= 0.5.
- PCK@0.05 e PCK@0.1, normalizados pelo maior lado da caixa da pessoa. Pessoa não
  detectada conta como erro em todos os seus keypoints (PCK fim a fim).
"""
import argparse
import contextlib
import io
import json
import re
from collections import defaultdict
import numpy as np
import pandas as pd
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from src.camera import PPM_BINS, PPM_LABELS, geometry

GT = "data/labels_coco/annotations_pose_coco.json"
CONF, OKS_THR, AREA_FACTOR = 0.5, 0.5, 0.53  # 0.53: razão área da pessoa / área da caixa (Ultralytics)
SIGMAS = np.array([.26, .25, .25, .35, .35, .79, .79, .72, .72, .62, .62, 1.07, 1.07, .87, .87, .89, .89]) / 10
STATS = ["AP", "AP50", "AP75", "AP_medium", "AP_large", "AR", "AR50", "AR75", "AR_medium", "AR_large"]
JOINTS = {"head": range(0, 5), "shoulder": (5, 6), "elbow": (7, 8), "wrist": (9, 10),
          "hip": (11, 12), "knee": (13, 14), "ankle": (15, 16)}


def oks(gt, dt):
    g, d = np.array(gt["keypoints"]).reshape(-1, 3), np.array(dt["keypoints"]).reshape(-1, 3)
    v = g[:, 2] > 0
    e = ((g[:, :2] - d[:, :2]) ** 2).sum(1) / (2 * (2 * SIGMAS) ** 2 * (gt["area"] + np.spacing(1)))
    return float(np.exp(-e)[v].mean())


def coco_stats(gt, dt, img_ids=None):
    with contextlib.redirect_stdout(io.StringIO()):
        ev = COCOeval(gt, dt, "keypoints")
        if img_ids is not None:
            ev.params.imgIds = sorted(img_ids)
        ev.evaluate(); ev.accumulate(); ev.summarize()
    return dict(zip(STATS, map(float, ev.stats)))


def match(gts, dts):
    """Associação gulosa por confiança, um para um, pelo maior OKS."""
    used, pairs = set(), {}
    for i, d in enumerate(dts):
        cand = [(oks(g, d), j) for j, g in enumerate(gts) if j not in used]
        if cand and max(cand)[0] >= OKS_THR:
            pairs[max(cand)[1]] = (i, max(cand)[0]); used.add(max(cand)[1])
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--imgsz", type=int, nargs="+", default=[640, 1280, 2560])
    args = ap.parse_args()
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(GT)
    for a in gt.anns.values():
        a["area"] = a["bbox"][2] * a["bbox"][3] * AREA_FACTOR
    geo = {i: geometry(im["file_name"]) for i, im in gt.imgs.items()}
    bin_of = {i: str(pd.cut([g["ppm"]], PPM_BINS, labels=PPM_LABELS, right=False)[0]) for i, g in geo.items()}
    summary, by_bin, per_image, per_joint = [], [], [], []
    for size in args.imgsz:
        with contextlib.redirect_stdout(io.StringIO()):
            dt = gt.loadRes(f"outputs/predictions/predictions_pose_{size}.json")
        rows = []
        for i, im in gt.imgs.items():
            gts = gt.imgToAnns[i]
            dts = sorted([d for d in dt.imgToAnns[i] if d["score"] >= CONF], key=lambda d: -d["score"])
            m = match(gts, dts)
            hit = {.05: defaultdict(list), .1: defaultdict(list)}
            for j, g in enumerate(gts):
                k = np.array(g["keypoints"]).reshape(-1, 3)
                e = np.full(17, np.inf)
                if j in m:
                    p = np.array(dts[m[j][0]]["keypoints"]).reshape(-1, 3)
                    e = np.hypot(*(k[:, :2] - p[:, :2]).T) / max(g["bbox"][2:])
                for name, idx in JOINTS.items():
                    for q in idx:
                        if k[q, 2] > 0:
                            for t in hit:
                                hit[t][name].append(bool(e[q] <= t))
            tp, fp, fn = len(m), len(dts) - len(m), len(gts) - len(m)
            allk = {t: [x for v in hit[t].values() for x in v] for t in hit}
            rows.append(dict(imgsz=size, filename=im["file_name"], **geo[i], ppm_bin=bin_of[i],
                             ppm_input=geo[i]["ppm"] * size / im["width"], gt_count=len(gts), pred_count=len(dts),
                             tp=tp, fp=fp, fn=fn, recall=tp / len(gts), precision=tp / len(dts) if dts else np.nan,
                             mean_oks=np.mean([o for _, o in m.values()]) if m else np.nan,
                             n_kpts=len(allk[.1]), pck05=np.mean(allk[.05]), pck10=np.mean(allk[.1])))
            for name in JOINTS:
                per_joint.append(dict(imgsz=size, ppm_bin=bin_of[i], joint=name, n=len(hit[.05][name]),
                                      ok05=sum(hit[.05][name]), ok10=sum(hit[.1][name])))
        df = pd.DataFrame(rows); per_image.append(df)

        def pooled(s):
            tp, fp, fn = s.tp.sum(), s.fp.sum(), s.fn.sum()
            return dict(images=len(s), persons=tp + fn, recall=tp / (tp + fn), precision=tp / max(tp + fp, 1),
                        f1=2 * tp / (2 * tp + fp + fn), pck05=np.average(s.pck05, weights=s.n_kpts),
                        pck10=np.average(s.pck10, weights=s.n_kpts))
        summary.append(dict(imgsz=size, **coco_stats(gt, dt), **pooled(df)))
        for b in PPM_LABELS:
            s = df[df.ppm_bin == b]
            if len(s):
                c = coco_stats(gt, dt, [i for i in gt.imgs if bin_of[i] == b])
                by_bin.append(dict(imgsz=size, ppm_bin=b, AP=c["AP"], AP50=c["AP50"], AR=c["AR"], **pooled(s)))
    o = "outputs/metrics/"
    pd.DataFrame(summary).to_csv(o + "pose_summary.csv", index=False)
    pd.DataFrame(by_bin).to_csv(o + "pose_by_ppm.csv", index=False)
    pd.concat(per_image).to_csv(o + "per_image_pose_metrics.csv", index=False)
    j = pd.DataFrame(per_joint).groupby(["imgsz", "ppm_bin", "joint"], as_index=False).sum()
    j["pck05"], j["pck10"] = j.ok05 / j.n, j.ok10 / j.n
    j.to_csv(o + "pose_pck_by_joint.csv", index=False)
    pd.set_option("display.width", 220, "display.max_columns", 40)
    print(pd.DataFrame(summary).round(3).to_string(index=False))
    print(pd.DataFrame(by_bin).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
