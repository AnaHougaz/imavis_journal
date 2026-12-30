"""Detecção e segmentação com IoU, por faixa de PPM (Nikon D7000, EXIF).

AP: protocolo COCO (IoU 0,50:0,95). Ponto de operação: confiança >= 0,5, IoU >= 0,5, um para um, mesma classe.
Segmentação usa IoU de máscara, calculado na resolução da rede.
"""
import contextlib
import copy
import io
import json
import numpy as np
import pandas as pd
import pycocotools.mask as mu
import statsmodels.api as sm
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from src.camera import PPM_BINS, PPM_LABELS, geometry

CLS = {1: "person", 3: "car", 4: "motorcycle"}
LONG = {500: 483, 1333: 1207, 2560: 2560}  # lado maior efetivo
CONF, IOU = .5, .5
O = "outputs/metrics/"


def coco(d):
    with contextlib.redirect_stdout(io.StringIO()):
        c = COCO(); c.dataset = d; c.createIndex()
    return c


def ap(gt, dt, kind, ids, cats=tuple(CLS)):
    with contextlib.redirect_stdout(io.StringIO()):
        e = COCOeval(gt, dt, kind); e.params.imgIds, e.params.catIds = list(ids), list(cats); e.evaluate(); e.accumulate(); e.summarize()
    return e.stats[0], e.stats[1]


def main():
    rows, B = [], []
    for task, kind, src in (("det", "bbox", "detection"), ("seg", "segm", "segmentation")):
        G0 = json.load(open(f"data/labels_coco/annotations_{src}_coco.json")); G0["annotations"] = [a for a in G0["annotations"] if a["category_id"] in CLS]
        for a in G0["annotations"]: a.setdefault("iscrowd", 0); a.setdefault("area", a["bbox"][2] * a["bbox"][3])
        name = {i["id"]: i["file_name"] for i in G0["images"]}; geo = {k: geometry(n) for k, n in name.items()}
        bins = {k: str(pd.cut([g["ppm"]], PPM_BINS, labels=PPM_LABELS, right=False)[0]) for k, g in geo.items()}
        for size in LONG:
            P = json.load(open(f"outputs/predictions/predictions_{task}_{size}.json")); G = copy.deepcopy(G0)
            if task == "seg":
                h, w = P[0]["segmentation"]["size"]; s = w / 4928
                for i in G["images"]: i["height"], i["width"] = h, w
                for a in G["annotations"]:
                    a["segmentation"] = mu.merge(mu.frPyObjects([(np.array(p) * s).tolist() for p in a["segmentation"] if len(p) >= 6], h, w)); a["area"] = float(mu.area(a["segmentation"]))
            gt = coco(G)
            with contextlib.redirect_stdout(io.StringIO()): dt = gt.loadRes(P)
            base = dict(task=task, size=size)
            for i in name:
                for c, cn in CLS.items():
                    g = [a for a in G["annotations"] if a["image_id"] == i and a["category_id"] == c]
                    p = sorted((d for d in P if d["image_id"] == i and d["category_id"] == c and d["score"] >= CONF), key=lambda d: -d["score"])
                    key = "bbox" if task == "det" else "segmentation"; tp = 0
                    if g and p:
                        M = np.array(mu.iou([d[key] for d in p], [a[key] for a in g], [0] * len(g))); used = set()
                        for r in M:
                            j = max((q for q in range(len(g)) if q not in used), key=lambda q: r[q], default=None)
                            if j is not None and r[j] >= IOU: used.add(j); tp += 1
                    rows.append(dict(**base, filename=name[i], **geo[i], ppm_bin=bins[i], ppm_input=geo[i]["ppm"] * LONG[size] / 4928, cls=cn, n_gt=len(g), tp=tp, fn=len(g) - tp, fp=len(p) - tp,
                                     recall=tp / len(g) if g else np.nan))
            d = pd.DataFrame([r for r in rows if r["task"] == task and r["size"] == size])
            for b in ["All"] + PPM_LABELS:
                ids = [i for i in name if b in ("All", bins[i])]; q = d if b == "All" else d[d.ppm_bin == b]
                for cn, cats in [("all", tuple(CLS))] + [(v, (k,)) for k, v in CLS.items()]:
                    u = q if cn == "all" else q[q.cls == cn]; A = ap(gt, dt, kind, ids, cats)
                    B.append(dict(**base, ppm_bin=b, cls=cn, n=u.n_gt.sum(), AP=A[0], AP50=A[1], recall=u.tp.sum() / max(u.n_gt.sum(), 1) if u.n_gt.sum() else np.nan, precision=u.tp.sum() / (u.tp + u.fp).sum() if (u.tp + u.fp).sum() else np.nan, fp=u.fp.sum()))
    d, B = pd.DataFrame(rows), pd.DataFrame(B); B.loc[B.AP < 0, ["AP", "AP50"]] = np.nan
    d.to_csv(O + "per_image_det_seg_metrics.csv", index=False); B.to_csv(O + "det_seg_by_ppm.csv", index=False); T = []
    for (t, s, c), q in [(k, v) for k, v in d.groupby(["task", "size", "cls"])] + [((t, s, "all"), v) for (t, s), v in d.groupby(["task", "size"])]:
        for v in ("ppm", "ppm_input"):
            q = q[q.n_gt > 0]; z = sm.GLM(q[["tp", "fn"]].values, sm.add_constant(np.log(q[v])), family=sm.families.Binomial()).fit().params.values
            T.append(dict(task=t, size=s, cls=c, density=v, b0=z[0], b1=z[1], ppm50=np.exp(-z[0] / z[1]), ppm90=np.exp((np.log(9) - z[0]) / z[1])))
    T = pd.DataFrame(T); T.to_csv(O + "det_seg_ppm_thresholds.csv", index=False)
    pd.set_option("display.width", 230, "display.max_columns", 40, "display.max_rows", 200)
    for m in ("AP", "AP50", "recall", "precision", "fp"): print(m); print(B[B.cls == "all"].pivot(index="ppm_bin", columns=["task", "size"], values=m).reindex(PPM_LABELS + ["All"]).round(3))
    for m in ("recall", "precision", "AP", "n"): print(m, "1333"); print(B[(B["size"] == 1333)].pivot(index="ppm_bin", columns=["task", "cls"], values=m).reindex(PPM_LABELS + ["All"]).round(3))
    print(T.pivot(index=["task", "cls", "density"], columns="size", values=["ppm50", "ppm90"]).round(0))
    for t in ("det", "seg"):
        for c in CLS.values(): print(t, c); print((d[(d.task == t) & (d["size"] == 1333) & (d.cls == c)].pivot(index="distance", columns="focal", values="recall") * 100).round(0).to_string())


if __name__ == "__main__":
    main()
