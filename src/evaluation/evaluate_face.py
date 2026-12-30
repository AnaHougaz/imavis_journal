"""Avaliação de face em três níveis.

1. Detecção (Haar): AP@0.5, recall, precisão, F1 e IoU médio.
2. Reconhecimento isolado (ArcFace nas caixas anotadas):
   - identificação closed-set: rank-1 e CMC. A galeria de cada pessoa é a média dos embeddings dos
     3 rostos de maior PPM, sempre excluindo a imagem do probe (leave-one-image-out);
   - verificação 1:1 (pares de imagens diferentes): AUC, EER, TAR@FAR=1% e TAR/FAR no limiar 0.68.
3. Pipeline completo: rosto detectado (IoU >= 0.5) E identidade rank-1 correta.
"""
import contextlib
import io
import json
import numpy as np
import pandas as pd
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from sklearn.metrics import roc_auc_score, roc_curve
from src.camera import PPM_BINS, PPM_LABELS, geometry

GT = "data/labels_coco/annotations_face_coco.json"
OUT = "outputs/metrics/"
IOU, THR, GALLERY = 0.5, 0.68, 3


def iou(a, b):
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    i = max(0, w) * max(0, h)
    return i / (a[2] * a[3] + b[2] * b[3] - i)


def ap50(gt, dets, img_ids):
    if not any(d["image_id"] in img_ids for d in dets):
        return 0.0
    with contextlib.redirect_stdout(io.StringIO()):
        g = COCO(); g.dataset = dict(images=gt["images"], categories=[dict(id=1, name="face")],
                                     annotations=[{**a, "category_id": 1} for a in gt["annotations"]])
        g.createIndex()
        ev = COCOeval(g, g.loadRes([dict(image_id=d["image_id"], category_id=1, bbox=d["bbox"], score=d["score"])
                                    for d in dets]), "bbox")
        ev.params.imgIds, ev.params.maxDets = sorted(img_ids), [1, 100, 1000]
        ev.params.iouThrs = np.array([IOU]); ev.evaluate(); ev.accumulate()
    p = ev.eval["precision"][0, :, 0, 0, -1]
    return float(p[p > -1].mean()) if (p > -1).any() else 0.0


def verification(same, dist):
    """TAR@FAR, EER e AUC a partir de distâncias de cosseno (menor = mais parecido)."""
    far, tar, _ = roc_curve(same, -dist)
    e = np.argmin(np.abs(far - (1 - tar)))
    return dict(auc=roc_auc_score(same, -dist), eer=(far[e] + 1 - tar[e]) / 2,
                tar_at_far1=float(tar[far <= .01].max()), tar_068=float((dist[same] < THR).mean()),
                far_068=float((dist[~same] < THR).mean()))


def main():
    gt = json.load(open(GT)); dets = json.load(open("outputs/predictions/predictions_face_haar.json"))
    z = np.load("outputs/predictions/face_embeddings_arcface.npz")
    names = {i["id"]: i["file_name"] for i in gt["images"]}
    A = gt["annotations"]; assert [a["id"] for a in A] == sorted(z["gt_ids"].tolist())
    Eg = z["gt"][np.argsort(z["gt_ids"])]
    geo = {i: geometry(n) for i, n in names.items()}
    f = pd.DataFrame([dict(ann_id=a["id"], image_id=a["image_id"], filename=names[a["image_id"]],
                           person=f"P{a['category_id']:02d}", face_h_px=a["bbox"][3], **geo[a["image_id"]]) for a in A])
    f["ppm_bin"] = pd.cut(f.ppm, PPM_BINS, labels=PPM_LABELS, right=False).astype(str)

    # 1. detecção
    match, tp_det = {}, set()
    for i in names:
        used = set()
        for d in sorted([d for d in dets if d["image_id"] == i], key=lambda d: -d["score"]):
            c = [(iou(d["bbox"], a["bbox"]), k) for k, a in enumerate(A) if a["image_id"] == i and k not in used]
            if c and max(c)[0] >= IOU:
                match[max(c)[1]] = (d["id"], max(c)[0]); used.add(max(c)[1]); tp_det.add(d["id"])
    f["detected"] = [k in match for k in range(len(f))]
    f["iou"] = [match[k][1] if k in match else np.nan for k in range(len(f))]

    # 2a. identificação
    ids = np.array(sorted(f.person.unique())); img = f.image_id.values; per = f.person.values
    def ranks(emb, k):
        T = []
        for p in ids:
            g = f[(f.person == p) & (f.image_id != img[k])].nlargest(GALLERY, "ppm").index
            t = Eg[g].mean(0); T.append(t / np.linalg.norm(t))
        s = np.array(T) @ emb
        return int((s > s[list(ids).index(per[k])]).sum()) + 1
    f["rank"] = [ranks(Eg[k], k) for k in range(len(f))]
    f["pipeline_ok"] = [k in match and ranks(z["det"][match[k][0]], k) == 1 for k in range(len(f))]

    # 2b. verificação (o par entra na faixa do rosto de menor PPM)
    a, b = np.triu_indices(len(f), 1); ok = img[a] != img[b]; a, b = a[ok], b[ok]
    dist, same = 1 - (Eg[a] * Eg[b]).sum(1), per[a] == per[b]
    low = np.where(f.ppm.values[a] <= f.ppm.values[b], a, b); pb = f.ppm_bin.values[low]
    pd.DataFrame(dict(distance=dist.round(4), same=same, ppm_bin=pb)).to_csv(OUT + "face_pairs.csv.gz", index=False)

    def block(s, imgs, m):
        n_det = sum(d["image_id"] in imgs for d in dets); tp = int(s.detected.sum())
        return dict(images=len(imgs), faces=len(s), face_h_px=s.face_h_px.median(), haar_dets=n_det,
                    ap50=ap50(gt, dets, imgs), det_recall=tp / len(s), det_precision=tp / n_det if n_det else np.nan,
                    det_f1=2 * tp / (len(s) + n_det), mean_iou=s.iou.mean(), rank1=(s["rank"] == 1).mean(),
                    rank3=(s["rank"] <= 3).mean(), pipeline=s.pipeline_ok.mean(),
                    n_genuine=int(same[m].sum()), n_impostor=int((~same[m]).sum()), **verification(same[m], dist[m]))
    summ = pd.DataFrame([block(f, set(names), np.ones(len(a), bool))]); summ.to_csv(OUT + "face_summary.csv", index=False)
    bins = pd.DataFrame([dict(ppm_bin=q, **block(f[f.ppm_bin == q], {i for i in names if i in set(f[f.ppm_bin == q].image_id)}, pb == q))
                         for q in PPM_LABELS if (f.ppm_bin == q).any()])
    bins.to_csv(OUT + "face_by_ppm.csv", index=False)
    f.to_csv(OUT + "per_face_metrics.csv", index=False)
    cmc = pd.DataFrame([dict(group=n, rank=r, rate=(s["rank"] <= r).mean()) for n, s in
                        [("all", f), ("<100", f[f.ppm < 100]), ("100-300", f[(f.ppm >= 100) & (f.ppm < 300)]), (">300", f[f.ppm >= 300])]
                        for r in range(1, len(ids) + 1)])
    cmc.to_csv(OUT + "face_cmc.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    print(summ.round(3).T.to_string(header=False)); print(bins.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
