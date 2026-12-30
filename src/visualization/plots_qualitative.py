"""Figuras com fotos: anotações, poses preditas e grade de rostos com molduras iguais."""
import json
import cv2
import numpy as np
import pandas as pd
from src.camera import geometry
from src.evaluation.evaluate_pose import CONF
from src.visualization.style_pf import C, plt, save

LIMBS = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]
POSE = json.load(open("data/labels_coco/annotations_pose_coco.json"))
FACE = json.load(open("data/labels_coco/annotations_face_coco.json"))
ID = {i["file_name"]: i["id"] for i in POSE["images"]}
FILES = {(int(geometry(n)["distance"]), int(geometry(n)["focal"])): n for n in ID}


def load(n):
    return cv2.cvtColor(cv2.imread(f"data/images/{n}"), cv2.COLOR_BGR2RGB)


def of(d, i):
    return [a for a in d if a["image_id"] == i]


def group_crop(n, ratio):
    """Recorte que contém todas as pessoas, com proporção fixa."""
    b = np.array([a["bbox"] for a in of(POSE["annotations"], ID[n])])
    x0, y0 = b[:, :2].min(0); x1, y1 = (b[:, :2] + b[:, 2:]).max(0)
    w = max((x1 - x0) * 1.06, (y1 - y0) * 1.12 * ratio); h = w / ratio
    w, h = min(w, 4928), min(h, 3264)
    x = np.clip((x0 + x1) / 2 - w / 2, 0, 4928 - w); y = np.clip((y0 + y1) / 2 - h / 2, 0, 3264 - h)
    return x, y, w, h


def show(ax, img, crop):
    x, y, w, h = map(int, crop)
    ax.imshow(img[y:y + h, x:x + w], extent=(x, x + w, y + h, y), aspect="auto", interpolation="lanczos")
    ax.set(xlim=(x, x + w), ylim=(y + h, y)); ax.set_xticks([]); ax.set_yticks([])
    [s.set(visible=True, linewidth=.8) for s in ax.spines.values()]


def skeleton(ax, kp, color, thr=0):
    k = np.array(kp).reshape(-1, 3)
    for a, b in LIMBS:
        if min(k[a, 2], k[b, 2]) > thr:
            ax.plot(k[[a, b], 0], k[[a, b], 1], color=color, lw=1.6, solid_capstyle="round")
    v = k[:, 2] > thr; ax.scatter(k[v, 0], k[v, 1], s=7, color="white", edgecolor=color, linewidth=.8, zorder=3)


def box(ax, b, color, text=None):
    ax.add_patch(plt.Rectangle(b[:2], b[2], b[3], fill=False, ec=color, lw=1.4))
    if text:
        ax.text(b[0] + b[2] / 2, b[1], text, color="white", fontsize=7, ha="center", va="bottom",
                bbox=dict(fc=color, ec="none", pad=.8))


def annotations():
    fig, ax = plt.subplots(2, 1, figsize=(10, 7.4)); n = FILES[(80, 140)]; img, c = load(n), group_crop(n, 2.8)
    show(ax[0], img, c); show(ax[1], img, c)
    for a in of(POSE["annotations"], ID[n]):
        skeleton(ax[0], a["keypoints"], C[4])
    for a in of(FACE["annotations"], ID[n]):
        box(ax[1], a["bbox"], C[1], f"P{a['category_id']:02d}")
    ax[0].set_title("(a) Reference keypoints"); ax[1].set_title("(b) Reference face boxes and anonymous identities")
    save(fig, "outputs/figures/pose/qualitative_annotations")


def poses(size=1280):
    dt = [d for d in json.load(open(f"outputs/predictions/predictions_pose_{size}.json")) if d["score"] >= CONF]
    fig, ax = plt.subplots(2, 2, figsize=(12, 6.4))
    for a, k, l in zip(ax.flat, [(60, 24), (60, 50), (60, 70), (60, 140)], "abcd"):
        n = FILES[k]; show(a, load(n), group_crop(n, 2.2)); p = of(dt, ID[n]); g = geometry(n)
        [skeleton(a, d["keypoints"], C[4], .3) for d in p]
        a.set_title(f"({l}) f = {k[1]} mm, {g['ppm']:.0f} PPM: {len(p)} of {len(of(POSE['annotations'], ID[n]))} people", fontsize=11)
    save(fig, "outputs/figures/pose/qualitative_pose_predictions")


def faces(people=(3, 4, 5, 6, 7, 8, 9, 10), rows=((40, 18), (40, 35), (40, 70), (40, 140), ), side_m=.38):
    """Todo recorte cobre o mesmo quadrado físico (side_m) e tem moldura de mesma espessura."""
    m = pd.read_csv("outputs/metrics/per_face_metrics.csv").set_index("ann_id")
    fig, ax = plt.subplots(len(rows), len(people), figsize=(1.35 * len(people), 1.42 * len(rows)))
    for r, k in enumerate(rows):
        n = FILES[k]; img = load(n); g = geometry(n); s = side_m * g["ppm"]
        by = {a["category_id"]: a for a in of(FACE["annotations"], ID[n])}
        for c, p in enumerate(people):
            a = ax[r, c]; a.set_xticks([]); a.set_yticks([]); q = by.get(p)
            if q:
                x, y = q["bbox"][0] + q["bbox"][2] / 2, q["bbox"][1] + q["bbox"][3] / 2; h = int(round(s / 2))
                pad = cv2.copyMakeBorder(img, h, h, h, h, cv2.BORDER_REPLICATE); x, y = int(x) + h, int(y) + h
                a.imshow(cv2.resize(pad[y - h:y + h, x - h:x + h], (224, 224), interpolation=cv2.INTER_AREA if 2 * h > 224 else cv2.INTER_CUBIC))
                col = C[2] if m.loc[q["id"], "rank"] == 1 else C[1]
            else:
                col = "#bbbbbb"
            [sp.set(visible=True, color=col, linewidth=2.6) for sp in a.spines.values()]
            if r == 0: a.set_title(f"P{p:02d}", fontsize=10)
            if c == 0: a.set_ylabel(f"{g['ppm']:.0f} PPM", fontsize=10)
    fig.subplots_adjust(wspace=.08, hspace=.08)
    for e in ("pdf", "png"): fig.savefig(f"outputs/figures/face/qualitative_faces.{e}", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    annotations(); poses(); faces(); print("[OK] figuras qualitativas")
