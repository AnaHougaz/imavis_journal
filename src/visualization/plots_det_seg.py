"""Figuras de detecção e segmentação a partir de outputs/metrics/*det_seg*.csv e das predições."""
import json
import os
import numpy as np
import pandas as pd
import pycocotools.mask as mu
from matplotlib.lines import Line2D
from src.camera import PPM_LABELS, geometry
from src.evaluation.evaluate_det_seg import CLS, CONF, IOU, LONG
import cv2
from src.visualization.plots_qualitative import FILES, group_crop, load
from src.visualization.style_pf import C, heatmap, plt, save

O = "outputs/figures/det_seg/"; REF = 1333
COL = {"person": C[0], "car": C[1], "motorcycle": C[2]}
NAME = {"det": "Object detection (box IoU)", "seg": "Instance segmentation (mask IoU)"}


def show(a, img, crop, width=1500):
    """Recorta e reduz antes de desenhar: seis fotos de 16 MP em memória não cabem com folga em 7 GB."""
    x, y, w, h = map(int, crop); q = img[y:y + h, x:x + w]
    if w > width: q = cv2.resize(q, (width, round(width * h / w)), interpolation=cv2.INTER_AREA)
    a.imshow(q, extent=(x, x + w, y + h, y), aspect="auto", interpolation="antialiased"); a.set(xlim=(x, x + w), ylim=(y + h, y)); a.set_xticks([]); a.set_yticks([])
    [v.set(visible=True, linewidth=.8) for v in a.spines.values()]


def curves(b):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for a, t, l in zip(ax, NAME, "ab"):
        q = b[(b.task == t) & (b["size"] == REF)]
        for (c, col), k in zip(COL.items(), "os^"):
            a.plot(PPM_LABELS, q[q.cls == c].set_index("ppm_bin").recall.reindex(PPM_LABELS) * 100, marker=k, color=col, lw=2.2, label=f"{c} recall")
        a.plot(PPM_LABELS, q[q.cls == "all"].set_index("ppm_bin").precision.reindex(PPM_LABELS) * 100, color=C[6], ls="--", lw=1.8, label="precision (all classes)")
        a.set(title=f"({l}) {NAME[t]}", xlabel="Pixel density (PPM)", ylim=(-3, 104)); a.grid(axis="y", ls=":", alpha=.5); a.tick_params(axis="x", rotation=35)
    ax[0].set_ylabel("%"); ax[1].legend(loc="lower right"); save(fig, O + "recall_vs_ppm")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for a, t, l in zip(ax, NAME, "ab"):
        for s, col, k in zip(LONG, C, "os^"):
            q = b[(b.task == t) & (b["size"] == s) & (b.cls == "all")].set_index("ppm_bin")
            a.plot(PPM_LABELS, q.recall.reindex(PPM_LABELS) * 100, marker=k, color=col, lw=2.2, label=f"input {LONG[s]} px")
        a.set(title=f"({l}) {NAME[t]}", xlabel="Pixel density (PPM)", ylim=(-3, 104)); a.grid(axis="y", ls=":", alpha=.5); a.tick_params(axis="x", rotation=35)
    ax[0].set_ylabel("Recall, all classes (%)"); ax[1].legend(loc="lower right"); save(fig, O + "input_size")


def heatmaps(m):
    for t in NAME:
        fig, ax = plt.subplots(1, 3, figsize=(18, 5))
        for a, c in zip(ax, COL): heatmap(a, m[(m.task == t) & (m["size"] == REF) & (m.cls == c)], "recall", c.capitalize(), "Recall (%)")
        save(fig, O + f"heatmap_{t}")


def match(task, n):
    """Predições (conf >= 0,5) com marca de acerto e referências perdidas, no critério da avaliação."""
    G = json.load(open(f"data/labels_coco/annotations_{'detection' if task == 'det' else 'segmentation'}_coco.json")); i = {x["file_name"]: x["id"] for x in G["images"]}[n]
    P = [d for d in json.load(open(f"outputs/predictions/predictions_{task}_{REF}.json")) if d["image_id"] == i and d["score"] >= CONF and d["category_id"] in CLS]
    g = [a for a in G["annotations"] if a["image_id"] == i and a["category_id"] in CLS]; used = set()
    if task == "seg":
        h, w = P[0]["segmentation"]["size"]; s = w / 4928
        for a in g: a["r"] = mu.merge(mu.frPyObjects([(np.array(p) * s).tolist() for p in a["segmentation"] if len(p) >= 6], h, w))
    for d in sorted(P, key=lambda d: -d["score"]):
        c = [(float(mu.iou([d["bbox"]], [a["bbox"]], [0])[0, 0] if task == "det" else mu.iou([d["segmentation"]], [a["r"]], [0])[0, 0]), a["id"]) for a in g if a["category_id"] == d["category_id"] and a["id"] not in used]
        v, k = max(c, default=(0, None)); d["ok"] = v >= IOU
        if d["ok"]: used.add(k)
    return P, [a for a in g if a["id"] not in used], len(g)


def rect(a, b, col, **k): a.add_patch(plt.Rectangle(b[:2], b[2], b[3], fill=False, ec=col, **k))


def photos():
    F = (24, 50, 140); fig, ax = plt.subplots(3, 2, figsize=(12, 9.2))
    for r, f in enumerate(F):
        n = FILES[(60, f)]; img = load(n); crop = group_crop(n, 2.15)
        for a, t in zip(ax[r], NAME):
            P, miss, N = match(t, n); show(a, img, crop)
            for d in P:
                col = COL[CLS[d["category_id"]]]
                if t == "seg":
                    m = mu.decode(d["segmentation"]).astype(float); rgb = np.array([int(col[i:i + 2], 16) / 255 for i in (1, 3, 5)])
                    a.imshow(np.dstack([np.ones(m.shape + (3,)) * rgb, m * .5]), extent=(0, 4928, 3264, 0), aspect="auto", interpolation="nearest"); a.contour(np.linspace(0, 4928, m.shape[1]), np.linspace(0, 3264, m.shape[0]), m, [.5], colors=[col], linewidths=1.3)
                else: rect(a, d["bbox"], col, lw=1.8)
            for g in miss: rect(a, g["bbox"], "white", lw=1.5, ls="--")
            a.set(xlim=(crop[0], crop[0] + crop[2]), ylim=(crop[1] + crop[3], crop[1]))
            a.set_title(f"f = {f} mm, {geometry(n)['ppm']:.0f} PPM: {N - len(miss)} of {N} targets", fontsize=11.5)
    for a, t in zip(ax[0], NAME): a.annotate(NAME[t], (.5, 1.17), xycoords="axes fraction", ha="center", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, .035, 1, 1)); H = [Line2D([], [], color=v, lw=3, label=k) for k, v in COL.items()] + [Line2D([], [], color="#888888", lw=1.6, ls="--", label="missed target (white dashed box)")]
    fig.legend(handles=H, loc="lower center", ncol=4, fontsize=11.5)
    for e in ("pdf", "png"): fig.savefig(O + f"qualitative.{e}", dpi=200, bbox_inches="tight")
    plt.close(fig)

    K = ((40, 140), (20, 70), (20, 140)); fig, ax = plt.subplots(1, 3, figsize=(15, 3.9))
    for a, k, l in zip(ax, K, "abc"):
        n = FILES[k]; P, miss, N = match("det", n); show(a, load(n), (0, 0, 4928, 3264)); fp = sum(not d["ok"] for d in P)
        for d in P: rect(a, d["bbox"], C[2] if d["ok"] else C[1], lw=2, ls="-" if d["ok"] else "--")
        a.set_title(f"({l}) d = {k[0]} m, f = {k[1]} mm, {geometry(n)['ppm']:.0f} PPM\n{N - len(miss)} of {N} targets, {fp} false positive{'s' * (fp != 1)}", fontsize=11.5)
    fig.tight_layout(rect=(0, .07, 1, 1)); fig.legend(handles=[Line2D([], [], color=C[2], lw=2.5, label="correct detection"), Line2D([], [], color=C[1], lw=2.5, ls="--", label="false positive")], loc="lower center", ncol=2, fontsize=12)
    for e in ("pdf", "png"): fig.savefig(O + f"high_ppm.{e}", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(O, exist_ok=True); curves(pd.read_csv("outputs/metrics/det_seg_by_ppm.csv")); heatmaps(pd.read_csv("outputs/metrics/per_image_det_seg_metrics.csv")); photos(); print("[OK]", O)
