"""Figura de visão geral da metodologia (fig:overview). Fotos, caixas e curvas são do próprio conjunto.

Desenhada em 7,2 pol. e impressa em ~5,4 pol.: fonte mínima de 8,5 aqui = ~6,5 pt no artigo.
"""
import json
import os
import cv2
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from src.camera import geometry
from src.visualization.style_pf import C, plt
from src.visualization.plots_qualitative import FACE, FILES, ID, LIMBS, POSE, load, of

plt.rcParams.update({"font.family": "Liberation Sans", "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans",
                     "mathtext.it": "Liberation Sans:italic", "mathtext.bf": "Liberation Sans:bold"})
FW, FH = 7.2, 7.25
INK, EDGE, FILL, HEAD = "#1f2933", "#9fb0be", "#f5f8fa", "#24557a"
L = "data/labels_coco/annotations_"
M = "outputs/metrics/"
TASKS = [("Overview", 20, "Scene\nclassification", "ResNet-18\n(Places365)", "Top-$k$\naccuracy"),
         ("Outline", 40, "Object\ndetection", "Faster\nR-CNN", "AP, recall,\nprecision"),
         ("Discern", 80, "Instance\nsegmentation", "Mask R-CNN\n(ResNet-50)", "AP, recall,\nprecision"),
         ("Perceive", 125, "Pose\nestimation", "YOLO11m-\npose", "OKS-AP,\nPCK, recall"),
         ("Characterize", 250, "Fine-grained\nrecognition", "PromptPAR\n(CLIP)", "Mean\naccuracy"),
         ("Validate", 500, "Face\nrecognition", "Haar +\nArcFace", "Rank-1,\nCMC, FAR"),
         ("Scrutinize", 1500, "Text\n(OCR)", "EasyOCR\n(CRAFT+CRNN)", "CAR,\nword recall")]


def main():
    fig = plt.figure(figsize=(FW, FH)); bg = fig.add_axes([0, 0, 1, 1]); bg.set(xlim=(0, FW), ylim=(0, FH)); bg.axis("off")

    def panel(x, y, w, h, n, title):
        bg.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=.08", fc=FILL, ec=EDGE, lw=1))
        bg.text(x + .2, y + h - .19, str(n), color="white", fontsize=9.5, fontweight="bold", ha="center", va="center", bbox=dict(boxstyle="circle,pad=.22", fc=HEAD, ec="none"))
        bg.text(x + .4, y + h - .19, title, color=HEAD, fontsize=10.5, fontweight="bold", va="center")

    def arrow(a, b, **k): bg.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=12, color=k.pop("color", HEAD), lw=k.pop("lw", 1.8), shrinkA=0, shrinkB=0, **k))

    def axes(x, y, w, h): return fig.add_axes([x / FW, y / FH, w / FW, h / FH])

    def txt(x, y, s, size=8.8, **k): return bg.text(x, y, s, fontsize=size, color=k.pop("color", INK), ha=k.pop("ha", "center"), va=k.pop("va", "center"), **k)

    # 1 aquisição
    y0, h = 4.98, 2.2; panel(.05, y0, 2.27, h, 1, "Acquisition geometry")
    gx, cx, tx, cy = y0 + .72, .42, 1.92, y0 + 1.2
    bg.plot([.2, 2.17], [gx, gx], color="#8a97a3", lw=1.2)
    bg.fill([cx + .1, tx, tx], [cy, cy + .42, gx], color=C[5], alpha=.28, lw=0)
    for q in (-.12, 0, .12): bg.plot([cx, cx + q], [cy - .08, gx], color=INK, lw=1.2)
    bg.add_patch(plt.Rectangle((cx - .15, cy - .09), .24, .18, fc=INK)); bg.add_patch(plt.Rectangle((cx + .09, cy - .05), .09, .1, fc=INK))
    bg.add_patch(plt.Circle((tx, gx + .5), .06, fc=C[1])); bg.plot([tx, tx], [gx + .2, gx + .42], color=C[1], lw=5, solid_capstyle="round"); bg.plot([tx, tx], [gx, gx + .2], color=C[1], lw=3.2)
    txt(cx + .02, cy + .23, "$f$, $w$", 9.5); txt(1.2, cy + .02, "FOV", 9.5, color="#1c6d99")
    bg.annotate("", (cx, gx - .1), (tx, gx - .1), arrowprops=dict(arrowstyle="<->", color=INK, lw=1)); txt((cx + tx) / 2, gx - .1, "$d$", 9.5, bbox=dict(fc=FILL, ec="none", pad=1.5))
    txt(1.185, y0 + .36, "6 distances: 20–120 m"); txt(1.185, y0 + .17, "6 focal lengths: 18–140 mm")

    # 2 modelo
    panel(2.5, y0, 2.2, h, 2, "PPM and FOV model")
    txt(3.05, y0 + 1.6, r"$\mathrm{PPM}=\frac{f}{w\,d}$", 12.5); txt(4.15, y0 + 1.6, r"$\mathrm{FOV}=\frac{d\,s_w}{f}$", 12.5)
    g = pd.DataFrame([geometry(n) for n in ID]); p = g.pivot(index="distance", columns="focal", values="ppm")
    a = axes(3.02, y0 + .42, 1.0, .82); a.imshow(np.log(p.values), cmap="Blues", aspect="auto", vmin=np.log(15)); a.set_xticks(np.arange(-.5, 6), minor=True); a.set_yticks(np.arange(-.5, 6), minor=True)
    a.grid(which="minor", color="white", lw=1); a.tick_params(which="both", length=0, labelbottom=False, labelleft=False); [s.set_visible(False) for s in a.spines.values()]
    txt(3.52, y0 + .3, "focal length →", 8.5); txt(2.9, y0 + .83, "← distance", 8.5, rotation=90)
    c = axes(4.13, y0 + .42, .09, .82); c.imshow(np.linspace(1, .12, 50)[:, None], cmap="Blues", vmin=0, vmax=1, aspect="auto"); c.axis("off")
    txt(4.27, y0 + 1.17, "high", 8.5, ha="left"); txt(4.27, y0 + .83, "PPM", 8.5, ha="left"); txt(4.27, y0 + .49, "low", 8.5, ha="left"); txt(3.6, y0 + .12, "6 × 6 acquisition matrix", 8.5)

    # 3 conjunto
    panel(4.88, y0, 2.27, h, 3, "Controlled dataset")
    for k, (f, yy, s) in enumerate(((18, y0 + 1.16, "wide FOV,\nlow PPM"), (140, y0 + .42, "narrow FOV,\nhigh PPM"))):
        a = axes(4.98, yy, 1.02, .676); a.imshow(cv2.resize(load(FILES[(40, f)]), (900, 596), interpolation=cv2.INTER_AREA), aspect="auto"); a.set_xticks([]); a.set_yticks([]); [q.set(visible=True, linewidth=.8) for q in a.spines.values()]
        txt(6.07, yy + .5, f"$f$ = {f} mm", 9, ha="left", fontweight="bold"); txt(6.07, yy + .2, s, 8.6, ha="left", linespacing=1.05)
    txt(6.015, y0 + .28, "36 photographs + reference", 8.6); txt(6.015, y0 + .12, "(boxes, masks, keypoints, IDs, text)", 8.5)
    arrow((2.32, y0 + 1.1), (2.5, y0 + 1.1)); arrow((4.7, y0 + 1.1), (4.88, y0 + 1.1))

    # 4 redes
    y1, h1 = 1.83, 2.95; panel(.05, y1, 7.1, h1, 4, "Pretrained DNN inference (no fine-tuning)"); arrow((6.015, y0), (6.015, y1 + h1))
    X0, cw, tw, th = .74, .912, .85, .64
    for s, yy in (("IEC level", y1 + 2.4), ("Example", y1 + 1.86), ("Task", y1 + 1.33), ("Model", y1 + .82), ("Metrics", y1 + .29)): txt(.13, yy, s, 8.8, ha="left", fontweight="bold", color=HEAD)
    for yy in (y1 + 1.08, y1 + .56): bg.plot([.13, 7.05], [yy, yy], color=EDGE, lw=.7)
    for i, (lv, pp, task, mod, met) in enumerate(TASKS):
        x = X0 + cw * i; xc = x + tw / 2
        txt(xc, y1 + 2.49, lv, 9, fontweight="bold"); txt(xc, y1 + 2.32, f"{pp} PPM", 8.6)
        a = axes(x, y1 + 1.55, tw, th); thumb(a, i, tw / th); a.set_xticks([]); a.set_yticks([]); [q.set(visible=True, linewidth=.8) for q in a.spines.values()]
        txt(xc, y1 + 1.33, task, 8.8, linespacing=1.05); txt(xc, y1 + .82, mod, 8.5, linespacing=1.05); txt(xc, y1 + .29, met, 8.5, linespacing=1.05)

    # 5 análise
    y2, h2 = .05, 1.6; panel(.05, y2, 7.1, h2, 5, "Performance analysis"); arrow((3.6, y1), (3.6, y2 + h2))
    t = pd.read_csv(M + "pose_ppm_thresholds.csv").query("density=='ppm'").set_index("imgsz"); x = np.geomspace(30, 1000, 200)
    cur = lambda s: 1 / (1 + np.exp(-np.log(9) * np.log(x / t.ppm50[s]) / np.log(t.ppm90[s] / t.ppm50[s])))
    A = [axes(.36 + 1.76 * k, y2 + .5, 1.25, .72) for k in range(4)]
    for a in A: a.set_xticks([]); a.set_yticks([]); a.patch.set_alpha(0)
    for a in (A[0], A[3]): a.set(xscale="log", xlim=(30, 1000), ylim=(-.03, 1.08)); a.minorticks_off(); a.set_xticks([])
    A[0].plot(x, cur(1280), color=C[0], lw=2.2); A[0].axvline(125, color=C[1], ls="--", lw=1.5); A[0].text(115, .98, "IEC", color=C[1], fontsize=8.8, ha="right", va="top", fontweight="bold")
    hm = pd.read_csv(M + "per_word_ocr_metrics.csv", dtype={"mode": str}).query("mode=='2560'").pivot_table(index="distance", columns="focal", values="car")
    A[1].imshow(hm.values, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto"); A[1].set_xticks(np.arange(-.5, 6), minor=True); A[1].set_yticks(np.arange(-.5, 6), minor=True); A[1].grid(which="minor", color="white", lw=.8); A[1].tick_params(which="both", length=0); [s.set_visible(False) for s in A[1].spines.values()]
    fv = pd.read_csv(M + "scene_fov_control.csv").tv_wide.mean(); rs = pd.read_csv(M + "scene_resampling.csv").query("target_ppm==20").tv.mean()
    A[2].bar([0, 1], [rs, fv], color=[C[0], C[1]], width=.55); A[2].set(xlim=(-.6, 1.6), ylim=(0, .62))
    for k, (v, s) in enumerate(((rs, "PPM"), (fv, "FOV"))): A[2].text(k, v + .015, s, ha="center", va="bottom", fontsize=8.8)
    for s, c_ in zip((2560, 1280, 640), (C[2], C[0], C[4])): A[3].plot(x, cur(s), color=c_, lw=2)
    for a, l, s in ((A[0], "accuracy", "Performance vs. PPM\nand IEC level"), (A[1], "distance", "Operating envelope\n(distance × focal length)"), (A[2], "change", "PPM vs. FOV\n(framing)"), (A[3], "accuracy", "Network\ninput size")):
        a.set_ylabel(l, fontsize=8.5, labelpad=2); a.set_xlabel(s, fontsize=8.8, labelpad=4, fontweight="bold", color=INK, linespacing=1.05)
    os.makedirs("outputs/figures/overview", exist_ok=True)
    for e in ("pdf", "png"): fig.savefig(f"outputs/figures/overview/IMAVIS_overview.{e}", dpi=300)


def thumb(a, i, r):
    """Recorte de proporção r com a anotação da tarefa."""
    f = {0: 18, 1: 70, 2: 70}.get(i, 140); n = FILES[(40, f)]; img = load(n); k = ID[n]
    get = lambda s: [q for q in (lambda d: [z for z in d["annotations"] if d_id(d)[z["image_id"]] == n])(json.load(open(s)))]
    ppl = sorted((q for q in of(POSE["annotations"], k) if np.array(q["keypoints"])[2::3].min() > 0), key=lambda q: -q["bbox"][3])
    faces = of(FACE["annotations"], k); lw = 1.3
    if i == 0: cx, cy, w = 2464, 1632, 3264 * r
    elif i in (1, 2):
        b = np.array([q["bbox"] for q in get(L + "detection_coco.json")]); x0, x1 = b[:, 0].min(), (b[:, 0] + b[:, 2]).max(); cx, cy, w = x0 + .80 * (x1 - x0), (b[:, 1].min() + (b[:, 1] + b[:, 3]).max()) / 2, (x1 - x0) * .44
    elif i == 3: q = ppl[0]; b = q["bbox"]; cx, cy, w = b[0] + b[2] / 2, b[1] + b[3] / 2, b[3] * 1.06 * r
    elif i == 4: q = ppl[0]; b = q["bbox"]; cx, cy, w = b[0] + b[2] / 2, b[1] + b[3] * .30, b[3] * .66 * r  # recorte do tronco: atributos
    elif i == 5: q = next(q for q in faces if q["category_id"] == 6); b = q["bbox"]; cx, cy, w = b[0] + b[2] / 2, b[1] + b[3] / 2, b[3] * 1.7 * r
    else: o = get(L + "ocr_coco.json"); b = next(q for q in o if q["category_id"] == 0)["bbox"]; cx, cy, w = b[0] + b[2] / 2, b[1] + b[3] / 2, max(b[2] * 1.08, b[3] * 1.12 * r)
    h_ = w / r; x0, y0 = int(np.clip(cx - w / 2, 0, 4928 - w)), int(np.clip(cy - h_ / 2, 0, 3264 - h_)); c = img[y0:y0 + int(h_), x0:x0 + int(w)]
    a.imshow(cv2.resize(c, (420, int(420 / r)), interpolation=cv2.INTER_AREA if w > 420 else cv2.INTER_CUBIC), extent=(x0, x0 + w, y0 + h_, y0), aspect="auto"); a.set(xlim=(x0, x0 + w), ylim=(y0 + h_, y0))
    rect = lambda b, c: a.add_patch(plt.Rectangle(b[:2], b[2], b[3], fill=False, ec=c, lw=lw)); col = {1: C[4], 3: C[1], 4: C[3]}
    if i == 1: [rect(q["bbox"], col[q["category_id"]]) for q in get(L + "detection_coco.json")]
    if i == 2:
        for q in get(L + "segmentation_coco.json"):
            for s in q["segmentation"]: a.add_patch(plt.Polygon(np.reshape(s, (-1, 2)), fc=col.get(q["category_id"], C[4]), alpha=.55, ec="white", lw=.4))
    if i == 3:
        z = np.reshape(q["keypoints"], (-1, 3)); [a.plot(z[[u, v], 0], z[[u, v], 1], color=C[4], lw=1.7) for u, v in LIMBS]; a.scatter(z[5:, 0], z[5:, 1], s=5, color="white", ec=C[4], lw=.6, zorder=3)
    if i in (4, 5): rect(b, C[4])
    if i == 6: [a.add_patch(plt.Polygon(np.reshape(q["segmentation"][0], (-1, 2)), fill=False, ec=C[4], lw=lw)) for q in o if q["category_id"]]


def d_id(d): return {i["id"]: i["file_name"] for i in d["images"]}


if __name__ == "__main__":
    main()
