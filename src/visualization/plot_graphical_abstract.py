"""Graphical abstract (1328 x 531 px na base, exportado a 300 dpi). Sem fotos: nenhum participante aparece.

Uso: python -m src.visualization.plot_graphical_abstract <pasta de saída>
"""
import os
import sys
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from src.visualization.style_pf import C, plt

plt.rcParams.update({"font.family": "Liberation Sans", "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic"})
W, H = 13.28, 5.31
INK, EDGE, FILL, HEAD, DNN = "#1f2933", "#9fb0be", "#f5f8fa", "#24557a", C[1]


def thresholds():
    """PPM para 90% de recall: valores calculados na avaliação de cada tarefa."""
    m = "outputs/metrics/"
    read = lambda f, q: float(pd.read_csv(m + f).query(q).ppm90.iloc[0])
    ds = lambda k: read("det_seg_ppm_thresholds.csv", f"task == '{k}' and size == 1333 and cls == 'all' and density == 'ppm'")
    return {"det": ds("det"), "seg": ds("seg"), "pose": read("pose_ppm_thresholds.csv", "imgsz == 1280 and density == 'ppm'"),
            "ocr": read("ocr_ppm_thresholds.csv", "mode == '2560' and metric == 'hit'")}


def main(out):
    v = thresholds(); print(v)
    fig = plt.figure(figsize=(W, H), facecolor="white"); bg = fig.add_axes([0, 0, 1, 1]); bg.set(xlim=(0, W), ylim=(0, H)); bg.axis("off")
    txt = lambda x, y, s, size=17, **k: bg.text(x, y, s, fontsize=size, color=k.pop("color", INK), ha=k.pop("ha", "center"), va="center", **k)

    def panel(x, w, title):
        bg.add_patch(FancyBboxPatch((x, .85), w, 4.34, boxstyle="round,pad=0,rounding_size=.1", fc=FILL, ec=EDGE, lw=1.4)); txt(x + w / 2, 4.88, title, 19, color=HEAD, fontweight="bold")

    panel(.12, 3.7, "Controlled acquisition"); gx, cx, tx, cy = 2.55, .75, 3.25, 3.4
    bg.plot([.35, 3.6], [gx, gx], color="#8a97a3", lw=2); bg.fill([cx + .2, tx, tx], [cy, cy + .85, gx], color=C[5], alpha=.28, lw=0)
    for d in (-.22, 0, .22): bg.plot([cx, cx + d], [cy - .1, gx], color=INK, lw=2.4)
    bg.add_patch(plt.Rectangle((cx - .27, cy - .15), .42, .3, fc=INK)); bg.add_patch(plt.Rectangle((cx + .15, cy - .08), .15, .16, fc=INK))
    bg.add_patch(plt.Circle((tx, gx + .98), .12, fc=DNN)); bg.plot([tx, tx], [gx + .4, gx + .76], color=DNN, lw=10, solid_capstyle="round"); bg.plot([tx, tx], [gx + .03, gx + .4], color=DNN, lw=6.5, solid_capstyle="butt")
    txt(cx + .05, cy + .42, "$f$", 20); txt(2.3, cy + .05, "FOV", 18, color="#1c6d99")
    bg.annotate("", (cx, gx - .25), (tx, gx - .25), arrowprops=dict(arrowstyle="<->", color=INK, lw=1.8)); txt(2, gx - .25, "$d$", 20, bbox=dict(fc=FILL, ec="none", pad=3))
    txt(1.97, 1.8, "6 distances × 6 focal lengths"); txt(1.97, 1.44, "= 36 photos", 17); txt(1.97, 1.08, "7 pretrained DNN pipelines", 17)
    bg.add_patch(FancyArrowPatch((3.84, 3), (4.2, 3), arrowstyle="-|>", mutation_scale=22, color=HEAD, lw=3, shrinkA=0, shrinkB=0))

    panel(4.22, 8.94, "Is the IEC 62676-4 level enough for the DNN?")
    X = (4.45, 7.95, 9.33, 10.05)
    for x, s, ha in ((X[0], "Task", "left"), (X[1], "IEC level", "center"), (X[2], "Enough?", "center"), (X[3], "What we found", "left")): txt(x, 4.45, s, 16, ha=ha, color="#5b6875")
    G, Y, R = "#1a9850", "#f2b233", "#d73027"
    rows = [("Scene classification", 20, "Yes", G, "Field of view matters more"), ("Object detection", 40, "No", R, f"Needs {v['det']:.0f} PPM*"),
            ("Instance segmentation", 80, "No", R, f"Needs {v['seg']:.0f} PPM*"), ("Pose estimation", 125, "No", R, f"Needs {v['pose']:.0f} PPM*"),
            ("Fine-grained recognition", 250, "Partly", Y, "Small details are missed"), ("Face recognition", 500, "Partly", Y, "67–97% correct, by pipeline†"),
            ("Text recognition", 1500, "Yes", G, f"{v['ocr']:.0f} PPM* for 10 cm letters")]
    for i, (n, iec, ans, col, note) in enumerate(rows):
        y = 4.07 - i * .475
        if i % 2 == 0: bg.add_patch(plt.Rectangle((4.32, y - .237), 8.74, .475, fc="#e6edf2", ec="none"))
        txt(X[0], y, n, 17, ha="left", fontweight="bold"); txt(X[1], y, f"{iec} PPM", 17)
        bg.add_patch(FancyBboxPatch((X[2] - .47, y - .165), .94, .33, boxstyle="round,pad=0,rounding_size=.1", fc=col, ec="none")); txt(X[2], y - .01, ans, 16, color=INK if col == Y else "white", fontweight="bold")
        txt(X[3], y, note, 16, ha="left")
    bg.add_patch(FancyBboxPatch((.12, .3), W - .24, .45, boxstyle="round,pad=0,rounding_size=.1", fc=HEAD, ec="none")); txt(W / 2, .52, "PPM alone is not sufficient: field of view, network input size, and target size also matter", 19, color="white", fontweight="bold")
    txt(W - .14, .14, "* Estimated for 90% recall (network inputs of 1207–1280 px) or 90% of the words read (2560 px)   † Above 500 PPM, with reference face boxes", 12, ha="right")
    os.makedirs(out, exist_ok=True)
    for e in ("pdf", "png"): fig.savefig(f"{out}/graphical_abstract.{e}", dpi=300, bbox_inches=None)


if __name__ == "__main__": main(sys.argv[1])
