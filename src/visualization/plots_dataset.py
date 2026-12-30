"""Figuras do dataset: matriz das 36 fotos e alvos com as medidas reais."""
import os
import cv2
import numpy as np
from src.camera import geometry
from src.visualization.style_pf import C, plt
from src.visualization.plots_qualitative import FILES, ID, POSE, load, of

plt.rcParams.update({"font.family": "Liberation Sans"})
O = "outputs/figures/dataset/"
D, F = (20, 40, 60, 80, 100, 120), (18, 24, 35, 50, 70, 140)


def frame(a, lw=.7): a.set_xticks([]); a.set_yticks([]); [s.set(visible=True, linewidth=lw) for s in a.spines.values()]


def save(fig, n):
    for e, k in (("pdf", dict(dpi=300)), ("png", dict(dpi=220))): fig.savefig(f"{O}{n}.{e}", bbox_inches="tight", pad_inches=.03, **k)
    plt.close(fig)


def matrix():
    fig, ax = plt.subplots(6, 6, figsize=(7.4, 5.05))
    for i, d in enumerate(D):
        for j, f in enumerate(F):
            a = ax[i, j]; a.imshow(cv2.resize(load(FILES[(d, f)]), (420, 278), interpolation=cv2.INTER_AREA), aspect="auto"); frame(a)
            if i == 0: a.set_title(f"{f} mm", fontsize=10, pad=4)
            if j == 0: a.set_ylabel(f"{d} m", fontsize=10)
    fig.subplots_adjust(left=.07, right=1, top=.91, bottom=.0, wspace=.04, hspace=.05)
    fig.text(.535, .965, "Focal length → higher PPM, narrower FOV", ha="center", fontsize=10.5, fontweight="bold", color="#24557a")
    fig.text(.008, .455, "← Distance: lower PPM, wider FOV", va="center", rotation=90, fontsize=10.5, fontweight="bold", color="#24557a"); save(fig, "dataset_matrix")


def targets():
    fig = plt.figure(figsize=(7.4, 5.35)); g0 = fig.add_gridspec(2, 1, height_ratios=[1.75, 2], left=0, right=1, top=.955, bottom=0, hspace=.13); g = g0[1].subgridspec(2, 2, hspace=.04, wspace=.02)
    n = FILES[(60, 140)]; a = fig.add_subplot(g0[0]); x0, x1, y0, y1 = 330, 4560, 850, 2390
    a.imshow(load(n)[y0:y1, x0:x1], extent=(x0, x1, y1, y0), aspect="auto"); a.set(xlim=(x0, x1), ylim=(y1, y0)); frame(a)
    def lab(x, y, s): a.text(x, y, s, fontsize=8.8, ha="center", va="center", color="white", linespacing=1.1, bbox=dict(fc="#1f2933", ec="none", pad=2.2, alpha=.92), zorder=5)
    def br(u, v, y, h=28): a.plot([u, u, v, v], [y + h, y, y, y + h], color=C[4], lw=1.8, zorder=4)
    for u, v, s in ((894, 1946, "Jeep Renegade\nwidth 1.80 m"), (2441, 3502, "Fiat Palio\nlength 3.75 m (partly hidden)"), (3382, 4332, "Renault Logan\nwidth 1.73 m")):
        y = 1140 if u != 2441 else 1190; br(u + 20, v - 20, y); lab((u + v) / 2 - (120 if u == 2441 else 0), 985, s)
    br(379, 1107, 2210, -28); lab(743, 2300, "Motorcycle: 1.50 m"); b = (3735, 1362, 4080, 1600); a.add_patch(plt.Rectangle(b[:2], b[2] - b[0], b[3] - b[1], fill=False, ec=C[4], lw=1.8)); lab(3910, 2300, "Poster: 0.70 × 0.50 m")
    a.plot([3910, 3910], [2235, 1602], color=C[4], lw=1.1); a.annotate("", (2370, 1385), (2370, 2150), arrowprops=dict(arrowstyle="<->", color=C[4], lw=1.8, shrinkA=0, shrinkB=0)); lab(2330, 2300, "People: 1.70 m on average")
    a.set_title("(a) Reference targets (d = 60 m, f = 140 mm)", fontsize=10.5, fontweight="bold", color="#24557a", loc="left", pad=5)
    B = {}
    for k, f in enumerate((18, 35, 70, 140)):
        n = FILES[(60, f)]; p = geometry(n)["ppm"]; b = np.array([q["bbox"] for q in of(POSE["annotations"], ID[n])]); cx = (b[:, 0].min() + (b[:, 0] + b[:, 2]).max()) / 2; y = np.median(b[:, 1] + b[:, 3])
        w, h = 9.0 * p, 2.75 * p; x = int(cx - w / 2); yy = int(y + .3 * p - h); a = fig.add_subplot(g[k // 2, k % 2]); a.imshow(load(n)[yy:yy + int(h), x:x + int(w)], aspect="auto", interpolation="nearest"); frame(a)
        a.text(.012, .955, f"f = {f} mm", transform=a.transAxes, fontsize=9, va="top", color="white", bbox=dict(fc="#1f2933", ec="none", pad=2, alpha=.92))
        if k == 0: a.set_title("(b) Same region at d = 60 m: PPM increases with focal length", fontsize=10.5, fontweight="bold", color="#24557a", loc="left", pad=5)
    save(fig, "dataset_targets")


if __name__ == "__main__":
    os.makedirs(O, exist_ok=True); matrix(); targets(); print("[OK]", O)
