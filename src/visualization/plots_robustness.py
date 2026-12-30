"""Figuras da análise de robustez. Uso: python -m src.visualization.plots_robustness <pasta de saída>"""
import os
import sys
import numpy as np
import pandas as pd
from src.visualization.style_pf import C, plt, save

M = "outputs/metrics/"
NAME = dict(det="Object detection", seg="Instance segmentation", pose="Pose estimation")
BINS, LABELS = [0, 50, 75, 100, 150, 200, 300], ["<50", "50–75", "75–100", "100–150", "150–200", "200–300"]


def main(out):
    os.makedirs(out, exist_ok=True)
    r = pd.read_csv(M + "resampled_fixed_framing.csv"); c = pd.read_csv(M + "context_same_pixels.csv"); u = pd.read_csv(M + "threshold_uncertainty.csv").set_index(["task", "input"])
    x = np.geomspace(30, 400, 200); fig, ax = plt.subplots(1, 3, figsize=(11, 3.5), sharey=True)
    for a, (t, s) in zip(ax, (("det", 1207), ("seg", 1207), ("pose", 1280))):
        p50, p90 = u.loc[(t, s), ["ppm50", "ppm90"]]; b = np.log(9) / np.log(p90 / p50); a.plot(x, 100 / (1 + (x / p50) ** -b), color=C[0], lw=2.2, label="Original photographs (fit)")
        q = r[(r.task == t) & (r.fill == "blur")].groupby("target")[["tp", "n_gt"]].sum(); a.plot(q.index, 100 * q.tp / q.n_gt, "o-", color=C[1], lw=1.4, ms=5, label="Same photographs, reduced density")
        a.set(xscale="log", title=NAME[t], xlabel="Pixel density (PPM)", ylim=(0, 102)); a.set_xticks([40, 80, 125, 250]); a.set_xticklabels(["40", "80", "125", "250"]); a.minorticks_off(); a.grid(alpha=.25)
    ax[0].set_ylabel("Recall (%)"); h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(.5, -.09)); save(fig, f"{out}/fixed_framing")
    c["bin"] = pd.cut(c.ppm, BINS, labels=LABELS, right=False); fig, ax = plt.subplots(1, 3, figsize=(11, 3.5), sharey=True)
    for a, t in zip(ax, NAME):
        q = c[c.task == t].groupby(["fill", "bin"], observed=True)[["tp", "n_gt"]].sum(); v = (100 * q.tp / q.n_gt).unstack(0)
        for f, n, k, m in (("original", "Original surroundings", C[0], "o"), ("blur", "Blurred surroundings", C[2], "s"), ("gray", "Gray surroundings", C[1], "^")): a.plot(range(len(v)), v[f], marker=m, color=k, lw=1.8, ms=5, label=n)
        a.set(title=NAME[t], xlabel="Pixel density (PPM)", ylim=(-2, 102)); a.set_xticks(range(len(v))); a.set_xticklabels(v.index, fontsize=8.5); a.grid(alpha=.25)
    ax[0].set_ylabel("Recall (%)"); [a.tick_params(axis="x", labelrotation=25) for a in ax]; h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(.5, -.09)); save(fig, f"{out}/context")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "outputs/figures")
