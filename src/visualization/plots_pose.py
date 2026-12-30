"""Figuras de pose a partir de outputs/metrics/*pose*.csv."""
import os
import numpy as np
import pandas as pd
import statsmodels.api as sm
from src.camera import PPM_LABELS
from src.visualization.style_pf import C, heatmap, plt, save

O = "outputs/figures/pose/"


def main():
    os.makedirs(O, exist_ok=True)
    b, m = pd.read_csv("outputs/metrics/pose_by_ppm.csv"), pd.read_csv("outputs/metrics/per_image_pose_metrics.csv")
    j = pd.read_csv("outputs/metrics/pose_pck_by_joint.csv"); sizes = sorted(b.imgsz.unique())

    fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for a, (v, t) in zip(ax, [("AP", "OKS-based AP@[.50:.95]"), ("recall", "Recall (OKS ≥ 0.5, conf ≥ 0.5)")]):
        for s, c, k in zip(sizes, C, "os^"):
            q = b[b.imgsz == s].set_index("ppm_bin").reindex(PPM_LABELS)
            a.plot(PPM_LABELS, q[v] * 100, marker=k, color=c, lw=2, label=f"input {s} px")
        a.set(title=t, xlabel="Native pixel density (PPM)", ylim=(-3, 103)); a.grid(axis="y", ls=":", alpha=.5)
        a.tick_params(axis="x", rotation=35)
    ax[0].set_ylabel("%"); ax[0].legend(); save(fig, O + "pose_ap_recall_vs_ppm")

    # curva logística de recall x log(PPM); ponto = PPM em que o recall chega a 50%
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True); rows = []
    for a, (v, t, xl) in zip(ax, [("ppm", "(a) Pixel density of the photograph", "PPM in the original image"),
                                  ("ppm_input", "(b) Pixel density seen by the network", "PPM after resizing to the network input")]):
        for s, c in zip(sizes, C):
            q = m[m.imgsz == s]
            b0, b1 = sm.GLM(np.c_[q.tp, q.fn], sm.add_constant(np.log(q[v])), family=sm.families.Binomial()).fit().params
            x = np.geomspace(20, 800, 400); x50 = np.exp(-b0 / b1); x90 = np.exp((np.log(9) - b0) / b1)
            a.plot(x, 100 / (1 + np.exp(-(b0 + b1 * np.log(x)))), color=c, lw=2.6, label=f"{s} px: {x50:.0f} PPM")
            a.plot(x50, 50, "o", color=c, ms=8, mec="white", zorder=5)
            rows.append(dict(imgsz=s, density=v, ppm50=x50, ppm90=x90))
        a.axhline(50, color="gray", ls=":", lw=1); a.set_xscale("log"); a.minorticks_off()
        tk = [25, 50, 100, 200, 400, 800]; a.set_xticks(tk, tk); a.set(xlim=(20, 800), ylim=(0, 103), title=t, xlabel=xl)
        a.legend(title="Input size: PPM at 50% recall", loc="upper left" if v == "ppm" else "lower right")
    ax[0].set_ylabel("Pose recall (%)")
    pd.DataFrame(rows).to_csv("outputs/metrics/pose_ppm_thresholds.csv", index=False); print(pd.DataFrame(rows).round(0))
    save(fig, O + "pose_native_vs_input_ppm")

    fig, ax = plt.subplots(1, len(sizes), figsize=(6 * len(sizes), 5.2))
    for a, s in zip(ax, sizes):
        heatmap(a, m[m.imgsz == s], "recall", f"Input {s} px", "Recall (%)")
    save(fig, O + "pose_recall_heatmap")

    big = max(sizes); fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for (n, c), k in zip(zip(["head", "shoulder", "elbow", "wrist", "hip", "knee", "ankle"], C), "os^DvPX"):
        q = j[(j.imgsz == big) & (j.joint == n)].set_index("ppm_bin").reindex(PPM_LABELS)
        ax.plot(PPM_LABELS, q.pck05 * 100, marker=k, color=c, lw=1.8, label=n)
    ax.set(xlabel="Native pixel density (PPM)", ylabel="PCK@0.05 (%)", ylim=(-3, 103)); ax.grid(axis="y", ls=":", alpha=.5)
    ax.legend(ncol=2); save(fig, O + "pose_pck_by_joint")
    print("[OK]", O)


if __name__ == "__main__":
    main()
