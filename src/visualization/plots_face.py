"""Figuras de face a partir de outputs/metrics/face_*.csv."""
import os
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve
from src.camera import PPM_LABELS
from src.visualization.style_pf import C, heatmap, plt, save

O = "outputs/figures/face/"


def main():
    os.makedirs(O, exist_ok=True)
    b, f = pd.read_csv("outputs/metrics/face_by_ppm.csv"), pd.read_csv("outputs/metrics/per_face_metrics.csv")
    cmc, p = pd.read_csv("outputs/metrics/face_cmc.csv"), pd.read_csv("outputs/metrics/face_pairs.csv.gz")

    fig, ax = plt.subplots(figsize=(8, 4.3)); q = b.set_index("ppm_bin").reindex(PPM_LABELS)
    for (v, t), c, k in zip([("det_recall", "Haar detection recall (IoU ≥ 0.5)"), ("rank1", "ArcFace rank-1 (annotated boxes)"),
                             ("pipeline", "Full pipeline (detected and rank-1)")], C, "os^"):
        ax.plot(PPM_LABELS, q[v] * 100, marker=k, color=c, lw=2, label=t)
    ax.axhline(10, color="gray", ls=":", lw=1); ax.text(7.05, 11.5, "chance", color="gray", ha="right", fontsize=9)
    ax.set(xlabel="Native pixel density (PPM)", ylabel="%", ylim=(-3, 103)); ax.grid(axis="y", ls=":", alpha=.5)
    ax.legend(loc="upper left"); save(fig, O + "face_detection_vs_recognition")

    fig, ax = plt.subplots(1, 3, figsize=(18, 5.2)); f["rank1"] = (f["rank"] == 1).astype(float)
    for a, (v, t) in zip(ax, [("detected", "Haar detection recall"), ("rank1", "ArcFace rank-1"), ("pipeline_ok", "Full pipeline")]):
        heatmap(a, f.assign(**{v: f[v].astype(float)}), v, t, "%")
    save(fig, O + "face_heatmaps")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2)); T = {"<100": "< 100 PPM", "100-300": "100–300 PPM", ">300": "≥ 300 PPM"}
    G = {"<100": PPM_LABELS[:3], "100-300": PPM_LABELS[3:6], ">300": PPM_LABELS[6:]}
    for (g, t), c, k in zip(T.items(), C, "os^"):
        r = cmc[cmc.group == g]; ax[0].plot(r["rank"], r.rate * 100, marker=k, color=c, lw=2, label=t)
        s = p[p.ppm_bin.isin(G[g])]; far, tar, _ = roc_curve(s.same, -s.distance); ax[1].plot(far, tar * 100, color=c, lw=2, label=t)
    ax[0].plot([1, 10], [10, 100], ls=":", color="gray", label="chance"); ax[0].set(xlabel="Rank", ylabel="Identification rate (%)", title="CMC", ylim=(0, 103))
    x = np.logspace(-3, 0); ax[1].plot(x, x * 100, ls=":", color="gray"); ax[1].set(xscale="log", xlim=(1e-3, 1), xlabel="False accept rate", ylabel="True accept rate (%)", title="ROC", ylim=(0, 103))
    ax[0].legend(loc="lower right"); [a.grid(ls=":", alpha=.5) for a in ax]; save(fig, O + "face_cmc_roc")

    fig, ax = plt.subplots(figsize=(8.5, 4.3)); L = [q for q in PPM_LABELS if (p.ppm_bin == q).any()]
    for off, same, c, t in [(-.19, True, C[0], "same person"), (.19, False, C[1], "different people")]:
        bp = ax.boxplot([p[(p.ppm_bin == q) & (p.same == same)].distance for q in L], positions=np.arange(len(L)) + off, widths=.33,
                        showfliers=False, patch_artist=True, medianprops=dict(color="black"))
        [x.set(facecolor=c, alpha=.65) for x in bp["boxes"]]; ax.plot([], [], color=c, lw=7, alpha=.65, label=t)
    ax.axhline(.68, color="black", ls="--", lw=1, label="DeepFace threshold (0.68)"); ax.set_xticks(range(len(L)), L)
    ax.set(xlabel="PPM of the lower-density face in the pair", ylabel="Cosine distance"); ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(.5, 1.13))
    save(fig, O + "face_distance_distributions"); print("[OK]", O)


if __name__ == "__main__":
    main()
