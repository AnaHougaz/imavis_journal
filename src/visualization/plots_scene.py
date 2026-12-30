"""Figuras de cena a partir de outputs/metrics/*scene*.csv."""
import os
import numpy as np
import pandas as pd
from PIL import Image
from src.camera import PPM_LABELS, geometry
from src.visualization.style_pf import C, heatmap, plt, save

O, M = "outputs/figures/scene/", "outputs/metrics/"


def main():
    os.makedirs(O, exist_ok=True)
    d = pd.read_csv(M + "per_image_scene_metrics.csv"); f = d[d.kind == "full"]
    b = pd.read_csv(M + "scene_by_ppm.csv").set_index("ppm_bin").reindex(PPM_LABELS)

    fig, ax = plt.subplots(figsize=(7, 4))
    for k, c, m in zip((1, 3, 5), C, "os^"):
        ax.plot(PPM_LABELS, b[f"broad_top{k}"] * 100, marker=m, color=c, lw=2, label=f"Top-{k}")
    ax.set(xlabel="Native pixel density (PPM)", ylabel="Accuracy, broad group (%)", ylim=(-3, 103))
    ax.grid(axis="y", ls=":", alpha=.5); ax.legend(loc="lower center", ncol=3); save(fig, O + "scene_topk_vs_ppm")

    fig, ax = plt.subplots(figsize=(7, 5.2)); heatmap(ax, f, "p_broad", "Probability of the broad group", "Probability (%)")
    save(fig, O + "scene_probability_heatmap")

    r = pd.read_csv(M + "scene_resampling.csv"); c18 = pd.read_csv(M + "scene_fov_control.csv")
    fig, ax = plt.subplots(figsize=(7.5, 4.2)); fl = sorted(c18.focal.unique()); x = np.arange(len(fl))
    for q, l, c, m in [(c18.groupby("focal").tv_wide.mean(), "Different framing (18 mm photo)", C[1], "s"),
                       (c18.groupby("focal").tv_same_fov.mean(), "Similar framing, another photo (18 mm crop)", C[4], "^"),
                       (r[r.target_ppm == 20].groupby("focal").tv.mean(), "Same photo reduced to 20 PPM", C[0], "o")]:
        ax.plot(x, q.reindex(fl), marker=m, color=c, lw=2.2, ms=7, label=l)
    ax.set_xticks(x, [f"{int(v)} mm" for v in fl]); ax.set(xlabel="Focal length of the reference photo", ylabel="Change in prediction\n(0 = identical, 1 = disjoint)", ylim=(-.02, 1.02))
    ax.grid(axis="y", ls=":", alpha=.5); ax.legend(loc="upper left"); save(fig, O + "scene_framing_vs_ppm")

    t = d.set_index(["distance", "focal", "kind"]); fig, ax = plt.subplots(2, 4, figsize=(12, 4.9))
    for j, fo in enumerate((18, 35, 70, 140)):
        n = t.loc[(40, fo, "full"), "filename"]; g = geometry(n); im = Image.open(f"data/images/{n}").convert("RGB")
        lo = im.resize([round(v * 20 / g["ppm"]) for v in im.size], Image.LANCZOS)
        for i, (k, q, p) in enumerate((("full", im.resize((1200, 795)), g["ppm"]), ("ppm20", lo, 20))):
            a = ax[i, j]; z = t.loc[(40, fo, k)]; a.imshow(q, interpolation="nearest"); a.set_xticks([]); a.set_yticks([])
            [s.set(visible=True, linewidth=.8) for s in a.spines.values()]
            a.set_title(f"f = {fo} mm, {p:.0f} PPM\n{z.top1} ({z.conf * 100:.0f}%)", fontsize=10.5)
    save(fig, O + "qualitative_scene"); print("[OK]", O)


if __name__ == "__main__":
    main()
