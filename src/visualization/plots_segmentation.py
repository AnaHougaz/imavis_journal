import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from matplotlib.patches import Patch
from statsmodels.nonparametric.smoothers_lowess import lowess

CLASSES = {
    "person":     {"color": "#1f77b4", "marker": "o", "ls": "-"},
    "car":        {"color": "#ff7f0e", "marker": "s", "ls": "--"},
    "motorcycle": {"color": "#2ca02c", "marker": "^", "ls": "-."},
}
COLOR_BAR = "#1c24cb"
COLOR_REC = "#d90202"
SAVE_KW = {"dpi": 200, "bbox_inches": "tight"}

METRICS_CSV  = "outputs/metrics/per_image_segmentation_metrics.csv"
SUMMARY_CSV  = "outputs/metrics/coco_summary_segm.csv"
OUT_DIR      = "outputs/figures/segmentation"
MODEL_LABEL  = "Mask R-CNN"

os.makedirs(OUT_DIR, exist_ok=True)


def save(fig, name):
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path, **SAVE_KW)
    plt.close(fig)
    print(f"[OK] {path}")


# ---------- 1. Barras agrupadas por PPM ----------
def plot_recall_by_ppm(df):
    bins = [0, 50, 100, 150, 200, 250, 300, 400, 600, np.inf]
    labels = ["0-50", "50-100", "100-150", "150-200", "200-250",
              "250-300", "300-400", "400-600", ">600"]
    df = df.copy()
    df["ppm_bin"] = pd.cut(df["ppm"], bins=bins, labels=labels, right=False)
    agg = (df.groupby(["class", "ppm_bin"], observed=True)["recall"].mean()
             .unstack(level=0).reindex(columns=list(CLASSES)))
    agg = agg.dropna(how="all")

    fig, ax = plt.subplots(figsize=(11, 5.5))
    x = np.arange(len(agg.index))
    width = 0.26
    for i, cls in enumerate(CLASSES):
        if cls not in agg.columns:
            continue
        vals = agg[cls].values * 100
        ax.bar(x + (i - 1) * width, vals, width,
               color=CLASSES[cls]["color"], label=cls.capitalize(),
               alpha=0.9, edgecolor="white", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(agg.index)
    ax.set_xlabel("Spatial Resolution (PPM — px·m⁻¹)", fontweight="bold")
    ax.set_ylabel("Mean Recall (%)", fontweight="bold")
    ax.yaxis.set_major_formatter(mticker.PercentFormatter())
    ax.set_ylim(0, 108)
    ax.grid(axis="y", ls=":", alpha=0.4)
    ax.set_title(f"{MODEL_LABEL} — Mean Recall vs. Spatial Resolution (PPM)\n"
                 "Grouped by class and PPM bin", pad=14)
    ax.legend(title="Class")
    sns.despine(ax=ax)
    plt.tight_layout()
    save(fig, "recall_vs_ppm.png")


# ---------- 3. LOESS para FOV ----------
def plot_fov_loess(df):
    fig, ax = plt.subplots(figsize=(8, 5))
    for cls, cfg in CLASSES.items():
        sub = df[df["class"] == cls].dropna(subset=["fov_w_m", "recall"])
        if sub.empty:
            continue
        agg = (sub.groupby("fov_w_m")["recall"].mean()
                  .reset_index().sort_values("fov_w_m"))
        if len(agg) < 4:
            ax.plot(agg["fov_w_m"], agg["recall"] * 100,
                    marker=cfg["marker"], color=cfg["color"], label=cls.capitalize())
        else:
            sm = lowess(agg["recall"].values, agg["fov_w_m"].values,
                        frac=0.6, return_sorted=True)
            ax.plot(sm[:, 0], sm[:, 1] * 100, label=cls.capitalize(),
                    color=cfg["color"], lw=2.5)
    ax.set_xlabel("Field of View Width (m)", fontweight="bold")
    ax.set_ylabel("Average Recall (%)", fontweight="bold")
    ax.yaxis.set_major_formatter(mticker.PercentFormatter())
    ax.set_ylim(0, 108)
    ax.set_title(f"{MODEL_LABEL} — Detection Performance vs. Field of View\n"
                 "LOESS-smoothed mean recall per class", pad=14)
    ax.legend(title="Class")
    sns.despine(ax=ax)
    plt.tight_layout()
    save(fig, "recall_vs_fov.png")


# ---------- 4. Curva de distância ----------
def plot_distance_curve(df):
    fig, ax = plt.subplots(figsize=(8, 5))
    for cls, cfg in CLASSES.items():
        sub = (df[df["class"] == cls].groupby("distance")["recall"]
                 .mean().reset_index().sort_values("distance"))
        if sub.empty:
            continue
        ax.plot(sub["distance"].astype(str), sub["recall"] * 100,
                marker=cfg["marker"], color=cfg["color"],
                linestyle=cfg["ls"], lw=2, markersize=7, label=cls.capitalize())
    ax.set_xlabel("Camera Distance (m)", fontweight="bold")
    ax.set_ylabel("Mean Recall (%)", fontweight="bold")
    ax.yaxis.set_major_formatter(mticker.PercentFormatter())
    ax.set_ylim(0, 108)
    ax.axhline(100, color="gray", ls=":", lw=1, alpha=0.4)
    ax.legend(title="Class")
    ax.set_title(f"{MODEL_LABEL} — Effect of Distance on Detection\n"
                 "Mean recall across all focal lengths", pad=14)
    sns.despine(ax=ax)
    plt.tight_layout()
    save(fig, "recall_vs_distance.png")


# ---------- 5. Curva de focal ----------
def plot_focal_curve(df):
    fig, ax = plt.subplots(figsize=(8, 5))
    for cls, cfg in CLASSES.items():
        sub = (df[df["class"] == cls].groupby("focal")["recall"]
                 .mean().reset_index().sort_values("focal"))
        if sub.empty:
            continue
        ax.plot(sub["focal"].astype(str), sub["recall"] * 100,
                marker=cfg["marker"], color=cfg["color"],
                linestyle=cfg["ls"], lw=2, markersize=7, label=cls.capitalize())
    ax.set_xlabel("Focal Length (mm)", fontweight="bold")
    ax.set_ylabel("Mean Recall (%)", fontweight="bold")
    ax.yaxis.set_major_formatter(mticker.PercentFormatter())
    ax.set_ylim(0, 108)
    ax.axhline(100, color="gray", ls=":", lw=1, alpha=0.4)
    ax.legend(title="Class")
    ax.set_title(f"{MODEL_LABEL} — Effect of Focal Length on Detection\n"
                 "Mean recall across all distances", pad=14)
    sns.despine(ax=ax)
    plt.tight_layout()
    save(fig, "recall_vs_focal.png")


# ---------- 6. Heatmaps ----------
def _build_matrices(df, cls):
    sub = df[df["class"] == cls]
    if sub.empty:
        return None, None
    rec = sub.pivot_table(index="distance", columns="focal",
                          values="recall", aggfunc="mean")
    tp = sub.pivot_table(index="distance", columns="focal",
                         values="tp", aggfunc="sum").fillna(0)
    fn = sub.pivot_table(index="distance", columns="focal",
                         values="fn", aggfunc="sum").fillna(0)
    gt = tp + fn   # tp+fn = total de objetos GT nessa célula
    rec = rec.reindex(sorted(rec.index))
    gt  = gt.reindex(index=rec.index, columns=rec.columns).fillna(0)
    return rec, gt


def _heatmap_one(ax, rec, gt, title, show_ylabel=True):
    mask = (gt == 0)
    sns.heatmap(
        rec * 100, annot=False, cmap="RdYlGn",
        vmin=0, vmax=100, linewidths=0.4, linecolor="white",
        cbar_kws={"label": "Recall (%)"}, ax=ax, mask=mask,
    )
    for i, dist in enumerate(rec.index):
        for j, focal in enumerate(rec.columns):
            if mask.loc[dist, focal]:
                ax.text(j + 0.5, i + 0.5, "N/A", ha="center", va="center",
                        fontsize=11, fontweight="bold", color="gray")
            else:
                rec_v = rec.loc[dist, focal] * 100
                ax.text(j + 0.5, i + 0.5, f"{rec_v:.0f}%",
                        ha="center", va="center", fontsize=12, fontweight="bold",
                        color="black" if rec_v > 40 else "white")
    ax.set_title(title, pad=10)
    ax.set_xlabel("Focal Length (mm)", fontweight="bold")
    ax.set_ylabel("Camera Distance (m)" if show_ylabel else "", fontweight="bold")
    ax.set_xticklabels([f"{int(c)} mm" for c in rec.columns], rotation=0)
    ax.set_yticklabels([f"{int(r)} m" for r in rec.index], rotation=0)
    sns.despine(ax=ax, left=True, bottom=True)


def plot_heatmaps(df):
    # combinado 1×3
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    for ax, cls in zip(axes, CLASSES.keys()):
        rec, gt = _build_matrices(df, cls)
        if rec is None:
            ax.axis("off"); continue
        _heatmap_one(ax, rec, gt,
                     f"{cls.capitalize()} Detection Recall",
                     show_ylabel=(ax == axes[0]))
    fig.suptitle(f"{MODEL_LABEL} Recall by Focal Length and Distance — All Target Classes",
                 fontsize=13, y=1.02)
    legend_elements = [
        Patch(facecolor="lightgray", edgecolor="gray", label="N/A (No Ground Truth)"),
        Patch(facecolor="green", label="High Recall"),
        Patch(facecolor="red", label="Low Recall"),
    ]
    fig.legend(handles=legend_elements, loc="lower center", ncol=3, frameon=False)
    plt.tight_layout()
    save(fig, "heatmap_all_classes.png")

    # individuais
    for cls in CLASSES:
        rec, gt = _build_matrices(df, cls)
        if rec is None:
            continue
        fig, ax = plt.subplots(figsize=(11, 5.5))
        _heatmap_one(ax, rec, gt,
                     f"{MODEL_LABEL} Recall by Focal Length and Distance — {cls.capitalize()}")
        plt.tight_layout()
        save(fig, f"heatmap_{cls}.png")


# ---------- 7. Barras+linha detalhado ----------
def plot_bar_line_fixed(df, cls="person", fixed_distance=None, fixed_focal=None,
                        out="detail.png"):
    sub = df[df["class"] == cls].copy()
    if fixed_distance is not None:
        sub = sub[sub["distance"] == fixed_distance].sort_values("focal")
        xcol, xlabel = "focal", "Focal Length  $f$  (mm)"
        subtitle = f"at distance = {fixed_distance} m"
    elif fixed_focal is not None:
        sub = sub[sub["focal"] == fixed_focal].sort_values("distance")
        xcol, xlabel = "distance", "Camera Distance  $d$  (m)"
        subtitle = f"at focal = {fixed_focal} mm"
    else:
        return
    if sub.empty:
        print(f"[AVISO] Sem dados para {cls} ({out}) — pulando.")
        return

    fig, ax_bar = plt.subplots(figsize=(9, 5.5))
    ax_bar.bar(sub[xcol].astype(str), sub["tp"],
               color=COLOR_BAR, alpha=0.55, width=0.55, label="Detected")
    ax_bar.set_ylim(0, max(sub["tp"].max(), sub["tp"].max()) + 2)
    ax_bar.set_xlabel(xlabel, fontweight="bold")
    ax_bar.set_yticks([])
    for s in ("left", "right", "top"):
        ax_bar.spines[s].set_visible(False)

    ax_rec = ax_bar.twinx()
    ax_rec.plot(sub[xcol].astype(str), sub["recall"],
                marker="o", color=COLOR_REC, lw=2.2, markersize=8, label="Recall")
    ax_rec.set_ylabel("Recall (%)", color=COLOR_REC, fontweight="bold")
    ax_rec.tick_params(axis="y", labelcolor=COLOR_REC)
    ax_rec.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
    ax_rec.set_ylim(0, 1.25)
    ax_rec.axhline(1.0, color=COLOR_REC, ls=":", lw=1, alpha=0.5)

    h1, l1 = ax_bar.get_legend_handles_labels()
    h2, l2 = ax_rec.get_legend_handles_labels()
    ax_bar.legend(h1 + h2, l1 + l2, loc="lower right", framealpha=0.9, edgecolor="0.8")
    ax_bar.set_title(f"{MODEL_LABEL} — {cls.capitalize()}\n"
                     f"Bars = Detected  |  Line = Recall  |  {subtitle}", pad=14)
    sns.despine(ax=ax_rec, left=True, right=False)
    fig.tight_layout()
    save(fig, out)


# ---------- main ----------
def main():
    df = pd.read_csv(METRICS_CSV)
    print(f"[INFO] {len(df)} linhas em {METRICS_CSV}")

    plot_recall_by_ppm(df)
    plot_recall_by_size()
    plot_fov_loess(df)
    plot_distance_curve(df)
    plot_focal_curve(df)
    plot_heatmaps(df)
    plot_bar_line_fixed(df, cls="person", fixed_distance=60,
                        out="detail_person_at_60m.png")
    plot_bar_line_fixed(df, cls="person", fixed_focal=50,
                        out="detail_person_at_50mm.png")

    print(f"\n[OK] Todos os gráficos em {OUT_DIR}/")


if __name__ == "__main__":
    main()