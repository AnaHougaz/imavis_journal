"""Estilo comum às figuras de pose e face."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

plt.rcParams.update({"font.size": 11, "axes.labelsize": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "pdf.fonttype": 42})
C = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#555555"]  # Okabe-Ito


def save(fig, path):
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(f"{path}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def heatmap(ax, df, value, title, label):
    """Mesmo visual dos heatmaps de detecção (plots.py): RdYlGn, 0-100, rótulos em negrito."""
    p = df.pivot_table(index="distance", columns="focal", values=value) * 100
    sns.heatmap(p, ax=ax, vmin=0, vmax=100, cmap="RdYlGn", annot=False,
                linewidths=.4, linecolor="white", cbar_kws={"label": label})
    for i in range(p.shape[0]):
        for j in range(p.shape[1]):
            v = p.iloc[i, j]
            na = v != v
            ax.text(j + .5, i + .5, "N/A" if na else f"{v:.0f}%", ha="center", va="center", fontsize=12,
                    fontweight="bold", color="gray" if na else "black" if v >= 25 else "white")
    ax.set_title(title, pad=10)
    ax.set_xlabel("Focal Length (mm)", fontweight="bold"); ax.set_ylabel("Camera Distance (m)", fontweight="bold")
    ax.set_xticklabels([f"{int(c)} mm" for c in p.columns], rotation=0)
    ax.set_yticklabels([f"{int(r)} m" for r in p.index], rotation=0)
