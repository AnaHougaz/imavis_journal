"""Heatmap do desempenho de cada tarefa por faixa de FOV. Uso: python -m src.visualization.plots_fov <pasta de saída>"""
import os
import sys
import pandas as pd
import seaborn as sns
from src.evaluation.evaluate_fov import LABELS
from src.visualization.style_pf import plt, save


def main(out):
    os.makedirs(out, exist_ok=True)
    d = pd.read_csv("outputs/metrics/fov_by_task.csv"); order = list(dict.fromkeys(d.task))
    p = d.pivot(index="task", columns="fov_bin", values="pct_scene").reindex(index=order, columns=LABELS)
    fig, ax = plt.subplots(figsize=(8.6, 4))
    sns.heatmap(p, ax=ax, vmin=0, vmax=100, cmap="RdYlGn", annot=True, fmt=".0f", annot_kws=dict(fontweight="bold", fontsize=12), linewidths=1, linecolor="white", cbar_kws=dict(label="Correct results (%)"))
    ax.set_xlabel("Horizontal field of view (m)", fontweight="bold"); ax.set_ylabel(""); ax.tick_params(length=0, labelsize=11.5, rotation=0)
    save(fig, f"{out}/performance_vs_fov")


if __name__ == "__main__": main(sys.argv[1])
