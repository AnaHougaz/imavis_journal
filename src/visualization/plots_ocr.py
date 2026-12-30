"""Figuras de OCR a partir de outputs/metrics/*ocr*.csv."""
import json
import os
import cv2
import numpy as np
import pandas as pd
from src.camera import PPM_LABELS, geometry
from src.visualization.style_pf import C, heatmap, plt, save

O, M = "outputs/figures/ocr/", "outputs/metrics/"
NAME = {"1280": "1280 px", "2560": "2560 px (default)", "4928": "4928 px (native)"}
WORDS = ["SENAI", "CIMATEC", "UNIVERSIDADE"]


def curve(ax, t, m, v, color, label):
    r = t[(t["mode"] == m) & (t.metric == v)].iloc[0]; x = np.geomspace(20, 1500, 400)
    ax.plot(x, 100 / (1 + np.exp(-(r.b0 + r.b1 * np.log(x)))), color=color, lw=2.6, label=f"{label}: {r.ppm50:.0f} PPM")
    ax.plot(r.ppm50, 50, "o", color=color, ms=8, mec="white", zorder=5)


def main():
    os.makedirs(O, exist_ok=True)
    d = pd.read_csv(M + "per_word_ocr_metrics.csv", dtype={"mode": str}); b = pd.read_csv(M + "ocr_by_ppm.csv", dtype={"mode": str})
    t = pd.read_csv(M + "ocr_ppm_thresholds.csv", dtype={"mode": str}); bw = pd.read_csv(M + "ocr_by_word.csv", dtype={"mode": str})

    fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for a, v, l in zip(ax, ("detected", "hit"), ("(a) Words detected (IoU ≥ 0.5)", "(b) Words detected and read (CAR ≥ 0.7)")):
        for (m, n), c, k in zip(NAME.items(), C, "os^"):
            q = b[b["mode"] == m].set_index("ppm_bin").reindex(PPM_LABELS); a.plot(PPM_LABELS, q[v] * 100, marker=k, color=c, lw=2, label=n)
        a.set(title=l, xlabel="Native pixel density (PPM)", ylim=(-3, 103)); a.grid(axis="y", ls=":", alpha=.5); a.tick_params(axis="x", rotation=35)
    ax[0].set_ylabel("Words (%)"); ax[0].legend(title="Detector input", loc="upper left"); save(fig, O + "ocr_detection_e2e_vs_ppm")

    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    for m, v, c, l in (("2560", "detected", C[1], "Detection"), ("gtbox", "hit", C[2], "Reading, reference box"), ("2560", "hit_any", C[4], "Pipeline, any confidence"),
                       ("2560", "hit", C[0], "Pipeline, confidence ≥ 0.2")):
        curve(ax, t, m, v, c, l)
    ax.axhline(50, color="gray", ls=":", lw=1); ax.set_xscale("log"); ax.minorticks_off(); tk = [25, 50, 100, 200, 400, 800, 1500]; ax.set_xticks(tk, tk)
    ax.set(xlim=(20, 1500), ylim=(0, 103), xlabel="Native pixel density (PPM)", ylabel="Words (%)"); ax.legend(title="Stage: PPM at 50%", loc="upper left", fontsize=10)
    top = ax.secondary_xaxis("top", functions=(lambda x: x * .1, lambda x: x / .1)); top.set_xticks([2.5, 5, 10, 20, 40, 80, 150], ["2.5", "5", "10", "20", "40", "80", "150"]); top.minorticks_off()
    top.set_xlabel("Letter height (px, for 10 cm letters)"); save(fig, O + "ocr_stages")

    fig, ax = plt.subplots(1, 2, figsize=(12, 5.2))
    for a, (m, l) in zip(ax, (("2560", "Full pipeline (2560 px)"), ("gtbox", "Reading with reference box"))): heatmap(a, d[d["mode"] == m], "car", l, "Mean CAR (%)")
    save(fig, O + "ocr_car_heatmap")

    fig, ax = plt.subplots(figsize=(7, 4))
    for w, c, k in zip(WORDS, C, "os^"):
        q = bw[(bw["mode"] == "gtbox") & (bw.word == w)].set_index("ppm_bin").reindex(PPM_LABELS); ax.plot(PPM_LABELS, q.car * 100, marker=k, color=c, lw=2, label=w)
    ax.set(xlabel="Native pixel density (PPM)", ylabel="Mean CAR (%)", ylim=(-3, 103)); ax.grid(axis="y", ls=":", alpha=.5); ax.legend(loc="lower right"); save(fig, O + "ocr_car_by_word")
    photos(d)


def photos(d, combos=((120, 18), (40, 18), (40, 24), (40, 35), (40, 50), (40, 140))):
    """Cartaz em molduras iguais (mesmo tamanho físico) com caixas de referência e o texto lido."""
    gt = json.load(open("data/labels_coco/annotations_ocr_coco.json")); ids = {i["file_name"]: i["id"] for i in gt["images"]}
    combo = {(geometry(n)["distance"], geometry(n)["focal"]): n for n in ids}; fig, ax = plt.subplots(2, 3, figsize=(12, 7.6))
    for a, k in zip(ax.flat, combos):
        n = combo[k]; g = geometry(n); img = cv2.cvtColor(cv2.imread(f"data/images/{n}"), cv2.COLOR_BGR2RGB); an = [x for x in gt["annotations"] if x["image_id"] == ids[n]]
        p = next(x for x in an if x["category_id"] == 0)["bbox"]; cx, cy = p[0] + p[2] / 2, p[1] + p[3] / 2; w, h = .86 * g["ppm"], .60 * g["ppm"]
        x0, y0 = int(max(cx - w / 2, 0)), int(max(cy - h / 2, 0)); c = img[y0:y0 + round(h), x0:x0 + round(w)]
        a.imshow(c, extent=(x0, x0 + c.shape[1], y0 + c.shape[0], y0), aspect="auto", interpolation="nearest"); a.set_xticks([]); a.set_yticks([])
        lines = []
        for x in an:
            if x["category_id"] == 0: continue
            r = d[(d.filename == n) & (d["mode"] == "2560") & (d.word == x["text"])].iloc[0]; col = C[2] if r.hit else C[1]
            q = np.reshape(x["segmentation"][0], (-1, 2)); a.add_patch(plt.Polygon(q, fill=False, ec=col, lw=2)); lines.append(r.text if isinstance(r.text, str) else "–")
        a.set(xlim=(x0, x0 + c.shape[1]), ylim=(y0 + c.shape[0], y0)); [s.set(visible=True, linewidth=1.2) for s in a.spines.values()]
        a.set_title(f"{g['ppm']:.0f} PPM (d = {k[0]} m, f = {k[1]} mm)", fontsize=11); a.set_xlabel(" | ".join(lines), fontsize=10)
    save(fig, O + "qualitative_ocr"); cv2.imwrite(O + "qualitative_ocr.jpg", cv2.imread(O + "qualitative_ocr.png"), [cv2.IMWRITE_JPEG_QUALITY, 92]); print("[OK]", O)


if __name__ == "__main__":
    main()
