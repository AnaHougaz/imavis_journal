"""Figuras de atributos de pessoa (fine-grained): acurácia média por PPM, mapas de calor e fotos com os atributos preditos."""
import json
import os
import cv2
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from src.camera import PPM_LABELS, geometry
from src.evaluation.evaluate_par import score
from src.visualization.plots_qualitative import FILES, load
from src.visualization.style_pf import C, heatmap, plt, save

O = "outputs/figures/par/"
KEY = {"hat": "hat", "female": "gender", "long_coat": "long coat", "glasses": "glasses", "upper_logo": "logo", "upper_plaid": "plaid"}
NAME = {**KEY, "female": "female", "short_sleeve": "short sleeves", "long_sleeve": "long sleeves", "trousers": "trousers", "shorts": "shorts", "skirt_dress": "skirt or dress", "boots": "boots"}


def curves(b):
    b = b.set_index("ppm_bin").reindex(PPM_LABELS) * 100; fig, ax = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    for k, n, c, m in (("specificity_key", "absent attributes rejected (specificity)", C[2], "s"), ("mA", "mean accuracy (mA)", C[0], "o"), ("recall_key", "present attributes recognized (recall)", C[1], "^")):
        ax[0].plot(PPM_LABELS, b[k], marker=m, color=c, lw=2.8 if k == "mA" else 1.9, label=n)
    for (k, n), c, m in zip(KEY.items(), C, "os^Dvp"): ax[1].plot(PPM_LABELS, b["mA_" + k], marker=m, color=c, lw=2, label=n)
    for a, t in zip(ax, ("(a) All evaluated attributes", "(b) Mean accuracy per attribute")):
        a.axhline(50, color=C[6], ls="--", lw=1.3, zorder=0); a.set(title=t, xlabel="Pixel density (PPM)", ylim=(-3, 104)); a.grid(axis="y", ls=":", alpha=.5); a.tick_params(axis="x", rotation=35)
    ax[1].text(7.2, 41, "dashed: constant answer (50%)", fontsize=9.5, color=C[6], ha="right", va="top"); ax[0].set_ylabel("%")
    ax[0].legend(loc="upper center", bbox_to_anchor=(.5, -.47), ncol=1, fontsize=10); ax[1].legend(loc="upper center", bbox_to_anchor=(.5, -.47), ncol=3, fontsize=10); save(fig, O + "accuracy_vs_ppm")


def heatmaps(L):
    k = L[L.attr.isin(KEY)]; R = []
    for (d, f), q in k.groupby(["distance", "focal"]):
        r = score(q); r = r[(r.n_pos > 0) & (r.n_neg > 0)]; R.append(dict(distance=d, focal=f, mA=r.mA.mean(), recall=q[q.y == 1].ok.mean()))
    R = pd.DataFrame(R); R.to_csv("outputs/metrics/par_by_configuration.csv", index=False); fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    heatmap(ax[0], R, "mA", "(a) Mean accuracy (constant answer = 50%)", "mA (%)"); heatmap(ax[1], R, "recall", "(b) Recall of the attributes that are present", "Recall (%)"); save(fig, O + "heatmap")


def photos(L, people=("P01", "P03", "P06", "P04"), cols=((120, 18), (80, 35), (40, 50), (60, 140))):
    """Mesma pessoa em quatro densidades, com molduras iguais. Verde: presente e reconhecido; laranja: presente e perdido; vermelho: atribuído sem existir."""
    D = {a["id"]: a["bbox"] for a in json.load(open("data/labels_coco/annotations_detection_coco.json"))["annotations"]}; P = pd.read_csv("outputs/predictions/predictions_par.csv").set_index(["filename", "person"]).ann_id
    fig, ax = plt.subplots(len(people), len(cols), figsize=(12.6, 2.6 * len(people))); H, W = 2.05, 1.25  # janela em metros
    for j, k in enumerate(cols):
        n = FILES[k]; img = load(n); g = geometry(n); h, w = H * g["ppm"], W * g["ppm"]
        for i, p in enumerate(people):
            a = ax[i, j]; a.set(xlim=(0, 2.0), ylim=(1, 0)); a.axis("off"); x, y, bw, bh = D[P[n, p]]; cx, cy = x + bw / 2, y + bh / 2
            M = np.float32([[300 / w, 0, 150 - cx * 300 / w], [0, 492 / h, 246 - cy * 492 / h]]); s = max(1, int(w // 300))
            z = cv2.blur(img, (s, s)) if s > 1 else img; c = cv2.warpAffine(z, M, (300, 492), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT)
            a.imshow(c, extent=(0, 1, 1, 0), aspect="auto"); a.add_patch(plt.Rectangle((0, 0), 1, 1, fill=False, ec="#333333", lw=1.2)); a.set(xlim=(0, 2.0), ylim=(1, 0))
            q = L[(L.filename == n) & (L.person == p)]; t = [(NAME[r.attr], C[2] if r.pred else C[4], "✓" if r.pred else "–") for r in q[q.y == 1].itertuples()] + [(NAME[r.attr], "#c0392b", "✗") for r in q[(q.y == 0) & (q.pred == 1)].itertuples()]
            for m, (s_, c_, u) in enumerate(t): a.text(1.04, .09 + .135 * m, u, color=c_, fontsize=12, fontweight="bold", va="center", family="DejaVu Sans"); a.text(1.15, .09 + .135 * m, s_, color="#222222", fontsize=10, va="center")
            if not i: a.set_title(f"{g['ppm']:.0f} PPM\n(d = {k[0]} m, f = {k[1]} mm)", fontsize=11, x=.4)
            if not j: a.text(-.08, .5, p, rotation=90, ha="center", va="center", fontsize=12, fontweight="bold")
    fig.subplots_adjust(wspace=.04, hspace=.06, bottom=.05)
    fig.legend(handles=[Line2D([], [], color=c, marker=f"${u}$", ls="", ms=9, label=s) for c, u, s in ((C[2], "✓", "present and recognized"), (C[4], "–", "present and missed"), ("#c0392b", "✗", "assigned but absent"))], loc="lower center", ncol=3, fontsize=11.5, prop={"family": "DejaVu Sans", "size": 10.5})
    for e in ("pdf", "png"): fig.savefig(O + f"qualitative.{e}", dpi=200, bbox_inches="tight")
    plt.close(fig)


# linhas da grade: rótulo, pessoa, fonte da caixa (peça em roupas_por_pessoa ou região do rosto), atributo avaliado
TILES = [("Shirt\n(plaid)", "P04", "shirt", "upper_plaid"), ("T-shirt\n(short sleeves)", "P06", "tshirt", "short_sleeve"), ("T-shirt\n(logo)", "P05", "tshirt", "upper_logo"),
         ("Lab coat\n(long coat)", "P09", "coat", "long_coat"), ("Trousers", "P06", "pants", "trousers"), ("Trousers", "P02", "pants", "trousers"),
         ("Hat", "P06", "HAT", "hat"), ("Glasses", "P10", "EYES", "glasses")]


def tiles(L, px=112):
    """Grade no estilo do Fashion-MNIST: uma peça por linha, uma faixa de PPM por coluna; toda a linha cobre o mesmo tamanho físico."""
    d = json.load(open("data/preannotations/roupas_por_pessoa/_annotations.coco.json")); im = {i["id"]: i["file_name"] for i in d["images"]}; cat = {c["id"]: c["name"] for c in d["categories"]}
    B = {(im[a["image_id"]], cat[a["category_id"]]): a["bbox"] for a in d["annotations"]}; f = json.load(open("data/labels_coco/annotations_face_coco.json")); im = {i["id"]: i["file_name"] for i in f["images"]}
    for a in f["annotations"]:
        x, y, w, h = a["bbox"]; p = f"P{a['category_id']:02d}"; n = im[a["image_id"]]
        B[n, p + "_HAT"] = [x - .2 * w, y - .45 * h, 1.4 * w, 1.35 * h]; B[n, p + "_EYES"] = [x - .1 * w, y + .02 * h, 1.2 * w, .75 * h]
    K = [(r[1], f"{r[1]}_{r[2]}", r[3]) for r in TILES]; ppm = {n: geometry(n)["ppm"] for n in {k[0] for k in B}}; S = L.set_index(["filename", "person", "attr"]); ok = lambda n, p, k, a: (n, k) in B and (n, p, a) in S.index and S.at[(n, p, a), "y"] == 1
    side = [np.median([max(B[n, k][2:]) / ppm[n] for n in ppm if (n, k) in B and ppm[n] > 150]) * 1.08 for _, k, _ in K]; cols = []
    for b in PPM_LABELS:  # foto da faixa com mais peças da grade visíveis
        c = L[L.ppm_bin == b].filename.unique(); cols.append(max(c, key=lambda n: (sum(ok(n, *k) for k in K), ppm[n])))
    fig, ax = plt.subplots(len(K), len(cols), figsize=(1.12 * len(cols), 1.12 * len(K)))
    for j, n in enumerate(cols):
        img = load(n)
        for i, (p, k, at) in enumerate(K):
            a = ax[i, j]; a.set_xticks([]); a.set_yticks([]); a.set_facecolor("black"); col = "#bbbbbb"
            if ok(n, p, k, at):
                x, y, w, h = B[n, k]; s = side[i] * ppm[n]
                x0, y0 = x + w / 2 - s / 2, y + h / 2 - s / 2; X0, Y0, X1, Y1 = int(max(x0, 0)), int(max(y0, 0)), int(min(x0 + s, 4928)), int(min(y0 + s, 3264)); c = np.zeros((int(s) + 2, int(s) + 2, 3), np.uint8); u, v = int(X0 - x0), int(Y0 - y0); c[v:v + Y1 - Y0, u:u + X1 - X0] = img[Y0:Y1, X0:X1]
                c = c[:int(s) - 1, :int(s) - 1]; a.imshow(cv2.resize(c, (px * 2, px * 2), interpolation=cv2.INTER_AREA if s > px * 2 else cv2.INTER_NEAREST)); col = C[2] if S.at[(n, p, at), "pred"] else C[4]
            else: a.text(.5, .5, "n/a", color="white", ha="center", va="center", transform=a.transAxes, fontsize=9)
            [z.set(visible=True, color=col, linewidth=2.6) for z in a.spines.values()]
            if not i: a.set_title(f"{ppm[n]:.0f}\nPPM", fontsize=10.5)
            if not j: a.set_ylabel(TILES[i][0].replace("\n", f", {p}\n") if "\n" in TILES[i][0] else f"{TILES[i][0]}, {p}", fontsize=9.5, rotation=0, ha="right", va="center", labelpad=6)
    fig.subplots_adjust(wspace=.08, hspace=.08, bottom=.05); fig.legend(handles=[Line2D([], [], color=c, lw=3, label=s) for c, s in ((C[2], "attribute recognized"), (C[4], "attribute missed"))], loc="lower center", ncol=2, fontsize=10.5)
    for e in ("pdf", "png"): fig.savefig(O + f"garment_grid.{e}", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(O, exist_ok=True); L = pd.read_csv("outputs/metrics/per_person_par.csv"); curves(pd.read_csv("outputs/metrics/par_by_ppm.csv")); heatmaps(L); photos(L); tiles(L); print("[OK]", O)
