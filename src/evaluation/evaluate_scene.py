"""Avaliação de cena. O local é único, logo o rótulo é um conjunto fixo de classes aceitas.

Estrito: estrada em meio à vegetação. Amplo: acrescenta classes que descrevem só a estrada ou só o mato.
"""
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from src.camera import PPM_BINS, PPM_LABELS, geometry

GROUPS = {"strict": ["field_road", "forest_road"]}
GROUPS["broad"] = GROUPS["strict"] + ["highway", "street", "field/wild"]
O = "outputs/metrics/"


def main():
    z = np.load("outputs/predictions/scene_places365.npz"); names = z["names"].tolist(); rows = []
    for p, f, k in zip(z["probs"], z["files"], z["kind"]):
        order = np.argsort(-p); r = dict(filename=f, kind=k, **geometry(str(f)), top1=names[order[0]], conf=p[order[0]],
                                         entropy=float(-(p * np.log(p + 1e-12)).sum() / np.log(len(p))),
                                         top5="|".join(names[i] for i in order[:5]))
        for g, c in GROUPS.items():
            ix = [names.index(x) for x in c]; r[f"p_{g}"] = p[ix].sum()
            r[f"rank_{g}"] = int(min(np.where(np.isin(order, ix))[0]) + 1)
        rows.append(r)
    d = pd.DataFrame(rows); d["ppm_bin"] = pd.cut(d.ppm, PPM_BINS, labels=PPM_LABELS, right=False).astype(str)
    d.to_csv(O + "per_image_scene_metrics.csv", index=False); f = d[d.kind == "full"]

    def block(s):
        return dict(images=len(s), **{f"{g}_top{k}": (s[f"rank_{g}"] <= k).mean() for g in GROUPS for k in (1, 3, 5)},
                    p_strict=s.p_strict.mean(), p_broad=s.p_broad.mean(), conf=s.conf.mean(), entropy=s.entropy.mean(),
                    labels=s.top1.nunique(), mode=s.top1.mode()[0], mode_share=s.top1.value_counts(normalize=True).iloc[0])
    b = pd.DataFrame([dict(ppm_bin="All", **block(f))] + [dict(ppm_bin=q, **block(f[f.ppm_bin == q])) for q in PPM_LABELS])
    b.to_csv(O + "scene_by_ppm.csv", index=False)
    t = pd.DataFrame([dict(variable=v, rho=spearmanr(f.ppm, f[v])[0], p=spearmanr(f.ppm, f[v])[1]) for v in ("p_broad", "p_strict", "conf", "entropy")])
    t.to_csv(O + "scene_correlation.csv", index=False)

    # FOV x PPM: distância de variação total entre distribuições
    P = {(a, k): p for p, a, k in zip(z["probs"], z["files"], z["kind"])}; tv = lambda a, b: .5 * np.abs(a - b).sum(); R = []
    w = {geometry(n)["distance"]: n for n in f.filename if geometry(n)["focal"] == 18}
    for n in f.filename:
        g = geometry(n)
        if g["focal"] != 18:
            a, b_, c = P[n, "full"], P[n, "crop18"], P[w[g["distance"]], "full"]
            R.append(dict(filename=n, distance=g["distance"], focal=g["focal"], ppm=g["ppm"], tv_same_fov=tv(a, b_), tv_wide=tv(a, c),
                          same_top1_fov=a.argmax() == b_.argmax(), same_top1_wide=a.argmax() == c.argmax(),
                          broad_real=a[[names.index(x) for x in GROUPS["broad"]]].sum(), broad_crop=b_[[names.index(x) for x in GROUPS["broad"]]].sum()))
    R = pd.DataFrame(R); R.to_csv(O + "scene_fov_control.csv", index=False)

    # só o PPM muda: foto reamostrada x foto original
    Q = []
    for r in d[d.kind.str.startswith("ppm")].itertuples():
        a, b_ = P[r.filename, "full"], P[r.filename, r.kind]; o = f[f.filename == r.filename].iloc[0]
        Q.append(dict(filename=r.filename, focal=r.focal, distance=r.distance, target_ppm=int(r.kind[3:]), width_px=round(4928 * int(r.kind[3:]) / r.ppm),
                      tv=tv(a, b_), same_top1=a.argmax() == b_.argmax(), p_broad=r.p_broad, p_broad_full=o.p_broad,
                      top1_ok=r.rank_broad == 1, top1_ok_full=o.rank_broad == 1))
    Q = pd.DataFrame(Q); Q.to_csv(O + "scene_resampling.csv", index=False)
    pd.set_option("display.width", 230, "display.max_columns", 40)
    print(b.round(3).to_string(index=False)); print(t.round(4).to_string(index=False))
    print(R.drop(columns="filename").groupby("focal").mean().round(3)); print(R.drop(columns="filename").mean().round(3).to_string())
    num = Q.drop(columns=["filename", "distance"]); print(num.groupby("target_ppm").mean().round(3)); print(num.groupby("target_ppm").size())
    print(Q.pivot_table(index="focal", columns="target_ppm", values=["tv", "same_top1", "width_px"]).round(2).to_string())
    ext = GROUPS["broad"] + ["driveway", "hangar/outdoor", "parking_lot"]; print("sensibilidade top-1 ampliado", f.top1.isin(ext).mean())
    from scipy.stats import wilcoxon; print("wilcoxon tv", wilcoxon(R.tv_same_fov, R.tv_wide))
    print(f.top1.value_counts().to_string()); print(f.groupby("distance")[["p_broad"]].mean().round(2).T); print(f.pivot(index="distance", columns="focal", values="top1").to_string())


if __name__ == "__main__":
    main()
