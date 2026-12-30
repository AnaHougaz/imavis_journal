"""Atributos de pessoa (fine-grained) por faixa de PPM.

Como quase todos usam manga curta e calça, acertar sempre o valor mais comum já dá nota alta. Por isso o resultado
principal é a acurácia balanceada (mA) nos atributos com exemplos positivos e negativos no conjunto, em que esse
palpite fixo vale 50%. Célula vazia na referência não entra na conta.
"""
import numpy as np
import pandas as pd
from src.camera import PPM_BINS, PPM_LABELS

D, O, THR = "data/preannotations/atributos_pessoa/", "outputs/metrics/", .5
ATTR = ["female", "hat", "glasses", "short_sleeve", "long_sleeve", "upper_logo", "upper_plaid", "long_coat", "trousers", "shorts", "skirt_dress", "boots"]


def score(q):
    r = {}
    for a, s in q.groupby("attr"):
        p, n = s[s.y == 1], s[s.y == 0]; r[a] = dict(n_pos=len(p), n_neg=len(n), recall=p.ok.mean() if len(p) else np.nan, specificity=n.ok.mean() if len(n) else np.nan)
    r = pd.DataFrame(r).T; r["mA"] = (r.recall + r.specificity) / 2; return r


def main():
    P = pd.read_csv("outputs/predictions/predictions_par.csv"); g = pd.read_csv(D + "atributos_por_pessoa.csv", encoding="utf-8-sig").set_index("pessoa"); f = pd.read_csv(D + "por_foto.csv", encoding="utf-8-sig")
    print("referencia: preenchida por inspecao visual assistida; duvidas (casaco, logo, chapeu, genero) decididas pela equipe em 2026-12-30")
    f = f.set_index(["arquivo", "pessoa", "atributo"]).valor
    L = pd.DataFrame([dict(filename=r.filename, person=r.person, ppm=r.ppm, distance=r.distance, focal=r.focal, attr=a, y=f.get((r.filename, r.person, a), g.at[r.person, a]), score=getattr(r, a)) for r in P.itertuples() for a in ATTR]).dropna(subset=["y"])
    L["pred"] = (L.score >= THR).astype(int); L["ok"] = L.pred == L.y; L["ppm_bin"] = pd.cut(L.ppm, PPM_BINS, labels=PPM_LABELS, right=False).astype(str)
    A = score(L); key = A.index[(A.n_pos > 0) & (A.n_neg > 0)]; B = []
    for b in PPM_LABELS + ["All"]:
        s = L if b == "All" else L[L.ppm_bin == b]; r = score(s); k = s[s.attr.isin(key)]; tp = ((s.y == 1) & (s.pred == 1)).sum()
        B.append(dict(ppm_bin=b, people=s.groupby(["filename", "person"]).ngroups, mA=r.loc[r.index.isin(key), "mA"].mean(), recall_key=k[k.y == 1].ok.mean(), specificity_key=k[k.y == 0].ok.mean(),
                      accuracy_all=s.ok.mean(), precision_all=tp / max((s.pred == 1).sum(), 1), recall_all=tp / (s.y == 1).sum(), **{f"mA_{a}": r.mA.get(a) for a in key}, short_sleeve=r.recall.get("short_sleeve"), trousers=r.recall.get("trousers")))
    B = pd.DataFrame(B); L.to_csv(O + "per_person_par.csv", index=False); B.to_csv(O + "par_by_ppm.csv", index=False); A.to_csv(O + "par_by_attribute.csv")
    pd.set_option("display.width", 220, "display.max_columns", 30); print(A.round(3)); print(B.round(3).to_string(index=False)); print(L[L.ppm >= 300].groupby("attr").ok.mean().round(3).to_dict())


if __name__ == "__main__":
    main()
