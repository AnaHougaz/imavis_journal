"""Funções comuns às análises de robustez: ajuste logístico, bootstrap por imagem e associação um para um."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize

SEED, N_BOOT = 0, 1000


def fit(ppm, k, n, ridge=1e-4):
    """Logística de k/n em log(PPM). Devolve (PPM para 50%, PPM para 90%). A penalidade mínima só evita divergência."""
    l, k, n = np.log(np.asarray(ppm, float)) - 5, np.asarray(k, float), np.asarray(n, float)

    def f(b):
        z = b[0] + b[1] * l; p = 1 / (1 + np.exp(-np.clip(z, -500, 500))); r = n * p - k
        return np.sum(n * np.logaddexp(0, z) - k * z) + ridge * b[1] ** 2, np.array([r.sum(), (r * l).sum() + 2 * ridge * b[1]])
    a, b = minimize(f, [0, 3], jac=True, method="BFGS").x
    if b <= 0: return np.nan, np.nan
    with np.errstate(over="ignore"): return np.exp(5 - a / b), np.exp(5 + (np.log(9) - a) / b)


def bootstrap(df, k="tp", n="n_gt", reps=N_BOOT):
    """Reamostra IMAGENS (e não alvos, que são dependentes dentro da foto). Devolve estimativa e IC de 95%."""
    g = df.groupby("filename").agg(ppm=("ppm", "first"), k=(k, "sum"), n=(n, "sum")); g = g[g.n > 0]
    p50, p90 = fit(g.ppm, g.k, g.n); rng = np.random.default_rng(SEED); v = g.values; B = []
    for _ in range(reps):
        s = v[rng.integers(0, len(v), len(v))]; B.append(fit(*s.T))
    q = np.nanpercentile(np.array(B), [2.5, 97.5], axis=0)
    return dict(ppm50=p50, ppm50_lo=q[0, 0], ppm50_hi=q[1, 0], ppm90=p90, ppm90_lo=q[0, 1], ppm90_hi=q[1, 1])


def count(gt, pred, sim, tau, thr=.5):
    """Acertos e falsos positivos com score >= tau; sim: matriz (previsões x referências) já com classe conferida."""
    used, tp, fp = set(), 0, 0
    for i in sorted((i for i, p in enumerate(pred) if p["score"] >= tau), key=lambda i: -pred[i]["score"]):
        c = [(sim[i, j], j) for j in range(len(gt)) if j not in used and sim[i, j] >= thr]
        if c: used.add(max(c)[1]); tp += 1
        else: fp += 1
    return tp, fp


def table(rows): return pd.DataFrame(rows)
