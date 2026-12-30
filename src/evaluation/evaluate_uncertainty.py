"""Incerteza dos limiares de PPM (bootstrap por imagem), retirada de uma distância por vez e abertura registrada no EXIF.

Difração: em uma lente ideal, a frequência de corte é 1/(lambda N). O PPM limitado pela difração é a densidade cuja frequência de
Nyquist coincide com esse corte: PPM_dif = PPM * min(1, 2 w / (lambda N)). É um limite superior da resolução, não uma medida da lente.
"""
import glob
import os
import pandas as pd
from PIL import Image
from src.camera import PIXEL_PITCH_MM, geometry
from src.evaluation.robustness import bootstrap, fit

O, LAMBDA_MM = "outputs/metrics/", 550e-6


def main():
    D = pd.read_csv(O + "per_image_det_seg_metrics.csv"); P = pd.read_csv(O + "per_image_pose_metrics.csv").rename(columns=dict(gt_count="n_gt"))
    W = pd.read_csv(O + "per_word_ocr_metrics.csv", dtype={"mode": str}); W["n_gt"], W["tp"] = 1, W.hit
    S = [(t, {500: 483, 1333: 1207}.get(s, s), g) for (t, s), g in D.groupby(["task", "size"])] + [("pose", s, g) for s, g in P.groupby("imgsz")] \
        + [("ocr", int(m), g) for m, g in W[W["mode"] != "gtbox"].groupby("mode")]
    R, L = [], []
    for t, s, g in S:
        R.append(dict(task=t, input=s, **bootstrap(g)))
        for d in sorted(g.distance.unique()):
            q = g[g.distance != d].groupby("filename").agg(ppm=("ppm", "first"), k=("tp", "sum"), n=("n_gt", "sum")); L.append(dict(task=t, input=s, without_m=int(d), ppm90=fit(*q.values.T)[1]))
    R, L = pd.DataFrame(R), pd.DataFrame(L); r = L.groupby(["task", "input"]).ppm90.agg(["min", "max"]).reset_index()
    R = R.merge(r.rename(columns=dict(min="lodo_min", max="lodo_max"))).sort_values(["task", "input"]); R.round(1).to_csv(O + "threshold_uncertainty.csv", index=False)
    print(R.round(0).to_string(index=False))
    if not glob.glob("data/images/*.JPG"): return
    A = []
    for p in sorted(glob.glob("data/images/*.JPG")):
        g = geometry(os.path.basename(p)); N = float(Image.open(p)._getexif()[33437]); A.append(dict(filename=os.path.basename(p), distance=g["distance"], focal=g["focal"], ppm=g["ppm"], f_number=N,
                 airy_px=2.44 * LAMBDA_MM * N / PIXEL_PITCH_MM, ppm_diffraction=g["ppm"] * min(1, 2 * PIXEL_PITCH_MM / (LAMBDA_MM * N))))
    A = pd.DataFrame(A); A.round(2).to_csv(O + "aperture.csv", index=False)
    print(A.pivot(index="distance", columns="focal", values="f_number")); print("Spearman focal x abertura", round(A[["focal", "f_number"]].corr("spearman").iloc[0, 1], 2)); print(A.groupby("f_number")[["airy_px"]].first().round(1).T)
    print("PPM limitado por difração / PPM:", (A.ppm_diffraction / A.ppm).round(2).agg(["min", "max"]).to_dict())


if __name__ == "__main__":
    main()
