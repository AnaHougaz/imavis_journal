"""Face com detector atual (SCRFD-10G) e alinhamento por marcos, com dois modelos de reconhecimento (ArcFace do artigo e ArcFace R50 WebFace600K).

Detecção: foto inteira com o lado maior em 640 (padrão do modelo) e em blocos de 640 px na densidade nativa.
Reconhecimento: caixa de referência; os cinco marcos vêm do SCRFD aplicado ao recorte ampliado de cada rosto. Sem marcos, usa-se o recorte sem alinhamento.
Pesos: pacote buffalo_l do InsightFace, permitido apenas para pesquisa não comercial. Os embeddings não são gravados.
"""
import argparse
import json
import os
import cv2
import numpy as np
import onnxruntime as ort
import pandas as pd
from sklearn.metrics import roc_auc_score
from src.camera import PPM_BINS, PPM_LABELS, geometry
from src.evaluation.evaluate_face import GALLERY, GT, IOU, THR, iou
from src.inference.run_face_inference import crop112

REF = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]], np.float32)
O = "outputs/metrics/"


class SCRFD:
    def __init__(self, path): self.net = ort.InferenceSession(path, providers=["CPUExecutionProvider"]); self.inp = self.net.get_inputs()[0].name

    def __call__(self, img, size=640, thr=.5):
        """Caixas (x, y, w, h), scores e marcos nas coordenadas de img."""
        s = size / max(img.shape[:2]); r = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR); c = np.zeros((size, size, 3), np.uint8); c[:r.shape[0], :r.shape[1]] = r[:size, :size]
        o = self.net.run(None, {self.inp: ((c[..., ::-1].astype(np.float32) - 127.5) / 128).transpose(2, 0, 1)[None]}); o = [v.reshape(-1, v.shape[-1]) for v in o]; B = []
        for i, st in enumerate((8, 16, 32)):
            n = size // st; a = np.stack(np.meshgrid(np.arange(n), np.arange(n)), -1).reshape(-1, 2).repeat(2, 0) * st; p, b, k = o[i][:, 0], o[i + 3] * st, o[i + 6] * st
            for j in np.where(p >= thr)[0]:
                x1, y1, x2, y2 = a[j, 0] - b[j, 0], a[j, 1] - b[j, 1], a[j, 0] + b[j, 2], a[j, 1] + b[j, 3]; B.append(([x1 / s, y1 / s, (x2 - x1) / s, (y2 - y1) / s], float(p[j]), (k[j].reshape(5, 2) + a[j]) / s))
        return nms(B)


def nms(B, thr=.4):
    keep = []
    for d in sorted(B, key=lambda d: -d[1]):
        if all(iou(d[0], q[0]) < thr for q in keep): keep.append(d)
    return keep


def tiles(det, img, t=640, step=480):
    B = []; H, W = img.shape[:2]
    for y in sorted({min(v, H - t) for v in range(0, H, step)}):
        for x in sorted({min(v, W - t) for v in range(0, W, step)}): B += [([b[0] + x, b[1] + y, b[2], b[3]], s, k) for b, s, k in det(img[y:y + t, x:x + t])]
    return nms(B)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--scrfd", required=True); ap.add_argument("--arcface", required=True); ap.add_argument("--w600k", required=True); a = ap.parse_args()
    det = SCRFD(a.scrfd); gt = json.load(open(GT)); name = {i["id"]: i["file_name"] for i in gt["images"]}; A = gt["annotations"]; crops, rows = [], []
    for i, n in name.items():
        img = cv2.imread(f"data/images/{n}"); g = [q for q in A if q["image_id"] == i]; hit = {}
        D = {"full": det(img), "tiles": nms(tiles(det, img) + det(img))}
        for m, B in D.items():
            used = set()
            for b, s, _ in B:
                c = [(iou(b, q["bbox"]), j) for j, q in enumerate(g) if j not in used]
                if c and max(c)[0] >= IOU: used.add(max(c)[1])
            hit[m] = used
        for j, q in enumerate(g):
            x, y, w, h = q["bbox"]; m = max(w, h); x0, y0 = int(max(0, x + w / 2 - m)), int(max(0, y + h / 2 - m)); c = img[y0:int(y0 + 2 * m), x0:int(x0 + 2 * m)]
            f = [d for d in det(c, 320, .3) if iou(d[0], [x - x0, y - y0, w, h]) >= .3]; plain = crop112(img, q["bbox"]) * 255; al = plain
            if f:
                M, _ = cv2.estimateAffinePartial2D(f[0][2].astype(np.float32), REF, method=cv2.LMEDS)
                if M is not None: al = cv2.warpAffine(c, M, (112, 112)).astype(np.float32)
            crops.append((plain, al)); rows.append(dict(filename=n, person=f"P{q['category_id']:02d}", ppm=geometry(n)["ppm"], face_h_px=h, landmarks=bool(f), det_full=j in hit["full"], det_tiles=j in hit["tiles"]))
    f = pd.DataFrame(rows); per, im, ppm = f.person.values, f.filename.values, f.ppm.values; ids = sorted(set(per)); R = []
    f["bin"] = pd.cut(f.ppm, PPM_BINS, labels=PPM_LABELS, right=False).astype(str); u, v = np.triu_indices(len(f), 1); z = im[u] != im[v]; u, v = u[z], v[z]; same = per[u] == per[v]; low = f.bin.values[np.where(ppm[u] <= ppm[v], u, v)]
    for net_name, path, rgb in (("ArcFace (paper)", a.arcface, False), ("ArcFace R50 (WebFace600K)", a.w600k, True)):
        if not os.path.exists(path): print("[falta]", path); continue
        net = ort.InferenceSession(path, providers=["CPUExecutionProvider"]); inp = net.get_inputs()[0]
        for k, pre in enumerate(("box", "aligned")):
            X = np.stack([c[k] for c in crops]); X = (X[..., ::-1].transpose(0, 3, 1, 2) - 127.5) / 127.5 if rgb else X / 255
            E = np.concatenate([net.run(None, {inp.name: X[i:i + 32].astype(np.float32)})[0] for i in range(0, len(X), 32)]); E /= np.linalg.norm(E, axis=1, keepdims=True); ok = []
            for q in range(len(f)):
                T = []
                for p in ids:
                    c = np.where((per == p) & (im != im[q]))[0]; c = c[np.argsort(-ppm[c], kind="stable")][:GALLERY]; t = E[c].mean(0); T.append(t @ E[q] / np.linalg.norm(t))
                ok.append(ids[int(np.argmax(T))] == per[q])
            ok, d = np.array(ok), 1 - (E[u] * E[v]).sum(1); f[f"rank1_{'paper' if not rgb else 'w600k'}_{pre}"] = ok
            for b in PPM_LABELS + ["All"]:
                m, w = (np.ones(len(f), bool), np.ones(len(u), bool)) if b == "All" else (f.bin.values == b, low == b); L = m & f.landmarks.values
                R.append(dict(model=net_name, input=pre, ppm_bin=b, faces=m.sum(), landmarks=f.landmarks[m].mean(), det_full=f.det_full[m].mean(), det_tiles=f.det_tiles[m].mean(), rank1=ok[m].mean(), rank1_with_landmarks=ok[L].mean() if L.any() else np.nan,
                              auc=roc_auc_score(same[w], -d[w]), far_068=(d[w & ~same] < THR).mean(), tar_068=(d[w & same] < THR).mean()))
    f.round(2).to_csv(O + "per_face_aligned.csv", index=False)  # sem embeddings
    R = pd.DataFrame(R); R.round(4).to_csv(O + "face_aligned.csv", index=False); pd.set_option("display.width", 220, "display.max_columns", 30); print(R.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
