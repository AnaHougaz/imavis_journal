"""Prepara a anotação de fine-grained por pessoa: atributos definidos uma vez e copiados para as 36 fotos.

Saídas em data/preannotations/roupas_por_pessoa/:
  _annotations.coco.json  caixas pré-anotadas com classe Pxx_peca (importar no Roboflow, Object Detection)
  fotos_ficha/Pxx.jpg     até três recortes nítidos de cada pessoa, para preencher atributos.csv
  revisao.csv             fotos por prioridade e pessoas com peça ausente ou ligação duvidosa
"""
import json
import os
import cv2
import numpy as np
import pandas as pd
from src.camera import geometry

IN, OUT = "data/preannotations/", "data/preannotations/roupas_por_pessoa/"
SHORT = {"coat": "coat", "pants": "pants", "shirt, blouse": "shirt", "top, t-shirt, sweatshirt": "tshirt"}

FIX = {"P06_shirt": "P06_tshirt", "P07_tshirt": "P07_shirt"}  # corrigido pelos recortes de maior densidade
EXTRA = ["P01_tshirt", "P09_tshirt"]  # peca sob o jaleco: sem caixa sugerida, desenhar na revisao


def inter(a, b):
    return max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])) * max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))


def main():
    os.makedirs(OUT + "fotos_ficha", exist_ok=True)
    d = json.load(open(IN + "roupas/_annotations.coco.json")); name = {i["id"]: i["file_name"] for i in d["images"]}; cat = {c["id"]: SHORT[c["name"]] for c in d["categories"]}
    det = {a["id"]: a["bbox"] for a in json.load(open("data/labels_coco/annotations_detection_coco.json"))["annotations"]}; ppl = pd.read_csv(IN + "pessoas.csv"); rev = []
    for a in d["annotations"]:
        q = ppl[ppl.arquivo == name[a["image_id"]]]; s = sorted(((inter(a["bbox"], det[k]) / a["area"], p) for k, p in zip(q.ann_id_deteccao, q.pessoa)), reverse=True)
        a["cls"] = f"{s[0][1]}_{cat[a['category_id']]}"; a["cls"] = FIX.get(a["cls"], a["cls"])
        if len(s) > 1 and s[1][0] > .9: rev.append(dict(arquivo=name[a["image_id"]], pessoa=s[0][1], motivo=f"caixa {a['cls']} tambem cabe em {s[1][1]}: conferir a pessoa"))
    names = sorted({a["cls"] for a in d["annotations"]} | set(EXTRA)); cid = {n: i + 1 for i, n in enumerate(names)}
    for i, n in name.items():
        have = {a["cls"] for a in d["annotations"] if a["image_id"] == i}
        for p in ppl[ppl.arquivo == n].pessoa:
            for c in names:
                if c.startswith(p) and c not in have and c not in EXTRA: rev.append(dict(arquivo=n, pessoa=p, motivo=f"sem caixa {c}: acrescentar se a peca estiver visivel"))
    ann = [dict(id=k + 1, image_id=a["image_id"], category_id=cid[a["cls"]], bbox=a["bbox"], area=a["area"], iscrowd=0) for k, a in enumerate(d["annotations"])]
    json.dump(dict(info=dict(description="Pre-anotacao automatica: exige revisao humana"), licenses=[], images=d["images"], annotations=ann,
                   categories=[dict(id=i, name=n, supercategory="garment") for n, i in cid.items()]), open(OUT + "_annotations.coco.json", "w"))
    R = pd.DataFrame(rev, columns=["arquivo", "pessoa", "motivo"]); R["ppm"] = [round(geometry(n)["ppm"]) for n in R.arquivo]; R["prioridade"] = np.where(R.ppm >= 150, 1, 2)
    R.sort_values(["prioridade", "ppm"], ascending=[True, False])[["prioridade", "ppm", "arquivo", "pessoa", "motivo"]].to_csv(OUT + "revisao.csv", index=False)
    for p, g in ppl.groupby("pessoa"):  # recortes menos encobertos entre os de maior densidade
        g = g.assign(ppm=[geometry(n)["ppm"] for n in g.arquivo], cov=[sum(inter(det[k], det[j]) for j in ppl[(ppl.arquivo == n) & (ppl.ann_id_deteccao != k)].ann_id_deteccao) / (det[k][2] * det[k][3]) for k, n in zip(g.ann_id_deteccao, g.arquivo)])
        T = []
        for r in g[g.ppm > 340].sort_values("cov").head(3).sort_values("ppm").itertuples():
            x, y, w, h = det[r.ann_id_deteccao]; m = .06 * h; im = cv2.imread("data/images/" + r.arquivo); c = im[max(0, int(y - m)):int(y + h + m), max(0, int(x - m)):int(x + w + m)]; c = cv2.resize(c, (round(c.shape[1] * 900 / c.shape[0]), 900), interpolation=cv2.INTER_AREA)
            T.append(cv2.copyMakeBorder(c, 0, 0, 0, 12, cv2.BORDER_CONSTANT, value=(255, 255, 255)))
        cv2.imwrite(OUT + f"fotos_ficha/{p}.jpg", np.hstack(T), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(len(ann), "caixas;", len(names), "classes;", len(R), "itens a conferir,", (R.prioridade == 1).sum(), "com >= 150 PPM"); print(names)


if __name__ == "__main__":
    main()
