"""Referência de OCR: caixas das três palavras do cartaz e do próprio cartaz.

O texto é conhecido (cartaz escrito à mão). As caixas vêm de data/preannotations/ocr; se houver revisão no
Roboflow, passar o arquivo exportado em --src.
"""
import argparse
import json
import re

WORDS = ["SENAI", "CIMATEC", "UNIVERSIDADE"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--src", default="data/preannotations/ocr/_annotations.coco.json")
    d = json.load(open(ap.parse_args().src)); ref = json.load(open("data/labels_coco/annotations_detection_coco.json"))
    ids = {re.sub(r"\.\w+$", "", i["file_name"]).lower(): i for i in ref["images"]}
    key = lambda n: re.sub(r"(_jpe?g)?(\.rf\..*)?(\.\w+)?$", "", n, flags=re.I).lower()
    img = {i["id"]: ids[key(i.get("extra", {}).get("name", i["file_name"]))] for i in d["images"]}
    cat = {c["id"]: c["name"].upper() for c in d["categories"]}; names = ["POSTER"] + WORDS; out = []
    for a in d["annotations"]:
        if cat[a["category_id"]] in names:
            n = cat[a["category_id"]]; s = a["segmentation"]
            out.append(dict(id=len(out) + 1, image_id=img[a["image_id"]]["id"], category_id=names.index(n), bbox=a["bbox"],
                            segmentation=s, area=a["area"], iscrowd=0, **({"text": n} if n != "POSTER" else {})))
    k = {}
    for a in out: k.setdefault(a["image_id"], []).append(a["category_id"])
    assert len(k) == 36 and all(sorted(v) == [0, 1, 2, 3] for v in k.values()), "faltam caixas"
    json.dump(dict(images=ref["images"], annotations=out, categories=[dict(id=i, name=n) for i, n in enumerate(names)]),
              open("data/labels_coco/annotations_ocr_coco.json", "w"))
    print(f"[OK] {len(out)} caixas em {len(k)} imagens")


if __name__ == "__main__":
    main()
