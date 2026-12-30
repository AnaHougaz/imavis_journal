"""Normaliza os exports do Roboflow (pose e face, revisados à mão) para o padrão do projeto.

Mantém os image_id de annotations_detection_coco.json e remove a categoria-raiz do Roboflow.
"""
import json
import re

DET = "data/labels_coco/annotations_detection_coco.json"
JOBS = {
    "pose": ("data/labels_coco/_pose_roboflow.json", "data/labels_coco/annotations_pose_coco.json"),
    "face": ("data/labels_coco/_face_roboflow.json", "data/labels_coco/annotations_face_coco.json"),
}


# Correções de identidade: (arquivo, id errado, x da caixa) -> id certo.
# d120_f24: a pessoa sentada em frente ao Jeep foi rotulada P03 (que já aparece em outra caixa); é a P02.
ID_FIXES = {("shot_31_d_120_f_24.JPG", 3, 2184): 2}


def original_name(im):
    return (im.get("extra") or {}).get("name") or re.sub(r"_JPG\.rf\..*", ".JPG", im["file_name"])


def main():
    ref = json.load(open(DET))
    ids = {im["file_name"]: im["id"] for im in ref["images"]}
    for task, (src, dst) in JOBS.items():
        d = json.load(open(src))
        to_id = {im["id"]: ids[original_name(im)] for im in d["images"]}
        cats = [c for c in d["categories"] if c["id"] != 0]
        anns = []
        for a in d["annotations"]:
            b = dict(id=len(anns) + 1, image_id=to_id[a["image_id"]], category_id=a["category_id"],
                     bbox=a["bbox"], area=a["bbox"][2] * a["bbox"][3], iscrowd=0)
            if task == "face":
                name = original_name(next(i for i in d["images"] if i["id"] == a["image_id"]))
                b["category_id"] = ID_FIXES.get((name, a["category_id"], round(a["bbox"][0])), a["category_id"])
            if task == "pose":
                k = a.get("keypoints", [])
                b["keypoints"], b["num_keypoints"] = k, sum(v > 0 for v in k[2::3])
            anns.append(b)
        if task == "face":
            pairs = [(a["image_id"], a["category_id"]) for a in anns]
            dup = sorted({p for p in pairs if pairs.count(p) > 1})
            if dup:
                print("[AVISO] identidade repetida na mesma imagem (image_id, pessoa):", dup)
        json.dump(dict(images=ref["images"], annotations=anns, categories=cats), open(dst, "w"))
        print(f"[OK] {task}: {len(anns)} anotações -> {dst}")


if __name__ == "__main__":
    main()
