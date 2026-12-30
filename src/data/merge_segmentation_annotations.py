import json
import re
from collections import defaultdict, Counter

BBOX_JSON = "data/labels_coco/annotations_detection_coco.json"
POLY_JSON = "data/labels_coco/_annotations_formatado.json"
OUT_JSON  = "data/labels_coco/annotations_segmentation_coco.json"

# formatado: {1:car, 2:motorcycle, 3:person}; COCO: {1:person, 3:car, 4:motorcycle}
POLY_TO_COCO = {1: 3, 2: 4, 3: 1}

# shot_2_d_20_f_24_JPG.rf.cmjU2Gidcyfzx9NBjWSy.JPG -> shot_2_d_20_f_24.JPG
RF_PATTERN = re.compile(r"(.+)_JPG\.rf\.[^.]+\.JPG$", re.IGNORECASE)


def normalize_fname(name):
    m = RF_PATTERN.match(name)
    if m:
        return m.group(1) + ".JPG"
    return name


def bbox_iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    iw = max(0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    if inter == 0:
        return 0.0
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union


def main():
    with open(BBOX_JSON) as f:
        bbox_coco = json.load(f)
    with open(POLY_JSON) as f:
        poly_coco = json.load(f)

    # indexa bboxes por (file_name_normalizado, coco_category_id)
    coco_id_to_fname = {im["id"]: im["file_name"] for im in bbox_coco["images"]}
    bboxes_by = defaultdict(list)
    for a in bbox_coco["annotations"]:
        fname = coco_id_to_fname[a["image_id"]]
        x, y, w, h = a["bbox"]
        bboxes_by[(fname, a["category_id"])].append({
            "ann": a,
            "bbox_xyxy": [x, y, x + w, y + h],
            "polygons": [],
        })

    # formatado: id interno -> file_name normalizado
    fmt_id_to_fname = {
        im["id"]: normalize_fname(im["file_name"])
        for im in poly_coco["images"]
    }

    n_assigned, n_dropped, n_nomatch = 0, 0, 0
    for a in poly_coco["annotations"]:
        old_cat = a["category_id"]
        if old_cat not in POLY_TO_COCO:
            n_dropped += 1
            continue
        coco_cat = POLY_TO_COCO[old_cat]
        seg = a.get("segmentation")
        if not isinstance(seg, list) or not seg or len(seg[0]) < 6:
            n_dropped += 1
            continue

        fname = fmt_id_to_fname.get(a["image_id"])
        if fname is None:
            n_nomatch += 1
            continue

        xs = seg[0][0::2]
        ys = seg[0][1::2]
        if not xs or not ys:
            n_dropped += 1
            continue
        poly_bbox = [min(xs), min(ys), max(xs), max(ys)]

        candidates = bboxes_by.get((fname, coco_cat), [])
        if not candidates:
            n_dropped += 1
            continue

        best_iou, best = 0.0, None
        for cand in candidates:
            iou = bbox_iou(poly_bbox, cand["bbox_xyxy"])
            if iou > best_iou:
                best_iou, best = iou, cand
        if best is None:
            n_dropped += 1
            continue

        best["polygons"].append(seg[0])
        n_assigned += 1

    # monta JSON final
    fname_to_coco_id = {im["file_name"]: im["id"] for im in bbox_coco["images"]}
    out_anns = []
    for (fname, cat), cands in bboxes_by.items():
        for cand in cands:
            if not cand["polygons"]:
                continue
            a = cand["ann"]
            x, y, w, h = a["bbox"]
            out_anns.append({
                "id": len(out_anns) + 1,
                "image_id": fname_to_coco_id[fname],
                "category_id": cat,
                "bbox": [x, y, w, h],
                "segmentation": cand["polygons"],
                "area": float(w * h),
                "iscrowd": 0,
            })

    out = {
        "images": bbox_coco["images"],
        "annotations": out_anns,
        "categories": [
            {"id": 1, "name": "person"},
            {"id": 3, "name": "car"},
            {"id": 4, "name": "motorcycle"},
        ],
    }
    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=2)

    print(f"Polígonos atribuídos : {n_assigned}")
    print(f"Descartados          : {n_dropped}")
    print(f"Sem file_name match  : {n_nomatch}")
    print(f"Anotações finais     : {len(out_anns)}")
    print(f"Freq por classe      : {dict(Counter(a['category_id'] for a in out_anns))}")
    print(f"Salvo em             : {OUT_JSON}")


if __name__ == "__main__":
    main()