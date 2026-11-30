import json, os, re
import numpy as np
import pandas as pd
from collections import defaultdict
import pycocotools.mask as mask_util

IOU_THRESHOLD = 0.5
TARGET_IDS = {1, 3, 4}
ID_TO_NAME = {1: "person", 3: "car", 4: "motorcycle"}
SENSOR_WIDTH_MM = 36.0
PIXEL_PITCH_MM = 0.0085

GT_JSON   = "data/labels_coco/annotations_segmentation_coco.json"
PRED_JSON = "outputs/predictions/predictions_segmentation.json"
OUT_CSV   = "outputs/metrics/per_image_segmentation_metrics.csv"


def parse_fname(fname):
    m = re.search(r"d_(\d+(?:\.\d+)?)_f_(\d+(?:\.\d+)?)", fname)
    return (float(m.group(1)), float(m.group(2))) if m else (None, None)


def main():
    with open(GT_JSON) as f:
        coco = json.load(f)
    with open(PRED_JSON) as f:
        preds = json.load(f)

    # === FIX: dimensões corretas para frPyObjects ===
    img_meta = {im["id"]: im for im in coco["images"]}
    id_to_file = {im["id"]: im["file_name"] for im in coco["images"]}

    gt_by_img = defaultdict(lambda: {"rles": [], "labels": []})
    for a in coco["annotations"]:
        seg = a["segmentation"]
        img_id = a["image_id"]
        h = img_meta[img_id]["height"]
        w = img_meta[img_id]["width"]
        if isinstance(seg, list):
            rles = mask_util.frPyObjects(seg, h, w)   # ← h, w corretos
            rle = mask_util.merge(rles)
        else:
            rle = seg
        gt_by_img[img_id]["rles"].append(rle)
        gt_by_img[img_id]["labels"].append(a["category_id"])

    rows = []
    for img_id, fname in id_to_file.items():
        if fname not in preds:
            continue
        p = preds[fname]
        gt_rles   = gt_by_img[img_id]["rles"]
        gt_labels = gt_by_img[img_id]["labels"]

        pred_rles   = p["masks_rle"]
        pred_labels = p["labels"]
        pred_scores = p["scores"]

        # ordena predições por score decrescente
        order = np.argsort(pred_scores)[::-1]
        pred_rles   = [pred_rles[i]   for i in order]
        pred_labels = [pred_labels[i] for i in order]

        matched = set()
        per_class = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})

        for prle, plab in zip(pred_rles, pred_labels):
            if plab not in TARGET_IDS:
                continue
            best_iou, best_j = 0.0, -1
            for j, (grle, glab) in enumerate(zip(gt_rles, gt_labels)):
                if j in matched or glab != plab:
                    continue
                iou = mask_util.iou([prle], [grle], [0])[0, 0]
                if iou > best_iou:
                    best_iou, best_j = iou, j
            if best_iou >= IOU_THRESHOLD:
                per_class[plab]["tp"] += 1
                matched.add(best_j)
            else:
                per_class[plab]["fp"] += 1

        for j, glab in enumerate(gt_labels):
            if glab in TARGET_IDS and j not in matched:
                per_class[glab]["fn"] += 1

        d, fval = parse_fname(fname)
        for cls_id, c in per_class.items():
            tp, fp, fn = c["tp"], c["fp"], c["fn"]
            prec = tp / (tp + fp) if tp + fp else 0.0
            rec  = tp / (tp + fn) if tp + fn else 0.0
            f1   = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
            rows.append({
                "filename": fname, "class": ID_TO_NAME[cls_id],
                "distance": d, "focal": fval,
                "tp": tp, "fp": fp, "fn": fn,
                "precision": prec, "recall": rec, "f1": f1,
            })

    df = pd.DataFrame(rows)
    df["fov_w_m"] = (SENSOR_WIDTH_MM / df["focal"]) * df["distance"]
    df["ppm"]     = df["focal"] / (PIXEL_PITCH_MM * df["distance"])

    os.makedirs("outputs/metrics", exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    print(f"[OK] {len(df)} linhas → {OUT_CSV}")
    print(df.groupby("class")[["precision", "recall", "f1"]].mean().round(3))


if __name__ == "__main__":
    main()