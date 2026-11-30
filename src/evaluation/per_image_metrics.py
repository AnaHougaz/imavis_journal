import json, os, re
import numpy as np
import pandas as pd
from collections import defaultdict

IOU_THRESHOLD = 0.5
TARGET_IDS = {1, 3, 4}
ID_TO_NAME = {1: "person", 3: "car", 4: "motorcycle"}
SENSOR_WIDTH_MM = 36.0
PIXEL_PITCH_MM = 0.0085

def iou(a, b):
    xa1, ya1, xa2, ya2 = a
    xb1, yb1, xb2, yb2 = b
    iw = max(0, min(xa2, xb2) - max(xa1, xb1))
    ih = max(0, min(ya2, yb2) - max(ya1, yb1))
    inter = iw * ih
    ua = (xa2 - xa1) * (ya2 - ya1) + (xb2 - xb1) * (yb2 - yb1) - inter
    return inter / ua if ua > 0 else 0.0

def match_image(gt_boxes, gt_labels, pred_boxes, pred_labels, pred_scores, thr=IOU_THRESHOLD):
    per_class = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
    order = np.argsort(pred_scores)[::-1]
    pred_boxes = [pred_boxes[i] for i in order]
    pred_labels = [pred_labels[i] for i in order]
    matched = set()
    for pbox, plab in zip(pred_boxes, pred_labels):
        if plab not in TARGET_IDS:
            continue
        best_iou, best_j = 0.0, -1
        for j, (gbox, glab) in enumerate(zip(gt_boxes, gt_labels)):
            if j in matched or glab != plab:
                continue
            v = iou(pbox, gbox)
            if v > best_iou:
                best_iou, best_j = v, j
        if best_iou >= thr:
            per_class[plab]["tp"] += 1
            matched.add(best_j)
        else:
            per_class[plab]["fp"] += 1
    for j, glab in enumerate(gt_labels):
        if glab in TARGET_IDS and j not in matched:
            per_class[glab]["fn"] += 1
    return per_class

def parse_fname(fname):
    m = re.search(r"d_(\d+(?:\.\d+)?)_f_(\d+(?:\.\d+)?)", fname)
    return (float(m.group(1)), float(m.group(2))) if m else (None, None)

from collections import Counter  # adicione no topo

def main():
    with open("data/labels_coco/annotations_detection_coco.json") as f:
        coco = json.load(f)
    with open("outputs/predictions/predictions.json") as f:
        preds = json.load(f)

    id_to_file = {im["id"]: im["file_name"] for im in coco["images"]}
    gt_by_img = defaultdict(lambda: {"boxes": [], "labels": []})
    for a in coco["annotations"]:
        x, y, w, h = a["bbox"]
        gt_by_img[a["image_id"]]["boxes"].append([x, y, x + w, y + h])
        gt_by_img[a["image_id"]]["labels"].append(a["category_id"])

    rows = []
    for img_id, fname in id_to_file.items():
        if fname not in preds:
            continue
        p = preds[fname]
        gt_labels = gt_by_img[img_id]["labels"]
        gt_cnt = Counter(gl for gl in gt_labels if gl in TARGET_IDS)
        pred_cnt = Counter(l for l in p["labels"] if l in TARGET_IDS)
        per_class = match_image(
            gt_by_img[img_id]["boxes"], gt_labels,
            p["boxes"], p["labels"], p["scores"],
        )
        d, fval = parse_fname(fname)
        all_classes = set(per_class) | set(gt_cnt) | set(pred_cnt)
        for cls_id in all_classes:
            c = per_class.get(cls_id, {"tp": 0, "fp": 0, "fn": 0})
            tp, fp, fn = c["tp"], c["fp"], c["fn"]
            n_gt, n_pred = gt_cnt.get(cls_id, 0), pred_cnt.get(cls_id, 0)
            prec = tp / (tp + fp) if tp + fp else 0.0
            rec = tp / (tp + fn) if tp + fn else 0.0
            f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
            rows.append({
                "filename": fname, "class": ID_TO_NAME[cls_id],
                "distance": d, "focal": fval,
                "gt_count": n_gt, "pred_count": n_pred, "detected": tp,
                "tp": tp, "fp": fp, "fn": fn,
                "precision": prec, "recall": rec, "f1": f1,
            })

    df = pd.DataFrame(rows)
    df["fov_w_m"] = (SENSOR_WIDTH_MM / df["focal"]) * df["distance"]
    df["ppm"] = df["focal"] / (PIXEL_PITCH_MM * df["distance"])

    os.makedirs("outputs/metrics", exist_ok=True)
    df.to_csv("outputs/metrics/per_image_metrics.csv", index=False)
    print(f"[OK] {len(df)} linhas → outputs/metrics/per_image_metrics.csv")
    print(df.groupby("class")[["precision", "recall", "f1"]].mean().round(3))

if __name__ == "__main__":
    main()