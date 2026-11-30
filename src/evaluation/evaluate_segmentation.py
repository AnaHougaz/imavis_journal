import json, os
import numpy as np
import pandas as pd
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

TARGET_IDS = {1, 3, 4}
ID_TO_NAME = {1: "person", 3: "car", 4: "motorcycle"}

STAT_NAMES = [
    "AP@[.50:.95]|all", "AP@.50|all", "AP@.75|all",
    "AP@[.50:.95]|small", "AP@[.50:.95]|medium", "AP@[.50:.95]|large",
    "AR@[.50:.95]|all|md1", "AR@[.50:.95]|all|md10", "AR@[.50:.95]|all|md100",
    "AR@[.50:.95]|small", "AR@[.50:.95]|medium", "AR@[.50:.95]|large",
]


def predictions_to_coco_segm(gt_json, preds_json, out_json):
    with open(gt_json) as f:
        gt = json.load(f)
    fname_to_id = {img["file_name"]: img["id"] for img in gt["images"]}
    with open(preds_json) as f:
        preds = json.load(f)

    coco_dt = []
    for fname, det in preds.items():
        img_id = fname_to_id.get(fname)
        if img_id is None:
            continue
        for box, lab, sc, rle in zip(det["boxes"], det["labels"],
                                     det["scores"], det["masks_rle"]):
            if lab not in TARGET_IDS:
                continue
            x1, y1, x2, y2 = box
            coco_dt.append({
                "image_id": img_id,
                "category_id": lab,
                "segmentation": rle,
                "score": sc,
                "bbox": [x1, y1, x2 - x1, y2 - y1],
            })
    with open(out_json, "w") as f:
        json.dump(coco_dt, f)
    print(f"[OK] {len(coco_dt)} máscaras convertidas.")


def _stats_dict(stats):
    return {name: float(v) for name, v in zip(STAT_NAMES, stats)}


def _mean(vals):
    v = np.asarray(vals)
    v = v[v > -1]
    return float(np.mean(v)) if v.size else float("nan")


def evaluate_segm(gt_json, dt_json, out_dir):
    coco_gt = COCO(gt_json)
    coco_dt = coco_gt.loadRes(dt_json)

    ev = COCOeval(coco_gt, coco_dt, iouType="segm")
    ev.params.catIds = sorted(TARGET_IDS)
    ev.evaluate()
    ev.accumulate()
    ev.summarize()

    # --- Linha ALL (vem direto do ev.stats, é o resultado "oficial") ---
    overall = _stats_dict(ev.stats)

    # --- Linhas por classe (extraídas de ev.eval, sem re-rodar COCOeval) ---
    prec = ev.eval["precision"]   # shape (T=10, R=101, K=3, A=4, M=3)
    rec  = ev.eval["recall"]      # shape (T=10, K=3, A=4, M=3)
    cats = list(ev.params.catIds)

    per_class = []
    for k, cid in enumerate(cats):
        row = {"class": ID_TO_NAME[int(cid)], "category_id": int(cid)}
        row["AP@[.50:.95]|all"]    = _mean(prec[:, :, k, 0, -1])
        row["AP@.50|all"]          = _mean(prec[0, :, k, 0, -1])
        row["AP@.75|all"]          = _mean(prec[5, :, k, 0, -1])
        row["AP@[.50:.95]|small"]  = _mean(prec[:, :, k, 1, -1])
        row["AP@[.50:.95]|medium"] = _mean(prec[:, :, k, 2, -1])
        row["AP@[.50:.95]|large"]  = _mean(prec[:, :, k, 3, -1])
        row["AR@[.50:.95]|all|md1"]   = _mean(rec[:, k, 0, 0])
        row["AR@[.50:.95]|all|md10"]  = _mean(rec[:, k, 0, 1])
        row["AR@[.50:.95]|all|md100"] = _mean(rec[:, k, 0, 2])
        row["AR@[.50:.95]|small"]  = _mean(rec[:, k, 1, -1])
        row["AR@[.50:.95]|medium"] = _mean(rec[:, k, 2, -1])
        row["AR@[.50:.95]|large"]  = _mean(rec[:, k, 3, -1])
        per_class.append(row)

    # --- Monta DataFrame: 1 linha ALL + 3 linhas de classe = 4 linhas ---
    rows = [{"class": "ALL", "category_id": -1, **overall}]
    rows.extend(per_class)
    df = pd.DataFrame(rows)

    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, "coco_summary_segm.csv")
    json_path = os.path.join(out_dir, "coco_summary_segm.json")
    df.to_csv(csv_path, index=False)
    with open(json_path, "w") as f:
        json.dump({
            "overall": overall,
            "per_class": {row["class"]: row for row in per_class},
        }, f, indent=2)

    print(df.to_string(index=False))
    return df


if __name__ == "__main__":
    predictions_to_coco_segm(
        "data/labels_coco/annotations_segmentation_coco.json",
        "outputs/predictions/predictions_segmentation.json",
        "outputs/predictions/predictions_segmentation_coco.json",
    )
    evaluate_segm(
        "data/labels_coco/annotations_segmentation_coco.json",
        "outputs/predictions/predictions_segmentation_coco.json",
        "outputs/metrics",
    )