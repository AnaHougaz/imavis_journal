import json, os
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

def predictions_to_coco(gt_json, preds_json, out_json):
    with open(gt_json) as f:
        gt = json.load(f)
    fname_to_id = {img["file_name"]: img["id"] for img in gt["images"]}
    with open(preds_json) as f:
        preds = json.load(f)

    dt, n_filtered = [], 0
    for fname, d in preds.items():
        img_id = fname_to_id.get(fname)
        if img_id is None:
            continue
        for box, lab, sc in zip(d["boxes"], d["labels"], d["scores"]):
            if lab not in TARGET_IDS:
                n_filtered += 1
                continue
            x1, y1, x2, y2 = box
            dt.append({"image_id": img_id, "category_id": lab,
                       "bbox": [x1, y1, x2 - x1, y2 - y1], "score": sc})
    with open(out_json, "w") as f:
        json.dump(dt, f)
    print(f"[OK] {len(dt)} detecções mantidas, {n_filtered} descartadas.")

def _stats_dict(stats):
    return {name: float(v) for name, v in zip(STAT_NAMES, stats)}

def evaluate(gt_json, dt_json, out_dir):
    coco_gt = COCO(gt_json)
    coco_dt = coco_gt.loadRes(dt_json)

    # overall
    ev = COCOeval(coco_gt, coco_dt, iouType="bbox")
    ev.params.catIds = sorted(TARGET_IDS)
    ev.evaluate(); ev.accumulate(); ev.summarize()
    overall = _stats_dict(ev.stats)

    # por classe
    per_class = {}
    for cid in sorted(TARGET_IDS):
        ev_c = COCOeval(coco_gt, coco_dt, iouType="bbox")
        ev_c.params.catIds = [cid]
        ev_c.evaluate(); ev_c.accumulate(); ev_c.summarize()
        per_class[cid] = _stats_dict(ev_c.stats)

    rows = [{"class": "ALL", "category_id": -1, **overall}]
    for cid, d in per_class.items():
        rows.append({"class": ID_TO_NAME[cid], "category_id": cid, **d})
    df = pd.DataFrame(rows)

    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(os.path.join(out_dir, "coco_summary.csv"), index=False)
    with open(os.path.join(out_dir, "coco_summary.json"), "w") as f:
        json.dump({
            "overall": overall,
            "per_class": {ID_TO_NAME[c]: d for c, d in per_class.items()},
        }, f, indent=2)

    print(df.to_string(index=False))
    return df

if __name__ == "__main__":
    predictions_to_coco(
        "data/labels_coco/annotations_detection_coco.json",          # ← novo
        "outputs/predictions/predictions.json",
        "outputs/predictions/predictions_coco.json",
    )
    evaluate(
        "data/labels_coco/annotations_detection_coco.json",          # ← novo
        "outputs/predictions/predictions_coco.json",
        "outputs/metrics",
    )