# src/evaluation/evaluate.py
import json
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

def predictions_to_coco(gt_json, preds_json, out_json):
    """Converte predictions.json (saída do run_inference) para o formato COCO."""
    with open(gt_json) as f:
        gt = json.load(f)
    # mapa filename -> image_id
    fname_to_id = {img["file_name"]: img["id"] for img in gt["images"]}

    with open(preds_json) as f:
        preds = json.load(f)

    coco_dt = []
    for fname, det in preds.items():
        img_id = fname_to_id.get(fname)
        if img_id is None:
            continue
        for box, label, score in zip(det["boxes"], det["labels"], det["scores"]):
            x1, y1, x2, y2 = box
            # COCO espera [x, y, w, h]; e category_id do COCO (1=person, 3=car, 4=motorcycle)
            if label not in (1, 3, 4):
                continue
            coco_dt.append({
                "image_id": img_id,
                "category_id": label,
                "bbox": [x1, y1, x2 - x1, y2 - y1],
                "score": score,
            })

    with open(out_json, "w") as f:
        json.dump(coco_dt, f)
    print(f"Predições COCO salvas em {out_json} ({len(coco_dt)} detecções)")

def evaluate(gt_json, dt_json):
    coco_gt = COCO(gt_json)
    coco_dt = coco_gt.loadRes(dt_json)

    ev = COCOeval(coco_gt, coco_dt, iouType="bbox")
    ev.evaluate()
    ev.accumulate()
    ev.summarize()   # imprime mAP@0.5, mAP@0.5:0.95, etc.
    return ev

if __name__ == "__main__":
    predictions_to_coco(
        "data/annotations_coco.json",
        "outputs/predictions/predictions.json",
        "outputs/predictions/predictions_coco.json",
    )
    evaluate("data/annotations_coco.json", "outputs/predictions/predictions_coco.json")