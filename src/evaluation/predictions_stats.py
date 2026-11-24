import json, os
from collections import Counter
import pandas as pd

TARGET_IDS = {1, 3, 4}
ID_TO_NAME = {1: "person", 3: "car", 4: "motorcycle"}

def main():
    with open("outputs/predictions/predictions.json") as f:
        preds = json.load(f)

    counts = Counter()
    n_dets = 0
    for v in preds.values():
        counts.update(v["labels"])
        n_dets += len(v["boxes"])

    rows = [{
        "category_id": cid,
        "name": ID_TO_NAME.get(cid, f"other_{cid}"),
        "is_target": cid in TARGET_IDS,
        "count": cnt,
        "pct": round(100 * cnt / n_dets, 2),
    } for cid, cnt in sorted(counts.items(), key=lambda x: -x[1])]
    df = pd.DataFrame(rows)

    os.makedirs("outputs/metrics", exist_ok=True)
    df.to_csv("outputs/metrics/label_distribution.csv", index=False)

    summary = {
        "n_images": len(preds),
        "n_detections": n_dets,
        "n_detections_target": int(df.loc[df["is_target"], "count"].sum()),
        "n_detections_other": int(df.loc[~df["is_target"], "count"].sum()),
    }
    with open("outputs/metrics/predictions_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))
    print(df.to_string(index=False))

if __name__ == "__main__":
    main()