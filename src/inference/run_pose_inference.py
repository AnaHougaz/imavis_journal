"""Inferência de pose com YOLO11m-pose na imagem inteira (sem fine-tuning).

--imgsz: lado maior da entrada da rede. 640 é o padrão do modelo; 1280 e 2560 medem o efeito da
redução interna, que diminui o PPM que a rede de fato recebe.
"""
import argparse
import json
import os
from ultralytics import YOLO

GT = "data/labels_coco/annotations_pose_coco.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="yolo11m-pose.pt")
    ap.add_argument("--imgsz", type=int, nargs="+", default=[640, 1280, 2560])
    ap.add_argument("--conf", type=float, default=0.01, help="baixo de propósito: AP usa a curva inteira")
    args = ap.parse_args()
    model = YOLO(args.weights)
    images = json.load(open(GT))["images"]
    os.makedirs("outputs/predictions", exist_ok=True)
    for size in args.imgsz:
        dt = []
        for im in images:
            r = model.predict(f"data/images/{im['file_name']}", imgsz=size, conf=args.conf,
                              max_det=100, verbose=False)[0]
            if r.boxes is None:
                continue
            for box, s, k in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.keypoints.data.tolist()):
                x1, y1, x2, y2 = box
                dt.append(dict(image_id=im["id"], category_id=1, score=s, bbox=[x1, y1, x2 - x1, y2 - y1],
                               keypoints=[v for p in k for v in p]))
        out = f"outputs/predictions/predictions_pose_{size}.json"
        json.dump(dt, open(out, "w"))
        print(f"[OK] imgsz={size}: {len(dt)} poses -> {out}")


if __name__ == "__main__":
    main()
