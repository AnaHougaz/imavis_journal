import json, os, glob
from PIL import Image

YOLO_TO_COCO = {0: 1, 1: 3, 2: 4}  # person, car, motorcycle

def yolo_to_coco(img_dir, label_dir, output_json):
    images = []
    annotations = []
    ann_id = 1
    for fname in sorted(os.listdir(label_dir)):
        if not fname.endswith(".txt"):
            continue
        base = os.path.splitext(fname)[0]
        candidates = glob.glob(os.path.join(img_dir, base + ".*"))
        if not candidates:
            print(f"[AVISO] Sem imagem para {fname}, pulando.")
            continue
        img_path = candidates[0]
        img_name = os.path.basename(img_path)

        w, h = Image.open(img_path).size
        img_id = len(images) + 1
        images.append({"id": img_id, "file_name": img_name, "width": w, "height": h})

        with open(os.path.join(label_dir, fname)) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                cls, xc, yc, bw, bh = map(float, parts)
                x_min = (xc - bw / 2) * w
                y_min = (yc - bh / 2) * h
                box_w = bw * w
                box_h = bh * h
                annotations.append({
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": YOLO_TO_COCO[int(cls)],
                    "bbox": [x_min, y_min, box_w, box_h],
                    "area": box_w * box_h,
                    "iscrowd": 0,
                })
                ann_id += 1

    coco = {
        "images": images,
        "annotations": annotations,
        "categories": [
            {"id": 1, "name": "person"},
            {"id": 3, "name": "car"},
            {"id": 4, "name": "motorcycle"},
        ],
    }
    with open(output_json, "w") as f:
        json.dump(coco, f, indent=2)
    print(f"COCO salvo em {output_json} — {len(images)} imagens, {len(annotations)} anotações.")

if __name__ == "__main__":
    yolo_to_coco("data/images", "data/labels_yolo", "data/annotations_coco.json")