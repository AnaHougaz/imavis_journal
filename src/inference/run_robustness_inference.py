"""Inferências da análise de robustez, sem fine-tuning.

arch:      outras arquiteturas nas fotos inteiras (YOLO11m, RT-DETR-l, YOLO11m-seg, Keypoint R-CNN).
tiles:     Faster R-CNN em blocos na densidade nativa, somados à foto inteira.
resample:  fotos com PPM >= 300 reduzidas a PPM menores e centralizadas em um fundo do tamanho da foto original (cinza ou a própria foto muito borrada). Conteúdo e
           enquadramento dos alvos não mudam; só a densidade. O fundo mantém a mesma redução até a entrada da rede.
context:   fotos com PPM < 300 em que só o entorno do grupo é substituído (cinza ou versão muito borrada da própria foto). Os pixels dos
           alvos, o PPM e a entrada da rede não mudam; muda apenas o que aparece ao redor.
"""
import argparse
import json
import os
import cv2
import numpy as np
import pycocotools.mask as mu
import torch
from torchvision.models import detection as tv
from torchvision.ops import batched_nms
from src.camera import geometry

GT, OUT = "data/labels_coco/annotations_detection_coco.json", "outputs/predictions/robustness_"
YOLO_CLS, TARGET = {0: 1, 2: 3, 3: 4}, {1, 3, 4}
W, H, SOURCE_PPM, TARGETS = 4928, 3264, 300, (40, 60, 80, 100, 125, 150, 185, 200, 250, 300)
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def box(b): return [b[0], b[1], b[2] - b[0], b[3] - b[1]]


def yolo(path, size, weights):
    from ultralytics import RTDETR, YOLO
    net = (RTDETR if "rtdetr" in path else YOLO)(os.path.join(weights, path)); pose, seg = "pose" in path, "seg" in path

    def run(img):
        r = net.predict(img, imgsz=size, conf=.01 if pose else .05, max_det=100, verbose=False)[0]; out = []
        for i, (b, s, c) in enumerate(zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.int().tolist())):
            if c not in YOLO_CLS: continue
            d = dict(category_id=YOLO_CLS[c], score=s, bbox=box(b))
            if pose: d["keypoints"] = r.keypoints.data[i].flatten().tolist()
            if seg:
                g = size / W; q = r.masks.xy[i] * g; h = round(H * g)
                if len(q) < 3: continue
                d["segmentation"] = mu.merge(mu.frPyObjects([q.flatten().tolist()], h, size)); d["segmentation"]["counts"] = d["segmentation"]["counts"].decode()
            out.append(d)
        return out
    return run


def rcnn(kind, lo=800, hi=1333):
    net = {"det": tv.fasterrcnn_resnet50_fpn, "seg": tv.maskrcnn_resnet50_fpn, "pose": tv.keypointrcnn_resnet50_fpn}[kind](weights="DEFAULT").eval().to(DEV)
    net.transform.min_size, net.transform.max_size = (lo,), hi; shape = {}
    if kind == "seg": net.transform.postprocess = lambda r, s, o: (shape.update(s=s[0]), r)[1]

    def run(img):
        x = torch.from_numpy(img[..., ::-1].copy()).to(DEV).permute(2, 0, 1).float() / 255
        with torch.inference_mode(): r = net([x])[0]
        k = img.shape[1] / shape["s"][1] if kind == "seg" else 1; keep = [i for i, c in enumerate(r["labels"].tolist()) if c in TARGET]; out = []
        m = (tv.roi_heads.paste_masks_in_image(r["masks"][keep], r["boxes"][keep], shape["s"]) >= .5)[:, 0].cpu().numpy().astype(np.uint8) if kind == "seg" and keep else None
        for j, i in enumerate(keep):
            d = dict(category_id=int(r["labels"][i]), score=float(r["scores"][i]), bbox=box([v * k for v in r["boxes"][i].tolist()]))
            if kind == "pose": d["keypoints"] = r["keypoints"][i].flatten().tolist()
            if kind == "seg": d["segmentation"] = mu.encode(np.asfortranarray(m[j])); d["segmentation"]["counts"] = d["segmentation"]["counts"].decode()
            out.append(d)
        return out
    return run


def tiled(tw=1280, th=848, nx=5, ny=5):
    """Blocos em escala 1:1 com sobreposição. Caixas cortadas por uma borda interna do bloco são descartadas."""
    full, tile = rcnn("det"), rcnn("det", th, tw)

    def run(img):
        P = full(img)
        for y in np.linspace(0, H - th, ny).astype(int):
            for x in np.linspace(0, W - tw, nx).astype(int):
                for d in tile(img[y:y + th, x:x + tw]):
                    a, b, w, h = d["bbox"]
                    if (a < 2 and x > 0) or (b < 2 and y > 0) or (a + w > tw - 2 and x < W - tw) or (b + h > th - 2 and y < H - th): continue
                    P.append({**d, "bbox": [a + float(x), b + float(y), w, h]})
        if not P: return P
        b = torch.tensor([[p["bbox"][0], p["bbox"][1], p["bbox"][0] + p["bbox"][2], p["bbox"][1] + p["bbox"][3]] for p in P])
        return [P[i] for i in batched_nms(b, torch.tensor([p["score"] for p in P]), torch.tensor([p["category_id"] for p in P]), .5).tolist()]
    return run


def blurred(img): return cv2.resize(cv2.resize(img, (31, 20), interpolation=cv2.INTER_AREA), (W, H), interpolation=cv2.INTER_CUBIC)


def resampled(img, ppm, target, fill="gray"):
    """Foto reduzida (média por área) e centralizada no fundo. Devolve imagem, escala e deslocamento."""
    s = target / ppm; w, h = round(W * s), round(H * s); c = np.full((H, W, 3), 114, np.uint8) if fill == "gray" else blurred(img); x, y = (W - w) // 2, (H - h) // 2
    c[y:y + h, x:x + w] = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA); return c, s, x, y


def surround(img, boxes, ppm, fill, half=(6, 4)):
    """Mantém uma janela de até 12 x 8 m centrada no grupo e substitui o restante da foto."""
    b = np.array(boxes); cx, cy = (b[:, 0].min() + (b[:, 0] + b[:, 2]).max()) / 2, (b[:, 1] + b[:, 3] / 2).mean()
    x, y = [[int(np.clip(c + s * m * ppm, 0, L)) for s in (-1, 1)] for c, m, L in ((cx, half[0], W), (cy, half[1], H))]
    c = np.full_like(img, 114) if fill == "gray" else blurred(img)
    c[y[0]:y[1], x[0]:x[1]] = img[y[0]:y[1], x[0]:x[1]]; return c


ARCH = {"det_yolo11m_1280": ("yolo11m.pt", 1280), "det_yolo11m_2560": ("yolo11m.pt", 2560), "det_rtdetr_1280": ("rtdetr-l.pt", 1280), "seg_yolo11m_1280": ("yolo11m-seg.pt", 1280),
        "seg_yolo11m_2560": ("yolo11m-seg.pt", 2560), "pose_krcnn_1207": None}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("stage", choices=["arch", "tiles", "resample", "context"]); ap.add_argument("--weights", default="."); ap.add_argument("--only", nargs="+"); a = ap.parse_args()
    ims = json.load(open(GT))["images"]; load = lambda n: cv2.imread(f"data/images/{n}")
    if a.stage in ("arch", "tiles"):
        for name in (a.only or ARCH) if a.stage == "arch" else ["det_tiles"]:
            net = tiled() if a.stage == "tiles" else yolo(*ARCH[name], a.weights) if ARCH[name] else rcnn("pose"); P = {}
            for i in ims: P[i["file_name"]] = net(load(i["file_name"])); torch.cuda.empty_cache()
            json.dump(P, open(f"{OUT}{name}.json", "w")); print("[OK]", name, sum(map(len, P.values())), flush=True)
        return
    if a.stage == "context":
        g = json.load(open(GT)); people = {i["file_name"]: [q["bbox"] for q in g["annotations"] if q["image_id"] == i["id"]] for i in ims}
        for name in a.only or ("det", "seg", "pose"):
            net = yolo("yolo11m-pose.pt", 1280, a.weights) if name == "pose" else rcnn(name)
            P = [dict(filename=n, fill=f, pred=net(load(n) if f == "original" else surround(load(n), b, geometry(n)["ppm"], f))) for n, b in people.items() if geometry(n)["ppm"] < SOURCE_PPM for f in ("original", "gray", "blur")]
            json.dump(P, open(f"{OUT}context_{name}.json", "w")); print("[OK] context", name, len(P), flush=True)
        return
    ims = [i["file_name"] for i in ims if geometry(i["file_name"])["ppm"] >= SOURCE_PPM]; print(ims)
    for name in a.only or ("det", "seg", "pose"):
        net = yolo("yolo11m-pose.pt", 1280, a.weights) if name == "pose" else rcnn(name); P = []
        for n in ims:
            img, ppm = load(n), geometry(n)["ppm"]
            for t, f in [(t, f) for t in TARGETS for f in ("gray", "blur")]:
                c, s, x, y = resampled(img, ppm, t, f); P.append(dict(filename=n, target=t, fill=f, scale=s, dx=x, dy=y, pred=net(c)))
        json.dump(P, open(f"{OUT}resampled_{name}.json", "w")); print("[OK]", name, len(P), flush=True)


if __name__ == "__main__":
    main()
