"""Face: detecção (OpenCV Haar) e embeddings (ArcFace), com os parâmetros do DeepFace.

Haar: imagem inteira, scaleFactor=1.1, minNeighbors=10.
ArcFace (ONNX do DeepFace): BGR, 112x112 com padding, escala 0-1, sem alinhamento.
Embeddings são extraídos das caixas anotadas (isola o reconhecimento) e das caixas do Haar.
Requer opencv < 5 (o CascadeClassifier saiu do pacote principal na versão 5).
"""
import argparse
import json
import os
import cv2
import numpy as np
import onnxruntime as ort

GT = "data/labels_coco/annotations_face_coco.json"


def crop112(img, box):
    x, y, w, h = box
    c = img[max(0, int(y)):int(np.ceil(y + h)), max(0, int(x)):int(np.ceil(x + w))]
    f = min(112 / c.shape[0], 112 / c.shape[1])
    c = cv2.resize(c, (max(1, int(c.shape[1] * f)), max(1, int(c.shape[0] * f))))
    dy, dx = 112 - c.shape[0], 112 - c.shape[1]
    c = np.pad(c, ((dy // 2, dy - dy // 2), (dx // 2, dx - dx // 2), (0, 0)))
    return c.astype(np.float32) / 255


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=os.path.expanduser("~/.deepface/weights/arcface_weights.onnx"))
    args = ap.parse_args()
    net = ort.InferenceSession(args.weights, providers=["CPUExecutionProvider"])
    inp = net.get_inputs()[0].name
    haar = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    def embed(crops):
        if not crops:
            return np.zeros((0, 512), np.float32)
        e = np.concatenate([net.run(None, {inp: np.stack(crops[i:i + 32])})[0] for i in range(0, len(crops), 32)])
        return e / np.linalg.norm(e, axis=1, keepdims=True)

    gt = json.load(open(GT))
    dets, gt_crops, gt_ids, det_crops = [], [], [], []
    for im in gt["images"]:
        img = cv2.imread(f"data/images/{im['file_name']}")
        boxes, _, scores = haar.detectMultiScale3(img, 1.1, 10, outputRejectLevels=True)
        for b, s in zip(boxes, scores):
            b = [float(v) for v in b]
            dets.append(dict(id=len(dets), image_id=im["id"], bbox=b, score=float(np.ravel(s)[0])))
            det_crops.append(crop112(img, b))
        for a in gt["annotations"]:
            if a["image_id"] == im["id"]:
                gt_crops.append(crop112(img, a["bbox"])); gt_ids.append(a["id"])
    os.makedirs("outputs/predictions", exist_ok=True)
    json.dump(dets, open("outputs/predictions/predictions_face_haar.json", "w"))
    np.savez_compressed("outputs/predictions/face_embeddings_arcface.npz", gt_ids=np.array(gt_ids),
                        gt=embed(gt_crops), det=embed(det_crops))
    print(f"[OK] {len(dets)} detecções Haar, {len(gt_ids)} rostos anotados")


if __name__ == "__main__":
    main()
