"""Tempo de inferência e memória de GPU por tarefa, com as mesmas configurações das avaliações.

Uma tarefa por execução, para a memória de uma não contaminar a outra:
  python -m src.evaluation.benchmark_runtime --task scene   (det, seg, pose, par, face, ocr)
Mede do vetor da foto em RAM até a saída final (pré e pós-processamento incluídos; leitura do JPEG não).
12 fotos (6 distâncias x 24 e 70 mm), após 2 execuções de aquecimento. Grava outputs/metrics/runtime.csv.
"""
import argparse
import json
import os
import time
import numpy as np
import pandas as pd
import torch
from PIL import Image
from src.camera import parse_fname

H = os.path.expanduser("~/"); G = "data/labels_coco/annotations_"; OUT = "outputs/metrics/runtime.csv"


def build(a):
    """Devolve {configuração: função(nome, foto PIL) -> nº de itens processados}."""
    if a.task == "scene":
        from torchvision import transforms as T; from torchvision.models import resnet18
        ck = torch.load(a.places, map_location="cpu", weights_only=False)["state_dict"]; net = resnet18(num_classes=365); net.load_state_dict({k.replace("module.", ""): v for k, v in ck.items()}); net.eval().cuda()
        tf = T.Compose([T.Resize((256, 256)), T.CenterCrop(224), T.ToTensor(), T.Normalize([.485, .456, .406], [.229, .224, .225])])
        return {"224": lambda n, im: (net(tf(im)[None].cuda()).softmax(1).cpu(), 1)[1]}, net
    if a.task in ("det", "seg"):
        from torchvision.models import detection as D; from torchvision.transforms.functional import to_tensor; from src.inference.run_det_seg_inference import MIN
        from torchvision.models.detection.roi_heads import paste_masks_in_image
        net = (D.fasterrcnn_resnet50_fpn(weights="COCO_V1") if a.task == "det" else D.maskrcnn_resnet50_fpn(weights="COCO_V1")).eval().cuda(); sh = {}; net.transform.postprocess = lambda r, s, o: (sh.update(s=s[0]), r)[1]

        def f(size):
            def g(n, im):
                net.transform.min_size, net.transform.max_size = (MIN[size],), size; r = net([to_tensor(im).cuda()])[0]
                if a.task == "seg":
                    k = [i for i, l in enumerate(r["labels"].tolist()) if l in (1, 3, 4)]
                    if k: (paste_masks_in_image(r["masks"][k], r["boxes"][k], sh["s"]) >= .5).cpu()
                r["boxes"].cpu(); return 1
            return g
        return {str(s): f(s) for s in (500, 1333, 2560)}, net
    if a.task == "pose":
        from ultralytics import YOLO
        m = YOLO(a.yolo); f = lambda s: lambda n, im: (m.predict(np.asarray(im)[:, :, ::-1], imgsz=s, conf=.01, max_det=100, verbose=False)[0].keypoints.data.cpu(), 1)[1]
        return {str(s): f(s) for s in (640, 1280, 2560)}, m.model
    if a.task == "par":
        from torchvision import transforms as T; from src.inference.run_par_inference import network, pad
        net, clip = network(H + ".cache/promptpar/PromptPAR", H + ".cache/promptpar/PA100k_Checkpoint.pth"); tf = T.Compose([T.ToTensor(), T.Normalize([.5] * 3, [.5] * 3)]); d = json.load(open(G + "detection_coco.json")); i = {x["file_name"]: x["id"] for x in d["images"]}

        def f(n, im):
            X = [tf(pad(im.crop((x, y, x + w, y + h)))) for x, y, w, h in (q["bbox"] for q in d["annotations"] if q["image_id"] == i[n] and q["category_id"] == 1)]
            for b in torch.stack(X).split(4): net(b.cuda(), clip_model=clip)[0].sigmoid().cpu()
            return len(X)
        return {"224": f}, torch.nn.ModuleList([net, clip])
    if a.task == "ocr":
        import easyocr; from src.inference.run_ocr_inference import ALLOW
        rd = easyocr.Reader(["pt", "en"], gpu=True, model_storage_directory=a.easyocr, verbose=False); f = lambda c: lambda n, im: (rd.readtext(np.asarray(im)[:, :, ::-1], text_threshold=.5, mag_ratio=1.3, canvas_size=c, allowlist=ALLOW), 1)[1]
        return {str(c): f(c) for c in (1280, 2560)}, torch.nn.ModuleList([rd.detector, rd.recognizer])
    import cv2; import onnxruntime as ort; from src.inference.run_face_inference import crop112
    s = ort.InferenceSession(a.arcface, providers=["CPUExecutionProvider"]); k = s.get_inputs()[0].name; hc = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml"); d = json.load(open(G + "face_coco.json")); i = {x["file_name"]: x["id"] for x in d["images"]}

    def emb(n, im):
        im = np.asarray(im)[:, :, ::-1]; X = np.stack([crop112(im, q["bbox"]) for q in d["annotations"] if q["image_id"] == i[n]]); s.run(None, {k: X}); return len(X)
    return {"haar": lambda n, im: (hc.detectMultiScale3(np.ascontiguousarray(np.asarray(im)[:, :, ::-1]), 1.1, 10, outputRejectLevels=True), 1)[1], "arcface112": emb}, None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--task", required=True); ap.add_argument("--places", default=H + ".cache/places365/resnet18_places365.pth.tar"); ap.add_argument("--yolo", default="yolo11m-pose.pt")
    ap.add_argument("--easyocr", default=H + ".EasyOCR/model"); ap.add_argument("--arcface", default=H + ".deepface/weights/arcface_weights.onnx"); a = ap.parse_args()
    files = sorted(i["file_name"] for i in json.load(open(G + "detection_coco.json"))["images"] if parse_fname(i["file_name"])[1] in (24, 70)); run, net = build(a); R = []; gpu = a.task != "face"
    par = sum(p.numel() for p in net.parameters()) / 1e6 if net is not None else np.nan; ims = [Image.open("data/images/" + n).convert("RGB") for n in files]
    with torch.inference_mode():
        for c, f in run.items():
            for n, im in list(zip(files, ims))[:2]: f(n, im)
            if gpu: torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            t, N = [], 0
            for n, im in zip(files, ims):
                t0 = time.perf_counter(); N += f(n, im)
                if gpu: torch.cuda.synchronize()
                t.append((time.perf_counter() - t0) * 1e3)
            R.append(dict(task=a.task, config=c, device="GPU" if gpu else "CPU", images=len(t), items=N, ms_mean=np.mean(t), ms_std=np.std(t, ddof=1), ms_median=np.median(t), ms_per_item=np.sum(t) / N, vram_mb=torch.cuda.max_memory_allocated() / 2**20 if gpu else np.nan, params_m=par))
    R = pd.DataFrame(R)
    if os.path.exists(OUT): o = pd.read_csv(OUT); R = pd.concat([o[o.task != a.task], R])
    R.to_csv(OUT, index=False); print(R[R.task == a.task].round(1).to_string(index=False, header=False), flush=True)


if __name__ == "__main__":
    main()
