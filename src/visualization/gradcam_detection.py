"""Grad-CAM da classe person no Faster R-CNN R50-FPN (entrada 1333), somado nos níveis P2-P5 da FPN.

Alvo: soma das 10 maiores probabilidades de person entre as propostas. Também mede a fração da ativação dentro
das caixas de referência, comparada com a fração da área que elas ocupam (ganho = 1 equivale a mapa sem foco).
"""
import json
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights, fasterrcnn_resnet50_fpn
from torchvision.transforms.functional import to_tensor
from src.camera import geometry
from src.visualization.plots_qualitative import FILES, load
from src.visualization.plots_det_seg import show
from src.visualization.style_pf import C, plt, save

GT = json.load(open("data/labels_coco/annotations_detection_coco.json")); ID = {i["file_name"]: i["id"] for i in GT["images"]}


def cam(net, img, dev):
    x, _ = net.transform([to_tensor(img).to(dev)]); f = net.backbone(x.tensors)
    f = {k: v.detach().requires_grad_() for k, v in f.items()}
    with torch.no_grad(): props, _ = net.rpn(x, f)
    s = net.roi_heads.box_predictor(net.roi_heads.box_head(net.roi_heads.box_roi_pool(f, props, x.image_sizes)))[0].softmax(1)[:, 1]
    g = torch.autograd.grad(s.topk(10).values.sum(), list(f.values()), allow_unused=True); h, w = x.image_sizes[0]; H, W = x.tensors.shape[-2:]; m = 0
    for a, d in zip(f.values(), g):
        if d is not None: m = m + F.interpolate(F.relu((d.mean((2, 3), keepdim=True) * a).sum(1, keepdim=True)), (H, W), mode="bilinear", align_corners=False)
    m = m[0, 0, :h, :w].detach().cpu().numpy(); return m / m.max()


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"; net = fasterrcnn_resnet50_fpn(weights=FasterRCNN_ResNet50_FPN_Weights.COCO_V1).eval().to(dev); R, keep = [], {}
    for n in ID:
        img = load(n); m = cam(net, img, dev); k = m.shape[1] / img.shape[1]; u = np.zeros(m.shape, bool)
        for a in GT["annotations"]:
            if a["image_id"] == ID[n] and a["category_id"] == 1: x, y, w, h = [v * k for v in a["bbox"]]; u[int(y):int(np.ceil(y + h)), int(x):int(np.ceil(x + w))] = True
        R.append(dict(filename=n, ppm=geometry(n)["ppm"], cam_inside=m[u].sum() / m.sum(), area=u.mean()))
        if n in (FILES[(60, 18)], FILES[(60, 140)]): keep[n] = m
    R = pd.DataFrame(R); R["gain"] = R.cam_inside / R.area; R.to_csv("outputs/metrics/gradcam_focus.csv", index=False)
    print(R.sort_values("ppm").round(3).to_string()); print("rho", R.ppm.corr(R.cam_inside, method="spearman"), R.ppm.corr(R.gain, method="spearman"))
    fig, ax = plt.subplots(2, 2, figsize=(11, 7.6))
    for j, f in enumerate((18, 140)):
        n = FILES[(60, f)]; img = load(n); q = R.set_index("filename").loc[n]
        for i in (0, 1):
            show(ax[i, j], img, (0, 0, 4928, 3264))
        ax[1, j].imshow(keep[n], extent=(0, 4928, 3264, 0), cmap="jet", alpha=.5, vmin=0, vmax=1, aspect="auto"); ax[1, j].set(xlim=(0, 4928), ylim=(3264, 0))
        for a in GT["annotations"]:
            if a["image_id"] == ID[n] and a["category_id"] == 1: ax[0, j].add_patch(plt.Rectangle(a["bbox"][:2], *a["bbox"][2:], fill=False, ec=C[4], lw=1.2))
        ax[0, j].set_title(f"f = {f} mm, {q.ppm:.0f} PPM"); ax[1, j].set_title(f"{q.cam_inside * 100:.0f}% of the activation inside person boxes")
    ax[0, 0].set_ylabel("Image and reference boxes"); ax[1, 0].set_ylabel("Grad-CAM (person)"); save(fig, "outputs/figures/det_seg/gradcam_detection")


if __name__ == "__main__":
    main()
