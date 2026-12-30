"""Atributos de pedestre (PA-100K) com PromptPAR (CLIP ViT-L/14), pesos oficiais, sem fine-tuning.

Entrada: recorte de cada pessoa pela caixa de referência da detecção, o que isola o reconhecimento da localização.
  python -m src.inference.run_par_inference --repo <OpenPAR/PromptPAR> --weights <PA100k_Checkpoint.pth>
"""
import argparse
import json
import os
import sys
import types
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms as T
from src.camera import geometry

ATTR = ["female", "age_over_60", "age_18_60", "age_under_18", "front", "side", "back", "hat", "glasses", "handbag", "shoulder_bag", "backpack", "hold_front",
        "short_sleeve", "long_sleeve", "upper_stride", "upper_logo", "upper_plaid", "upper_splice", "lower_stripe", "lower_pattern", "long_coat", "trousers", "shorts", "skirt_dress", "boots"]


def network(repo, weights):
    """O repositório lê sys.argv na importação e carrega um ViT que o checkpoint substitui: ambos são contornados aqui."""
    sys.argv = ["x", "PA100k", "--use_textprompt", "--use_div", "--use_vismask", "--use_GL", "--use_mm_former"]; sys.path.insert(0, repo)
    import packaging.version; sys.modules.setdefault("pkg_resources", types.SimpleNamespace(packaging=packaging))  # removido do setuptools atual
    import models.vit as V
    V.ViT.load_param = lambda self, path: None
    from clip.model import build_model
    from dataset.preprocess.pa100k_pad import attr_words
    from models.base_block import TransformerClassifier
    ck = torch.load(weights, map_location="cpu", weights_only=True); clip = build_model(ck["ViT_model"]); net = TransformerClassifier(clip, len(attr_words), attr_words)
    r = net.load_state_dict({k.replace("vis_embed.", "visual_embed."): v for k, v in ck["model_state_dict"].items()}, strict=False)
    net.visual_embed = torch.nn.Identity()  # sem uso no treino: comentada no codigo de 2023 e com pesos ainda iguais aos da inicializacao
    print("faltando:", r.missing_keys, "| sobrando:", r.unexpected_keys[:8], len(r.unexpected_keys)); assert not r.missing_keys
    return net.eval().cuda(), clip.eval().cuda()


def pad(im, s=224):
    """Mesma entrada do treino (Pad_datasets do PromptPAR): proporção mantida, lado maior = s, bordas pretas centradas."""
    k = s / max(im.size); im = im.resize((max(1, round(im.width * k)), max(1, round(im.height * k))), Image.BILINEAR)
    q = Image.new("RGB", (s, s)); q.paste(im, ((s - im.width) // 2, (s - im.height) // 2)); return q


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--repo", required=True); ap.add_argument("--weights", required=True); a = ap.parse_args()
    det = {x["id"]: x for x in json.load(open("data/labels_coco/annotations_detection_coco.json"))["annotations"]}; ppl = pd.read_csv("data/preannotations/pessoas.csv")
    net, clip = network(a.repo, a.weights); tf = T.Compose([T.ToTensor(), T.Normalize([.5] * 3, [.5] * 3)]); rows = []
    for n, g in ppl.groupby("arquivo"):
        img = Image.open("data/images/" + n).convert("RGB"); X = []
        for k in g.ann_id_deteccao:
            x, y, w, h = det[k]["bbox"]; X.append(tf(pad(img.crop((x, y, x + w, y + h)))))
        with torch.inference_mode(): P = torch.cat([torch.sigmoid(net(b.cuda(), clip_model=clip)[0]).cpu() for b in torch.stack(X).split(4)]).numpy()
        rows += [dict(filename=n, ann_id=k, person=p, box_h_px=det[k]["bbox"][3], **geometry(n), **dict(zip(ATTR, q.round(4)))) for k, p, q in zip(g.ann_id_deteccao, g.pessoa, P)]
    pd.DataFrame(rows).to_csv("outputs/predictions/predictions_par.csv", index=False); print("[OK]", len(rows), "pessoas")


if __name__ == "__main__":
    main()
