#!/usr/bin/env bash
# Downloads the pretrained weights that the libraries do not fetch by themselves, and checks their SHA-256.
# torchvision (Faster/Mask R-CNN), Ultralytics (YOLO11m-pose), and EasyOCR download theirs on first use.
set -euo pipefail

check() { echo "$1  $2" | sha256sum --check --quiet - && echo "[OK] $2"; }
fetch() { mkdir -p "$(dirname "$2")"; [ -f "$2" ] || curl -fL --retry 3 -o "$2" "$1"; }

P="$HOME/.cache/places365"
fetch http://places2.csail.mit.edu/models_places365/resnet18_places365.pth.tar "$P/resnet18_places365.pth.tar"
fetch https://raw.githubusercontent.com/csailvision/places365/master/categories_places365.txt "$P/categories_places365.txt"
check 2f4759217d470da2b803f8f66cd4488a066406b555a5fb95ee9a4663f9f05588 "$P/resnet18_places365.pth.tar"

A="$HOME/.deepface/weights/arcface_weights.onnx"
fetch https://github.com/serengil/deepface_models/releases/download/v1.0/arcface_weights.onnx "$A"
check a897e00dcf6f15e99f7218f8ed081550ebd38c7115c434772faa7c488eb6ad40 "$A"

R="$HOME/.cache/promptpar"; mkdir -p "$R"
if [ ! -e "$R/PromptPAR" ]; then
  git clone --quiet https://github.com/Event-AHU/OpenPAR.git "$R/OpenPAR"
  git -C "$R/OpenPAR" checkout --quiet 34c775f
  ln -s OpenPAR/PromptPAR "$R/PromptPAR"
fi
W="$R/PA100k_Checkpoint.pth"
if [ -f "$W" ]; then check 2876b2024709f388e304ba53edc4cb5ec75ecc28d7e4bed0d7ced3d0809dbb48 "$W"
else echo "[ACTION] Download PA100k_Checkpoint.pth (1.2 GB) from the Google Drive folder in $R/PromptPAR/README.md to $W, then run this script again."; fi
