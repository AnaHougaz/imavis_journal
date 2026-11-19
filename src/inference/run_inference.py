import os, json, torch
from PIL import Image
from torchvision import transforms
from src.models.detector import load_detector

def run_inference(image_dir, output_dir, device="cuda"):
    model = load_detector(device)
    preprocess = transforms.Compose([transforms.ToTensor()])

    results = {}
    for fname in sorted(os.listdir(image_dir)):
        if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        img = Image.open(os.path.join(image_dir, fname)).convert("RGB")
        tensor = preprocess(img).unsqueeze(0).to(device)  # [1, C, H, W]

        with torch.no_grad():
            preds = model(tensor)[0]   # dicionário com boxes, labels, scores

        # Mover para CPU e converter para listas
        results[fname] = {
            "boxes": preds["boxes"].cpu().tolist(),
            "labels": preds["labels"].cpu().tolist(),
            "scores": preds["scores"].cpu().tolist()
        }

    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "predictions.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"Predições salvas em {output_dir}/predictions.json")

if __name__ == "__main__":
    run_inference("data/images", "outputs/predictions")