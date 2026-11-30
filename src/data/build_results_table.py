"""Gera tabelas markdown dos resultados e injeta no README entre marcadores."""
import os
import pandas as pd

CONFIGS = [
    {
        "key": "bbox_ms800",
        "csv": "outputs/metrics/coco_summary_bbox_ms800.csv",
        "label": "Detecção @800",
        "subtitle": "Faster R-CNN, min_size=800, detections_per_img=100 (baseline COCO)",
    },
    {
        "key": "bbox_ms320",
        "csv": "outputs/metrics/coco_summary_bbox_ms320.csv",
        "label": "Detecção @320",
        "subtitle": "Faster R-CNN, min_size=320, detections_per_img=20 (reduzido por VRAM)",
    },
    {
        "key": "segm_ms320",
        "csv": "outputs/metrics/coco_summary_segm.csv",
        "label": "Segmentação @320",
        "subtitle": "Mask R-CNN, min_size=320, detections_per_img=20 (reduzido por VRAM)",
    },
]

CLASSES = ["ALL", "person", "car", "motorcycle"]

# (nome no CSV, rótulo na tabela)
METRICS_SHORT = [
    ("AP@.50|all",              "AP@0.5"),
    ("AP@[.50:.95]|all",        "AP@[.50:.95]"),
    ("AP@.75|all",              "AP@0.75"),
    ("AR@[.50:.95]|all|md1",    "AR@1"),
    ("AR@[.50:.95]|all|md10",   "AR@10"),
    ("AR@[.50:.95]|all|md100",  "AR@100"),
    ("AP@[.50:.95]|small",      "AP small"),
    ("AP@[.50:.95]|medium",     "AP medium"),
    ("AP@[.50:.95]|large",      "AP large"),
]


def fmt(v, decimals=3):
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return "—"
    try:
        f = float(v)
    except (TypeError, ValueError):
        return "—"
    if f < 0:
        return "—"
    return f"{f:.{decimals}f}"


def load_all():
    out = {}
    for cfg in CONFIGS:
        if not os.path.exists(cfg["csv"]):
            print(f"[AVISO] {cfg['csv']} não encontrado — pulando {cfg['key']}")
            continue
        out[cfg["key"]] = pd.read_csv(cfg["csv"]).set_index("class")
    return out


def build_main_table(data):
    lines = ["### Comparação principal — AP@0.5 / AP@[.50:.95]\n"]
    lines.append("| Classe | Detecção @800 | Detecção @320 | Segmentação @320 |")
    lines.append("|:---|:---:|:---:|:---:|")
    for cls in CLASSES:
        cells = [f"**{cls}**"]
        for cfg in CONFIGS:
            key = cfg["key"]
            if key not in data or cls not in data[key].index:
                cells.append("—")
                continue
            row = data[key].loc[cls]
            ap50 = fmt(row.get("AP@.50|all"))
            ap   = fmt(row.get("AP@[.50:.95]|all"))
            cells.append(f"{ap50} / {ap}")
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("*Cada célula: `AP@0.5 / AP@[.50:.95]`. "
                 "`—` indica métrica indefinida (sem amostras naquela faixa).*\n")
    return "\n".join(lines)


def build_best_per_class(data):
    lines = ["### Melhor configuração por classe (AP@0.5)\n"]
    lines.append("| Classe | Melhor config | AP@0.5 | AP@[.50:.95] |")
    lines.append("|:---|:---|:---:|:---:|")
    for cls in CLASSES:
        best_key, best_val = None, -1.0
        for cfg in CONFIGS:
            key = cfg["key"]
            if key not in data or cls not in data[key].index:
                continue
            val = data[key].loc[cls].get("AP@.50|all", -1)
            if pd.notna(val) and val > best_val:
                best_val = val
                best_key = key
        if best_key is None:
            lines.append(f"| **{cls}** | — | — | — |")
            continue
        row = data[best_key].loc[cls]
        label = next(c["label"] for c in CONFIGS if c["key"] == best_key)
        lines.append(f"| **{cls}** | {label} | "
                     f"{fmt(best_val)} | {fmt(row.get('AP@[.50:.95]|all'))} |")
    lines.append("")
    return "\n".join(lines)


def build_detail_table(data, cfg):
    key = cfg["key"]
    if key not in data:
        return ""
    df = data[key]
    lines = [f"### {cfg['label']} — métricas completas\n",
             f"*{cfg['subtitle']}*\n"]
    headers = ["Classe"] + [m[1] for m in METRICS_SHORT]
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("|" + "|".join([":---"] + [":---:"] * len(METRICS_SHORT)) + "|")
    for cls in CLASSES:
        if cls not in df.index:
            continue
        row = df.loc[cls]
        cells = [f"**{cls}**"]
        for col, _ in METRICS_SHORT:
            cells.append(fmt(row.get(col)))
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    return "\n".join(lines)


def inject_into_readme(block, readme="README.md",
                       start="<!-- RESULTS_START -->",
                       end="<!-- RESULTS_END -->"):
    if not os.path.exists(readme):
        print(f"[AVISO] {readme} não existe — salvando em RESULTS.md")
        with open("RESULTS.md", "w") as f:
            f.write(block)
        return
    with open(readme) as f:
        content = f.read()
    if start not in content or end not in content:
        print(f"[AVISO] marcadores ausentes em {readme}.")
        print(f"Adicione `{start}` e `{end}` no README onde a tabela deve entrar.")
        print("\n--- BLOCO GERADO (copie manualmente) ---\n")
        print(block)
        print("\n--- FIM ---")
        return
    pre, _, rest = content.partition(start)
    _, _, post = rest.partition(end)
    with open(readme, "w") as f:
        f.write(pre + start + "\n\n" + block + "\n" + end + post)
    print(f"[OK] README atualizado entre {start} e {end}")


def main():
    data = load_all()
    if not data:
        print("[ERRO] Nenhum CSV encontrado. Rode os evaluate antes.")
        return
    blocks = [build_main_table(data), build_best_per_class(data)]
    for cfg in CONFIGS:
        b = build_detail_table(data, cfg)
        if b:
            blocks.append(b)
    inject_into_readme("\n".join(blocks))


if __name__ == "__main__":
    main()