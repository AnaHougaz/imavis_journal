"""Checks the main numbers of the paper against the CSV files in outputs/metrics/. The photographs are not required.

  python -m scripts.verify_results
"""
import sys
from pathlib import Path
import pandas as pd

M = Path(__file__).resolve().parents[1] / "outputs" / "metrics"


def values():
    """Yields (description, value in the repository, value in the paper, decimals)."""
    t = pd.read_csv(M / "det_seg_ppm_thresholds.csv").query("cls == 'all' and density == 'ppm'").set_index(["task", "size"]).ppm90
    for k, n, v in ((("det", 500), "Detection, input 483", 735), (("det", 1333), "Detection, input 1207", 272), (("det", 2560), "Detection, input 2560", 204), (("seg", 1333), "Segmentation, input 1207", 253)):
        yield f"{n}: PPM for 90% recall", t[k], v, 0
    p = pd.read_csv(M / "pose_ppm_thresholds.csv").query("density == 'ppm'").set_index("imgsz").ppm90
    yield "Pose, input 1280: PPM for 90% recall", p[1280], 289, 0
    o = pd.read_csv(M / "ocr_ppm_thresholds.csv", dtype={"mode": str}).set_index(["mode", "metric"]).ppm90
    yield "OCR, input 2560: PPM for 90% of the words", o["2560", "hit"], 302, 0
    f = pd.read_csv(M / "face_by_ppm.csv").set_index("ppm_bin")
    yield "Face, >500 PPM: rank-1 (%)", f.rank1[">500"] * 100, 66.7, 1
    a = pd.read_csv(M / "par_by_ppm.csv").set_index("ppm_bin").mA * 100
    yield "Attributes, <50 PPM: mA (%)", a["<50"], 55.2, 1
    yield "Attributes, 200-300 PPM: mA (%)", a["200-300"], 71.4, 1
    yield "Attributes, >500 PPM: mA (%)", a[">500"], 77.6, 1
    s = pd.read_csv(M / "scene_resampling.csv").query("target_ppm == 20")
    yield "Scene, resampled to 20 PPM: broad Top-1 (%)", s.top1_ok.mean() * 100, 58.3, 1

    q = pd.read_csv(M / "threshold_uncertainty.csv").set_index(["task", "input"])
    for k, lo, hi in ((("det", 1207), 212, 382), (("seg", 1207), 211, 324), (("pose", 1280), 242, 369), (("ocr", 2560), 250, 324)):
        yield f"{k[0]}, input {k[1]}: lower limit of the 95% CI", q.ppm90_lo[k], lo, 0
        yield f"{k[0]}, input {k[1]}: upper limit of the 95% CI", q.ppm90_hi[k], hi, 0
    g = pd.read_csv(M / "face_aligned.csv").set_index(["model", "input", "ppm_bin"])
    yield "Face with aligned faces and second model, >500 PPM: rank-1 (%)", g.rank1[("ArcFace R50 (WebFace600K)", "aligned", ">500")] * 100, 96.7, 1


def main():
    bad = 0
    for name, got, paper, d in values():
        ok = round(got, d) == paper; bad += not ok
        print(f"[{'OK' if ok else 'DIFF'}] {name}: {got:.{d}f} (paper: {paper})")
    return bad


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
