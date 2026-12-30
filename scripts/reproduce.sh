#!/usr/bin/env bash
# Runs inference, evaluation, and figures. Usage: scripts/reproduce.sh [scene|detseg|pose|par|face|ocr|figures|fov|robustness|runtime|all]
# Requires the photographs in data/images/ (see data/README.md) and scripts/download_weights.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python}"; W="$HOME/.cache/promptpar"
run() { echo "== $*"; "$PY" -m "$@"; }
[ "$(ls data/images/*.JPG 2>/dev/null | wc -l)" -eq 36 ] || { echo "The 36 photographs are not in data/images/. See data/README.md."; exit 1; }

scene()  { run src.inference.run_scene_inference; run src.evaluation.evaluate_scene; run src.visualization.plots_scene; }
detseg() { run src.inference.run_det_seg_inference; run src.evaluation.evaluate_det_seg; run src.evaluation.false_positive_types; run src.visualization.plots_det_seg; }
pose()   { run src.inference.run_pose_inference; run src.evaluation.evaluate_pose; run src.visualization.plots_pose; }
par()    { run src.inference.run_par_inference --repo "$W/PromptPAR" --weights "$W/PA100k_Checkpoint.pth"; run src.evaluation.evaluate_par; run src.visualization.plots_par; }
face()   { run src.inference.run_face_inference; run src.evaluation.evaluate_face; run src.visualization.plots_face; }
ocr()    { run src.inference.run_ocr_inference; run src.evaluation.evaluate_ocr; run src.visualization.plots_ocr; }
figures() { run src.visualization.plots_dataset; run src.visualization.plot_camera_model; run src.visualization.plots_qualitative; run src.visualization.plot_overview; }
fov()    { run src.evaluation.evaluate_fov; run src.visualization.plots_fov outputs/figures; run src.visualization.plot_graphical_abstract outputs/figures; }
robustness() {  # extra weights: see docs/tasks/robustness.md (R="$HOME/.cache/robustness")
  R="${R:-$HOME/.cache/robustness}"; run src.evaluation.evaluate_uncertainty
  for t in arch tiles resample context; do run src.inference.run_robustness_inference "$t" --weights "$R"; done
  run src.evaluation.evaluate_robustness; run src.inference.run_ocr_resampled
  run src.evaluation.evaluate_face_aligned --scrfd "$R/scrfd.onnx" --arcface "$HOME/.deepface/weights/arcface_weights.onnx" --w600k "$R/w600k.onnx"
  run src.visualization.plots_robustness outputs/figures
}
runtime() { for t in scene det seg pose par face ocr; do run src.evaluation.benchmark_runtime --task "$t"; done; }

case "${1:-all}" in
  scene|detseg|pose|par|face|ocr|figures|fov|robustness|runtime) "$1" ;;
  all) scene; detseg; pose; par; face; ocr; figures; fov; run scripts.verify_results ;;
  *) echo "Unknown stage: $1"; exit 1 ;;
esac
