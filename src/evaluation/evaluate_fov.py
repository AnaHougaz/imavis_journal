"""Desempenho das sete tarefas por faixa de campo de visão (FOV horizontal, em metros).

visible: acertos / alvos presentes na foto. scene: acertos / todos os alvos da cena (quem saiu do quadro conta como perdido).
Usa apenas os CSV já calculados; não precisa das fotografias.
"""
import pandas as pd

M = "outputs/metrics/"
BINS = [0, 8, 15, 25, 35, 50, 75, 100, 200]
LABELS = ["<8", "8–15", "15–25", "25–35", "35–50", "50–75", "75–100", ">100"]
WIDTH = 4928
MAIN = ["female", "hat", "glasses", "upper_logo", "upper_plaid", "long_coat"]


def per_image():
    """Uma linha por tarefa e foto: hits, visible e scene (denominadores)."""
    out = []

    def add(task, d): out.append(d.assign(task=task)[["task", "filename", "fov", "hits", "visible", "scene"]])
    s = pd.read_csv(M + "per_image_scene_metrics.csv").query("kind == 'full'")
    add("Scene classification", s.assign(fov=s.fov_w_m, hits=(s.rank_broad == 1).astype(int), visible=1, scene=1))
    ds = pd.read_csv(M + "per_image_det_seg_metrics.csv").query("size == 1333")
    for k, n in (("det", "Object detection"), ("seg", "Instance segmentation")):
        add(n, ds[ds.task == k].groupby("filename", as_index=False).agg(fov=("fov_w_m", "first"), hits=("tp", "sum"), visible=("n_gt", "sum")).assign(scene=14))
    p = pd.read_csv(M + "per_image_pose_metrics.csv").query("imgsz == 1280")
    add("Pose estimation", p.assign(fov=p.fov_w_m, hits=p.tp, visible=p.gt_count, scene=10))
    a = pd.read_csv(M + "per_person_par.csv"); a = a[a.attr.isin(MAIN)]; pos = a[a.y == 1]
    # atributos presentes por participante; o chapéu de P03 varia e só conta nas fotos em que foi observado
    fixed = pos[~((pos.person == "P03") & (pos.attr == "hat"))].drop_duplicates(["person", "attr"]).shape[0]
    g = pos.groupby("filename").agg(hits=("ok", "sum"), visible=("ok", "size"), p3=("attr", "size"))
    g["scene"] = fixed + pos[(pos.person == "P03") & (pos.attr == "hat")].groupby("filename").size().reindex(g.index, fill_value=0)
    g["fov"] = WIDTH / a.groupby("filename").ppm.first(); add("Fine-grained recognition", g.reset_index())
    f = pd.read_csv(M + "per_face_metrics.csv")
    add("Face recognition", f.assign(h=f["rank"] == 1).groupby("filename", as_index=False).agg(fov=("fov_w_m", "first"), hits=("h", "sum"), visible=("h", "size")).assign(scene=10))
    o = pd.read_csv(M + "per_word_ocr_metrics.csv"); o = o[o["mode"].astype(str) == "2560"]
    add("Text recognition", o.groupby("filename", as_index=False).agg(fov=("fov_w_m", "first"), hits=("hit", "sum"), visible=("hit", "size")).assign(scene=3))
    return pd.concat(out)


def main():
    d = per_image(); d["fov_bin"] = pd.cut(d.fov, BINS, labels=LABELS)
    g = d.groupby(["task", "fov_bin"], observed=True, sort=False).agg(images=("hits", "size"), hits=("hits", "sum"), visible=("visible", "sum"), scene=("scene", "sum")).reset_index()
    g["pct_visible"] = 100 * g.hits / g.visible; g["pct_scene"] = 100 * g.hits / g.scene
    g.round(2).to_csv(M + "fov_by_task.csv", index=False)
    for c in ("pct_visible", "pct_scene"): print(c, g.pivot(index="task", columns="fov_bin", values=c).reindex(columns=LABELS).round(1).to_string(), sep="\n")
    r = []
    ds = pd.read_csv(M + "det_seg_ppm_thresholds.csv").query("cls == 'all' and density == 'ppm'"); r += [(t, s, v) for t, s, v in zip(ds.task, ds["size"], ds.ppm90)]
    p = pd.read_csv(M + "pose_ppm_thresholds.csv").query("density == 'ppm'"); r += [("pose", s, v) for s, v in zip(p.imgsz, p.ppm90)]
    o = pd.read_csv(M + "ocr_ppm_thresholds.csv").query("metric == 'hit' and mode != 'gtbox'"); r += [("ocr", s, v) for s, v in zip(o["mode"], o.ppm90)]
    t = pd.DataFrame(r, columns=["task", "input", "ppm90"]); t["max_fov_m"] = WIDTH / t.ppm90
    t.round(2).to_csv(M + "fov_limits.csv", index=False); print(t.round(1).to_string())


if __name__ == "__main__": main()
