"""Modelo de câmera (fig:tilted): (a) foto inclinada, Eq. da escala geral; (b) condição frontal, GSD, PPM e FOV.

Todos os pontos são calculados: raios, plano de imagem e triângulos semelhantes estão em escala dentro de cada painel.
Convenção (Wolf et al.): t é medido a partir da normal ao plano do objeto; y' começa no ponto nadir n.
"""
import os
import numpy as np
from matplotlib.patches import Arc, FancyBboxPatch, Polygon
from src.visualization.style_pf import C, plt

plt.rcParams.update({"font.family": "Liberation Sans", "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans",
                     "mathtext.it": "Liberation Sans:italic", "mathtext.bf": "Liberation Sans:bold"})
INK, MUTE, HEAD, AXIS, RAY = "#1f2933", "#7b8894", "#24557a", C[0], C[1]


def dim(ax, a, b, s, off=(0, 0), color=INK, size=11, **k):
    ax.annotate("", a, b, arrowprops=dict(arrowstyle="<->", color=color, lw=1.1, shrinkA=0, shrinkB=0))
    m = (np.array(a) + b) / 2 + off; ax.text(*m, s, color=color, fontsize=size, ha=k.pop("ha", "center"), va=k.pop("va", "center"), bbox=dict(fc="white", ec="none", pad=1.2), zorder=6, **k)


def dot(ax, p, s, off, **k):
    ax.plot(*p, "o", color=k.pop("color", INK), ms=4.5, zorder=7); ax.text(p[0] + off[0], p[1] + off[1], s, fontsize=10, color=INK, ha="center", va="center", zorder=7)


def tilted(ax):
    H, h, f, t = 5.0, .75, 1.75, np.radians(28); L = np.array([0, H]); ex = np.array([np.sin(t), -np.cos(t)]); pl = np.array([np.cos(t), np.sin(t)])
    o = L + f * ex; n = L + [0, -f / np.cos(t)]; P = np.array([4.15, h]); r = P - L; p = L + r * f / (r @ ex)
    assert abs((p - o) @ ex) < 1e-9 and abs(np.linalg.norm(o - n) - f * np.tan(t)) < 1e-9
    S1, S2 = (f / np.cos(t) - np.linalg.norm(p - n) * np.sin(t)) / (H - h), f / (r @ ex); assert abs(S1 - S2) < 1e-9  # confere a Eq. geral
    x = np.linspace(-1.2, 5.0, 200); g = h * np.exp(-((x - P[0]) / 1.15) ** 2)
    ax.fill_between(x, g, -.0, color="#d9e3cf", lw=0); ax.plot(x, g, color="#6d8a4f", lw=1.4); ax.plot([-1.2, 5.6], [0, 0], color=MUTE, lw=1.2, ls="--"); ax.text(1.55, -.2, "datum", fontsize=9.5, color=MUTE, ha="center", va="center")
    ax.plot([0, 0], [H, 0], color=MUTE, lw=1.1, ls=":")
    q = L + ex * (H / np.cos(t)); ax.plot(*zip(L, q), color=AXIS, lw=1.3, ls="-."); ax.text(1.72, 1.35, "optical axis", color=AXIS, fontsize=9.5, rotation=-np.degrees(np.pi / 2 - t), ha="center", va="center", rotation_mode="anchor")
    ax.plot(*zip(L, P), color=RAY, lw=1.6); a, b = n - .55 * pl, p + .6 * pl; ax.plot(*zip(a, b), color=INK, lw=3, solid_capstyle="round"); ax.text(*(b + [.12, .1]), "image plane", fontsize=9.5, ha="left", va="center")
    ax.plot(*zip(n, p), color=C[2], lw=3.4, zorder=4); ax.text(*((o + p) / 2 + ex * .3 + [.02, 0]), "$y'$", color=C[2], fontsize=12, ha="center", va="center", fontweight="bold")
    ax.add_patch(Arc(L, 2.1, 2.1, theta1=270, theta2=270 + np.degrees(t), color=INK, lw=1.2)); v = np.array([np.sin(t / 2), -np.cos(t / 2)]); ax.text(*(L + 1.27 * v), "$t$", fontsize=12, ha="center", va="center")
    body = np.array([-.22 * pl, .22 * pl, .22 * pl - .42 * ex, -.22 * pl - .42 * ex]) + L; ax.add_patch(Polygon(body, fc=INK, zorder=5)); ax.plot(*L, "o", color="white", mec=INK, ms=6, zorder=8)
    ax.text(L[0] - .3, L[1] + .48, "camera", fontsize=9.5, ha="right", va="center")
    dim(ax, (-.85, H), (-.85, 0), "$H$", size=12); ax.plot([-1.0, 0], [H, H], color=MUTE, lw=.7)
    ax.plot([0, 5.3], [H, H], color=MUTE, lw=.7); ax.plot([P[0], 5.3], [h, h], color=MUTE, lw=.7); dim(ax, (5.15, H), (5.15, h), "$H-h$", size=12); dim(ax, (5.15, h), (5.15, 0), "", size=1); ax.text(5.36, h / 2, "$h$", fontsize=12, color=INK, ha="center", va="center")
    w = np.array([-r[1], r[0]]) / np.linalg.norm(r); mm = L + .66 * r; ax.text(*(mm + .24 * w), "$d$", color=RAY, fontsize=12, ha="center", va="center")
    fo = L + .8 * f * ex + .2 * pl; ax.text(fo[0], fo[1], "$f$", color=AXIS, fontsize=12, ha="center", va="center")
    dot(ax, n, "$n$", (.2, -.17)); dot(ax, o, "$o$", (-.02, -.27)); dot(ax, p, "$p$", (.05, .27), color=RAY); dot(ax, P, "$P$", (.12, -.3), color=RAY)
    ax.set(xlim=(-1.3, 5.75), ylim=(-.45, 5.95)); ax.set_aspect("equal")


def frontal(ax):
    """Vista superior: sensor (esquerda), centro de projeção e plano do objeto."""
    N, f, d, sw = 9, 1.5, 4.3, 1.62; W = sw * d / f; w, G = sw / N, W / N; y0 = 2.75; k = 2  # pixel destacado
    X = lambda i, s, z: y0 + s * (i - N / 2) * z
    for i in range(N):
        hi = i == N - 1 - k; ax.add_patch(plt.Rectangle((-f - .16, X(i, 1, w)), .16, w, fc=C[1] if hi else "#e6edf2", ec=INK, lw=.7, zorder=4)); hj = i == k
        ax.add_patch(plt.Rectangle((d, X(i, 1, G)), .16, G, fc=C[1] if hj else "#e6edf2", ec=INK, lw=.7, zorder=4))
    for s in (-1, 1): ax.plot([-f, d], [y0 + s * sw / 2, y0 - s * W / 2], color=MUTE, lw=1)
    a0, a1 = X(N - 1 - k, 1, w), X(N - k, 1, w); b0, b1 = X(k, 1, G), X(k + 1, 1, G); assert abs((a0 - y0) / f + (b1 - y0) / d) < 1e-9
    ax.fill([-f, 0, -f], [a0, y0, a1], color=C[1], alpha=.35, lw=0); ax.fill([0, d, d], [y0, b0, b1], color=C[1], alpha=.35, lw=0)
    ax.plot([-f, d], [y0, y0], color=AXIS, lw=1.2, ls="-."); ax.plot(0, y0, "o", color="white", mec=INK, ms=6, zorder=8); ax.plot([0, 0], [y0 - .42, y0 - .1], color=INK, lw=2.2); ax.plot([0, 0], [y0 + .1, y0 + .42], color=INK, lw=2.2)
    ax.text(0, y0 + .66, "lens", fontsize=9.5, ha="center"); ax.text(-f - .1, y0 + sw / 2 + .16, "sensor", fontsize=9.5, ha="center"); ax.text(d + .1, y0 + W / 2 + .13, "object plane", fontsize=9.5, ha="center")
    yb = y0 - W / 2 - .33; dim(ax, (-f, yb), (0, yb), "$f$", size=12); dim(ax, (0, yb), (d, yb), "$d$", size=12)
    for x, y in ((-f, y0 - sw / 2), (0, y0 - .42), (d, y0 - W / 2)): ax.plot([x, x], [yb - .08, y], color=MUTE, lw=.7, ls=":")
    dim(ax, (-f - .42, y0 - sw / 2), (-f - .42, y0 + sw / 2), "$s_w$", (-.02, -.12), size=11.5); ax.annotate("$w$", (-f + .0, (a0 + a1) / 2), (-f + .72, y0 + .98), color=C[1], fontsize=12, ha="center", va="center", arrowprops=dict(arrowstyle="-", color=C[1], lw=.9))
    dim(ax, (d + 1.08, y0 - W / 2), (d + 1.08, y0 + W / 2), "FOV", (0, .5), size=10.5); ax.text(d + .22, (b0 + b1) / 2, "GSD", color=C[1], fontsize=10.5, va="center", fontweight="bold")
    ax.set(xlim=(-2.2, 5.8), ylim=(-.45, 5.95)); ax.set_aspect("equal")


def main():
    fig = plt.figure(figsize=(7.4, 4.25)); a = fig.add_axes([0, .235, .475, .70]); b = fig.add_axes([.485, .235, .515, .70])
    tilted(a); frontal(b)
    for x, s in ((.02, "(a) General case: tilted geometry (side view)"), (.51, "(b) Particular case, $t=0$°: frontal (top view)")): fig.text(x, .958, s, fontsize=10.2, fontweight="bold", color=HEAD)
    for x in (a, b): x.axis("off")
    # derivação: da escala geral à densidade de pixels
    s = fig.add_axes([0, 0, 1, .225]); s.set(xlim=(0, 7.4), ylim=(0, .956)); s.axis("off")
    for x0, x1, fc in ((.08, 2.42, "#eef3f7"), (4.02, 7.32, "#fdf1e7")): s.add_patch(FancyBboxPatch((x0, .1), x1 - x0, .74, boxstyle="round,pad=0,rounding_size=.07", fc=fc, ec="#9fb0be", lw=.9))
    s.text(1.25, .47, r"$S=\dfrac{f\,(\cos t)^{-1}-y'\sin t}{H-h}$", fontsize=12.5, ha="center", va="center", color=INK)
    s.annotate("", (3.98, .47), (2.46, .47), arrowprops=dict(arrowstyle="-|>", color=C[1], lw=2, shrinkA=0, shrinkB=0))
    s.text(3.2, .69, "$t=0$°", fontsize=11, ha="center", va="center", color=C[1], fontweight="bold"); s.text(3.2, .2, r"$\cos t=1,\ \sin t=0$" + "\n" + r"$H-h=d$", fontsize=9.2, ha="center", va="center", color=INK, linespacing=1.25)
    s.text(5.67, .47, r"$S=\dfrac{f}{d}\;\;\rightarrow\;\;\mathrm{GSD}=\dfrac{w}{S}\;\;\rightarrow\;\;\mathrm{PPM}=\dfrac{f}{w\,d}$", fontsize=11.6, ha="center", va="center", color=INK)
    os.makedirs("outputs/figures/overview", exist_ok=True)
    for e in ("pdf", "png"): fig.savefig(f"outputs/figures/overview/camera_model.{e}", dpi=220)


if __name__ == "__main__":
    main()
