"""Figure 1: why co-moving low rank. Uses exact solutions and saved fields from figruns/ (study.py --save_field 1).

    ../.venv/bin/python fig1.py --fields figruns --out ../paper/figures/fig1.pdf
"""
import argparse, glob, os, sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from study import exact_solution  # noqa: E402

plt.rcParams.update({"font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6,
                     "ytick.labelsize": 6, "legend.fontsize": 6})


def comoving(u, t, c):
    nx = u.shape[1]
    k = 2 * np.pi * np.fft.fftfreq(nx, 1 / nx)
    return np.real(np.fft.ifft(np.fft.fft(u, axis=1) * np.exp(1j * k[None, :] * c * t[:, None]), axis=1))


def load_field(d, model, c):
    f = sorted(glob.glob(os.path.join(d, f"field_{model}+fs*_c{c}_a0.0_s0.npy")))
    return np.load(f[0]) if f else None


def main(a):
    c = 4.0
    x, t, u = exact_solution(c, 0.01)
    v = comoving(u, t, c)
    fig = plt.figure(figsize=(6.8, 1.75))
    gs = fig.add_gridspec(1, 5, width_ratios=[1, 1, 1.05, 1, 1], wspace=0.42)
    ext = [0, 1, 0, 1]
    vmax = np.abs(u).max()
    panels = [(u, "(a) fixed frame"), (v, "(b) co-moving frame")]
    for i, (f, title) in enumerate(panels):
        ax = fig.add_subplot(gs[i])
        ax.imshow(f, origin="lower", aspect="auto", extent=ext, cmap="viridis", vmin=0, vmax=vmax)
        ax.axhline(0.5, color="w", lw=0.6, ls="--")
        ax.set_title(title); ax.set_xlabel("$x$" if i == 0 else "$\\xi = x - \\hat X(t)$")
        if i == 0:
            ax.set_ylabel("$t$")
    ax = fig.add_subplot(gs[2])
    for f, lab, col in [(u, "fixed frame", "#7f7f7f"), (v, "co-moving", "#d62728")]:
        s = np.linalg.svd(f, compute_uv=False)
        ax.semilogy(np.arange(1, 31), (s / s[0])[:30], "o-", ms=2, lw=1, color=col, label=lab)
    ax.axhline(1e-3, color="k", lw=0.5, ls=":")
    ax.set_title("(c) singular values"); ax.set_xlabel("index"); ax.legend(frameon=False)
    ax.set_ylim(1e-7, 1.5)
    for i, (model, title) in enumerate([("dense_ff", "(d) Fourier-feat. PINN"), ("colr", "(e) CoLR-PINN")]):
        ax = fig.add_subplot(gs[3 + i])
        F = load_field(a.fields, model, c)
        if F is None:
            ax.text(0.5, 0.5, "pending", ha="center"); ax.set_title(title); continue
        up, ug = F
        err = np.linalg.norm(up[t > 0.5] - ug[t > 0.5]) / np.linalg.norm(ug[t > 0.5])
        ax.imshow(up, origin="lower", aspect="auto", extent=ext, cmap="viridis", vmin=0, vmax=vmax)
        ax.axhline(0.5, color="w", lw=0.6, ls="--")
        ax.set_title(f"{title}\nforecast error {100*err:.1f}%"); ax.set_xlabel("$x$")
    fig.savefig(a.out, bbox_inches="tight"); print("wrote", a.out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fields", default="figruns")
    p.add_argument("--out", default="../paper/figures/fig1.pdf")
    main(p.parse_args())
