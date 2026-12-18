"""Rank law for fixed-frame separable models of advected profiles (Prop. 3 and its travel-distance extension).

eps-rank of u(x,t) = f(x - D t) on [0,1) x [0,1] (D = travel distance in domain lengths), measured by SVD of the
space-time matrix, vs the prediction min(2K_eps + 1, 2 K_eps D + 1), K_eps = sqrt(ln(1/eps)/2) / (pi w) for a Gaussian
of width w. Sine initial conditions (the standard convection benchmark) have rank 2 for every D.
    ../.venv/bin/python rank_law.py --out ../paper/figures/rank_law.pdf
"""
import argparse, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})


def gauss(x, w):
    return sum(np.exp(-(x - 0.5 - k) ** 2 / (2 * w ** 2)) for k in (-2, -1, 0, 1, 2))


def eps_rank(U, eps):
    s = np.linalg.svd(U, compute_uv=False)
    tail = np.sqrt(np.cumsum((s ** 2)[::-1])[::-1] / (s ** 2).sum())
    return int(np.argmax(tail <= eps))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="../paper/figures/rank_law.pdf")
    ap.add_argument("--eps", type=float, default=1e-2)
    a = ap.parse_args()
    nx, nt = 1024, 2048
    x = np.arange(nx) / nx; t = np.linspace(0, 1, nt)
    Ds = np.array([0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1, 1.5, 2, 4, 8])
    res = {}
    fig, ax = plt.subplots(figsize=(3.3, 2.3))
    for w, col in [(0.05, "#d62728"), (0.02, "#1f77b4")]:
        K = np.sqrt(np.log(1 / a.eps) / 2) / (np.pi * w)
        r = [eps_rank(gauss((x[None] - D * t[:, None]) % 1, w), a.eps) for D in Ds]
        res[f"gauss_w{w}"] = dict(D=Ds.tolist(), rank=r, K_eps=K)
        ax.plot(Ds, r, "o", color=col, ms=4, label=f"Gaussian, $w={w}$ (SVD)")
        Df = np.logspace(np.log10(Ds[0]), np.log10(Ds[-1]), 200)
        ax.plot(Df, np.minimum(2 * K + 1, 2 * K * Df + 1), "-", color=col, lw=1, alpha=0.7)
    r = [eps_rank(np.sin(2 * np.pi * (x[None] - D * t[:, None])), a.eps) for D in Ds]
    res["sine"] = dict(D=Ds.tolist(), rank=r)
    ax.plot(Ds, r, "s", color="k", ms=3, label=r"$\sin$ (convection benchmark)")
    ax.axhline(1, color="gray", ls=":", lw=1); ax.text(Ds[0], 1.15, "co-moving frame: rank 1", fontsize=6, color="gray")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("travel distance $D=cT$ (domain lengths)"); ax.set_ylabel(f"fixed-frame rank ($\\epsilon={a.eps:g}$)")
    ax.legend(frameon=False, fontsize=6, loc="upper left")
    fig.tight_layout(); os.makedirs(os.path.dirname(a.out), exist_ok=True); fig.savefig(a.out, bbox_inches="tight")
    json.dump(res, open(os.path.splitext(a.out)[0] + ".json", "w"), indent=1)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
