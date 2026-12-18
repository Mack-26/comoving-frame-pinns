"""Spectral bias in time: which temporal frequencies can the networks used in the paper fit and extrapolate?

A fixed-frame model of a plume with K significant Fourier modes advected at speed c must represent temporal factors
exp(-2 pi i k c t), |k| <= K, i.e. frequencies up to K c cycles per unit time (Proposition 3); in the co-moving frame
the factors are monotone decays. We fit f(t) = sin(2 pi nu t + phase) on the observation window t in [0, 0.5] with the
same tanh networks and optimiser as the paper (time network of the separable models: 1-16-16-1; dense PINN width:
1-64x4-1; Adam 2e-3, decayed x0.3 every third of 8000 steps) and report window and extrapolation (t in (0.5, 1]) errors.
    ../.venv/bin/python spectral_bias.py --out ../paper/figures/spectral_bias.pdf
"""
import argparse, json, math, os
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

torch.set_num_threads(1)
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})


def mlp(width, depth):
    L, d = [], 1
    for _ in range(depth):
        L += [nn.Linear(d, width), nn.Tanh()]; d = width
    return nn.Sequential(*L, nn.Linear(d, 1))


def fit(nu, width, depth, seed, steps=8000):
    torch.manual_seed(seed)
    net = mlp(width, depth)
    t = torch.linspace(0, 1, 401)[:, None]
    ph = 2 * math.pi * np.random.default_rng(seed).uniform()
    y = torch.sin(2 * math.pi * nu * t + ph)
    w = t[:, 0] <= 0.5
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    sch = torch.optim.lr_scheduler.StepLR(opt, steps // 3, 0.3)
    for _ in range(steps):
        opt.zero_grad(); loss = ((net(t[w]) - y[w]) ** 2).mean(); loss.backward(); opt.step(); sch.step()
    with torch.no_grad():
        p = net(t)
    rel = lambda m: float(torch.linalg.norm(p[m] - y[m]) / torch.linalg.norm(y[m]))
    return rel(w), rel(~w)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="../paper/figures/spectral_bias.pdf")
    ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args()
    nus = [0.5, 1, 2, 4, 8, 16, 32, 64]
    nets = {"time net 1-16-16-1": (16, 2), "PINN width 4x64": (64, 4)}
    res = {}
    for name, (wd, dp) in nets.items():
        res[name] = {str(nu): [fit(nu, wd, dp, s) for s in range(a.seeds)] for nu in nus}
        print(name, {nu: np.round(np.mean(v, 0), 3).tolist() for nu, v in res[name].items()}, flush=True)
    fig, ax = plt.subplots(figsize=(3.3, 2.3))
    for (name, r), col in zip(res.items(), ["#1f77b4", "#7f7f7f"]):
        W = [np.mean([z[0] for z in r[str(nu)]]) for nu in nus]
        X = [np.mean([z[1] for z in r[str(nu)]]) for nu in nus]
        ax.plot(nus, W, "o-", color=col, ms=3, label=f"{name}, window")
        ax.plot(nus, X, "s--", color=col, ms=3, label=f"{name}, extrapolation")
    K = 9.7   # significant modes of the w=0.05 plume at eps=1e-2 (Prop. 3)
    for c in (0.5, 1, 2, 4, 8):
        ax.axvline(K * c, color="#d62728", lw=0.6, alpha=0.6)
        ax.text(K * c, 1.6, f"c={c:g}", rotation=90, fontsize=5, color="#d62728", va="top")
    ax.set_xscale("log", base=2); ax.set_yscale("log")
    ax.set_xlabel(r"temporal frequency $\nu$ (cycles per unit time)"); ax.set_ylabel("relative $L_2$ error")
    ax.legend(frameon=False, fontsize=5, loc="lower right")
    fig.tight_layout(); os.makedirs(os.path.dirname(a.out), exist_ok=True); fig.savefig(a.out, bbox_inches="tight")
    json.dump(res, open(os.path.splitext(a.out)[0] + ".json", "w"), indent=1)


if __name__ == "__main__":
    main()
