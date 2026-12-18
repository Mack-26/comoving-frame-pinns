"""Aggregate result JSONs into the paper's table (LaTeX + markdown) and headline figure.

    ../.venv/bin/python analyze.py --res results --fig ../paper/figures
"""
import argparse, glob, json, os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LABEL = {
    "data_only": "MLP, data only", "dense": "Dense PINN", "small": "Small dense PINN",
    "pruned": "Pruned PINN (90%)", "lowrank": "Low-rank PINN (r=4)",
    "conservative": "Mass-conserving PINN", "pinn_sindy": "PINN + sparse PDE (SINDy)",
}
PRIOR = {"data_only": "--", "dense": "none", "small": "size", "pruned": "sparsity", "lowrank": "low rank",
         "conservative": "conservation", "pinn_sindy": "sparse equation"}
ORDER = list(LABEL)


def load(d):
    rows = [json.load(open(f)) for f in glob.glob(os.path.join(d, "*.json"))]
    df = pd.DataFrame(rows)
    df["tag"] = df.get("tag", "").fillna("")
    return df


def ms(x, fmt="{:.3f}"):
    return f"{fmt.format(x.mean())} $\\pm$ {fmt.format(x.std(ddof=0))}"


def main_table(df, noise=0.02):
    main = df[(df.tag == "") & (df.noise == noise)]
    out = []
    for c in sorted(main.c_true.unique()):
        for m in ORDER:
            g = main[(main.model == m) & (main.c_true == c)]
            if g.empty:
                continue
            out.append({
                "c": c, "model": LABEL[m], "prior": PRIOR[m], "seeds": len(g),
                "nonzero": int(g.n_nonzero.median()),
                "err_interp": ms(g.err_interp), "err_extrap": ms(g.err_extrap),
                "c_relerr": ms(g.c_relerr) if "c_relerr" in g and g.c_relerr.notna().all() else "--",
                "kappa_relerr": ms(g.kappa_relerr) if "kappa_relerr" in g and g.kappa_relerr.notna().all() else "--",
                "mass_drift": ms(g.mass_drift, "{:.1e}"),
            })
    return pd.DataFrame(out)


def frontier_fig(df, path, noise=0.02):
    sub = df[df.noise == noise].copy()
    fam = {"dense": "Dense (width sweep)", "small": "Dense (width sweep)", "pruned": "Pruned (sparsity sweep)",
           "lowrank": "Low-rank (rank sweep)", "conservative": "Mass-conserving", "pinn_sindy": "PINN + SINDy",
           "data_only": "Data only"}
    sub["family"] = sub.model.map(fam)
    cs = sorted(sub.c_true.unique())
    fig, axes = plt.subplots(1, len(cs), figsize=(4.2 * len(cs), 3.4), sharey=True)
    axes = np.atleast_1d(axes)
    colors = {"Dense (width sweep)": "#4C72B0", "Pruned (sparsity sweep)": "#DD8452",
              "Low-rank (rank sweep)": "#55A868", "Mass-conserving": "#C44E52", "PINN + SINDy": "#8172B3",
              "Data only": "#937860"}
    for ax, c in zip(axes, cs):
        s = sub[sub.c_true == c]
        for f, g in s.groupby("family"):
            agg = g.groupby(["model", "tag"]).agg(p=("n_nonzero", "median"), m=("err_extrap", "mean"),
                                                 sd=("err_extrap", "std")).reset_index().sort_values("p")
            ax.errorbar(agg.p, agg.m, yerr=agg.sd.fillna(0), marker="o", ms=4, capsize=2, lw=1.2,
                        label=f, color=colors.get(f))
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("nonzero parameters"); ax.set_title(f"advection speed c = {c:g}")
        ax.grid(alpha=0.3, which="both")
    axes[0].set_ylabel("forecast rel. $L_2$ error, $t\\in(0.5,1]$")
    axes[-1].legend(fontsize=7, loc="best")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    print("wrote", path)


def noise_table(df):
    sub = df[(df.tag == "") & (df.c_true == 1.0)]
    t = sub.groupby(["model", "noise"]).err_extrap.agg(["mean", "std"]).reset_index()
    return t.pivot(index="model", columns="noise", values="mean")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results")
    ap.add_argument("--fig", default="../paper/figures")
    a = ap.parse_args()
    os.makedirs(a.fig, exist_ok=True)
    df = load(a.res)
    print(f"{len(df)} results")
    t = main_table(df)
    print(t.to_markdown(index=False))
    with open(os.path.join(a.fig, "..", "table_main.tex"), "w") as f:
        f.write(t.to_latex(index=False, escape=False))
    print(noise_table(df).round(3).to_markdown())
    frontier_fig(df, os.path.join(a.fig, "frontier.pdf"))
