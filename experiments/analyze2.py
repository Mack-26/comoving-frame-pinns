"""Tables and figures for the CoLR-PINN study (results written by study.py / sweep.py).

    ../.venv/bin/python analyze2.py --res results --paper ../paper
"""
import argparse, glob, json, os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False})

LABEL = {
    "data_only": "MLP (data only)", "dense": "PINN", "dense+fs": "PINN + FS", "dense_ff+fs": "Fourier-feature PINN + FS",
    "small+fs": "Small PINN + FS", "lowrank+fs": "Low-rank PINN + FS", "pruned+fs": "Pruned PINN (90\\%) + FS",
    "sep+fs": "Separable, fixed frame + FS", "frame_mlp+fs": "Co-moving MLP + FS", "colr": "CoLR (no FS)",
    "colr+fs": "\\textbf{CoLR-PINN (ours)}", "colr_sindy+fs": "\\textbf{CoLR + sparse PDE (ours)}",
    "dense_sindy+fs": "PINN + FS + sparse PDE", "var+fs": "4D-Var (spectral solver) + FS",
    "colr+fs_oracle": "CoLR, oracle wind",
}
ORDER = list(LABEL)
PLOT = {  # key: (label, color, marker, linestyle)
    "dense+fs": ("PINN", "#7f7f7f", "o", "-"),
    "dense_ff+fs": ("Fourier-feature PINN", "#1f77b4", "s", "-"),
    "lowrank+fs": ("Low-rank PINN", "#2ca02c", "^", "-"),
    "pruned+fs": ("Pruned PINN", "#ff7f0e", "v", "-"),
    "sep+fs": ("Separable (fixed frame)", "#9467bd", "D", "--"),
    "frame_mlp+fs": ("Co-moving MLP", "#8c564b", "P", "--"),
    "var+fs": ("4D-Var (reference)", "#bcbd22", "x", ":"),
    "tinn+fs": ("TINN", "#17becf", "<", "-"),
    "lpinn+fs": ("Lagrangian PINN", "#e377c2", ">", "-"),
    "colr+fs": ("CoLR-PINN (ours)", "#d62728", "*", "-"),
}


def load(d):
    rows = []
    for f in glob.glob(os.path.join(d, "*.json")):
        r = json.load(open(f))
        r["key"] = r["model"] + ("+fs" if r.get("fs") else "") + ("_oracle" if r.get("oracle") else "")
        rows.append(r)
    df = pd.DataFrame(rows)
    for col, dflt in [("tag", ""), ("kappa_amp_true", 0.0), ("mu_true", 0.0), ("basis", "fourier"), ("oracle", 0)]:
        if col not in df:
            df[col] = dflt
        df[col] = df[col].fillna(dflt)
    return df


def base(df):
    return df[(df.tag == "") & (df.noise == 0.02) & (df.n_sensors == 8) & (df.amp == 0) &
              (df.kappa_amp_true == 0) & (df.mu_true == 0)]


def pm(x, fmt="{:.3f}"):
    x = x.dropna()
    if len(x) == 0:
        return "--"
    return f"{fmt.format(x.mean())}$\\pm${fmt.format(x.std(ddof=0))}"


def fig_peclet(df, path):
    sub = base(df)
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.4))
    for ax, metric, title in [(axes[0], "err_interp", "reconstruction, $t\\leq0.5$"),
                              (axes[1], "err_extrap", "forecast, $t\\in(0.5,1]$")]:
        for key, (lab, col, mk, ls) in PLOT.items():
            g = sub[sub.key == key].groupby("c_true")[metric].agg(["median", lambda s: s.quantile(.25), lambda s: s.quantile(.75)])
            if g.empty:
                continue
            g.columns = ["med", "lo", "hi"]
            ax.plot(g.index, g.med, marker=mk, ls=ls, color=col, label=lab, ms=4 if mk != "*" else 7,
                    lw=1.8 if "ours" in lab else 1.0, zorder=3 if "ours" in lab else 2)
            ax.fill_between(g.index, g.lo, g.hi, color=col, alpha=0.12, lw=0)
        ax.set_xscale("log", base=2); ax.set_yscale("log")
        ax.set_xlabel("advection speed $c$ (Péclet $=100c$)"); ax.set_title(title)
        ax.grid(alpha=0.3, which="both", lw=0.5)
    axes[0].set_ylabel("relative $L_2$ error")
    axes[1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    fig.tight_layout(); fig.savefig(path, bbox_inches="tight"); plt.close(fig)
    print("wrote", path)


MAIN_ROWS = [  # (key, tag, label) in table order
    ("dense+fs", "", "PINN"), ("dense+fs", "_causal", "PINN, causal training"),
    ("dense_ff+fs", "", "Fourier-feature PINN"), 
    ("small+fs", "", "Small PINN"), ("lowrank+fs", "", "Low-rank PINN"), ("pruned+fs", "", "Pruned PINN (90\\%)"),
    ("sep+fs", "", "Separable, fixed frame"), ("sep+fs", "_tff32", "Separable, fixed frame + temporal Fourier"),
    ("var+fs", "", "4D-Var (spectral solver)"), ("colr", "", "CoLR, no frame search"),
    ("lpinn+fs", "", "Lagrangian PINN"), ("lpinn+fs", "_lr2e-3", "Lagrangian PINN, tuned lr"),
    ("tinn+fs", "", "TINN (Levenberg--Marquardt)"),
    ("frame_mlp+fs", "", "Co-moving MLP (ours)"), ("colr+fs", "", "\\textbf{CoLR-PINN (ours)}"),

]


def significance(sub, ours=("colr+fs", ""), exclude=(("colr+fs", "_oracle"), ("colr+fs_oracle", "_oracle"),
                                                       ("var+fs", ""), ("frame_mlp+fs", ""), ("colr_sindy+fs", ""))):
    """One-sided Mann-Whitney U (ours < baseline) on forecast error, Holm-corrected over baselines (PINNeval)."""
    from scipy.stats import mannwhitneyu
    a = sub[(sub.key == ours[0]) & (sub.tag == ours[1])].err_extrap.dropna()
    tests = []
    for key, tag, label in MAIN_ROWS:
        if (key, tag) == ours or (key, tag) in exclude:
            continue
        b = sub[(sub.key == key) & (sub.tag == tag)].err_extrap.dropna()
        if len(a) and len(b):
            tests.append((label, mannwhitneyu(a, b, alternative="less").pvalue))
    tests.sort(key=lambda z: z[1])
    m = len(tests); ok = True; out = []
    for i, (label, pv) in enumerate(tests):
        ok = ok and pv <= 0.05 / (m - i)
        out.append((label, pv, ok))
    return out


def table_main(df, c, path):
    sub = df[(df.noise == 0.02) & (df.n_sensors == 8) & (df.amp == 0) & (df.kappa_amp_true == 0) & (df.mu_true == 0)]
    sub = sub[sub.c_true == c]
    sig = significance(sub)
    print(f"--- significance c={c} (Holm, one-sided MWU, CoLR < baseline):",
          "ALL significant" if sig and all(z[2] for z in sig) else [(l, round(p, 4)) for l, p, ok in sig if not ok])
    lines = []
    for key, tag, label in MAIN_ROWS:
        g = sub[(sub.key == key) & (sub.tag == tag)]
        if g.empty:
            continue
        lines.append(" & ".join([label, f"{int(g.n_nonzero.median()):,}", pm(g.err_interp), pm(g.err_extrap),
                                 pm((g.c_hat - c).abs() / c) if "c_hat" in g else "--",
                                 pm(g.kappa_relerr) if "kappa_relerr" in g else "--"]) + r" \\")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"--- main table c={c}\n" + "\n".join(lines))


def table_compute(df, path, c=4.0):
    """PINNeval-style compute reporting: parameters, optimiser and steps, precision, median wall-clock (1 CPU core)."""
    sub = df[(df.noise == 0.02) & (df.n_sensors == 8) & (df.amp == 0) & (df.kappa_amp_true == 0) & (df.mu_true == 0)
             & (df.c_true == c)]
    OPT = {"lpinn+fs": "Adam(AMSGrad) 8k", "tinn+fs": "Levenberg--Marquardt 1.5k", "var+fs": "Adam 3k (adjoint by AD)"}
    lines = []
    for key, tag, label in MAIN_ROWS:
        g = sub[(sub.key == key) & (sub.tag == tag)]
        if g.empty or "train_time_s" not in g:
            continue
        opt = OPT.get(key, "Adam 8k")
        lines.append(" & ".join([label, f"{int(g.n_nonzero.median()):,}", opt, "fp32",
                                 f"{g.train_time_s.median() / 60:.1f}"]) + r" \\")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("--- compute (median minutes, 1 CPU core)\n" + "\n".join(lines))


def table_wind(df, path):
    sub = df[(df.amp > 0) & (df.tag == "")]
    lines = []
    for key in ORDER:
        g = sub[sub.key == key]
        if g.empty:
            continue
        lines.append(" & ".join([LABEL[key], f"{int(g.n_nonzero.median()):,}", pm(g.err_interp), pm(g.err_extrap),
                                 pm(g.wind_rmse) if "wind_rmse" in g else "--"]) + r" \\")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("--- wind table\n" + "\n".join(lines))


def table_misspec(df, path):
    sub = df[(df.kappa_amp_true > 0) | (df.mu_true > 0)]
    lines = []
    for key, tag in [(k, t) for t in ["", "_misspec"] for k in ORDER]:
        g = sub[(sub.key == key) & (sub.tag == tag)]
        if g.empty:
            continue
        label = LABEL[key] + (", constant-$\\kappa$ model" if tag else "")
        lines.append(" & ".join([label, pm(g.err_interp), pm(g.err_extrap),
                                 pm((g.c_hat - g.c_true).abs() / g.c_true),
                                 pm(g.mu_hat) if "mu_hat" in g else "--"]) + r" \\")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("--- misspecified / variable-kappa table\n" + "\n".join(lines))


def table_robust(df, path):
    sub = df[(df.c_true == 4.0) & (df.tag == "") & (df.amp == 0) & (df.kappa_amp_true == 0)]
    rows = []
    for key in ["dense+fs", "dense_ff+fs", "frame_mlp+fs", "colr+fs"]:
        g = sub[sub.key == key]
        r = {"model": PLOT[key][0]}
        for nz in [0.0, 0.02, 0.05, 0.1]:
            r[f"noise {int(nz*100)}%"] = g[(g.noise == nz) & (g.n_sensors == 8)].err_extrap.mean()
        for ns in [4, 16]:
            r[f"{ns} sensors"] = g[(g.noise == 0.02) & (g.n_sensors == ns)].err_extrap.mean()
        rows.append(r)
    t = pd.DataFrame(rows)
    print("--- robustness (forecast error, c=4)\n" + t.round(3).to_string(index=False))
    with open(path, "w") as f:
        for _, r in t.iterrows():
            f.write(" & ".join([r["model"]] + [f"{v:.3f}" if pd.notna(v) else "--" for v in list(r.values)[1:]]) + r" \\" + "\n")


def fig_frontier(df, path):
    sub = df[(df.noise == 0.02) & (df.n_sensors == 8) & (df.amp == 0) & (df.kappa_amp_true == 0)]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.4), sharey=True)
    rank_tags = ["_R1", "_R2", "_R4", "", "_R16"]          # "" = default rank 8
    fams = {"colr+fs": ("CoLR-PINN (rank 1-16)", rank_tags), "sep+fs": ("Separable, fixed frame (rank 1-16)", rank_tags),
            "dense_ff+fs": ("Fourier-feature PINN (width 8-64)", ["_w8", "_w16", "_w32", ""]),
            "lowrank+fs": ("Low-rank PINN", [""]), "pruned+fs": ("Pruned PINN", [""]), "dense+fs": ("PINN", [""])}
    for ax, c in zip(axes, [1.0, 4.0]):
        s = sub[sub.c_true == c]
        for key, (lab, tags) in fams.items():
            g = s[(s.key == key) & s.tag.isin(tags)].groupby("tag").agg(p=("n_nonzero", "median"), m=("err_extrap", "median"))
            g = g.reindex([t for t in tags if t in g.index])
            if g.empty:
                continue
            col = PLOT[key][1]
            ax.plot(g.p, g.m, marker=PLOT[key][2], color=col, label=lab, lw=1.6 if key == "colr+fs" else 1, ms=4)
            if key == "colr+fs":
                for t, row in g.iterrows():
                    ax.annotate(f"r={t[2:] if t else 8}", (row.p, row.m), fontsize=6, xytext=(3, 3), textcoords="offset points")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.grid(alpha=0.3, which="both", lw=0.5)
        ax.set_xlabel("nonzero parameters"); ax.set_title(f"$c={c:g}$")
    axes[0].set_ylabel("forecast rel. $L_2$ error")
    axes[1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    fig.tight_layout(); fig.savefig(path, bbox_inches="tight"); plt.close(fig)
    print("wrote", path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results")
    ap.add_argument("--paper", default="../paper")
    a = ap.parse_args()
    figd = os.path.join(a.paper, "figures"); os.makedirs(figd, exist_ok=True)
    df = load(a.res)
    print(len(df), "results")
    fig_peclet(df, os.path.join(figd, "peclet.pdf"))
    for c in [1.0, 4.0]:
        table_main(df, c, os.path.join(a.paper, f"tab_main_c{int(c)}.tex"))
    table_wind(df, os.path.join(a.paper, "tab_wind.tex"))
    table_compute(df, os.path.join(a.paper, "tab_compute.tex"))
    table_misspec(df, os.path.join(a.paper, "tab_misspec.tex"))
    table_robust(df, os.path.join(a.paper, "tab_robust.tex"))
    fig_frontier(df, os.path.join(figd, "frontier.pdf"))
