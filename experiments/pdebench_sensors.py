"""Sensor-count scaling on PDEBench advection (paper/figures/pdeb_sensors.pdf): forecast error vs number of sensors,
fixed frame (dashed) vs transport frame (solid), beta = 1 and 4, mean over PDEBench samples.
    ../.venv/bin/python pdebench_sensors.py
"""
import glob, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
HERE = os.path.dirname(os.path.abspath(__file__))
PAIRS = [("dense", "frame_mlp", "PINN", "#7f7f7f"), ("dense_ff", "frame_ff", "Fourier-feature PINN", "#1f77b4"),
         ("sep", "colr", "separable / CoLR", "#d62728")]
SS = [8, 16, 32, 64]


def err(model, beta, S):
    v = [json.load(open(f))["err_extrap"] for f in
         glob.glob(os.path.join(HERE, f"results_pdebench/{model}+fs*_pdeb{beta}_i*_c*_S{S}_s0.json"))]
    return (np.mean(v), len(v)) if v else (np.nan, 0)


def main():
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.3), sharey=True)
    res = {}
    for ax, beta in zip(axes, (1, 4)):
        for fx, fr, lab, col in PAIRS:
            a = [err(fx, beta, S) for S in SS]; b = [err(fr, beta, S) for S in SS]
            res[f"{lab} beta={beta}"] = dict(fixed=a, frame=b)
            ax.plot(SS, [100 * z[0] for z in a], "--o", color=col, ms=3, lw=1)
            ax.plot(SS, [100 * z[0] for z in b], "-s", color=col, ms=3, lw=1.5, label=lab)
        ax.set_xscale("log", base=2); ax.set_xticks(SS); ax.set_xticklabels(SS)
        ax.set_xlabel("number of sensors"); ax.set_title(rf"PDEBench advection, $\beta={beta}$")
        ax.grid(alpha=0.3, lw=0.5)
    axes[0].set_ylabel("forecast rel. $L_2$ error (%)")
    axes[1].legend(frameon=False, fontsize=6, title="solid: transport frame\ndashed: fixed frame", title_fontsize=6)
    fig.tight_layout()
    out = os.path.join(HERE, "..", "paper", "figures", "pdeb_sensors.pdf")
    fig.savefig(out, bbox_inches="tight")
    json.dump({k: {kk: [list(map(float, z)) for z in vv] for kk, vv in v.items()} for k, v in res.items()},
              open(out.replace(".pdf", ".json"), "w"), indent=1)
    for k, v in res.items():
        print(k, "fixed", [round(100 * z[0]) for z in v["fixed"]], "frame", [round(100 * z[0]) for z in v["frame"]],
              "n", [z[1] for z in v["frame"]])


if __name__ == "__main__":
    main()
