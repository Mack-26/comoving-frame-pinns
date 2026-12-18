"""Parsimony audit of environmental physics-informed ML: figure (main text) + full table (appendix).

Every row was checked against the original paper (see paper/verification_table.md and paper/lit_2024_2026.md).
params: trainable weights+biases (None = not reported). physics: how physics enters training.
coord: coordinate-based PINN (network of (x,t) with a residual loss). ood: 'yes' genuine OOD / extrapolation,
'partial' (held-out time window / sub-region / single event / chronological forecast), 'no'.
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROWS = [  # key, label, year, domain, arch, params, physics, coord, ood, size_study
    ("wildfirepinn", "Wildfire level set", 2020, "atmosphere", r"$3\to16\to1$", 81, "soft residual", 1, "no", 0),
    ("karimpouli2020seismic", "Seismic wave", 2020, "geosphere", r"$2\to4{\times}20\to1$", 1341, "soft residual", 1, "no", 1),
    ("chen2021pinnsr", "PINN-SR (Burgers)", 2021, "method", r"$2\to8{\times}20\to1$", 3021, "sparse regression", 1, "partial", 0),
    ("lutjens2021pcepinn", "PCE-PINN", 2021, "ocean", r"$2\to3{\times}128\to3$", 33795, "none", 0, "no", 0),
    ("teisberg2021ice", "Ice thickness", 2021, "cryosphere", r"$2\to5{\times}1000\to5$", 4012005, "soft residual", 1, "no", 0),
    ("gwpinn", "GW-PINN", 2022, "groundwater", r"$3\to4{\times}40\to1$", 5121, "hard BC + soft", 1, "no", 0),
    ("okazaki2022crustal", "Crustal deformation", 2022, "geosphere", r"$2\to8{\times}40\to1$", 11641, "soft residual", 1, "no", 0),
    ("daw2022pgnn", "PGNN lake temperature", 2022, "hydrosphere", r"$12\to3{\times}12\to1$", 481, "soft penalty", 0, "partial", 0),
    ("poulet2023tectonic", "Tectonic stress", 2023, "geosphere", r"$5\to4{\times}40\to5$", 5365, "soft residual", 1, "no", 0),
    ("feng2023differentiable", r"$\delta$HBV", 2023, "hydrology", "LSTM + HBV", None, "differentiable model", 0, "yes", 0),
    ("dehghanshoar2024nitrogen", "Foliar nitrogen", 2024, "biosphere", r"$22\to3{\times}100\to1$", 22601, "soft penalty", 0, "no", 1),
    ("cheng2024icesheet", "Helheim ice sheet", 2024, "cryosphere", r"$3\times[2\to6{\times}20]$", 6585, "soft residual", 1, "no", 0),
    ("feng2024deepdive", r"$\delta$HBV-globe", 2024, "hydrology", "LSTM + HBV", None, "differentiable model", 0, "yes", 0),
    ("kochkov2024neuralgcm", "NeuralGCM", 2024, "atmosphere", "spectral core + MLP", 14_500_000, "differentiable model", 0, "yes", 0),
    ("vogiatzoglou2025wildfire", "Wildfire parameters", 2025, "atmosphere", r"$2\to4{\times}20\to3$", 1383, "soft residual", 1, "no", 0),
    ("anague2025joint", "Inverse ADE (source)", 2025, "atmosphere", r"$3\to3{\times}80\to1$ + $f$", 33962, "soft residual", 1, "no", 0),
    ("panahi2025parametric", "Reactive transport", 2025, "groundwater", r"$5\to5{\times}150\to1$", 91651, "soft residual", 1, "no", 1),
    ("battina2025ocean", "Ocean pollutant", 2025, "ocean", r"$3\to9{\times}128\to1$", 132737, "soft residual", 1, "no", 1),
    ("ctenet2025", "CTENet air quality", 2025, "atmosphere", "ConvLSTM + ADR step", None, "differentiable model", 0, "partial", 1),
    ("radfar2025alpine", "ALPINE flooding", 2025, "hydrosphere", "UNet + ConvLSTM", 110_107_075, "soft penalty", 0, "partial", 0),
    ("letrung2026aerochem", "AeroChem air quality", 2026, "atmosphere", "graph ADR + S-Mamba", 550_000, "differentiable model", 0, "partial", 1),
]

MARK = {"soft residual": ("o", "#1f77b4"), "hard BC + soft": ("s", "#2ca02c"), "soft penalty": ("^", "#9467bd"),
        "sparse regression": ("D", "#8c564b"), "differentiable model": ("P", "#d62728"), "none": ("x", "#7f7f7f")}


def figure(path):
    fig, ax = plt.subplots(figsize=(3.3, 2.3))
    seen = set()
    jit = {}
    for key, lab, yr, dom, arch, p, phys, coord, ood, size in ROWS:
        if p is None:
            continue
        j = jit.get(yr, 0); jit[yr] = j + 1
        x = yr + (j - 2) * 0.07
        mk, col = MARK[phys]
        filled = ood in ("yes", "partial")
        ax.scatter(x, p, marker=mk, s=28, color=col if (filled or mk == "x") else "none", **({} if mk == "x" else {}),
                   **({"edgecolors": col} if mk != "x" else {}), linewidths=1.0, label=phys if phys not in seen else None, zorder=3)
        seen.add(phys)
    ax.axhline(1952, color="k", lw=0.8, ls="--")
    ax.text(2019.85, 1952 * 1.35, "CoLR-PINN (ours)", fontsize=6.5)
    ax.set_yscale("log"); ax.set_xlabel("year"); ax.set_ylabel("trainable parameters")
    ax.set_xticks(range(2020, 2027)); ax.tick_params(labelsize=7)
    ax.grid(alpha=0.3, lw=0.5, which="major")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(fontsize=5.5, loc="upper center", bbox_to_anchor=(0.5, -0.28), frameon=False, ncol=3, handletextpad=0.2, columnspacing=0.6)
    fig.tight_layout(); fig.savefig(path, bbox_inches="tight"); plt.close(fig)
    print("wrote", path)


def table(path):
    lines = []
    for key, lab, yr, dom, arch, p, phys, coord, ood, size in ROWS:
        ps = "n.r." if p is None else (f"{p/1e6:.1f}M" if p >= 1e6 else f"{p:,}")
        lines.append(f"{lab}~\\citep{{{key}}} & {yr} & {dom} & {arch} & {ps} & {phys} & "
                     f"{'yes' if size else 'no'} & {ood} \\\\")
    open(path, "w").write("\n".join(lines) + "\n")
    print("wrote", path)
    coord = [r for r in ROWS if r[7]]
    print(f"coordinate PINNs: {len(coord)}; with forecast/OOD beyond window: "
          f"{sum(r[8] == 'yes' for r in coord)}; partial: {sum(r[8] == 'partial' for r in coord)}")
    print(f"size studies: {sum(r[9] for r in ROWS)} of {len(ROWS)}; genuine OOD: {sum(r[8] == 'yes' for r in ROWS)}")
    ps = [r[5] for r in ROWS if r[5]]
    print(f"param range {min(ps):,} .. {max(ps):,}")


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    paper = os.path.join(here, "..", "paper")
    figure(os.path.join(paper, "figures", "audit.pdf"))
    table(os.path.join(paper, "tab_audit_full.tex"))
