"""Summarize ETEX-1 runs (results_etex/*.json) into paper/tab_etex_rows.tex (DATEM forecast stats, mean +- std over seeds).

    ../.venv/bin/python etex_analyze.py --res results_etex --paper ../paper
"""
import argparse, glob, json, os

import pandas as pd

NAMES = {"dense": "PINN (fixed frame)", "puff": "Gaussian puff", "comlp": "Co-moving MLP", "colr": r"\textbf{\colr}"}
WIND = {"met": "reanalysis + bias", "learned": "learned"}
STATS = ["NMSE", "R", "FB", "FMS", "KSP", "RANK"]


def load(d):
    rows = []
    for f in glob.glob(os.path.join(d, "*.json")):
        r = json.load(open(f))
        row = dict(model=r["model"], wind=r["wind"], affine=int(r.get("affine", 0)), N=r["n_stations"], seed=r["seed"],
                   tag=r.get("tag", ""),
                   P=r["n_params"], kappa=r.get("kappa_m2s"), fitR=r["fit"]["R"])
        row.update({k: r["forecast"][k] for k in STATS})
        rows.append(row)
    return pd.DataFrame(rows)


def pm(s, fmt):
    if s.mean() > 1e3:
        return r"$>10^3$"
    return f"{fmt.format(s.mean())}$\\pm${fmt.format(s.std(ddof=0))}" if len(s) > 1 else fmt.format(s.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results_etex")
    ap.add_argument("--paper", default="../paper")
    ap.add_argument("--affine", type=int, nargs="+", default=[0], help="frames to tabulate (1 = affine, appendix)")
    ap.add_argument("--name", default="tab_etex_rows.tex")
    ap.add_argument("--met_tag", default="_b3", help="tag of the reanalysis-wind runs to tabulate (_b3 = bounded bias)")
    a = ap.parse_args()
    df = load(a.res)
    df = df[(df.tag == "") | (df.tag == a.met_tag)]
    df = df[~((df.wind == "met") & (df.tag != a.met_tag) & (df.affine == 0) & (df.N == 0))] if a.met_tag else df
    g = df.groupby(["N", "wind", "affine", "model"])
    print(g[STATS + ["fitR", "kappa"]].mean().round(3).join(g.size().rename("n")).to_string())
    lines = []
    for wind in ["met", "learned"]:
        for model in ["puff", "dense", "comlp", "colr"]:
            for aff in a.affine:
                s = df[(df.N == 0) & (df.wind == wind) & (df.model == model) & (df.affine == aff)]
                if s.empty:
                    continue
                cells = [NAMES[model] + (" (affine)" if aff else ""), WIND[wind], f"{int(s.P.median()):,}",
                         pm(s.NMSE, "{:.1f}"), pm(s.R, "{:.2f}"), pm(s.FB, "{:.2f}"), pm(s.FMS, "{:.0f}"),
                         pm(s.KSP, "{:.0f}"), pm(s.RANK, "{:.2f}")]
                lines.append(" & ".join(cells) + r" \\")
        lines.append(r"\midrule")
    with open(os.path.join(a.paper, a.name), "w") as f:
        f.write("\n".join(lines[:-1]) + "\n")
    sp = df[(df.wind == "met") & (df.affine == 0)].groupby(["model", "N"]).RANK.agg(["mean", "std", "size"])
    with open(os.path.join(a.paper, "tab_etex_sparse.tex"), "w") as f:
        for model in ["dense", "comlp", "colr"]:
            cells = [NAMES[model]] + [pm(df[(df.wind == "met") & (df.affine == 0) & (df.model == model) & (df.N == n)].RANK,
                                         "{:.2f}") if ((df.model == model) & (df.N == n)).any() else "--" for n in [0, 40, 20]]
            f.write(" & ".join(cells) + r" \\" + "\n")
    print("\n--- RANK vs number of fit stations (0 = all)\n" + sp.round(2).to_string())


if __name__ == "__main__":
    main()
