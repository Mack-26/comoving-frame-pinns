"""Table for the flow-map appendix (flowmap.py results): forecast error and velocity error on non-uniform flows.
    ../.venv/bin/python flow_analyze.py --res results_flow --out ../paper/tab_flow.tex
"""
import argparse, glob, json
import numpy as np

ROWS = [("dense", "_ffs", "PINN (fixed frame)"), ("colr", "_ffs", r"\colr{} (uniform frame)"),
        ("fmlr", "_ffs", "Flow-map low-rank, learned flow"), ("fmlr", "_oracle", "Flow-map low-rank, true flow")]
FLOWS = [("swirl", 1.0), ("swirl", 2.0), ("shear", 1.0), ("shear", 2.0)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results_flow"); ap.add_argument("--out", default="../paper/tab_flow.tex")
    a = ap.parse_args()
    R = [json.load(open(f)) for f in glob.glob(f"{a.res}/*.json")]
    lines = []
    for model, tag, label in ROWS:
        cells = [label]
        for flow, amp in FLOWS:
            g = [r for r in R if r["model"] == model and r["tag"] == tag and r["flow"] == flow
                 and (r["A"] if flow == "swirl" else r["s"]) == amp]
            fc = np.array([r["err_extrap"] for r in g])
            cells.append(f"{fc.mean():.2f}" if len(g) else "--")
        lines.append(" & ".join(cells) + r" \\")
    open(a.out, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
