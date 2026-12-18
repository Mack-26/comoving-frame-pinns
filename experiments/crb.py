"""Cramér–Rao check for wind and diffusivity identification (Proposition 4).

PDE-constrained bound: the observations are u(x_i, t_i; theta) + noise, with u the exact solution of the transport
equation and theta = (c, kappa, A1, x1, w1, A2, x2, w2) -- wind, diffusivity and the 6 parameters of the (unknown)
two-Gaussian initial condition. Fisher information I = J^T J / sigma^2 (J by central differences at the sensors);
any unbiased estimator has var(c_hat) >= [I^-1]_cc. Also reported: the known-shape bound 1/sqrt(I_cc).
    ../.venv/bin/python crb.py --res results --out ../paper/tab_crb.tex
"""
import argparse, glob, json
import numpy as np
import study

TWO_PI = 2 * np.pi


def field(theta, x, t):
    c, kap, A1, x1, w1, A2, x2, w2 = theta
    g = lambda x0, w: sum(np.exp(-((x - x0 + s) ** 2) / (2 * w ** 2)) for s in (-1, 0, 1))
    u0 = A1 * g(x1, w1) + A2 * g(x2, w2)
    k = TWO_PI * np.fft.fftfreq(len(x), d=1.0 / len(x))
    ph = np.exp(-1j * k[None, :] * c * t[:, None] - kap * k[None, :] ** 2 * t[:, None])
    return np.real(np.fft.ifft(np.fft.fft(u0)[None, :] * ph, axis=1))


def fisher(c, kappa, xg, tt, sens, sig):
    th = np.array([c, kappa, 1.0, 0.25, 0.05, 0.6, 0.6, 0.08])
    J = []
    for j in range(len(th)):
        h = 1e-6 * max(1, abs(th[j])); tp, tm = th.copy(), th.copy(); tp[j] += h; tm[j] -= h
        J.append(((field(tp, xg, tt) - field(tm, xg, tt)) / (2 * h))[:, sens].ravel())
    J = np.array(J).T
    return J.T @ J / sig ** 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results")
    ap.add_argument("--out", default="../paper/tab_crb.tex")
    a = ap.parse_args()
    args = study.parser().parse_args([])
    rows, lines = [], []
    for c in [0.5, 1.0, 2.0, 4.0, 8.0]:
        args.c = c
        (xg, tg, ug), _, (sens, tidx, _) = study.make_data(args)
        sig = args.noise * np.abs(ug).max()
        I = fisher(c, args.kappa, xg, tg[tidx], sens, sig)
        Iinv = np.linalg.inv(I)
        crb = float(np.sqrt(Iinv[0, 0])); crb_known = float(1 / np.sqrt(I[0, 0]))
        crb_kappa_rel = float(np.sqrt(Iinv[1, 1]) / args.kappa)
        r = {"c": c, "crb_std": crb, "crb_known_shape": crb_known, "crb_kappa_rel": crb_kappa_rel}
        for model, key in [("colr+fs", "colr"), ("dense+fs", "dense"), ("frame_mlp+fs", "comlp")]:
            R = [json.load(open(f)) for f in sorted(glob.glob(f"{a.res}/{model}_c{c}_a0.0_n0.02_S8_s[0-9].json"))]
            ch = np.array([z["c_hat"] for z in R])
            r[f"{key}_kappa_rmse_rel"] = float(np.sqrt(np.mean([z["kappa_relerr"] ** 2 for z in R]))) if R else float("nan")
            r[f"{key}_rmse"] = float(np.sqrt(np.mean((ch - c) ** 2))) if len(ch) else float("nan")
            r[f"{key}_std"] = float(np.std(ch)) if len(ch) else float("nan")
            r[f"{key}_n"] = len(ch)
        rows.append(r)
        lines.append(f"{c:g} & {crb:.1e} & {r['colr_rmse']:.1e} & {r['colr_rmse'] / crb:.2f} & {r['dense_rmse']:.1e} & "
                     f"{100 * crb_kappa_rel:.1f} & {100 * r['colr_kappa_rmse_rel']:.1f} \\\\")
    open(a.out, "w").write("\n".join(lines) + "\n")
    json.dump(rows, open(a.out.replace(".tex", ".json"), "w"), indent=1)
    for r in rows:
        print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})


if __name__ == "__main__":
    main()
