"""Generate paper/numbers.tex: every result number quoted in the paper text, as LaTeX macros computed from result files.
The text must use these macros (\\N...) instead of typed numbers, so text, tables and data cannot drift apart.
    ../.venv/bin/python paper_numbers.py      # writes ../paper/numbers.tex and prints a summary
Conventions: errors as percentages with 1 decimal ("1.1"), means over seeds; sample counts are reported alongside.
"""
import glob, json, math, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "paper", "numbers.tex")
M = {}


def J(pattern):
    return [json.load(open(f)) for f in glob.glob(os.path.join(HERE, pattern))]


def base1d(model, c, tag=""):
    """1D main setting (8 sensors, 2% noise, constant wind)."""
    R = J(f"results/{model}+fs{tag}_c{c}_a0.0_n0.02_S8_s[0-9].json")
    return [r for r in R if not r.get("kappa_amp_true") and not r.get("mu_true")]


def pct(x, nd=1):
    return f"{100 * x:.{nd}f}"


WORDS = {"30": "Thirty", "50": "Fifty", "100": "Hundred", "200": "TwoHundred"}


def put(name, val):
    for k in sorted(WORDS, key=len, reverse=True):
        name = name.replace(k, WORDS[k])
    assert name.isalpha(), f"LaTeX macro names must be letters only: {name}"
    M[name] = val


def sci(v):
    m, e = f"{v:.1e}".split("e")
    return f"{m}\\times10^{{{int(e)}}}"


# ---------------------------------------------------------------- 1D (8 sensors), per model and speed
CS = [(4.0, "Four"), (8.0, "Eight"), (1.0, "One"), (0.5, "Half"), (2.0, "Two")]
for key, model, tag in [("Colr", "colr", ""), ("Comlp", "frame_mlp", ""), ("Pinn", "dense", ""), ("Ff", "dense_ff", ""),
                        ("Causal", "dense", "_causal"), ("Lpinn", "lpinn", ""), ("LpinnTuned", "lpinn", "_lr2e-3"),
                        ("Tinn", "tinn", ""), ("SepTff", "sep", "_tff32"), ("FrameTinn", "frame_tinn", ""),
                        ("FrameFf", "frame_ff", ""), ("FrameSmall", "frame_small", ""), ("FrameLowrank", "frame_lowrank", ""),
                        ("Small", "small", ""), ("Lowrank", "lowrank", ""), ("Var", "var", "")]:
    for c, cs in CS:
        R = base1d(model, c, tag)
        if R:
            e = np.array([r["err_extrap"] for r in R])
            put(f"N{key}Fc{cs}", pct(e.mean()))
            put(f"N{key}Seeds{cs}", str(len(R)))
fixed = ["dense", "dense_ff", "small", "lowrank", "pruned", "sep"]
vals = [np.mean([r["err_extrap"] for r in base1d(m, 4.0)]) for m in fixed if base1d(m, 4.0)]
put("NMinFixedFcFour", pct(min(vals), 0))
pd_, pc_ = base1d("dense", 4.0)[0]["n_params"], base1d("colr", 4.0)[0]["n_params"]
put("NParamRatio", f"{pd_ / pc_:.1f}")

# ---------------------------------------------------------------- convection
C = J("results_conv/*.json")


def conv(mode, model, beta, tag=""):
    v = [r["rMAE"] for r in C if r["mode"] == mode and r.get("model", "") == model and float(r["beta"]) == beta
         and r.get("tag", "") == tag and not r.get("fp64")]
    return (np.mean(v), len(v)) if v else (np.nan, 0)


for b in (30, 50, 100, 200):
    for mode in ("forward", "inverse"):
        v, n = conv(mode, "colr", b)
        if n:
            put(f"NConvColr{mode.title()}{b}", sci(v))
            put(f"NConvColr{mode.title()}{b}Seeds", str(n))
rr = [r["rRMSE"] for r in C if r["mode"] == "forward" and r.get("model") == "colr" and float(r["beta"]) == 200]
if rr:
    put("NConvColrForwardTwoHundredRelL", sci(np.mean(rr)))
bhm = {}
for r in C:
    if r["mode"] == "inverse" and r.get("model") == "colr":
        bhm.setdefault(float(r["beta"]), []).append(r["beta_hat"] - r["beta"])
put("NConvBetaMeanErrMax", f"{max(abs(np.mean(v)) for v in bhm.values()):.3f}")
bh = [abs(r["beta_hat"] - r["beta"]) for r in C if r["mode"] == "inverse" and r.get("model") == "colr"]
if bh:
    put("NConvBetaErrMax", f"{max(bh):.3f}")

# ---------------------------------------------------------------- plug-in summary (c = 4) and significance count
from scipy.stats import mannwhitneyu
PAIRS = [("dense", "", "frame_mlp", ""), ("dense_ff", "", "frame_ff", ""), ("small", "", "frame_small", ""),
         ("lowrank", "", "frame_lowrank", ""), ("tinn", "", "frame_tinn", ""), ("sep", "_tff32", "colr", "")]
fx4, fr4, nsig, ntot = [], [], 0, 0
for a_, at, b_, bt in PAIRS:
    for c, _ in CS:
        A = np.array([r["err_extrap"] for r in base1d(a_, c, at)]); B = np.array([r["err_extrap"] for r in base1d(b_, c, bt)])
        if len(A) and len(B):
            ntot += 1; nsig += mannwhitneyu(B, A, alternative="less").pvalue < 0.05
            if c == 4.0:
                fx4.append(A.mean()); fr4.append(B.mean())
put("NPlugArch", str(len(PAIRS)))
# matched pairs only (exclude separable+temporal-Fourier -> CoLR, which differ in more than the frame)
mx4 = []; mr4 = []; msig = 0; mtot = 0
for a_, at, b_, bt in PAIRS[:-1]:
    for c, _ in CS:
        A = np.array([r["err_extrap"] for r in base1d(a_, c, at)]); B = np.array([r["err_extrap"] for r in base1d(b_, c, bt)])
        if len(A) and len(B):
            mtot += 1; msig += mannwhitneyu(B, A, alternative="less").pvalue < 0.05
            if c == 4.0:
                mx4.append(A.mean()); mr4.append(B.mean())
put("NMatchArch", str(len(PAIRS) - 1)); put("NMatchSig", str(msig)); put("NMatchTot", str(mtot))
# Holm correction across all matched architecture-speed pairs
pv = []
for a_, at, b_, bt in PAIRS[:-1]:
    for c, _ in CS:
        A = np.array([r["err_extrap"] for r in base1d(a_, c, at)]); B = np.array([r["err_extrap"] for r in base1d(b_, c, bt)])
        if len(A) and len(B):
            pv.append(mannwhitneyu(B, A, alternative="less").pvalue)
pv = sorted(pv); holm = 0
for i_, p_ in enumerate(pv):
    if p_ <= 0.05 / (len(pv) - i_):
        holm += 1
    else:
        break
put("NMatchSigHolm", str(holm))
put("NMatchFixedMinFour", pct(min(mx4), 0)); put("NMatchFixedMaxFour", pct(max(mx4), 0))
put("NMatchFrameMinFour", pct(min(mr4))); put("NMatchFrameMaxFour", pct(max(mr4)))
put("NPlugSig", str(nsig)); put("NPlugTot", str(ntot))
put("NPlugFixedMinFour", pct(min(fx4), 0)); put("NPlugFixedMaxFour", pct(max(fx4), 0))
put("NPlugFrameMinFour", pct(min(fr4))); put("NPlugFrameMaxFour", pct(max(fr4)))

# ---------------------------------------------------------------- spectral bias (time networks)
sb = json.load(open(os.path.join(HERE, "..", "paper", "figures", "spectral_bias.json")))
tn = sb["time net 1-16-16-1"]
fit_ok = [float(nu) for nu, v in tn.items() if np.mean([z[0] for z in v]) < 0.05]
put("NSpecMaxFreq", f"{max(fit_ok):g}")
put("NSpecFailFreq", f"{min(float(nu) for nu, v in tn.items() if np.mean([z[0] for z in v]) > 0.5):g}")
put("NSpecExtrapMin", pct(min(np.mean([z[1] for z in v]) for net in sb.values() for v in net.values()), 0))
put("NSpecFailFreqWide", f"{min(float(nu) for nu, v in sb['PINN width 4x64'].items() if np.mean([z[0] for z in v]) > 0.5):g}")
K = math.sqrt(math.log(1 / 1e-2) / 2) / (math.pi * 0.05)
for c, cs in CS:
    put(f"NFreqNeed{cs}", f"{K * c:.0f}")

# ---------------------------------------------------------------- Cramer-Rao table summary
cr = json.load(open(os.path.join(HERE, "..", "paper", "tab_crb.json")))
rat = [r["colr_rmse"] / r["crb_std"] for r in cr]
put("NCrbRatioMin", f"{min(rat):.1f}"); put("NCrbRatioMax", f"{max(rat):.1f}")
kr = [r["colr_kappa_rmse_rel"] / r["crb_kappa_rel"] for r in cr]
put("NCrbKappaRatioMin", f"{min(kr):.1f}"); put("NCrbKappaRatioMax", f"{max(kr):.1f}")

# ---------------------------------------------------------------- diagnostic (true wind, dense data)
D = J("results_diag/*.json")
def diag(model, tag):
    v = [r for r in D if r["model"] == model and r.get("tag", "") == tag]
    return np.mean([r["err_interp"] for r in v]), np.mean([r["err_extrap"] for r in v])
put("NDiagFixedWindow", f"{diag('sep', '_diagR64')[0]:.2f}")
put("NDiagTffFc", pct(diag("sep", "_diagR16_tff32")[1]))
put("NDiagColrFc", pct(diag("colr", "_diagR8")[1]))

# ---------------------------------------------------------------- 2D (lambda = 0.1, no selection)
T2 = J("results2d/*.json")
def two(model, tag, real, key="err_extrap"):
    v = [r[key] for r in T2 if r["model"] == model and r.get("tag", "") == tag and bool(r.get("real_wind")) == real]
    return np.mean(v)
put("NTwoColrReal", pct(two("colr", "_lam0.1", True), 0)); put("NTwoPinnReal", pct(two("dense", "_lam0.1", True), 0))
put("NTwoComlpReal", pct(two("frame_mlp", "_lam0.1", True), 0))

# ---------------------------------------------------------------- real tracer data (bounded correction)
import re as _re
rows = open(os.path.join(HERE, "..", "paper", "tab_real.tex")).read()
pers = _re.search(r"Persistence[^&]*& 0 & ([0-9.]+) & [-0-9.]+ & ([0-9.]+)", rows)
put("NPersEtex", pers.group(1)); put("NPersCaptex", pers.group(2))
for key, lab in [("Puff", "Gaussian puff"), ("Pinn", "PINN \\(fixed frame\\)"), ("Comlp", "Co-moving MLP"), ("Colr", "colr")]:
    m_ = _re.search(lab + r"[^&]*& [0-9,]+ & ([0-9.]+)\$\\pm\$[0-9.]+ & [-0-9.]+ & ([0-9.]+) &", rows)
    if m_:
        put(f"NRealEtex{key}", m_.group(1)); put(f"NRealCaptex{key}", m_.group(2))

# ---------------------------------------------------------------- time-varying wind (known period, J=1) and J=3 ablation
W = [r for r in J("results/*_c2.0_a1.5_n0.02_S8_s[0-9].json")]
def wsel(model, tag=""):
    return [r for r in W if r["model"] == model and r.get("tag", "") == tag and r.get("fs")]
cw = wsel("colr")
if cw:
    put("NWindColrFc", pct(np.mean([r["err_extrap"] for r in cw]))); put("NWindColrRmse", f"{np.mean([r['wind_rmse'] for r in cw]):.2f}")
    put("NWindComlpFc", pct(np.mean([r["err_extrap"] for r in wsel("frame_mlp")])))
    put("NWindFixedMin", pct(min(np.mean([r["err_extrap"] for r in wsel(m)]) for m in ("dense", "dense_ff", "sep") if wsel(m))))
    j3 = [np.mean([r["err_extrap"] for r in wsel(m, "_J3")]) for m in ("dense", "dense_ff", "sep", "frame_mlp", "colr") if wsel(m, "_J3")]
    put("NWindJthreeMin", pct(min(j3), 0)); put("NWindJthreeMax", pct(max(j3), 0))

# ---------------------------------------------------------------- misspecified physics (kappa(x), mu)
Ms = J("results/*_c4.0_a0.0_n0.02_S8_s[0-9]_ka0.5_mu0.5.json")
def msel(model, tag=""):
    return [r for r in Ms if r["model"] == model and r.get("tag", "") == tag]
if msel("colr"):
    put("NMisColrFc", pct(np.mean([r["err_extrap"] for r in msel("colr")])))
    put("NMisColrMu", f"{np.mean([r['mu_hat'] for r in msel('colr')]):.2f}")
    put("NMisFixedMin", pct(min(np.mean([r["err_extrap"] for r in msel(m)]) for m in ("dense", "dense_ff", "sep") if msel(m)), 0))
    put("NMisVarKappaAmp", f"{np.mean([r.get('kappa_amp_hat', np.nan) for r in msel('var')]):.2f}")
    mm = [np.mean([r["err_extrap"] for r in msel(m, "_misspec")]) for m in ("colr", "var") if msel(m, "_misspec")]
    put("NMisModelMin", pct(min(mm), 0)); put("NMisModelMax", pct(max(mm), 0))

# ---------------------------------------------------------------- robustness (c = 4)
def rob(model, noise=0.02, S=8):
    R = J(f"results/{model}+fs_c4.0_a0.0_n{noise}_S{S}_s[0-9].json")
    return np.mean([r["err_extrap"] for r in R if not r.get("tag")]) if R else np.nan
put("NRobNoiseZero", pct(rob("colr", 0.0))); put("NRobNoiseTen", pct(rob("colr", 0.1))); put("NRobFourSensors", pct(rob("colr", 0.02, 4)))

# ---------------------------------------------------------------- 2D extras
v2 = [two("var", f"_K{K}", True) for K in (4, 6, 8)]
put("NTwoVarRealMin", pct(min(v2), 0)); put("NTwoVarRealMax", pct(max(v2), 0))
P2 = {m: np.median([r["n_params"] for r in T2 if r["model"] == m]) for m in ("frame_mlp", "colr")}
put("NTwoParamRatio", f"{P2['frame_mlp'] / P2['colr']:.1f}")

# ---------------------------------------------------------------- flow-map appendix
F = J("results_flow/*.json")
orc = {}
for r in F:
    if r["model"] == "fmlr" and r.get("tag") == "_oracle":
        orc.setdefault((r["flow"], r["A"] if r["flow"] == "swirl" else r["s"]), []).append(r["err_extrap"])
om = {k: np.mean(v) for k, v in orc.items()}
mild = [v for k, v in om.items() if not (k[0] == "swirl" and k[1] == 2.0)]
put("NFlowOracleMin", pct(min(mild), 0)); put("NFlowOracleMax", pct(max(mild), 0))
put("NFlowOracleStrong", pct(om.get(("swirl", 2.0), np.nan), 0))

# ---------------------------------------------------------------- PDEBench 1D advection (external benchmark)
import re as _re2
def pdeb(model, beta, S=8):
    out = {}
    for f in glob.glob(os.path.join(HERE, f"results_pdebench/{model}+fs*_pdeb{beta}_i*_c*_S{S}_s0.json")):
        out[int(_re2.search(r"_i(\d+)_", f).group(1))] = json.load(open(f))["err_extrap"]
    return out
fx_, fr_ = [], []
for a_, b_ in [("dense", "frame_mlp"), ("dense_ff", "frame_ff"), ("small", "frame_small"), ("lowrank", "frame_lowrank"),
               ("sep", "colr")]:
    for beta in (1, 4):
        A, B = pdeb(a_, beta), pdeb(b_, beta)
        if A and B:
            fx_.append(np.mean(list(A.values()))); fr_.append(np.mean(list(B.values())))
if fx_:
    put("NPdebFixedMin", pct(min(fx_), 0)); put("NPdebFixedMax", pct(max(fx_), 0))
    put("NPdebFrameMin", pct(min(fr_), 0)); put("NPdebFrameMax", pct(max(fr_), 0))
for beta, w in ((1, "One"), (4, "Four")):
    A, B = pdeb("tinn", beta), pdeb("frame_tinn", beta)
    if A and B:
        put(f"NPdebTinn{w}", pct(np.mean(list(A.values())), 0)); put(f"NPdebFrameTinn{w}", pct(np.mean(list(B.values()))))

# ---------------------------------------------------------------- float64 + L-BFGS and the "every baseline >= x" minimum
fp = J("fp64/dense+fs_fp64_c4.0_*.json")
if fp:
    put("NFpPinnFcFour", pct(np.mean([r["err_extrap"] for r in fp])))
cands = [np.mean([r["err_extrap"] for r in base1d(m, 4.0, t)]) for m, t in
         [("dense", ""), ("dense_ff", ""), ("small", ""), ("lowrank", ""), ("pruned", ""), ("dense", "_causal"),
          ("lpinn", ""), ("lpinn", "_lr2e-3"), ("tinn", "")] if base1d(m, 4.0, t)]
if fp:
    cands.append(np.mean([r["err_extrap"] for r in fp]))
put("NBaselineMinFour", pct(min(cands), 0))

# ---------------------------------------------------------------- compute (median minutes, c = 4)
tc = np.median([r["train_time_s"] for r in base1d("colr", 4.0)]) / 60
tn_ = [r["train_time_s"] for r in J("results/colr_c4.0_a0.0_n0.02_S8_s[0-9].json")]
put("NTimeColr", f"{tc:.1f}")
if tn_:
    put("NTimeNoFs", f"{np.median(tn_) / 60:.1f}"); put("NTimeSearch", f"{tc - np.median(tn_) / 60:.1f}")

# ---------------------------------------------------------------- off-grid wind (true speed not on the search grid)
OG = J("results/colr+fs_offgrid_c*_a0.0_n0.02_S8_s[0-9].json")
if OG:
    put("NOffgridMaxErrC", f"{max(abs(r['c_hat'] - r['c_true']) for r in OG):.3f}")
    put("NOffgridFcMin", pct(min(r["err_extrap"] for r in OG))); put("NOffgridFcMax", pct(max(r["err_extrap"] for r in OG)))
    put("NOffgridRuns", str(len(OG)))

# ---------------------------------------------------------------- PDEBench sensor scaling (figures/pdeb_sensors.json)
ps = json.load(open(os.path.join(HERE, "..", "paper", "figures", "pdeb_sensors.json")))
fixed_dense = [v[0] for k, d in ps.items() if k.startswith(("PINN", "Fourier")) for v in d["fixed"]]
put("NSensFixedMin", pct(min(fixed_dense), 0)); put("NSensFixedMax", pct(max(fixed_dense), 0))
put("NSensFrameSixtyfour", pct(min(d["frame"][-1][0] for d in ps.values()), 0))

# ---------------------------------------------------------------- off-grid vs on-grid search start: same estimate
dd = []
for f in glob.glob(os.path.join(HERE, "results", "colr+fs_c*_a0.0_n0.02_S8_s[0-4].json")):
    g = f.replace(os.sep + "results" + os.sep, os.sep + "results_ongrid" + os.sep)
    if os.path.exists(g):
        dd.append(abs(json.load(open(f))["c_hat"] - json.load(open(g))["c_hat"]))
if dd:
    m_, e_ = f"{max(dd):.1e}".split("e"); put("NOffOnMaxDiff", f"{m_}\\times10^{{{int(e_)}}}")

# ---------------------------------------------------------------- mechanism controls: data-only (lambda=0), raw input
CTRL = [("dense", "", "Dense PINN"), ("dense_ff", "", "Fourier-feature PINN"),
        ("sep", "_tff32", "Separable + temporal FF"), ("dense", "_raw", "Dense PINN, raw $(x,t)$ input"),
        ("frame_mlp", "", "Frame MLP"), ("colr", "", r"\colr{}")]
def _ctrl(m, tag):
    R = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(HERE, "results", f"{m}+fs{tag}_c4.0_a0.0_n0.02_S8_s[0-4].json")))]
    return (100 * np.mean([r["err_interp"] for r in R]), 100 * np.mean([r["err_extrap"] for r in R]), len(R)) if R else None
lines = []
for m, t, lab in CTRL:
    a, b = _ctrl(m, t), _ctrl(m, (t + "_lam0") if t else "_lam0")
    if a and b:
        lines.append(f"{lab} & {a[0]:.1f} & {a[1]:.1f} & {b[0]:.1f} & {b[1]:.1f} \\\\")
        key = {"dense": "Dense", "dense_ff": "FF", "sep": "Sep", "frame_mlp": "FrameMLP", "colr": "Colr"}[m] + ("Raw" if t == "_raw" else "")
        put(f"NCtl{key}Win", f"{a[0]:.0f}"); put(f"NCtl{key}Fc", f"{a[1]:.0f}")
        put(f"NCtl{key}WinZero", f"{b[0]:.0f}"); put(f"NCtl{key}FcZero", f"{b[1]:.0f}")
if lines:
    with open(os.path.join(HERE, "..", "paper", "tab_controls.tex"), "w") as fh:
        fh.write("% generated by experiments/paper_numbers.py\n" + "\n".join(lines) + "\n")

# ---------------------------------------------------------------- write
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w") as f:
    f.write("% generated by experiments/paper_numbers.py -- do not edit by hand\n")
    for k, v in sorted(M.items()):
        f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
for k, v in sorted(M.items()):
    print(f"{k:28s} {v}")
