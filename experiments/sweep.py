"""Launch the full CoLR-PINN study with a bounded worker pool; skips configs whose result JSON exists.

    .venv/bin/python sweep.py --exp all --out results --workers 40
"""
import argparse, itertools, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor

ONE_THREAD = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}

HERE = os.path.dirname(os.path.abspath(__file__))

MAIN_MODELS = [  # (model, frame_search)
    ("data_only", 0), ("dense", 0), ("dense", 1), ("dense_ff", 1), ("small", 1), ("lowrank", 1),
    ("pruned", 1), ("sep", 1), ("frame_mlp", 1), ("colr", 0), ("colr", 1),
]


def exp_configs(exp, seeds):
    S = list(range(seeds))
    if exp in ("peclet", "all"):      # E1: advection-speed sweep (headline)
        for (m, fs), c, s in itertools.product(MAIN_MODELS, [0.5, 1.0, 2.0, 4.0, 8.0], S):
            yield dict(model=m, frame_search=fs, c=c, seed=s)
    if exp in ("wind", "all"):        # E2: time-varying (diurnal) wind, sparse harmonic dictionary
        for (m, fs), s in itertools.product([("data_only", 0), ("dense", 1), ("dense_ff", 1), ("sep", 1),
                                             ("frame_mlp", 1), ("colr", 1)], S):
            yield dict(model=m, frame_search=fs, c=2.0, amp=1.5, n_harm=1, l1_wind=1e-5, seed=s)   # known diurnal period
            if m != "data_only":   # identifiability ablation: 3 harmonics from half a period
                yield dict(model=m, frame_search=fs, c=2.0, amp=1.5, n_harm=3, l1_wind=1e-5, seed=s, tag="_J3")
    if exp in ("robust", "all"):      # E3: noise and sensor count at c = 4
        for (m, fs), s in itertools.product([("dense", 1), ("dense_ff", 1), ("frame_mlp", 1), ("colr", 1)], S[:3]):
            for nz in [0.0, 0.05, 0.1]:
                yield dict(model=m, frame_search=fs, c=4.0, noise=nz, seed=s)
            for ns in [4, 16]:
                yield dict(model=m, frame_search=fs, c=4.0, n_sensors=ns, seed=s)
    if exp in ("peclet", "all"):      # E1b: classical reference and oracle wind
        for c, s in itertools.product([0.5, 1.0, 2.0, 4.0, 8.0], S):
            yield dict(model="var", frame_search=1, c=c, seed=s)
            yield dict(model="colr", frame_search=1, c=c, seed=s, oracle=1, tag="_oracle")
        for c, s in itertools.product([1.0, 4.0, 8.0], S[:3]):   # basis ablation: fixed Fourier spatial basis
            yield dict(model="colr", frame_search=1, c=c, seed=s, basis="fourier", tag="_fourier")
    if exp in ("causal", "all"):      # causal-training baselines (Wang et al., CMAME 2024)
        for m, c, s in itertools.product(["dense", "dense_ff"], [0.5, 1.0, 2.0, 4.0, 8.0], S):
            yield dict(model=m, frame_search=1, c=c, seed=s, causal=1, tag="_causal")
    if exp in ("misspec", "all"):     # E5: spatially varying diffusivity + deposition (no closed form)
        for m, s in itertools.product(["dense", "dense_ff", "sep", "frame_mlp", "colr", "var"], S):
            yield dict(model=m, frame_search=1, c=4.0, kappa_amp=0.5, mu=0.5, n_kharm=2, learn_mu=1, l1_wind=1e-5, seed=s)
        for m, s in itertools.product(["colr", "var"], S):   # same, with the misspecified constant-kappa, no-decay model
            yield dict(model=m, frame_search=1, c=4.0, kappa_amp=0.5, mu=0.5, seed=s, tag="_misspec")
    if exp in ("seeds10", "all"):     # seeds 5-9 at c = 4 for the headline table (Holm-corrected Mann-Whitney needs n >= 6)
        for (m, fs), s in itertools.product(MAIN_MODELS, range(5, 10)):
            yield dict(model=m, frame_search=fs, c=4.0, seed=s)
        for s in range(5, 10):
            yield dict(model="var", frame_search=1, c=4.0, seed=s)
            yield dict(model="colr", frame_search=1, c=4.0, seed=s, oracle=1, tag="_oracle")
            for m in ["dense", "dense_ff"]:
                yield dict(model=m, frame_search=1, c=4.0, seed=s, causal=1, tag="_causal")
    if exp in ("offgrid", "all"):     # off-grid speeds and random sensor layouts (results files back the text claims)
        for (m, fs), c, s in itertools.product([("dense", 1), ("frame_mlp", 1), ("colr", 1)], [1.37, 2.71, 4.13], S):
            yield dict(model=m, frame_search=fs, c=c, seed=s, tag="_offgrid")
        for (m, fs), ls in itertools.product([("dense", 1), ("colr", 1)], [1, 2, 3, 4, 5]):
            yield dict(model=m, frame_search=fs, c=4.13, seed=0, layout_seed=ls, tag=f"_layout{ls}")
    if exp in ("rank", "all"):        # E4: rank sweep (parsimony frontier)
        for m, c, R, s in itertools.product(["colr", "sep"], [1.0, 4.0], [1, 2, 4, 16], S[:3]):
            yield dict(model=m, frame_search=1, c=c, R=R, seed=s, tag=f"_R{R}")
        for c, w, s in itertools.product([1.0, 4.0], [8, 16, 32], S[:3]):
            yield dict(model="dense_ff", frame_search=1, c=c, width=w, seed=s, tag=f"_w{w}", sindy=0)


def name(cfg):
    d = dict(amp=0.0, noise=0.02, n_sensors=8, tag="", kappa_amp=0.0, mu=0.0)
    d.update(cfg)
    n = (f"{d['model']}{'+fs' if d['frame_search'] else ''}{d['tag']}_c{float(d['c'])}_a{float(d['amp'])}"
         f"_n{float(d['noise'])}_S{d['n_sensors']}_s{d['seed']}")
    if d["kappa_amp"] or d["mu"]:
        n += f"_ka{float(d['kappa_amp'])}_mu{float(d['mu'])}"
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="all")
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    ap.add_argument("--workers", type=int, default=40)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    todo, seen = [], set()
    for cfg in exp_configs(a.exp, a.seeds):
        n = name(cfg)
        if n in seen or os.path.exists(os.path.join(a.out, n + ".json")):
            continue
        seen.add(n); todo.append((n, cfg))
    print(f"{len(todo)} runs to do", flush=True)
    if a.dry:
        return
    os.makedirs(os.path.join(a.out, "logs"), exist_ok=True)

    def go(item):
        n, cfg = item
        cmd = [sys.executable, os.path.join(HERE, "study.py"), "--out", a.out]
        for k, v in cfg.items():
            cmd += [f"--{k}", str(v)]
        with open(os.path.join(a.out, "logs", n + ".log"), "w") as log:
            r = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=ONE_THREAD)
        print(("ok  " if r.returncode == 0 else "ERR ") + n, flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(go, todo))
    print("SWEEP DONE", flush=True)


if __name__ == "__main__":
    main()
