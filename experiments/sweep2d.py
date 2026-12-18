"""2D study sweep (constant wind + three real-wind windows), bounded pool; skips finished configs.

    .venv/bin/python sweep2d.py --out results2d --workers 16
"""
import argparse, itertools, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor

ONE_THREAD = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}

HERE = os.path.dirname(os.path.abspath(__file__))
WIND = "delhi_wind_2025-11.json"
NN = ["dense", "dense_ff", "sep", "frame_mlp", "colr"]


def configs(seeds):
    S = range(seeds)
    for s, h0 in itertools.product(S, [0, 168, 336]):            # real wind: three 48 h windows (Nov 1, 8, 15)
        base = dict(wind_file=WIND, hour0=h0, kappa=0.0033, seed=s)
        yield dict(base, model="data_only", frame_search=0, tag="")
        for m, lam in itertools.product(NN, [0.1, 1.0]):
            yield dict(base, model=m, lam=lam, tag=f"_lam{lam}")
        for K in [4, 6, 8]:
            yield dict(base, model="var", var_K=K, tag=f"_K{K}")
    for s in S:                                                   # constant wind (3, 1.5): frame search on (cx, cy)
        yield dict(model="data_only", frame_search=0, seed=s, tag="")
        for m, lam in itertools.product(NN, [0.1, 1.0]):
            yield dict(model=m, lam=lam, seed=s, tag=f"_lam{lam}")
        for K in [4, 6, 8]:
            yield dict(model="var", var_K=K, seed=s, tag=f"_K{K}")


def name(c):
    if "wind_file" in c:
        return f"{c['model']}{c['tag']}_real_h{c['hour0']}_wn0.1_S16_s{c['seed']}"
    fs = c.get("frame_search", 1)
    return f"{c['model']}{'+fs' if fs else ''}{c['tag']}_cx3.0_cy1.5_n0.02_S16_s{c['seed']}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results2d")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seeds", type=int, default=5)
    a = ap.parse_args()
    todo = [c for c in configs(a.seeds) if not os.path.exists(os.path.join(a.out, name(c) + ".json"))]
    todo.sort(key=lambda c: "wind_file" not in c)   # fast real-wind runs first
    print(f"{len(todo)} runs to do", flush=True)
    os.makedirs(os.path.join(a.out, "logs"), exist_ok=True)

    def go(c):
        cmd = [sys.executable, os.path.join(HERE, "study2d.py"), "--out", a.out]
        for k, v in c.items():
            cmd += [f"--{k}", str(v)]
        with open(os.path.join(a.out, "logs", name(c) + ".log"), "w") as log:
            r = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=ONE_THREAD)
        print(("ok  " if r.returncode == 0 else "ERR ") + name(c), flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(go, todo))
    print("SWEEP DONE", flush=True)


if __name__ == "__main__":
    main()
