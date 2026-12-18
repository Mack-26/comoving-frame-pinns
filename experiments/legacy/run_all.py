"""Launch every configuration of the CPAL experiment in parallel. Skips configs whose JSON already exists.

    ../.venv/bin/python run_all.py --out results --workers 10 [--quick]
"""
import argparse, itertools, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable


def configs(seeds, quick):
    cs = [1.0, 4.0]
    noise = 0.02
    # 1) main table: every model, two advection strengths
    for m, c, s in itertools.product(["data_only", "dense", "small", "pruned", "lowrank", "conservative"], cs, seeds):
        yield m, dict(c=c, noise=noise, seed=s), ""
    if quick:
        return
    # 2) parameter-count sweeps (headline figure: forecast error vs. parameters), c = 1 and 4
    for c, s in itertools.product(cs, seeds[:3]):
        for r in [1, 2, 8, 16]:
            yield "lowrank", dict(c=c, noise=noise, seed=s, rank=r), f"_r{r}"
        for sp in [0.5, 0.75, 0.95, 0.98]:
            sched = [x for x in [0.5, 0.75, 0.9, 0.95, 0.98] if x <= sp]
            yield "pruned", dict(c=c, noise=noise, seed=s, prune_schedule=sched), f"_sp{int(sp*100)}"
        for w in [8, 16, 32]:
            yield "dense", dict(c=c, noise=noise, seed=s, width=w, sindy=0), f"_w{w}"
    # 3) noise robustness for the main models, c = 1
    for m, nz, s in itertools.product(["dense", "lowrank", "conservative", "pruned"], [0.0, 0.05, 0.1], seeds[:3]):
        yield m, dict(c=1.0, noise=nz, seed=s), ""


def cmd(model, kw, tag, out):
    a = [PY, os.path.join(HERE, "parsimony_ade.py"), "--model", model, "--out", out, "--tag", tag]
    for k, v in kw.items():
        if isinstance(v, list):
            a += [f"--{k}"] + [str(x) for x in v]
        else:
            a += [f"--{k}", str(v)]
    return a


def done(model, kw, tag, out):
    return os.path.exists(os.path.join(out, f"{model}{tag}_c{kw['c']}_n{kw['noise']}_s{kw['seed']}.json"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    todo = [c for c in configs(list(range(a.seeds)), a.quick) if not done(*c, a.out)]
    print(f"{len(todo)} runs to do", flush=True)
    os.makedirs(os.path.join(a.out, "logs"), exist_ok=True)

    def go(c):
        model, kw, tag = c
        name = f"{model}{tag}_c{kw['c']}_n{kw['noise']}_s{kw['seed']}"
        with open(os.path.join(a.out, "logs", name + ".log"), "w") as log:
            r = subprocess.run(cmd(model, kw, tag, a.out), stdout=log, stderr=subprocess.STDOUT)
        print(f"{'ok ' if r.returncode == 0 else 'ERR'} {name}", flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(go, todo))


if __name__ == "__main__":
    main()
