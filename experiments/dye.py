"""Real river dye-tracer forecasting (USGS releases, dye_data.py): observe the full breakthrough curves at the first two
stations, forecast the curves at every station further downstream.

PDE: c_t + U c_x = D c_xx - mu c on the reach (1D, constant unknown U, D, mu). Models (same data, same initial
velocity U0 = distance / peak-travel-time between stations 1 and 2):
  persist : station-2 curve shifted by the travel time at U0 (lag-and-shift persistence)
  ade     : classical analytic 1D advection-dispersion solution for an instantaneous release (Fickian), least squares
  pinn    : fixed-frame PINN  MLP(t, x)
  frame   : transport-frame network MLP(t, x - X(t)), X = U t, U shared with the residual (ours)
  colr    : transport-frame low-rank network sum_r a_r(t) phi_r(x - U t) (ours)
Metrics per target station: Nash-Sutcliffe efficiency (NSE), relative L2, peak-time error (h), peak-magnitude error.
    ../.venv/bin/python dye.py --event umor --model frame --seed 0
"""
import argparse, json, math, os, time
import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import least_squares

torch.set_num_threads(1)
HERE = os.path.dirname(os.path.abspath(__file__))


def load(event, n_obs=2, n_sub=300):
    z = np.load(os.path.join(HERE, "data", "dye", "events.npz"))
    js = sorted({int(k.split("/")[1]) for k in z.files if k.startswith(event + "/")})
    st = [(float(z[f"{event}/{j}/x"][0]), z[f"{event}/{j}/t"], z[f"{event}/{j}/c"]) for j in js]
    obs, tgt = st[:n_obs], st[n_obs:]
    sub = lambda t, c: (t[:: max(1, len(t) // n_sub)], c[:: max(1, len(t) // n_sub)])
    return [(x,) + sub(t, c) for x, t, c in obs], tgt


def metrics(p, o, t):
    p = np.clip(p, 0, None)
    nse = 1 - ((p - o) ** 2).sum() / ((o - o.mean()) ** 2).sum()
    rl2 = np.linalg.norm(p - o) / np.linalg.norm(o)
    return dict(nse=float(nse), rel_l2=float(rl2), peak_t_err=float(abs(t[np.argmax(p)] - t[np.argmax(o)])),
                peak_c_err=float(abs(p.max() - o.max()) / o.max()))


def ade_curve(th, x, t):
    A, x0, t0, U, D, mu = th
    tau = np.clip(t - t0, 1e-6, None)
    return A / np.sqrt(tau) * np.exp(-(x - x0 - U * tau) ** 2 / (4 * abs(D) * tau) - abs(mu) * tau) * (t > t0)


class Net(nn.Module):
    def __init__(self, kind, U0, D0, L, T, width=64, depth=4, R=8):
        super().__init__()
        self.kind, self.L, self.T = kind, L, T
        self.U = nn.Parameter(torch.tensor(float(U0 * T / L)))            # scaled units
        self.logD = nn.Parameter(torch.tensor(math.log(D0 * T / L ** 2)))
        self.mu = nn.Parameter(torch.tensor(0.0))

        def mlp(i, o, w, d):
            layers = []
            for k in range(d):
                layers += [nn.Linear(i if k == 0 else w, w), nn.Tanh()]
            return nn.Sequential(*layers, nn.Linear(w, o))
        if kind in ("pinn", "frame"):
            self.net = mlp(2, 1, width, depth)
        else:
            self.phi = mlp(1, R, 32, 2); self.a = mlp(1, R, 16, 2)

    def forward(self, x, t):                                              # scaled x in [0,1], t in [0,1]
        if self.kind == "pinn":
            z = self.net(torch.stack([t, 2 * x - 1], -1))[..., 0]
        else:
            xi = (x - self.U * t) * 4.0                                       # frame coordinate, O(1)
            if self.kind == "frame":
                z = self.net(torch.stack([t, xi], -1))[..., 0]
            else:
                z = (self.a(t[:, None]) * self.phi(xi[:, None])).sum(-1)
        return nn.functional.softplus(z)

    def residual(self, x, t):
        x = x.clone().requires_grad_(True); t = t.clone().requires_grad_(True)
        u = self(x, t)
        g = lambda a, b: torch.autograd.grad(a.sum(), b, create_graph=True)[0]
        ux = g(u, x)
        return g(u, t) + self.U * ux - self.logD.exp() * g(ux, x) + self.mu * u


def run(a):
    obs, tgt = load(a.event)
    L = max(x for x, _, _ in obs + tgt) * 1.05
    T = max(float(t.max()) for _, t, _ in obs + tgt)
    (x1, t1, c1), (x2, t2, c2) = obs
    U0 = (x2 - x1) / (t2[np.argmax(c2)] - t1[np.argmax(c1)])          # common initial velocity (peak travel time)
    var = lambda t, c: np.sum(c * (t - np.sum(c * t) / c.sum()) ** 2) / c.sum()
    D0 = max(U0 ** 2 * (var(t2, c2) - var(t1, c1)) / (2 * (t2[np.argmax(c2)] - t1[np.argmax(c1)])), 1e-3)
    scale = max(c.max() for _, _, c in obs)
    t0 = time.time(); preds = {}
    if a.model == "persist":
        for x, t, c in tgt:
            preds[x] = np.interp(t - (x - x2) / U0, t2, c2, left=0, right=0)
    elif a.model == "ade":
        X = np.concatenate([np.full(len(t), x) for x, t, _ in obs]); Tt = np.concatenate([t for _, t, _ in obs])
        C = np.concatenate([c for _, _, c in obs])
        th0 = [c1.max() * math.sqrt(max(t1[np.argmax(c1)], 0.1)), 0.0, 0.0, U0, D0, 0.0]
        f = least_squares(lambda th: ade_curve(th, X, Tt) - C, th0, max_nfev=5000)
        for x, t, c in tgt:
            preds[x] = ade_curve(f.x, x, t)
    else:
        torch.manual_seed(a.seed)
        m = Net(a.model, U0, D0, L, T)
        xd = torch.tensor(np.concatenate([np.full(len(t), x / L) for x, t, _ in obs]), dtype=torch.float32)
        td = torch.tensor(np.concatenate([t / T for _, t, _ in obs]), dtype=torch.float32)
        yd = torch.tensor(np.concatenate([c / scale for _, _, c in obs]), dtype=torch.float32)
        tmin = min(float(t.min()) for _, t, _ in obs) / T
        opt = torch.optim.Adam(m.parameters(), lr=a.lr)
        sch = torch.optim.lr_scheduler.StepLR(opt, a.steps // 3, 0.3)
        for it in range(a.steps):
            opt.zero_grad()
            xc = torch.rand(a.n_coll); tc = tmin + (1 - tmin) * torch.rand(a.n_coll)
            loss = ((m(xd, td) - yd) ** 2).mean() + a.lam * (m.residual(xc, tc) ** 2).mean()
            loss.backward(); opt.step(); sch.step()
        with torch.no_grad():
            for x, t, c in tgt:
                preds[x] = m(torch.full((len(t),), x / L), torch.tensor(t / T, dtype=torch.float32)).numpy() * scale
    res = dict(event=a.event, model=a.model, seed=a.seed, U0=U0, D0=D0, train_time_s=time.time() - t0,
               stations={f"{x:.2f}": metrics(preds[x], c, t) for x, t, c in tgt})
    if a.model not in ("persist", "ade"):
        res["U_hat"] = float(m.U.item() * L / T); res["D_hat"] = float(m.logD.exp().item() * L ** 2 / T)
    res["mean_nse"] = float(np.mean([v["nse"] for v in res["stations"].values()]))
    res["mean_rel_l2"] = float(np.mean([v["rel_l2"] for v in res["stations"].values()]))
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, f"{a.event}_{a.model}_s{a.seed}.json"), "w"), indent=1)
    extra = {"U_hat": round(res["U_hat"], 3)} if "U_hat" in res else {}
    print(json.dumps(dict({k: res[k] for k in ("event", "model", "seed", "mean_nse", "mean_rel_l2")}, U0=round(U0, 3), **extra)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--event", default="umor", choices=["umor", "ysr", "bpr"])
    p.add_argument("--model", default="frame", choices=["persist", "ade", "pinn", "frame", "colr"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--lam", type=float, default=0.1)
    p.add_argument("--n_coll", type=int, default=2048)
    p.add_argument("--out", default="results_dye")
    run(p.parse_args())
