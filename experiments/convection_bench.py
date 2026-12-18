"""Standard 1D convection benchmark (Krishnapriyan et al. 2021; PINNsFormer/PINNMamba/ProPINN/FP64-PINN protocol).

    u_t + beta u_x = 0,  x in [0, 2 pi], t in [0, 1],  u(x, 0) = sin x,  periodic.  Exact: u = sin(x - beta t).
Metrics on a 101 x 101 uniform grid: rMAE = sum|u - u_hat| / sum|u|,  rRMSE = sqrt(sum (u - u_hat)^2 / sum u^2).

Modes
  forward : beta known; losses = residual on a 101x101 collocation grid + initial condition (+ periodic BC for
            fixed-frame models). Directly comparable with published tables.
  inverse : beta unknown; data = n_sensors fixed sensors, t <= t_obs, Gaussian noise; forecast t in (t_obs, 1].
Models: pinn (MLP, fixed frame), colr (co-moving low rank, ours), comlp (co-moving MLP).
"""
import argparse, json, math, os, time

import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(1)


class MLP(nn.Module):
    def __init__(self, d_in, d_out, width, depth):
        super().__init__()
        dims = [d_in] + [width] * depth
        self.h = nn.ModuleList([nn.Linear(dims[i], dims[i + 1]) for i in range(depth)])
        self.o = nn.Linear(width, d_out)

    def forward(self, z):
        for l in self.h:
            z = torch.tanh(l(z))
        return self.o(z)


def emb(z, K=2):  # periodic embedding, period 2 pi
    return torch.cat([f(k * z) for k in range(1, K + 1) for f in (torch.sin, torch.cos)], 1)


class Model(nn.Module):
    def __init__(self, kind, beta0, learn_beta, width=64, depth=4, R=8, periodic_input=True):
        super().__init__()
        self.kind = kind
        self.beta = nn.Parameter(torch.tensor(float(beta0)), requires_grad=learn_beta)
        self.periodic_input = periodic_input
        if kind == "pinn":
            self.net = MLP(1 + (4 if periodic_input else 1), 1, width, depth)
        elif kind == "comlp":
            self.net = MLP(5, 1, width, depth)
        elif kind == "colr":
            self.phi = MLP(4, R, 32, 2)
            self.a = MLP(1, R, 16, 2)

    def forward(self, x, t):
        if self.kind == "pinn":
            xin = emb(x) if self.periodic_input else x
            return self.net(torch.cat([t, xin], 1))
        xi = x - self.beta * t
        if self.kind == "comlp":
            return self.net(torch.cat([t, emb(xi)], 1))
        return (self.a(t) * self.phi(emb(xi))).sum(1, keepdim=True)


def residual(m, x, t):
    x = x.clone().requires_grad_(True); t = t.clone().requires_grad_(True)
    u = m(x, t)
    ut = torch.autograd.grad(u.sum(), t, create_graph=True)[0]
    ux = torch.autograd.grad(u.sum(), x, create_graph=True)[0]
    return ut + m.beta * ux


def metrics(m, beta):
    x = torch.linspace(0, 2 * math.pi, 101, dtype=torch.get_default_dtype())
    t = torch.linspace(0, 1, 101, dtype=torch.get_default_dtype())
    T, X = torch.meshgrid(t, x, indexing="ij")
    with torch.no_grad():
        up = m(X.reshape(-1, 1), T.reshape(-1, 1)).reshape(101, 101).numpy()
    ue = np.sin(X.numpy() - beta * T.numpy())
    out = {"rMAE": float(np.abs(up - ue).sum() / np.abs(ue).sum()),
           "rRMSE": float(np.sqrt(((up - ue) ** 2).sum() / (ue ** 2).sum()))}
    tt = T.numpy()
    for name, mask in [("interp", tt <= 0.5), ("extrap", tt > 0.5)]:
        out[f"rRMSE_{name}"] = float(np.sqrt(((up - ue)[mask] ** 2).sum() / (ue[mask] ** 2).sum()))
    return out


def run(a):
    if a.fp64:
        torch.set_default_dtype(torch.float64)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dt = torch.get_default_dtype()
    learn = a.mode == "inverse"
    beta0 = a.beta if a.mode == "forward" else a.beta_init
    if learn and a.frame_search and a.model in ("colr", "comlp"):
        beta0 = frame_search(a, rng)
    m = Model(a.model, beta0, learn, a.width, a.depth, a.R)
    # collocation: 101 x 101 grid over the full horizon (standard protocol)
    xg = torch.linspace(0, 2 * math.pi, 101, dtype=dt); tg = torch.linspace(0, 1, 101, dtype=dt)
    T, X = torch.meshgrid(tg, xg, indexing="ij"); xc, tc = X.reshape(-1, 1), T.reshape(-1, 1)
    x0 = xg.reshape(-1, 1); t0 = torch.zeros_like(x0); u0 = torch.sin(x0)
    if learn:
        srng = np.random.default_rng(1234)
        xs = np.sort(srng.uniform(0, 2 * math.pi, a.n_sensors))
        ts = np.linspace(0, a.t_obs, int(a.t_obs / 0.02) + 1)
        TS, XS = np.meshgrid(ts, xs, indexing="ij")
        ys = np.sin(XS - a.beta * TS) + a.noise * rng.standard_normal(XS.shape)
        xd = torch.tensor(XS.reshape(-1, 1), dtype=dt); td = torch.tensor(TS.reshape(-1, 1), dtype=dt)
        yd = torch.tensor(ys.reshape(-1, 1), dtype=dt)

    def loss_fn():
        L = (residual(m, xc, tc) ** 2).mean()
        if learn:
            L = L + a.w_data * ((m(xd, td) - yd) ** 2).mean()
        else:
            L = L + a.w_ic * ((m(x0, t0) - u0) ** 2).mean()
        return L

    t_start = time.time()
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=a.lr)
    for it in range(a.adam_steps):
        opt.zero_grad(); L = loss_fn(); L.backward(); opt.step()
    if a.lbfgs_steps:
        opt = torch.optim.LBFGS(params, lr=1.0, max_iter=a.lbfgs_steps, history_size=50, tolerance_grad=1e-12,
                                tolerance_change=1e-15, line_search_fn="strong_wolfe")
        def closure():
            opt.zero_grad(); L = loss_fn(); L.backward(); return L
        opt.step(closure)
    res = dict(vars(a), **metrics(m, a.beta), beta_hat=float(m.beta.item()), train_time_s=time.time() - t_start,
               n_params=sum(p.numel() for n, p in m.named_parameters() if n != "beta"))
    os.makedirs(a.out, exist_ok=True)
    name = f"{a.mode}_{a.model}{a.tag}_b{a.beta}{'_fp64' if a.fp64 else ''}{'_lbfgs' if a.lbfgs_steps else ''}_s{a.seed}"
    json.dump(res, open(os.path.join(a.out, name + ".json"), "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("mode", "model", "beta", "rMAE", "rRMSE", "rRMSE_extrap", "beta_hat",
                                          "n_params", "train_time_s")}), flush=True)


def frame_search(a, rng):
    """Coarse-to-fine scan of beta with short fits of a small co-moving model (data + residual), beta frozen."""
    dt = torch.get_default_dtype()
    srng = np.random.default_rng(1234)
    xs = np.sort(srng.uniform(0, 2 * math.pi, a.n_sensors))
    ts = np.linspace(0, a.t_obs, int(a.t_obs / 0.02) + 1)
    TS, XS = np.meshgrid(ts, xs, indexing="ij")
    ys = np.sin(XS - a.beta * TS) + a.noise * np.random.default_rng(a.seed).standard_normal(XS.shape)
    xd = torch.tensor(XS.reshape(-1, 1), dtype=dt); td = torch.tensor(TS.reshape(-1, 1), dtype=dt)
    yd = torch.tensor(ys.reshape(-1, 1), dtype=dt)
    xc = torch.rand(2048, 1, dtype=dt) * 2 * math.pi; tc = torch.rand(2048, 1, dtype=dt)

    def score(b, steps):
        torch.manual_seed(0)
        m = Model("colr", b, False, R=4)
        opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=1e-2)
        for _ in range(steps):
            opt.zero_grad()
            L = ((m(xd, td) - yd) ** 2).mean() + 0.1 * (residual(m, xc, tc) ** 2).mean()
            L.backward(); opt.step()
        return L.item()
    orng = np.random.default_rng(10_000 + a.seed)       # random grid offsets: the true beta is never on the grid
    off = orng.uniform(0, 2.0) if getattr(a, "fs_offset", 1) else 0.0
    off2 = orng.uniform(-0.1, 0.1) if getattr(a, "fs_offset", 1) else 0.0
    coarse = [(b, score(b, 200)) for b in np.arange(off, a.beta_max + 1e-9, 2.0)]
    b1 = min(coarse, key=lambda z: z[1])[0]
    fine = [(b, score(b, 400)) for b in np.arange(b1 - 2 + off2, b1 + 2 + 1e-9, 0.2)]
    return float(min(fine, key=lambda z: z[1])[0])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", default="forward", choices=["forward", "inverse"])
    p.add_argument("--model", default="colr", choices=["pinn", "colr", "comlp"])
    p.add_argument("--beta", type=float, default=50.0)
    p.add_argument("--beta_init", type=float, default=1.0)
    p.add_argument("--beta_max", type=float, default=80.0)
    p.add_argument("--frame_search", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--R", type=int, default=8)
    p.add_argument("--adam_steps", type=int, default=5000)
    p.add_argument("--lbfgs_steps", type=int, default=0)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--w_ic", type=float, default=1.0)
    p.add_argument("--w_data", type=float, default=1.0)
    p.add_argument("--fp64", type=int, default=0)
    p.add_argument("--n_sensors", type=int, default=8)
    p.add_argument("--t_obs", type=float, default=0.5)
    p.add_argument("--noise", type=float, default=0.02)
    p.add_argument("--out", default="results_conv")
    p.add_argument("--tag", default="")
    p.add_argument("--fs_offset", type=int, default=1)
    run(p.parse_args())
