"""Lagrangian PINN baseline (Mojgani, Balajewicz & Hassanzadeh, CMAME 2023; official code github.com/rmojgani/LPINNs).

LPINN represents the solution on a moving grid: for a label xi (the grid point's position at t=0),
    x = X(xi, t)  (characteristic network, 2 hidden layers),   w = W(xi, t)  (state network, 4 hidden layers),
both with periodic input [cos, sin](xi) and t, tanh, width 50, trained on
    R_x = dX/dt - c(t) = 0,      R_w = dW/dt - kappa * d^2W/dx^2 (+ mu W) = 0,      X(xi, 0) = xi,
then interpolated (linearly, as in the official code) to Eulerian points.

Faithful to the official code: widths/depths, tanh, Adam(amsgrad) lr 1e-2, characteristic-residual weight 10x the
state residual, grid initial-condition weight 1000. Changes, all in LPINN's favour or needed for our setting:
  * X = xi + D(xi, t): the label is added explicitly (the official net must output xi from cos/sin(xi), which is
    discontinuous at the period boundary; the official code removes 2 boundary points from the error for this reason);
  * d^2W/dx^2 is taken w.r.t. the label as in the official code (exact for spatially uniform velocity, which holds
    in all 1D tasks here); --chain_rule 1 differentiates through X for non-uniform flows;
  * inverse problems: the velocity (and kappa, mu) are learnable, the unknown initial state is replaced by the
    sensor data, which are matched through the same differentiable linear interpolation used for evaluation;
    optional frame search initialises the velocity exactly as for every other model.

Tasks:
  ade   1D advection-diffusion inverse problem of study.py (same data, metrics and JSON format; model name 'lpinn').
  conv  standard convection benchmark of convection_bench.py, forward (beta known) or inverse (beta learned).
"""
import argparse, json, math, os, time

import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(1)


class MLP(nn.Module):
    def __init__(self, width, depth, d_out=1):
        super().__init__()
        dims = [3] + [width] * depth
        self.h = nn.ModuleList([nn.Linear(dims[i], dims[i + 1]) for i in range(depth)])
        self.o = nn.Linear(width, d_out)

    def forward(self, z):
        for l in self.h:
            z = torch.tanh(l(z))
        return self.o(z)


class LPINN(nn.Module):
    def __init__(self, period, width=50, depth_w=4, depth_x=2):
        super().__init__()
        self.L = period
        self.W = MLP(width, depth_w)
        self.D = MLP(width, depth_x)

    def feats(self, xi, t):
        a = 2 * math.pi * xi / self.L
        return torch.cat([torch.cos(a), torch.sin(a), t], 1)

    def forward(self, xi, t):
        z = self.feats(xi, t)
        return xi + self.D(z), self.W(z)          # position, state

    def residuals(self, xi, t, vel, kappa, mu=None, chain_rule=False):
        xi = xi.clone().requires_grad_(True); t = t.clone().requires_grad_(True)
        X, w = self(xi, t)
        g = lambda y, v: torch.autograd.grad(y.sum(), v, create_graph=True)[0]
        X_t, w_t = g(X, t), g(w, t)
        r_x = X_t - vel(t)
        if kappa is None:
            r_w = w_t
        else:
            w_s = g(w, xi)
            w_ss = g(w_s, xi)
            w_xx = w_ss                                    # official code: derivative w.r.t. the label
            if chain_rule:                                 # exact d2w/dx2 through x = X(xi, t) (non-uniform flow)
                X_s = g(X, xi); X_ss = g(X_s, xi)
                w_xx = (w_ss * X_s - w_s * X_ss) / X_s.clamp_min(0.1) ** 3
            r_w = w_t - kappa * w_xx
        if mu is not None:
            r_w = r_w + mu * w
        return r_x, r_w

    def eulerian(self, xq, times, n_labels=256):
        """Values at Eulerian points xq (1D tensor, shared by all times) for each time: linear interpolation of the
        moving-grid solution (periodic). Differentiable w.r.t. network parameters. Returns (len(times), len(xq))."""
        dt = xq.dtype
        lab = torch.arange(n_labels, dtype=dt) * (self.L / n_labels)
        out = []
        for tk in times:
            X, w = self(lab[:, None], torch.full((n_labels, 1), float(tk), dtype=dt))
            p = torch.remainder(X[:, 0], self.L); v = w[:, 0]
            order = torch.argsort(p.detach())
            p, v = p[order], v[order]
            p = torch.cat([p[-1:] - self.L, p, p[:1] + self.L]); v = torch.cat([v[-1:], v, v[:1]])
            j = torch.searchsorted(p.detach(), xq.detach()).clamp(1, len(p) - 1)
            p0, p1, v0, v1 = p[j - 1], p[j], v[j - 1], v[j]
            lam = (xq - p0) / (p1 - p0).clamp_min(1e-12)
            out.append(v0 + lam * (v1 - v0))
        return torch.stack(out)


def train(params, loss_fn, steps, lr, lbfgs_steps=0):
    opt = torch.optim.Adam(params, lr=lr, amsgrad=True)
    for _ in range(steps):
        opt.zero_grad(); L = loss_fn(); L.backward(); opt.step()
    if lbfgs_steps:
        opt = torch.optim.LBFGS(params, lr=1.0, max_iter=lbfgs_steps, history_size=50, line_search_fn="strong_wolfe")
        def closure():
            opt.zero_grad(); L = loss_fn(); L.backward(); return L
        opt.step(closure)


# ------------------------------------------------------------------------------------------------ 1D ADE (study.py)
def run_ade(a):
    import study
    torch.manual_seed(a.seed)
    (xg, tg, ug), data, (sens, tidx, obs) = study.make_data(a)
    t0 = time.time()
    c_init = 0.5
    if a.frame_search:
        c_init, _ = study.frame_search(a, data)
    if a.c0_init is not None:
        c_init = a.c0_init
    torch.manual_seed(a.seed)
    phys = study.Physics(c0=c_init, kappa0=0.02, learn_mu=a.learn_mu)
    m = LPINN(1.0, a.width, a.depth_w, a.depth_x)
    xs = torch.tensor(xg[sens], dtype=torch.float32)
    ts = tg[tidx]
    ys = torch.tensor(obs, dtype=torch.float32)
    ic_lab = torch.rand(256, 1)

    def loss_fn():
        L_data = ((m.eulerian(xs, ts) - ys) ** 2).mean()
        xi = torch.rand(a.n_coll, 1); tc = torch.rand(a.n_coll, 1) * a.t_end
        r_x, r_w = m.residuals(xi, tc, phys.c, phys.kappa, phys.mu_val() if a.learn_mu else None)
        X0, _ = m(ic_lab, torch.zeros_like(ic_lab))
        return (L_data + a.lam * (a.g_rx * (r_x ** 2).mean() + (r_w ** 2).mean())
                + a.g_ic * ((X0 - ic_lab) ** 2).mean())

    train(list(m.parameters()) + list(phys.parameters()), loss_fn, a.steps, a.lr)
    up = m.eulerian(torch.tensor(xg, dtype=torch.float32), tg).detach().numpy()
    interp = tg <= a.t_obs + 1e-9
    c_hat_t = phys.c(torch.tensor(tg[:, None], dtype=torch.float32)).detach().numpy().ravel()
    res = {"model": "lpinn", "fs": a.frame_search, "tag": a.tag, "seed": a.seed, "noise": a.noise, "c_true": a.c,
           "amp": a.amp, "kappa_true": a.kappa, "n_sensors": a.n_sensors,
           "err_interp": study.rel_l2(up[interp], ug[interp]), "err_extrap": study.rel_l2(up[~interp], ug[~interp]),
           "err_final": study.rel_l2(up[-1], ug[-1]),
           "n_params": sum(p.numel() for p in m.parameters()), "train_time_s": time.time() - t0, "c_init": c_init,
           "c_hat": float(phys.c0.item()), "kappa_hat": float(phys.kappa.item()),
           "wind_rmse": float(np.sqrt(np.mean((c_hat_t - study.true_wind(tg, a.c, a.amp, a.freq)) ** 2))),
           "kappa_relerr": abs(phys.kappa.item() - a.kappa) / a.kappa,
           "kappa_amp_true": a.kappa_amp, "mu_true": a.mu, "basis": "", "oracle": 0}
    res["n_nonzero"] = res["n_params"]
    if a.learn_mu:
        res["mu_hat"] = float(phys.mu.item())
    os.makedirs(a.out, exist_ok=True)
    name = f"lpinn{'+fs' if a.frame_search else ''}{a.tag}_c{a.c}_a{a.amp}_n{a.noise}_S{a.n_sensors}_s{a.seed}"
    if a.kappa_amp or a.mu:
        name += f"_ka{a.kappa_amp}_mu{a.mu}"
    json.dump(res, open(os.path.join(a.out, name + ".json"), "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("c_true", "err_interp", "err_extrap", "c_init", "c_hat", "kappa_hat",
                                          "train_time_s")}), flush=True)


# ------------------------------------------------------------------------------------- convection benchmark
def run_conv(a):
    import convection_bench as cb
    torch.manual_seed(a.seed)
    L = 2 * math.pi
    learn = a.mode == "inverse"
    beta0 = a.beta
    if learn:
        beta0 = a.beta_init
        if a.frame_search:
            cba = argparse.Namespace(beta=a.beta, beta_max=80.0, n_sensors=a.n_sensors, t_obs=a.t_obs, noise=a.noise,
                                     seed=a.seed)
            beta0 = cb.frame_search(cba, np.random.default_rng(a.seed))
    beta = nn.Parameter(torch.tensor(float(beta0)), requires_grad=learn)
    m = LPINN(L, a.width, a.depth_w, a.depth_x)
    lab = torch.linspace(0, L, 257)[:-1]                       # official grid: N=256 labels x M=100 times
    tt = torch.linspace(0, 1, 100)
    T, XI = torch.meshgrid(tt, lab, indexing="ij")
    xi_c, t_c = XI.reshape(-1, 1), T.reshape(-1, 1)
    lab0 = lab[:, None]
    if learn:
        srng = np.random.default_rng(1234)
        xs = np.sort(srng.uniform(0, L, a.n_sensors))
        ts = np.linspace(0, a.t_obs, int(a.t_obs / 0.02) + 1)
        TS, XS = np.meshgrid(ts, xs, indexing="ij")
        ys = torch.tensor(np.sin(XS - a.beta * TS) + a.noise * np.random.default_rng(a.seed).standard_normal(XS.shape),
                          dtype=torch.float32)
        xs_t = torch.tensor(xs, dtype=torch.float32)

    def loss_fn():
        r_x, r_w = m.residuals(xi_c, t_c, lambda t: beta + 0 * t, None)
        X0, w0 = m(lab0, torch.zeros_like(lab0))
        # official: L2 norms (not squared), weights 10 / 1 / 1000
        L_ = a.g_rx * torch.norm(r_x) + torch.norm(r_w) + a.g_ic * torch.norm(X0 - lab0)
        if learn:
            L_ = L_ + a.w_data * torch.norm(m.eulerian(xs_t, ts) - ys)
        else:
            L_ = L_ + a.g_ic * torch.norm(w0 - torch.sin(lab0))
        return L_

    t0 = time.time()
    train(list(m.parameters()) + ([beta] if learn else []), loss_fn, a.steps, a.lr, a.lbfgs_steps)
    xe = torch.linspace(0, L, 101); te = np.linspace(0, 1, 101)
    up = m.eulerian(xe, te).detach().numpy()
    TE, XE = np.meshgrid(te, xe.numpy(), indexing="ij")
    ue = np.sin(XE - a.beta * TE)
    res = dict(vars(a), rMAE=float(np.abs(up - ue).sum() / np.abs(ue).sum()),
               rRMSE=float(np.sqrt(((up - ue) ** 2).sum() / (ue ** 2).sum())),
               rRMSE_extrap=float(np.sqrt(((up - ue)[TE > 0.5] ** 2).sum() / (ue[TE > 0.5] ** 2).sum())),
               beta_hat=float(beta.item()), n_params=sum(p.numel() for p in m.parameters()),
               train_time_s=time.time() - t0, model="lpinn")
    os.makedirs(a.out, exist_ok=True)
    name = f"{a.mode}_lpinn{a.tag}_b{a.beta}_s{a.seed}"
    json.dump(res, open(os.path.join(a.out, name + ".json"), "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("mode", "beta", "rMAE", "rRMSE", "beta_hat", "train_time_s")}), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="ade", choices=["ade", "conv"])
    p.add_argument("--width", type=int, default=50)
    p.add_argument("--depth_w", type=int, default=4)
    p.add_argument("--depth_x", type=int, default=2)
    p.add_argument("--g_rx", type=float, default=10.0)
    p.add_argument("--g_ic", type=float, default=1000.0)
    a, rest = p.parse_known_args()
    if a.task == "ade":
        import study
        sp = study.parser()
        sp.set_defaults(lr=1e-2)
        b = sp.parse_args(rest)
    else:
        sp = argparse.ArgumentParser()
        sp.add_argument("--mode", default="forward", choices=["forward", "inverse"])
        sp.add_argument("--beta", type=float, default=50.0)
        sp.add_argument("--beta_init", type=float, default=1.0)
        sp.add_argument("--frame_search", type=int, default=1)
        sp.add_argument("--seed", type=int, default=0)
        sp.add_argument("--steps", type=int, default=100000)
        sp.add_argument("--lbfgs_steps", type=int, default=100)
        sp.add_argument("--lr", type=float, default=1e-2)
        sp.add_argument("--w_data", type=float, default=1000.0)
        sp.add_argument("--n_sensors", type=int, default=8)
        sp.add_argument("--t_obs", type=float, default=0.5)
        sp.add_argument("--noise", type=float, default=0.02)
        sp.add_argument("--out", default="results_conv")
        sp.add_argument("--tag", default="")
        b = sp.parse_args(rest)
    for k, v in vars(a).items():
        setattr(b, k, v)
    (run_ade if a.task == "ade" else run_conv)(b)
