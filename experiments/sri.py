"""Layered Lagrangian source-receptor inversion (SRI) for ETEX-1 / CAPTEX forecasting.

Model. The concentration at the start of the fit window (t = 0) is an unknown non-negative plume per atmospheric layer,
q_l(x) = sum_m q_{l,m} N(x; c_m, s0^2 I) on a grid of centres c_m. A sample at (x, t) sees layer l through the
back-trajectory Xi_l(x, t) of that layer's reanalysis wind (ERA5 100 m, NCEP 850 / 700 hPa) plus a bounded constant
correction b_l, and through a Gaussian spread s_l(t)^2 = s0^2 + 2 kappa t + (sigma_pos t)^2: diffusion plus the
position error of the trajectories, which grows with lead time. Hence
    u(x, t) = exp(-mu t) sum_l sum_m q_{l,m} (s0^2 / s_l(t)^2) exp(-|Xi_l(x, t) - c_m|^2 / (2 s_l(t)^2)),
linear in q (solved jointly with the ~10 transport parameters theta = (b_l, kappa, sigma_pos, mu)).
Loss: squared error of square-root concentrations (variance-stabilising for heavy-tailed tracer data) on the fit
window's sample averages (4 sub-times per sampling interval), plus a small L1 on q.
Same data, windows, reanalysis winds, +-3 m/s bound and DATEM metrics as etex.py.
    ../.venv/bin/python sri.py --dataset captex --release 2 --seed 0
"""
import argparse, json, math, os, time

import numpy as np
import torch
import torch.nn as nn

import etex as E

torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)


class SRI(nn.Module):
    def __init__(self, a, met, x0):
        super().__init__()
        self.met, self.n_rk = met, a.n_rk
        self.layers = tuple(int(l) for l in a.layers.split(","))
        g = torch.arange(-a.box, a.box + 1e-9, a.spacing)
        CX, CY = torch.meshgrid(g + x0[0], g + x0[1], indexing="ij")
        self.c = torch.stack([CX.flatten(), CY.flatten()], -1)                 # (M, 2)
        self.s0 = a.spacing
        M = self.c.shape[0]
        self.qraw = nn.Parameter(torch.full((len(self.layers), M), -4.0))
        self.braw = nn.Parameter(torch.zeros(len(self.layers), 2))
        self.bmax = a.bias_max_ms * 3600.0 * E.T_H / (E.L_KM * 1000.0)
        # physically bounded transport parameters (domain units: 1000 km, 1 day)
        self.kmax, self.smax = a.kappa_max, a.sig_max
        self.kraw = nn.Parameter(torch.logit(torch.tensor(a.kappa0 / a.kappa_max)))
        self.sraw = nn.Parameter(torch.logit(torch.tensor(a.sig0 / a.sig_max)))
        self.mu = nn.Parameter(torch.tensor(0.0))

    def bias(self):
        return self.bmax * torch.tanh(self.braw / self.bmax)

    def kappa(self):
        return self.kmax * torch.sigmoid(self.kraw)

    def sig(self):
        return self.smax * torch.sigmoid(self.sraw)

    def q(self):
        return nn.functional.softplus(self.qraw)

    def trace(self, l, t, x, y):
        b = self.bias()[l]; layer = self.layers[l]
        h = -t / self.n_rk; s = t.clone()
        for _ in range(self.n_rk):
            u1, v1 = self.met(layer, s, x, y); u1, v1 = u1 + b[0], v1 + b[1]
            xp, yp = x + h * u1, y + h * v1
            u2, v2 = self.met(layer, s + h, xp, yp); u2, v2 = u2 + b[0], v2 + b[1]
            x, y = x + 0.5 * h * (u1 + u2), y + 0.5 * h * (v1 + v2); s = s + h
        return x, y

    def forward(self, t, x, y):
        tt = t.clamp(min=0)
        s2 = self.s0 ** 2 + 2 * self.kappa() * tt + (self.sig() * tt) ** 2      # (N,)
        Q = self.q(); out = 0
        for l in range(len(self.layers)):
            xi, eta = self.trace(l, t, x, y)
            d2 = (xi[:, None] - self.c[None, :, 0]) ** 2 + (eta[:, None] - self.c[None, :, 1]) ** 2   # (N, M)
            K = (self.s0 ** 2 / s2)[:, None] * torch.exp(-d2 / (2 * s2[:, None]))
            out = out + K @ Q[l]
        return out * torch.exp(-self.mu * tt)


def window_mean(m, d, n_sub=4):
    ts, te = E.tens(d, "ts"), E.tens(d, "te"); x, y = E.tens(d, "x"), E.tens(d, "y")
    return sum(m(ts + (j + 0.5) / n_sub * (te - ts), x, y) for j in range(n_sub)) / n_sub


def run(a):
    E.configure(a)
    torch.manual_seed(a.seed)
    fit, fc = E.load_obs(a)
    a.t_fit_len = (a.t_fit1 - a.t_fit0) / E.T_H
    a.t_end = (a.t_fc1 - a.t_fit0) / E.T_H
    scale = float(fit.conc_ngm3.max())
    x0 = E.plume_moments(fit)
    met = E.MetWind(a)
    m = SRI(a, met, x0)
    with torch.no_grad():                                   # random init of the plume weights (seed-dependent)
        m.qraw.add_(0.5 * torch.randn_like(m.qraw))
    y = E.tens(fit, "conc_ngm3") / scale
    opt = torch.optim.Adam([{"params": [m.qraw], "lr": a.lr},
                            {"params": [m.braw, m.kraw, m.sraw, m.mu], "lr": a.lr_tr}])
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=max(1, a.steps // 3), gamma=0.3)
    t0 = time.time()
    for it in range(a.steps):
        opt.zero_grad()
        p = window_mean(m, fit)
        loss = ((torch.sqrt(p + 1e-4) - torch.sqrt(y + 1e-4)) ** 2).mean() + a.l1 * m.q().mean()
        loss.backward(); opt.step(); sched.step()
        if a.verbose and it % 200 == 0:
            print(f"{it} loss={loss.item():.4e} kappa={m.kappa().item():.4f} sig={m.sig().item():.3f} "
                  f"bias_ms={(m.bias() * E.L_KM * 1000 / (3600 * E.T_H)).detach().numpy().round(2).tolist()}", flush=True)
    with torch.no_grad():
        P_fit = (window_mean(m, fit) * scale).clamp(min=0).numpy()
        P_fc = (window_mean(m, fc) * scale).clamp(min=0).numpy()
        Q = m.q().numpy()
    res = dict(model="sri", wind="met", affine=0, seed=a.seed, n_stations=a.n_stations, lam=0.0,
               fit=E.datem(P_fit, fit.conc_ngm3.values), forecast=E.datem(P_fc, fc.conc_ngm3.values),
               n_fit=len(fit), n_fc=len(fc),
               kappa_m2s=m.kappa().item() * (E.L_KM * 1000) ** 2 / (E.T_H * 3600),
               sigma_pos_km_per_day=m.sig().item() * E.L_KM,
               layer_mass=(Q.sum(1) / Q.sum()).tolist(), layers=list(m.layers),
               bias_eff_ms=(m.bias() * E.L_KM * 1000 / (3600 * E.T_H)).detach().numpy().tolist(),
               mu_per_h=m.mu.item() / E.T_H, n_params=sum(p.numel() for p in m.parameters()),
               train_time_s=time.time() - t0, t_fit=[a.t_fit0, a.t_fit1], t_fc1=a.t_fc1, tag=a.tag,
               dataset=a.dataset, release=a.release, bias_max_ms=a.bias_max_ms)
    os.makedirs(a.out, exist_ok=True)
    name = f"{E.CFG['prefix']}_sri_met{a.tag}_N{a.n_stations}_s{a.seed}"
    json.dump(res, open(os.path.join(a.out, name + ".json"), "w"), indent=1)
    if a.save_pred:
        fc2 = fc.copy(); fc2["pred"] = P_fc; fc2.to_csv(os.path.join(a.out, name + "_fc.csv"), index=False)
    f = res["forecast"]
    print(json.dumps(dict(model="sri", dataset=a.dataset, release=a.release, fc_R=round(f["R"], 3),
                          fc_RANK=round(f["RANK"], 3), fit_RANK=round(res["fit"]["RANK"], 3),
                          layer_mass=[round(v, 2) for v in res["layer_mass"]], kappa=round(res["kappa_m2s"]),
                          sig_km_day=round(res["sigma_pos_km_per_day"]), time=round(res["train_time_s"]))), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="etex", choices=["etex", "captex"])
    p.add_argument("--release", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--t_fit0", type=float, default=14.0)
    p.add_argument("--t_fit1", type=float, default=35.0)
    p.add_argument("--t_fc1", type=float, default=65.0)
    p.add_argument("--n_stations", type=int, default=0)
    p.add_argument("--station_seed", type=int, default=0)
    p.add_argument("--layers", default="100,850,700")
    p.add_argument("--box", type=float, default=0.8, help="half-width of the plume grid (1000 km units)")
    p.add_argument("--spacing", type=float, default=0.08)
    p.add_argument("--n_rk", type=int, default=12)
    p.add_argument("--kappa0", type=float, default=0.01)
    p.add_argument("--sig0", type=float, default=0.1, help="initial position-error growth (domain units per day)")
    p.add_argument("--sig_max", type=float, default=0.4, help="max position-error growth: 400 km/day")
    p.add_argument("--kappa_max", type=float, default=0.1, help="max diffusivity: 0.1 units = 1.16e6 m2/s")
    p.add_argument("--lr_tr", type=float, default=2e-3)
    p.add_argument("--bias_max_ms", type=float, default=3.0)
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--lr", type=float, default=2e-2)
    p.add_argument("--l1", type=float, default=1e-4)
    p.add_argument("--save_pred", type=int, default=1)
    p.add_argument("--verbose", type=int, default=0)
    p.add_argument("--tag", default="_b3")
    p.add_argument("--out", default="")
    a = p.parse_args()
    if a.dataset == "captex":
        for k, v in dict(t_fit0=3.0, t_fit1=24.0, t_fc1=60.0).items():
            if getattr(a, k) == p.get_default(k):
                setattr(a, k, v)
    a.out = a.out or ("results_captex" if a.dataset == "captex" else "results_etex")
    run(a)
