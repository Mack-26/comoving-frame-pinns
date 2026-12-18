"""TINN baseline (Dai et al., ICML 2026: Time-Induced Neural Networks), in the 1D inverse transport setting of study.py.

u(x, t) = u_{theta(t)}(x): a spatial MLP (periodic embedding of x) whose weights follow a trajectory
    theta_{i,p}(t) = a_{i,p} Phi_i(t) + b_{i,p},   Phi(t) = (1 - alpha) t + alpha * N(t) in R^{2L}
(one scalar driver per weight / bias group, N a small MLP, alpha a learnable gate), trained with Levenberg–Marquardt on
the stacked residual vector [data misfit; sqrt(lam) * PDE residual], as in the paper (Algorithm 1). The wind c and
diffusivity kappa are learnable (inverse problem) and the wind is initialised by the same frame search as every model.
TINN's function class contains a shift w(x - X(t)) through its time-dependent first-layer bias, but the shift is not
tied to the wind in the residual.
"""
import json, math, os, time

import numpy as np
import torch
import torch.nn as nn
from torch.func import functional_call, vmap, grad, jvp, vjp

import study

torch.set_num_threads(1)
TWO_PI = 2 * math.pi


class TINN(nn.Module):
    def __init__(self, width=20, depth=2, K=2, n_width=16):
        super().__init__()
        dims = [2 * K] + [width] * depth + [1]
        self.K, self.L = K, len(dims) - 1
        self.W = nn.ParameterList([nn.Parameter(torch.randn(dims[i + 1], dims[i]) * math.sqrt(1.0 / dims[i]))
                                   for i in range(self.L)])
        self.b = nn.ParameterList([nn.Parameter(torch.zeros(dims[i + 1])) for i in range(self.L)])
        self.aW = nn.ParameterList([nn.Parameter(torch.zeros(dims[i + 1], dims[i])) for i in range(self.L)])
        self.ab = nn.ParameterList([nn.Parameter(torch.zeros(dims[i + 1])) for i in range(self.L)])
        self.N = nn.Sequential(nn.Linear(1, n_width), nn.Tanh(), nn.Linear(n_width, 2 * self.L))
        self.alpha = nn.Parameter(torch.full((2 * self.L,), 0.5))

    def forward(self, x, t):
        phi = (1 - self.alpha) * t + self.alpha * self.N(t)              # (n, 2L)
        h = torch.cat([f(TWO_PI * k * x) for k in range(1, self.K + 1) for f in (torch.sin, torch.cos)], 1)
        for l in range(self.L):
            W = self.W[l] + phi[:, 2 * l, None, None] * self.aW[l]        # (n, out, in)
            b = self.b[l] + phi[:, 2 * l + 1, None] * self.ab[l]
            h = torch.einsum("noi,ni->no", W, h) + b
            if l < self.L - 1:
                h = torch.tanh(h)
        return h


def run(a):
    torch.manual_seed(a.seed)
    (xg, tg, ug), data, _ = study.make_data(a)
    xd, td, yd = data
    t0 = time.time()
    c_init = 0.5
    if a.frame_search:
        c_init, _ = study.frame_search(a, data)
    if a.c0_init is not None:
        c_init = a.c0_init
    torch.manual_seed(a.seed)
    phys = study.Physics(c0=c_init, kappa0=0.02)
    m = TINN(a.tinn_width, a.tinn_depth)
    names = [n for n, _ in m.named_parameters()] + ["c0", "log_kappa"]
    shapes = [p.shape for p in m.parameters()] + [torch.Size([]), torch.Size([])]
    sizes = [int(np.prod(s)) if len(s) else 1 for s in shapes]
    psi = torch.cat([p.detach().flatten() for p in m.parameters()] +
                    [phys.c0.detach().view(1), phys.log_kappa.detach().view(1)])

    def unflat(v):
        out, i = {}, 0
        for n, s, k in zip(names, shapes, sizes):
            out[n] = v[i:i + k].view(s); i += k
        return out

    def residual_vec(v, xc, tc):
        P = unflat(v)
        c0, kap = P.pop("c0"), P.pop("log_kappa").exp()
        f = (lambda x, t: functional_call(m, P, (x - c0 * t, t))) if a.comoving else (lambda x, t: functional_call(m, P, (x, t)))
        rd = (f(xd, td) - yd).flatten() / math.sqrt(len(yd))
        u_pt = lambda x, t: f(x.view(1, 1), t.view(1, 1)).squeeze()      # scalar field at one point (torch.func)
        xs, ts = xc.flatten(), tc.flatten()
        ux = vmap(grad(u_pt, argnums=0))(xs, ts)
        ut = vmap(grad(u_pt, argnums=1))(xs, ts)
        uxx = vmap(grad(grad(u_pt, argnums=0), argnums=0))(xs, ts)
        r = ut + c0 * ux - kap * uxx
        return torch.cat([rd, math.sqrt(a.lam) * r / math.sqrt(len(xs))])

    mu = a.mu0
    gen = torch.Generator().manual_seed(a.seed)
    new_pts = lambda: (torch.rand(a.n_coll, 1, generator=gen), torch.rand(a.n_coll, 1, generator=gen) * a.t_end)
    xc, tc = new_pts()
    loss = (residual_vec(psi, xc, tc) ** 2).sum().item()
    for it in range(a.lm_iters):
        if it and it % a.resample == 0:
            xc, tc = new_pts(); loss = (residual_vec(psi, xc, tc) ** 2).sum().item()
        F = lambda v: residual_vec(v, xc, tc)
        r, vjp_fn = vjp(F, psi)                       # matrix-free LM: (J^T J + mu I) step = -J^T r by CG
        g = vjp_fn(r.detach())[0].detach()

        def cg(mu_):
            Ap = lambda s: vjp_fn(jvp(F, (psi,), (s,))[1].detach())[0].detach() + mu_ * s
            x = torch.zeros_like(g); res = -g - Ap(x); p = res.clone(); rs = res @ res
            for _ in range(a.cg_iters):
                Apk = Ap(p); al = rs / (p @ Apk); x = x + al * p; res = res - al * Apk
                rs_new = res @ res
                if rs_new.sqrt() < 1e-6 * g.norm():
                    break
                p = res + rs_new / rs * p; rs = rs_new
            return x
        while True:
            step = cg(mu)
            new = psi + step
            nl = (residual_vec(new, xc, tc) ** 2).sum().item()
            if np.isfinite(nl) and nl < loss:
                psi, loss, mu = new.detach(), nl, max(mu / 3, 1e-12); break
            mu *= 2
            if mu > 1e12:
                break
        if a.verbose and it % 50 == 0:
            P = unflat(psi)
            print(f"  it {it} loss {loss:.3e} mu {mu:.1e} c {P['c0'].item():.3f} "
                  f"k {P['log_kappa'].exp().item():.4f}", flush=True)
    train_time = time.time() - t0
    P = unflat(psi)
    c_hat, k_hat = P.pop("c0").item(), P.pop("log_kappa").exp().item()
    TT, XX = np.meshgrid(tg, xg, indexing="ij")
    with torch.no_grad():
        xe = torch.tensor(XX.reshape(-1, 1), dtype=torch.float32); te_ = torch.tensor(TT.reshape(-1, 1), dtype=torch.float32)
        up = functional_call(m, P, (xe - c_hat * te_ if a.comoving else xe, te_)).numpy().reshape(TT.shape)
    interp = tg <= a.t_obs + 1e-9
    n_par = sum(sizes) - 2
    res = {"model": "frame_tinn" if a.comoving else "tinn", "fs": a.frame_search, "tag": a.tag, "seed": a.seed, "noise": a.noise, "c_true": a.c,
           "amp": 0.0, "kappa_true": a.kappa, "n_sensors": a.n_sensors,
           "err_interp": study.rel_l2(up[interp], ug[interp]), "err_extrap": study.rel_l2(up[~interp], ug[~interp]),
           "err_final": study.rel_l2(up[-1], ug[-1]), "n_params": n_par, "n_nonzero": n_par,
           "train_time_s": train_time, "c_init": c_init, "c_hat": c_hat, "kappa_hat": k_hat,
           "wind_rmse": abs(c_hat - a.c), "kappa_relerr": abs(k_hat - a.kappa) / a.kappa,
           "kappa_amp_true": 0.0, "mu_true": 0.0, "basis": "", "oracle": 0, "lm_iters": a.lm_iters}
    os.makedirs(a.out, exist_ok=True)
    name = f"{'frame_tinn' if a.comoving else 'tinn'}{'+fs' if a.frame_search else ''}{a.tag}_c{a.c}_a0.0_n{a.noise}_S{a.n_sensors}_s{a.seed}"
    json.dump(res, open(os.path.join(a.out, name + ".json"), "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("c_true", "err_interp", "err_extrap", "c_init", "c_hat", "kappa_hat",
                                          "n_params", "train_time_s")}), flush=True)


if __name__ == "__main__":
    sp = study.parser()
    sp.add_argument("--tinn_width", type=int, default=20)
    sp.add_argument("--tinn_depth", type=int, default=2)
    sp.add_argument("--lm_iters", type=int, default=1500)
    sp.add_argument("--mu0", type=float, default=1e-3)
    sp.add_argument("--resample", type=int, default=100)
    sp.add_argument("--cg_iters", type=int, default=30)
    sp.add_argument("--comoving", type=int, default=0, help="transport-frame plug-in: x -> x - c t")
    a = sp.parse_args()
    a.n_coll = min(a.n_coll, 1024)
    run(a)
