"""Parsimony priors for physics-informed forecasting of pollutant transport.

Problem: 1D periodic advection-diffusion  u_t + c u_x = kappa u_xx,  x in [0,1), t in [0,1].
Observations: N_SENSORS fixed noisy sensors, sampled only in the training window t in [0, T_OBS].
Task: reconstruct the field in [0, T_OBS] (interpolation) and forecast (T_OBS, 1] (extrapolation),
while identifying the unknown coefficients (c, kappa).

Run one configuration:  python parsimony_ade.py --model dense --seed 0 --out results/
"""
import argparse, json, math, os, time

import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(1)
DTYPE = torch.float32

# ----------------------------------------------------------------------------- ground truth
def exact_solution(c, kappa, nx=256, nt=201, T=1.0):
    """Exact solution on a periodic grid via Fourier modes. IC: two Gaussian puffs (pollutant release)."""
    x = np.arange(nx) / nx
    t = np.linspace(0.0, T, nt)
    def g(x0, w):  # periodic Gaussian (sum of images)
        return sum(np.exp(-((x - x0 + s) ** 2) / (2 * w ** 2)) for s in (-1, 0, 1))
    u0 = 1.0 * g(0.25, 0.05) + 0.6 * g(0.6, 0.08)
    k = 2 * np.pi * np.fft.fftfreq(nx, d=1.0 / nx)
    U0 = np.fft.fft(u0)
    decay = np.exp((-1j * c * k[None, :] - kappa * k[None, :] ** 2) * t[:, None])
    u = np.real(np.fft.ifft(U0[None, :] * decay, axis=1))
    return x, t, u  # u: (nt, nx)


# ----------------------------------------------------------------------------- networks
def periodic_embed(x, t, K=2):
    feats = [t]
    for k in range(1, K + 1):
        feats += [torch.sin(2 * math.pi * k * x), torch.cos(2 * math.pi * k * x)]
    return torch.cat(feats, dim=1)


class LowRankLinear(nn.Module):
    def __init__(self, fan_in, fan_out, rank):
        super().__init__()
        self.V = nn.Parameter(torch.randn(rank, fan_in) / math.sqrt(fan_in))
        self.U = nn.Parameter(torch.randn(fan_out, rank) / math.sqrt(rank))
        self.b = nn.Parameter(torch.zeros(fan_out))

    def forward(self, h):
        return h @ self.V.T @ self.U.T + self.b


class MLP(nn.Module):
    def __init__(self, width=64, depth=4, rank=None, K=2):
        super().__init__()
        self.K = K
        d_in = 1 + 2 * K
        layers = []
        dims = [d_in] + [width] * depth
        for i in range(depth):
            if rank is not None and i > 0:  # keep input layer dense (tiny), factor hidden-hidden maps
                layers.append(LowRankLinear(dims[i], dims[i + 1], rank))
            else:
                layers.append(nn.Linear(dims[i], dims[i + 1]))
        self.hidden = nn.ModuleList(layers)
        self.out = nn.Linear(width, 1)

    def forward(self, x, t):
        h = periodic_embed(x, t, self.K)
        for layer in self.hidden:
            h = torch.tanh(layer(h))
        return self.out(h)


class ConservativeField(nn.Module):
    """u = m + d(psi)/dx with psi periodic in x  =>  d/dt int u dx = 0 exactly (mass conservation by construction)."""
    def __init__(self, **kw):
        super().__init__()
        self.psi = MLP(**kw)
        self.m = nn.Parameter(torch.tensor(0.0))

    def forward(self, x, t):
        if not x.requires_grad:
            x = x.requires_grad_(True)
        psi = self.psi(x, t)
        psi_x = torch.autograd.grad(psi.sum(), x, create_graph=True)[0]
        return self.m + psi_x


def count_params(model, masks=None):
    total = sum(p.numel() for p in model.parameters())
    if masks is None:
        return total, total
    nz = total - sum(int((m == 0).sum()) for m in masks.values())
    return total, nz


# ----------------------------------------------------------------------------- physics
def derivs(model, x, t, orders=2):
    x = x.clone().requires_grad_(True)
    t = t.clone().requires_grad_(True)
    u = model(x, t)
    g = lambda y, z: torch.autograd.grad(y.sum(), z, create_graph=True)[0]
    u_t, u_x = g(u, t), g(u, x)
    out = {"u": u, "u_t": u_t, "u_x": u_x}
    if orders >= 2:
        out["u_xx"] = g(u_x, x)
    if orders >= 3:
        out["u_xxx"] = g(out["u_xx"], x)
    return out


class Coeffs(nn.Module):
    def __init__(self, c0=0.5, kappa0=0.02):
        super().__init__()
        self.c = nn.Parameter(torch.tensor(c0))
        self.log_kappa = nn.Parameter(torch.tensor(math.log(kappa0)))

    @property
    def kappa(self):
        return self.log_kappa.exp()


# ----------------------------------------------------------------------------- sparse regression (STLSQ)
def stlsq(Theta, y, thresh, iters=10):
    norms = np.linalg.norm(Theta, axis=0) + 1e-12
    Th = Theta / norms
    xi = np.linalg.lstsq(Th, y, rcond=None)[0]
    for _ in range(iters):
        small = np.abs(xi) < thresh * np.abs(xi).max()
        xi[small] = 0
        big = ~small
        if big.sum() == 0:
            break
        xi[big] = np.linalg.lstsq(Th[:, big], y, rcond=None)[0]
    return xi / norms


def spectral_forecast(u0, coefs, names, t_grid):
    """Integrate u_t = sum_j coef_j * term_j(u) pseudo-spectrally with RK4 (handles nonlinear terms)."""
    nx = u0.size
    k = 2 * np.pi * np.fft.fftfreq(nx, d=1.0 / nx)

    def rhs(u):
        U = np.fft.fft(u)
        ux = np.real(np.fft.ifft(1j * k * U)); uxx = np.real(np.fft.ifft(-(k ** 2) * U))
        uxxx = np.real(np.fft.ifft(-1j * k ** 3 * U))
        terms = {"1": np.ones_like(u), "u": u, "u_x": ux, "u_xx": uxx, "u_xxx": uxxx,
                 "u^2": u ** 2, "u*u_x": u * ux, "u*u_xx": u * uxx}
        return sum(cf * terms[n] for cf, n in zip(coefs, names) if cf != 0)

    out = [u0.copy()]
    u = u0.copy()
    for i in range(1, len(t_grid)):
        dt_total = t_grid[i] - t_grid[i - 1]
        nsub = 20
        h = dt_total / nsub
        for _ in range(nsub):
            k1 = rhs(u); k2 = rhs(u + h / 2 * k1); k3 = rhs(u + h / 2 * k2); k4 = rhs(u + h * k3)
            u = u + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        out.append(u.copy())
    return np.stack(out)


# ----------------------------------------------------------------------------- experiment
def rel_l2(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def run(args):
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    xg, tg, ug = exact_solution(args.c, args.kappa)
    nt, nx = ug.shape

    # fixed sensor layout (independent of seed, so all models see the same network); noise depends on seed
    srng = np.random.default_rng(1234)
    sens_idx = np.sort(srng.choice(nx, args.n_sensors, replace=False))
    t_obs_idx = np.where(tg <= args.t_obs + 1e-9)[0][:: args.obs_stride]
    TT, XX = np.meshgrid(tg[t_obs_idx], xg[sens_idx], indexing="ij")
    clean = ug[np.ix_(t_obs_idx, sens_idx)]
    noisy = clean + args.noise * np.abs(ug).max() * rng.standard_normal(clean.shape)
    xd = torch.tensor(XX.reshape(-1, 1), dtype=DTYPE)
    td = torch.tensor(TT.reshape(-1, 1), dtype=DTYPE)
    ud = torch.tensor(noisy.reshape(-1, 1), dtype=DTYPE)

    kw = dict(width=args.width, depth=args.depth, K=2)
    if args.model == "lowrank":
        kw["rank"] = args.rank
    model = ConservativeField(**kw) if args.model == "conservative" else MLP(**kw)
    coeffs = Coeffs()
    physics = args.model != "data_only"
    params = list(model.parameters()) + (list(coeffs.parameters()) if physics else [])
    opt = torch.optim.Adam(params, lr=args.lr)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=max(1, args.steps // 3), gamma=0.3)

    masks = None
    prunable = [p for n, p in model.named_parameters() if p.dim() == 2]

    def apply_masks():
        if masks is not None:
            with torch.no_grad():
                for p in prunable:
                    p.mul_(masks[id(p)])

    def loss_fn():
        u_pred = model(xd.clone().requires_grad_(args.model == "conservative"), td)
        l_data = ((u_pred - ud) ** 2).mean()
        if not physics:
            l2 = sum((p ** 2).sum() for p in prunable)
            return l_data + args.wd * l2, l_data, torch.tensor(0.0)
        xc = torch.rand(args.n_coll, 1, dtype=DTYPE)
        tc = torch.rand(args.n_coll, 1, dtype=DTYPE) * args.t_end
        d = derivs(model, xc, tc)
        r = d["u_t"] + coeffs.c * d["u_x"] - coeffs.kappa * d["u_xx"]
        l_res = (r ** 2).mean()
        return l_data + args.lam * l_res, l_data, l_res

    def train(n_steps):
        for it in range(n_steps):
            opt.zero_grad()
            loss, ld, lr_ = loss_fn()
            loss.backward()
            if masks is not None:
                for p in prunable:
                    p.grad.mul_(masks[id(p)])
            opt.step()
            apply_masks()
            sched.step()
            if args.verbose and it % 1000 == 0:
                print(f"{it:6d} loss={loss.item():.3e} data={ld.item():.3e} res={lr_.item():.3e} "
                      f"c={coeffs.c.item():.3f} kappa={coeffs.kappa.item():.4f}", flush=True)

    t0 = time.time()
    train(args.steps)
    if args.model == "pruned":
        # iterative global magnitude pruning, fine-tuning after each round
        for target in args.prune_schedule:
            allw = torch.cat([p.detach().abs().flatten() for p in prunable])
            k = int(target * allw.numel())
            thr = allw.kthvalue(k).values
            masks = {id(p): (p.detach().abs() > thr).to(DTYPE) for p in prunable}
            apply_masks()
            opt = torch.optim.Adam(params, lr=args.lr * 0.3)
            sched = torch.optim.lr_scheduler.StepLR(opt, step_size=max(1, args.ft_steps // 2), gamma=0.3)
            train(args.ft_steps)
    train_time = time.time() - t0

    # ------------------------------------------------------------------ evaluation on full grid
    TT, XX = np.meshgrid(tg, xg, indexing="ij")
    xe = torch.tensor(XX.reshape(-1, 1), dtype=DTYPE)
    te = torch.tensor(TT.reshape(-1, 1), dtype=DTYPE)
    if args.model == "conservative":
        up = model(xe.requires_grad_(True), te).detach().numpy().reshape(nt, nx)
    else:
        with torch.no_grad():
            up = model(xe, te).numpy().reshape(nt, nx)
    interp = tg <= args.t_obs + 1e-9
    extrap = ~interp
    mass_true = ug.mean(1)
    res = {
        "model": args.model, "seed": args.seed, "noise": args.noise, "c_true": args.c,
        "kappa_true": args.kappa, "n_sensors": args.n_sensors,
        "err_interp": rel_l2(up[interp], ug[interp]),
        "err_extrap": rel_l2(up[extrap], ug[extrap]),
        "err_final": rel_l2(up[-1], ug[-1]),
        "mass_drift": float(np.abs(up.mean(1) - up[0].mean()).max() / mass_true[0]),
        "mass_err": float(np.abs(up.mean(1) - mass_true).max() / mass_true[0]),
        "train_time_s": train_time,
    }
    res["n_params"], res["n_nonzero"] = count_params(model, masks)
    if physics:
        res["c_hat"] = coeffs.c.item()
        res["kappa_hat"] = coeffs.kappa.item()
        res["c_relerr"] = abs(res["c_hat"] - args.c) / args.c
        res["kappa_relerr"] = abs(res["kappa_hat"] - args.kappa) / args.kappa

    # ------------------------------------------------------------------ PINN -> sparse PDE discovery -> forecast
    if args.model == "dense" and args.sindy:
        t_fit = tg[interp]
        Tf, Xf = np.meshgrid(t_fit, xg, indexing="ij")
        d = derivs(model, torch.tensor(Xf.reshape(-1, 1), dtype=DTYPE),
                   torch.tensor(Tf.reshape(-1, 1), dtype=DTYPE), orders=3)
        d = {k: v.detach().numpy().ravel() for k, v in d.items()}
        lib = {"1": np.ones_like(d["u"]), "u": d["u"], "u_x": d["u_x"], "u_xx": d["u_xx"],
               "u_xxx": d["u_xxx"], "u^2": d["u"] ** 2, "u*u_x": d["u"] * d["u_x"],
               "u*u_xx": d["u"] * d["u_xx"]}
        names = list(lib)
        Theta = np.stack([lib[n] for n in names], 1)
        xi = stlsq(Theta, d["u_t"], thresh=args.sindy_thresh)
        u_start = up[np.where(interp)[0][-1]]
        fc = spectral_forecast(u_start, xi, names, tg[np.where(interp)[0][-1]:])
        res_s = dict(res)
        res_s.update({
            "model": "pinn_sindy",
            "sindy_terms": {n: float(v) for n, v in zip(names, xi) if v != 0},
            "n_params": int((xi != 0).sum()), "n_nonzero": int((xi != 0).sum()),
            "err_extrap": rel_l2(fc[1:], ug[extrap]), "err_final": rel_l2(fc[-1], ug[-1]),
            "c_hat": float(-xi[names.index("u_x")]), "kappa_hat": float(xi[names.index("u_xx")]),
        })
        res_s["c_relerr"] = abs(res_s["c_hat"] - args.c) / args.c
        res_s["kappa_relerr"] = abs(res_s["kappa_hat"] - args.kappa) / args.kappa
        full = np.concatenate([up[interp], fc[1:]])
        res_s["mass_drift"] = float(np.abs(full.mean(1) - full[0].mean()).max() / mass_true[0])
        res_s["mass_err"] = float(np.abs(full.mean(1) - mass_true).max() / mass_true[0])
        _save(args, res_s, full if args.save_field else None)

    _save(args, res, up if args.save_field else None)
    return res


def _save(args, res, field):
    os.makedirs(args.out, exist_ok=True)
    res["tag"] = args.tag
    tag = f"{res['model']}{args.tag}_c{args.c}_n{args.noise}_s{args.seed}"
    with open(os.path.join(args.out, tag + ".json"), "w") as f:
        json.dump(res, f, indent=1)
    if field is not None:
        np.save(os.path.join(args.out, tag + "_field.npy"), field.astype(np.float32))
    print(json.dumps(res), flush=True)


def get_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="dense",
                   choices=["data_only", "dense", "small", "pruned", "lowrank", "conservative"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--c", type=float, default=1.0)
    p.add_argument("--kappa", type=float, default=0.01)
    p.add_argument("--noise", type=float, default=0.02)
    p.add_argument("--n_sensors", type=int, default=8)
    p.add_argument("--t_obs", type=float, default=0.5)
    p.add_argument("--t_end", type=float, default=1.0)
    p.add_argument("--obs_stride", type=int, default=2)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--rank", type=int, default=4)
    p.add_argument("--steps", type=int, default=8000)
    p.add_argument("--ft_steps", type=int, default=2000)
    p.add_argument("--prune_schedule", type=float, nargs="+", default=[0.5, 0.75, 0.9])
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--lam", type=float, default=0.1)
    p.add_argument("--wd", type=float, default=1e-6)
    p.add_argument("--n_coll", type=int, default=2048)
    p.add_argument("--sindy", type=int, default=1)
    p.add_argument("--sindy_thresh", type=float, default=0.05)
    p.add_argument("--save_field", type=int, default=0)
    p.add_argument("--verbose", type=int, default=0)
    p.add_argument("--out", default="results")
    p.add_argument("--tag", default="", help="suffix for sweep variants, e.g. _r8 or _sp95")
    return p


if __name__ == "__main__":
    args = get_parser().parse_args()
    if args.model == "small":  # parameter-matched control for the low-rank model
        args.width, args.depth = 16, 3
    run(args)
