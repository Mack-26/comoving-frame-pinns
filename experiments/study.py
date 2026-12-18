"""Co-moving low-rank PINNs (CoLR-PINN) vs. fixed-frame PINN baselines for forecasting pollutant transport.

PDE (periodic, unknown wind c(t) and diffusivity kappa):   u_t + c(t) u_x = kappa u_xx,  x in [0,1), t in [0,1]
Data: n_sensors fixed noisy sensors observed only for t <= t_obs. Goal: reconstruct t <= t_obs, forecast t > t_obs.

Model zoo (all share the same wind/diffusivity parameterisation in the residual):
  data_only   dense MLP, no physics
  dense       dense MLP PINN, fixed frame, low-order periodic embedding
  dense_ff    dense MLP PINN, fixed frame, high-order Fourier-feature embedding (strong baseline)
  small       size-matched dense PINN (width 16, depth 3)
  pruned      dense PINN, iterative magnitude pruning
  lowrank     dense PINN with rank-r hidden layers (LR-PINN-style)
  sep         separable low-rank expansion in the FIXED frame   u = sum_r a_r(t) phi_r(x)
  frame_mlp   dense MLP in the CO-MOVING frame  u = g(t, xi), xi = x - X(t)   (Lagrangian-style ablation)
  colr        OURS: separable low-rank expansion in the co-moving frame  u = sum_r a_r(t) phi_r(x - X(t)),
              X(t) = integral of the learned wind; frame and residual share the same wind parameters.
Suffix "+fs" (flag --frame_search 1) initialises the wind by frame search (same for any model).
"""
import argparse, json, math, os, time

import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(1)
DT = torch.float32
TWO_PI = 2 * math.pi


# ============================================================================ ground truth
def true_wind(t, c0, amp, freq):
    return c0 + amp * np.sin(TWO_PI * freq * t)


def true_X(t, c0, amp, freq):
    return c0 * t + (amp / (TWO_PI * freq)) * (1 - np.cos(TWO_PI * freq * t)) if amp else c0 * t


def exact_solution(c0, kappa, amp=0.0, freq=1.0, nx=256, nt=201, T=1.0, mu=0.0):
    x = np.arange(nx) / nx
    t = np.linspace(0.0, T, nt)
    def g(x0, w):
        return sum(np.exp(-((x - x0 + s) ** 2) / (2 * w ** 2)) for s in (-1, 0, 1))
    u0 = 1.0 * g(0.25, 0.05) + 0.6 * g(0.6, 0.08)
    k = TWO_PI * np.fft.fftfreq(nx, d=1.0 / nx)
    X = true_X(t, c0, amp, freq)
    ph = np.exp(-1j * k[None, :] * X[:, None] - (kappa * k[None, :] ** 2 + mu) * t[:, None])
    u = np.real(np.fft.ifft(np.fft.fft(u0)[None, :] * ph, axis=1))
    return x, t, u


def initial_condition(x):
    def g(x0, w):
        return sum(np.exp(-((x - x0 + s) ** 2) / (2 * w ** 2)) for s in (-1, 0, 1))
    return 1.0 * g(0.25, 0.05) + 0.6 * g(0.6, 0.08)


def numeric_solution(c0, kappa, amp=0.0, freq=1.0, kappa_amp=0.0, mu=0.0, nx=256, nt=201, T=1.0, sub=25):
    """Pseudo-spectral RK4 for u_t + c(t) u_x = (kappa(x) u_x)_x - mu u, kappa(x) = kappa (1 + kappa_amp sin 2 pi x)."""
    x = np.arange(nx) / nx
    t = np.linspace(0.0, T, nt)
    k = TWO_PI * np.fft.fftfreq(nx, d=1.0 / nx)
    kap = kappa * (1 + kappa_amp * np.sin(TWO_PI * x))
    def rhs(u, tt):
        ux = np.real(np.fft.ifft(1j * k * np.fft.fft(u)))
        return -true_wind(tt, c0, amp, freq) * ux + np.real(np.fft.ifft(1j * k * np.fft.fft(kap * ux))) - mu * u
    u = initial_condition(x); out = [u.copy()]
    h = (t[1] - t[0]) / sub
    for i in range(1, nt):
        tt = t[i - 1]
        for _ in range(sub):
            k1 = rhs(u, tt); k2 = rhs(u + h / 2 * k1, tt + h / 2); k3 = rhs(u + h / 2 * k2, tt + h / 2)
            k4 = rhs(u + h * k3, tt + h); u = u + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4); tt += h
        out.append(u.copy())
    return x, t, np.stack(out)


def ground_truth(args):
    if getattr(args, "pdebench", ""):   # external benchmark: PDEBench 1D advection sample (pdebench_data.py)
        z = np.load(args.pdebench)
        x, t, U = z["x"], z["t"], z["u"][args.pdebench_sample].astype(np.float64)
        T = t[-1] - t[0]
        args.c = float(z["beta"]) * T               # time rescaled to [0, 1]: u_t + (beta T) u_x = 0
        return x, (t - t[0]) / T, U
    if args.kappa_amp == 0:
        return exact_solution(args.c, args.kappa, args.amp, args.freq, mu=args.mu)
    return numeric_solution(args.c, args.kappa, args.amp, args.freq, args.kappa_amp, args.mu)


# ============================================================================ physics parameters
class Physics(nn.Module):
    """Wind c(t) = c0 + sum_j [alpha_j cos(2 pi j t) + beta_j sin(2 pi j t)] (sparse dictionary), kappa > 0."""
    def __init__(self, c0=0.5, kappa0=0.02, n_harm=0, n_kharm=0, learn_mu=False):
        super().__init__()
        self.c0 = nn.Parameter(torch.tensor(float(c0)))
        self.log_kappa = nn.Parameter(torch.tensor(math.log(kappa0)))
        self.n_harm, self.n_kharm, self.learn_mu = n_harm, n_kharm, learn_mu
        if n_harm:
            self.alpha = nn.Parameter(torch.zeros(n_harm))
            self.beta = nn.Parameter(torch.zeros(n_harm))
        if n_kharm:  # kappa(x) = kappa0 (1 + sum_j ka_j sin(2 pi j x) + kb_j cos(2 pi j x))
            self.ka = nn.Parameter(torch.zeros(n_kharm))
            self.kb = nn.Parameter(torch.zeros(n_kharm))
        if learn_mu:
            self.mu = nn.Parameter(torch.tensor(0.0))

    def kappa_x(self, x):
        """returns kappa(x) and d kappa / dx."""
        k0 = self.kappa
        if not self.n_kharm:
            return k0 + 0 * x, 0 * x
        j = torch.arange(1, self.n_kharm + 1, dtype=DT)
        w = TWO_PI * j
        s, c = torch.sin(w * x), torch.cos(w * x)
        kap = k0 * (1 + (self.ka * s + self.kb * c).sum(-1, keepdim=True))
        dkap = k0 * (w * (self.ka * c - self.kb * s)).sum(-1, keepdim=True)
        return kap, dkap

    def mu_val(self):
        return self.mu if self.learn_mu else torch.tensor(0.0)

    @property
    def kappa(self):
        return self.log_kappa.exp()

    def c(self, t):
        out = self.c0 + 0 * t
        if self.n_harm:
            j = torch.arange(1, self.n_harm + 1, dtype=DT)
            out = out + (self.alpha * torch.cos(TWO_PI * j * t) + self.beta * torch.sin(TWO_PI * j * t)).sum(-1, keepdim=True)
        return out

    def X(self, t):  # integral_0^t c(s) ds
        out = self.c0 * t
        if self.n_harm:
            j = torch.arange(1, self.n_harm + 1, dtype=DT)
            w = TWO_PI * j
            out = out + (self.alpha * torch.sin(w * t) / w + self.beta * (1 - torch.cos(w * t)) / w).sum(-1, keepdim=True)
        return out

    def l1(self):
        out = torch.tensor(0.0)
        if self.n_harm:
            out = out + self.alpha.abs().sum() + self.beta.abs().sum()
        if self.n_kharm:
            out = out + self.ka.abs().sum() + self.kb.abs().sum()
        return out


# ============================================================================ networks
def fourier(z, K):
    f = [torch.ones_like(z)]
    for k in range(1, K + 1):
        f += [torch.sin(TWO_PI * k * z), torch.cos(TWO_PI * k * z)]
    return torch.cat(f, 1)


class LowRankLinear(nn.Module):
    def __init__(self, fi, fo, r):
        super().__init__()
        self.V = nn.Parameter(torch.randn(r, fi) / math.sqrt(fi))
        self.U = nn.Parameter(torch.randn(fo, r) / math.sqrt(r))
        self.b = nn.Parameter(torch.zeros(fo))

    def forward(self, h):
        return h @ self.V.T @ self.U.T + self.b


class MLP(nn.Module):
    def __init__(self, d_in, d_out, width, depth, rank=None):
        super().__init__()
        dims = [d_in] + [width] * depth
        self.hidden = nn.ModuleList([
            LowRankLinear(dims[i], dims[i + 1], rank) if (rank and i > 0) else nn.Linear(dims[i], dims[i + 1])
            for i in range(depth)])
        self.out = nn.Linear(width, d_out)

    def forward(self, h):
        for l in self.hidden:
            h = torch.tanh(l(h))
        return self.out(h)


class FieldMLP(nn.Module):
    """u = MLP(t, Fourier_K(z)), z = x (fixed frame) or x - X(t) (co-moving frame)."""
    def __init__(self, phys, K=2, width=64, depth=4, rank=None, comoving=False, raw=False):
        super().__init__()
        self.phys, self.K, self.comoving, self.raw = phys, K, comoving, raw
        self.net = MLP(2 if raw else 1 + 2 * K + 1, 1, width, depth, rank)

    def forward(self, x, t):
        z = x - self.phys.X(t) if self.comoving else x
        if self.raw:   # control: non-periodic raw input (2x - 1, t) instead of the periodic embedding
            return self.net(torch.cat([t, 2 * z - 1], 1))
        return self.net(torch.cat([t, fourier(z, self.K)], 1))


class Separable(nn.Module):
    """u = sum_r a_r(t) phi_r(z),  phi_r(z) = W_r . Fourier_K(z),  a(t) = small MLP;  z = x or x - X(t)."""
    def __init__(self, phys, R=8, K=16, t_width=16, comoving=True, basis="fourier", x_width=32, t_ff=0):
        super().__init__()
        self.phys, self.K, self.comoving, self.basis, self.t_ff = phys, K, comoving, basis, t_ff
        if basis == "fourier":
            self.W = nn.Parameter(torch.randn(R, 2 * K + 1) * 0.1)
        else:  # learned spatial basis: small MLP on the same low-order periodic embedding the baselines use
            self.phi = MLP(5, R, x_width, 2)
        # optional temporal Fourier features (frequencies 1..t_ff cycles per unit time), as in LoRFS-style time bases
        self.a = MLP(1 + 2 * t_ff, R, t_width, 2)

    def t_feat(self, t):
        if not self.t_ff:
            return t
        m = torch.arange(1, self.t_ff + 1, dtype=t.dtype)
        return torch.cat([t, torch.sin(TWO_PI * m * t), torch.cos(TWO_PI * m * t)], 1)

    def forward(self, x, t):
        z = x - self.phys.X(t) if self.comoving else x
        phi = fourier(z, self.K) @ self.W.T if self.basis == "fourier" else self.phi(fourier(z, 2))
        return (self.a(self.t_feat(t)) * phi).sum(1, keepdim=True)


def build(args, phys):
    m = args.model
    if m in ("data_only", "dense", "pruned"):
        return FieldMLP(phys, K=2, width=args.width, depth=args.depth, raw=bool(args.raw_x))
    if m == "dense_ff":
        return FieldMLP(phys, K=args.K, width=args.width, depth=args.depth)
    if m == "small":
        return FieldMLP(phys, K=2, width=16, depth=3)
    if m == "lowrank":
        return FieldMLP(phys, K=2, width=args.width, depth=args.depth, rank=args.rank)
    if m == "frame_mlp":
        return FieldMLP(phys, K=2, width=args.width, depth=args.depth, comoving=True)
    # transport-frame plug-in versions of the fixed-frame baselines (only change: x -> x - X(t))
    if m == "frame_ff":
        return FieldMLP(phys, K=args.K, width=args.width, depth=args.depth, comoving=True)
    if m == "frame_small":
        return FieldMLP(phys, K=2, width=16, depth=3, comoving=True)
    if m == "frame_lowrank":
        return FieldMLP(phys, K=2, width=args.width, depth=args.depth, rank=args.rank, comoving=True)
    if m == "sep":
        return Separable(phys, R=args.R, K=args.K, comoving=False, basis=args.basis, t_ff=args.t_ff, t_width=args.t_width)
    if m == "colr":
        return Separable(phys, R=args.R, K=args.K, comoving=True, basis=args.basis, t_ff=args.t_ff, t_width=args.t_width)
    raise ValueError(m)


def net_params(model):
    return [p for n, p in model.named_parameters() if not n.startswith("phys.")]


# ============================================================================ physics residual
def grads(model, x, t, orders=2):
    x = x.clone().requires_grad_(True); t = t.clone().requires_grad_(True)
    u = model(x, t)
    g = lambda y, z: torch.autograd.grad(y.sum(), z, create_graph=True)[0]
    d = {"u": u, "u_t": g(u, t), "u_x": g(u, x)}
    d["u_xx"] = g(d["u_x"], x)
    if orders >= 3:
        d["u_xxx"] = g(d["u_xx"], x)
    return d, t


# ============================================================================ sparse regression
def stlsq(Theta, y, thresh, iters=10):
    nrm = np.linalg.norm(Theta, axis=0) + 1e-12
    Th = Theta / nrm
    xi = np.linalg.lstsq(Th, y, rcond=None)[0]
    for _ in range(iters):
        small = np.abs(xi) < thresh * np.abs(xi).max()
        xi[small] = 0
        if (~small).sum() == 0:
            break
        xi[~small] = np.linalg.lstsq(Th[:, ~small], y, rcond=None)[0]
    return xi / nrm


def spectral_forecast(u0, coefs, names, t_grid, nsub=20):
    nx = u0.size
    k = TWO_PI * np.fft.fftfreq(nx, d=1.0 / nx)
    def rhs(u):
        U = np.fft.fft(u)
        ux = np.real(np.fft.ifft(1j * k * U)); uxx = np.real(np.fft.ifft(-(k ** 2) * U))
        uxxx = np.real(np.fft.ifft(-1j * k ** 3 * U))
        T = {"1": np.ones_like(u), "u": u, "u_x": ux, "u_xx": uxx, "u_xxx": uxxx, "u^2": u ** 2,
             "u*u_x": u * ux, "u*u_xx": u * uxx}
        return sum(cf * T[n] for cf, n in zip(coefs, names) if cf != 0)
    out, u = [u0.copy()], u0.copy()
    for i in range(1, len(t_grid)):
        h = (t_grid[i] - t_grid[i - 1]) / nsub
        for _ in range(nsub):
            k1 = rhs(u); k2 = rhs(u + h / 2 * k1); k3 = rhs(u + h / 2 * k2); k4 = rhs(u + h * k3)
            u = u + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        out.append(u.copy())
    return np.stack(out)


# ============================================================================ classical baseline (strong-constraint 4D-Var)
def fit_var(args, phys, truth, raw, nx=64, sub=4):
    xg, tg, ug = truth
    sens, tidx, obs = raw
    xs = torch.tensor(xg[sens], dtype=DT)
    k = TWO_PI * torch.fft.fftfreq(nx, d=1.0 / nx).to(DT)
    xx = torch.arange(nx, dtype=DT) / nx
    K = args.K
    ic = nn.Parameter(torch.zeros(2 * K + 1)); 
    with torch.no_grad():
        ic[0] = float(obs[0].mean())
    params = [ic] + [p for p in phys.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=args.var_lr)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=max(1, args.var_steps // 3), gamma=0.3)
    dt = float(tg[1] - tg[0]); h = dt / sub
    n_steps = len(tg) - 1

    def integrate(n_out):
        u = fourier(xx[:, None], K) @ ic
        kap, _ = phys.kappa_x(xx[:, None]); kap = kap[:, 0]
        mu = phys.mu_val()
        out = [u]
        def rhs(u, tt):
            U = torch.fft.fft(u)
            ux = torch.fft.ifft(1j * k * U).real
            c = phys.c(torch.tensor([[tt]], dtype=DT))[0, 0]
            return -c * ux + torch.fft.ifft(1j * k * torch.fft.fft(kap * ux)).real - mu * u
        tt = 0.0
        for i in range(n_out):
            for _ in range(sub):
                k1 = rhs(u, tt); k2 = rhs(u + h / 2 * k1, tt + h / 2); k3 = rhs(u + h / 2 * k2, tt + h / 2)
                k4 = rhs(u + h * k3, tt + h); u = u + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4); tt += h
            out.append(u)
        return torch.stack(out)  # (n_out+1, nx)

    def at_points(U, xq):  # exact trigonometric interpolation of grid states to arbitrary x
        C = torch.fft.fft(U, dim=1) / nx
        E = torch.exp(1j * k[None, :] * xq[:, None])  # (P, nx)
        return (C.to(torch.complex64) @ E.T.to(torch.complex64)).real

    obs_t = torch.tensor(obs, dtype=DT)
    n_obs_steps = int(tidx[-1])
    for it in range(args.var_steps):
        opt.zero_grad()
        U = integrate(n_obs_steps)
        pred = at_points(U[tidx], xs)
        loss = ((pred - obs_t) ** 2).mean() + args.l1_wind * phys.l1()
        loss.backward(); opt.step(); sched.step()
        if args.verbose and it % 200 == 0:
            print(f"  var {it} loss={loss.item():.3e} c0={phys.c0.item():.3f} kappa={phys.kappa.item():.4f}", flush=True)
    with torch.no_grad():
        U = integrate(n_steps)
        up = at_points(U, torch.tensor(xg, dtype=DT)).numpy()
    return up, phys


# ============================================================================ experiment
def rel_l2(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def make_data(args):
    xg, tg, ug = ground_truth(args)
    srng = np.random.default_rng(args.layout_seed)
    sens = np.sort(srng.choice(len(xg), args.n_sensors, replace=False))
    tidx = np.where(tg <= args.t_obs + 1e-9)[0][:: args.obs_stride]
    TT, XX = np.meshgrid(tg[tidx], xg[sens], indexing="ij")
    rng = np.random.default_rng(args.seed)
    obs = ug[np.ix_(tidx, sens)] + args.noise * np.abs(ug).max() * rng.standard_normal((len(tidx), len(sens)))
    tens = lambda a: torch.tensor(a.reshape(-1, 1), dtype=DT)
    return (xg, tg, ug), (tens(XX), tens(TT), tens(obs)), (sens, tidx, obs)


def train(model, phys, data, args, steps, lr, physics=True, masks=None, train_phys=True, log=None):
    xd, td, ud = data
    params = net_params(model) + (list(phys.parameters()) if (physics and train_phys) else [])
    opt = torch.optim.Adam(params, lr=lr)
    warm = args.wind_warmup if (physics and train_phys) else 0
    wind_params = [p for n, p in phys.named_parameters() if n in ("c0", "alpha", "beta")]
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=max(1, steps // 3), gamma=0.3)
    mats = [p for p in net_params(model) if p.dim() == 2]
    last = None
    for it in range(steps):
        opt.zero_grad()
        l_data = ((model(xd, td) - ud) ** 2).mean()
        loss = l_data
        if physics:
            xc = torch.rand(args.n_coll, 1, dtype=DT)
            if args.causal:   # stratified in time: n_coll / M points per time bin, bins in order
                M = args.causal_bins
                tc = ((torch.arange(args.n_coll, dtype=DT) // (args.n_coll // M)).clamp(max=M - 1)[:, None]
                      + torch.rand(args.n_coll, 1, dtype=DT)) / M * args.t_end
            else:
                tc = torch.rand(args.n_coll, 1, dtype=DT) * args.t_end
            d, tcg = grads(model, xc, tc)
            kap, dkap = phys.kappa_x(xc)
            r = d["u_t"] + phys.c(tcg) * d["u_x"] - kap * d["u_xx"] - dkap * d["u_x"] + phys.mu_val() * d["u"]
            if args.causal:   # causal weights w_i = exp(-eps * sum_{k<i} L_k), no gradient (Wang et al., CMAME 2024)
                Lb = (r ** 2).view(M, -1).mean(1)
                w = torch.exp(-args.causal_eps * torch.cumsum(torch.cat([Lb.new_zeros(1), Lb[:-1]]), 0)).detach()
                l_res = (w * Lb).mean()
            else:
                l_res = (r ** 2).mean()
            loss = loss + args.lam * l_res + args.l1_wind * phys.l1()
        else:
            loss = loss + args.wd * sum((p ** 2).sum() for p in mats)
        if physics and args.gauge > 0 and getattr(model, "comoving", False):
            loss = loss + args.gauge * gauge_penalty(model, phys, args)
        loss.backward()
        if it < warm:   # wind warm-up: let the field form in the initial frame before the frame may move
            for p in wind_params:
                if p.grad is not None:
                    p.grad.zero_()
        if masks is not None:
            for p in mats:
                p.grad.mul_(masks[id(p)])
        opt.step(); sched.step()
        if masks is not None:
            with torch.no_grad():
                for p in mats:
                    p.mul_(masks[id(p)])
        last = (loss.item(), l_data.item())
        if log is not None and it % 1000 == 0:
            print(f"  {it:6d} loss={last[0]:.3e} data={last[1]:.3e} c0={phys.c0.item():.3f} "
                  f"kappa={phys.kappa.item():.4f}", flush=True)
    return last


def gauge_penalty(model, phys, args, n_t=16, n_xi=64):
    """Gauge fixing for co-moving models. In the true frame the field only diffuses/decays, which leaves the phase of
    every spatial Fourier mode unchanged (Prop. 2). Penalise changes of the first-mode phase of u(xi, t) over the whole
    horizon, so the frame (hence the wind dictionary) must carry all translation instead of the field drifting inside it."""
    t = torch.cat([torch.zeros(1, dtype=DT), torch.rand(n_t, dtype=DT) * args.t_end])
    xi = torch.arange(n_xi, dtype=DT) / n_xi
    T = t.repeat_interleave(n_xi)[:, None]
    XI = xi.repeat(len(t))[:, None]
    u = model(XI + phys.X(T), T).view(len(t), n_xi)
    re = (u * torch.cos(TWO_PI * xi)).mean(1); im = -(u * torch.sin(TWO_PI * xi)).mean(1)
    mag = torch.sqrt(re ** 2 + im ** 2) + 1e-8
    cr, ci = re / mag, im / mag
    return ((cr[1:] - cr[0]) ** 2 + (ci[1:] - ci[0]) ** 2).mean()


def refine_frame(model, phys, args, xg, tg):
    """Frame refinement by sparse regression of the plume displacement.
    A translation by d multiplies every spatial Fourier mode by exp(-2 pi i k d), and diffusion/decay do not change
    the phase, so the phase of the first mode of the fitted field u(x, t) gives the displacement X(t) - X(0).
    Regress it on the integrated wind dictionary {t, sin(w_j t)/w_j, (1-cos(w_j t))/w_j} with STLSQ and set the wind."""
    tt = tg[tg <= args.t_obs + 1e-9]
    TT, XX = np.meshgrid(tt, xg, indexing="ij")
    with torch.no_grad():
        u = model(torch.tensor(XX.reshape(-1, 1), dtype=DT), torch.tensor(TT.reshape(-1, 1), dtype=DT))
    u = u.numpy().reshape(len(tt), len(xg))
    m1 = (u * np.exp(-2j * np.pi * xg)[None, :]).sum(1)
    disp = -np.unwrap(np.angle(m1)) / (2 * np.pi)
    disp = disp - disp[0]
    cols, names = [tt], ["c0"]
    for j in range(1, args.n_harm + 1):
        w = TWO_PI * j
        cols += [np.sin(w * tt) / w, (1 - np.cos(w * tt)) / w]; names += [f"a{j}", f"b{j}"]
    xi = stlsq(np.stack(cols, 1), disp, thresh=args.refine_thresh)
    with torch.no_grad():
        phys.c0.fill_(float(xi[0]))
        for j in range(args.n_harm):
            phys.alpha[j] = float(xi[1 + 2 * j]); phys.beta[j] = float(xi[2 + 2 * j])
    return dict(zip(names, map(float, xi)))


def train_lbfgs(model, phys, data, args, physics=True):
    """Full-batch L-BFGS with strong-Wolfe line search on a FIXED collocation set (Rathore et al. 2024; Xu et al. 2025)."""
    xd, td, ud = data
    params = net_params(model) + ([p for p in phys.parameters() if p.requires_grad] if physics else [])
    g = torch.Generator().manual_seed(args.seed + 777)
    xc = torch.rand(2 * args.n_coll, 1, generator=g, dtype=DT)
    tc = torch.rand(2 * args.n_coll, 1, generator=g, dtype=DT) * args.t_end
    opt = torch.optim.LBFGS(params, lr=1.0, max_iter=args.lbfgs_steps, max_eval=int(1.25 * args.lbfgs_steps),
                            history_size=50, tolerance_grad=1e-12, tolerance_change=1e-15, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = ((model(xd, td) - ud) ** 2).mean()
        if physics:
            d, tcg = grads(model, xc, tc)
            kap, dkap = phys.kappa_x(xc)
            r = d["u_t"] + phys.c(tcg) * d["u_x"] - kap * d["u_xx"] - dkap * d["u_x"] + phys.mu_val() * d["u"]
            loss = loss + args.lam * (r ** 2).mean() + args.l1_wind * phys.l1()
        loss.backward()
        return loss
    opt.step(closure)


def frame_search(args, data):
    """Initialise the wind by a coarse scan: short fits of a tiny co-moving model for each candidate speed,
    with the speed frozen; pick the candidate with the lowest total loss."""
    import copy
    fs_args = copy.copy(args); fs_args.lam = args.fs_lam   # the search always uses its own fixed physics weight

    def scan(grid, steps):
        out = []
        for c_try in grid:
            torch.manual_seed(0)
            phys = Physics(c0=float(c_try), kappa0=0.01, n_harm=0)
            model = Separable(phys, R=4, K=args.K, comoving=True)
            loss, _ = train(model, phys, data, fs_args, steps=steps, lr=1e-2, physics=True, train_phys=False)
            out.append((float(c_try), loss))
        return out

    # stage 1: coarse grid over [-c_max, c_max]; stage 2: fine grid around the coarse optimum, longer fits
    # random grid offsets (per seed) so that the true wind never lies on the search grid
    orng = np.random.default_rng(10_000 + args.seed)
    off = orng.uniform(0, args.c_step) if args.fs_offset else 0.0
    off2 = orng.uniform(-args.c_step / 20, args.c_step / 20) if args.fs_offset else 0.0
    coarse = scan(np.arange(-args.c_max + off, args.c_max + 1e-9, args.c_step), args.fs_steps)
    c1 = min(coarse, key=lambda z: z[1])[0]
    fine = scan(np.arange(c1 - args.c_step + off2, c1 + args.c_step + 1e-9, args.c_step / 10), 2 * args.fs_steps)
    return min(fine, key=lambda z: z[1])[0], coarse + fine


def run(args):
    global DT
    if args.fp64:
        DT = torch.float64
        torch.set_default_dtype(torch.float64)
    torch.manual_seed(args.seed)
    (xg, tg, ug), data, raw = make_data(args)
    nt, nx = ug.shape
    t0 = time.time()
    c_init, fs_scores = 0.5, None
    if args.frame_search:
        c_init, fs_scores = frame_search(args, data)
    torch.manual_seed(args.seed)
    if args.c0_init is not None:
        c_init = args.c0_init
    phys = Physics(c0=c_init, kappa0=0.02, n_harm=args.n_harm, n_kharm=args.n_kharm, learn_mu=args.learn_mu)
    if args.alpha_init or args.beta_init:   # initialise the wind dictionary (e.g. from a stage-1 transport estimate)
        with torch.no_grad():
            for j, v in enumerate(args.alpha_init or []):
                phys.alpha[j] = v
            for j, v in enumerate(args.beta_init or []):
                phys.beta[j] = v
    if args.oracle:  # oracle frame: true wind, frozen
        with torch.no_grad():
            phys.c0.fill_(args.c)
            if args.n_harm and args.amp:
                phys.beta[int(round(args.freq)) - 1] = args.amp
        phys.c0.requires_grad_(False)
        if args.n_harm:
            phys.alpha.requires_grad_(False); phys.beta.requires_grad_(False)
    physics = args.model != "data_only"
    masks = None
    if args.model == "var":
        up, phys = fit_var(args, phys, (xg, tg, ug), raw)
        model = None
    else:
        model = build(args, phys)
        if args.refine and physics and args.n_harm and not args.oracle:
            refine_log = []
            n_stage = args.refine + 1
            for k in range(n_stage):
                train(model, phys, data, args, args.steps // n_stage, args.lr, physics=physics, log=args.verbose or None)
                if k < args.refine:
                    refine_log.append(refine_frame(model, phys, args, xg, tg))
                    if args.verbose:
                        print("  refined wind dictionary:", refine_log[-1], flush=True)
            args._refine_log = refine_log
        else:
            train(model, phys, data, args, args.steps, args.lr, physics=physics, log=args.verbose or None)
        if args.lbfgs_steps:
            train_lbfgs(model, phys, data, args, physics=physics)
    if args.model == "pruned":
        mats = [p for p in net_params(model) if p.dim() == 2]
        for target in args.prune_schedule:
            allw = torch.cat([p.detach().abs().flatten() for p in mats])
            thr = allw.kthvalue(int(target * allw.numel())).values
            masks = {id(p): (p.detach().abs() > thr).to(DT) for p in mats}
            with torch.no_grad():
                for p in mats:
                    p.mul_(masks[id(p)])
            train(model, phys, data, args, args.ft_steps, args.lr * 0.3, physics=True, masks=masks)
    train_time = time.time() - t0

    # ---------------------------------------------------------------- evaluation
    TT, XX = np.meshgrid(tg, xg, indexing="ij")
    if model is not None:
        with torch.no_grad():
            up = model(torch.tensor(XX.reshape(-1, 1), dtype=DT), torch.tensor(TT.reshape(-1, 1), dtype=DT))
        up = up.numpy().reshape(nt, nx)
    interp = tg <= args.t_obs + 1e-9
    n_total = (2 * args.K + 1) if model is None else sum(p.numel() for p in net_params(model))
    n_nz = n_total - (sum(int((m == 0).sum()) for m in masks.values()) if masks else 0)
    ttorch = torch.tensor(tg.reshape(-1, 1), dtype=DT)
    with torch.no_grad():
        c_hat_t = phys.c(ttorch).numpy().ravel()
    c_true_t = true_wind(tg, args.c, args.amp, args.freq)
    res = {
        "model": args.model, "fs": args.frame_search, "tag": args.tag, "seed": args.seed, "noise": args.noise,
        "c_true": args.c, "amp": args.amp, "kappa_true": args.kappa, "n_sensors": args.n_sensors,
        "err_interp": rel_l2(up[interp], ug[interp]), "err_extrap": rel_l2(up[~interp], ug[~interp]),
        "err_final": rel_l2(up[-1], ug[-1]),
        "mass_drift": float(np.abs(up.mean(1) - up[0].mean()).max() / ug[0].mean()),
        "n_params": n_total, "n_nonzero": n_nz, "train_time_s": train_time,
        "c_init": c_init, "fs_offset": args.fs_offset,
    }
    if physics:
        res.update({"c_hat": float(phys.c0.item()), "kappa_hat": float(phys.kappa.item()),
                    "wind_rmse": float(np.sqrt(np.mean((c_hat_t - c_true_t) ** 2))),
                    "kappa_relerr": abs(phys.kappa.item() - args.kappa) / args.kappa})
        if getattr(args, "_refine_log", None):
            res["refine_log"] = args._refine_log
        if args.n_harm:
            res["wind_alpha"] = phys.alpha.detach().numpy().tolist()
            res["wind_beta"] = phys.beta.detach().numpy().tolist()
        if args.n_kharm:
            res["kappa_a"] = phys.ka.detach().numpy().tolist()
            res["kappa_b"] = phys.kb.detach().numpy().tolist()
            res["kappa_amp_hat"] = float(phys.ka[0].item())
        if args.learn_mu:
            res["mu_hat"] = float(phys.mu.item())
    out = [res]

    # ---------------------------------------------------------------- learned field -> sparse PDE -> forecast
    if args.sindy and physics and args.amp == 0 and model is not None and args.kappa_amp == 0:
        Tf, Xf = np.meshgrid(tg[interp], xg, indexing="ij")
        d, _ = grads(model, torch.tensor(Xf.reshape(-1, 1), dtype=DT), torch.tensor(Tf.reshape(-1, 1), dtype=DT), 3)
        d = {k: v.detach().numpy().ravel() for k, v in d.items()}
        lib = {"1": np.ones_like(d["u"]), "u": d["u"], "u_x": d["u_x"], "u_xx": d["u_xx"], "u_xxx": d["u_xxx"],
               "u^2": d["u"] ** 2, "u*u_x": d["u"] * d["u_x"], "u*u_xx": d["u"] * d["u_xx"]}
        names = list(lib)
        xi = stlsq(np.stack([lib[n] for n in names], 1), d["u_t"], args.sindy_thresh)
        i0 = np.where(interp)[0][-1]
        if np.all(np.isfinite(xi)):
            fc = spectral_forecast(up[i0], xi, names, tg[i0:])
            err_ex = rel_l2(fc[1:], ug[~interp]) if np.all(np.isfinite(fc)) else float("nan")
        else:
            err_ex = float("nan")
        s = dict(res)
        s.update({"model": args.model + "_sindy", "sindy_terms": {n: float(v) for n, v in zip(names, xi) if v != 0},
                  "n_params": int((xi != 0).sum()), "n_nonzero": int((xi != 0).sum()), "err_extrap": err_ex,
                  "c_hat": float(-xi[names.index("u_x")]), "kappa_hat": float(xi[names.index("u_xx")]),
                  "kappa_relerr": abs(float(xi[names.index("u_xx")]) - args.kappa) / args.kappa})
        s["wind_rmse"] = abs(s["c_hat"] - args.c)
        out.append(s)

    os.makedirs(args.out, exist_ok=True)
    for r in out:
        name = f"{r['model']}{'+fs' if args.frame_search else ''}{args.tag}_c{args.c}_a{args.amp}_n{args.noise}_S{args.n_sensors}_s{args.seed}"
        if args.kappa_amp or args.mu:
            name += f"_ka{args.kappa_amp}_mu{args.mu}"
        with open(os.path.join(args.out, name + ".json"), "w") as f:
            json.dump(dict(r, kappa_amp_true=args.kappa_amp, mu_true=args.mu, basis=args.basis, oracle=args.oracle), f, indent=1)
        print(json.dumps({k: v for k, v in r.items() if k not in ("wind_alpha", "wind_beta")}), flush=True)
    if args.save_field:
        np.save(os.path.join(args.out, f"field_{args.model}{'+fs' if args.frame_search else ''}{args.tag}_c{args.c}_a{args.amp}_s{args.seed}.npy"),
                np.stack([up, ug]).astype(np.float32))
    return out


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="colr")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--c", type=float, default=1.0)
    p.add_argument("--amp", type=float, default=0.0, help="amplitude of sinusoidal wind variation")
    p.add_argument("--freq", type=float, default=1.0)
    p.add_argument("--kappa", type=float, default=0.01)
    p.add_argument("--noise", type=float, default=0.02)
    p.add_argument("--n_sensors", type=int, default=8)
    p.add_argument("--t_obs", type=float, default=0.5)
    p.add_argument("--t_end", type=float, default=1.0)
    p.add_argument("--obs_stride", type=int, default=2)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--rank", type=int, default=4)
    p.add_argument("--R", type=int, default=8)
    p.add_argument("--K", type=int, default=16)
    p.add_argument("--raw_x", type=int, default=0, help="control: raw (x, t) input for the dense PINN")
    p.add_argument("--n_harm", type=int, default=0)
    p.add_argument("--n_kharm", type=int, default=0, help="harmonics in the kappa(x) dictionary")
    p.add_argument("--learn_mu", type=int, default=0)
    p.add_argument("--kappa_amp", type=float, default=0.0, help="true kappa(x) = kappa (1 + kappa_amp sin 2 pi x)")
    p.add_argument("--mu", type=float, default=0.0, help="true first-order decay/deposition rate")
    p.add_argument("--basis", default="mlp", choices=["fourier", "mlp"])
    p.add_argument("--t_ff", type=int, default=0, help="temporal Fourier features (cycles 1..t_ff) for separable models")
    p.add_argument("--t_width", type=int, default=16)
    p.add_argument("--oracle", type=int, default=0)
    p.add_argument("--var_steps", type=int, default=1500)
    p.add_argument("--var_lr", type=float, default=2e-2)
    p.add_argument("--l1_wind", type=float, default=1e-5, help="L1 weight on wind/diffusivity dictionaries; must be small vs. the data MSE")
    p.add_argument("--steps", type=int, default=8000)
    p.add_argument("--ft_steps", type=int, default=2000)
    p.add_argument("--prune_schedule", type=float, nargs="+", default=[0.5, 0.75, 0.9])
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--lam", type=float, default=0.1)
    p.add_argument("--wd", type=float, default=1e-6)
    p.add_argument("--n_coll", type=int, default=2048)
    p.add_argument("--frame_search", type=int, default=0)
    p.add_argument("--c_max", type=float, default=8.0)
    p.add_argument("--c_step", type=float, default=0.5)
    p.add_argument("--fs_offset", type=int, default=1, help="random per-seed offset of the frame-search grid")
    p.add_argument("--fs_steps", type=int, default=300)
    p.add_argument("--fs_lam", type=float, default=0.1)
    p.add_argument("--sindy", type=int, default=1)
    p.add_argument("--sindy_thresh", type=float, default=0.05)
    p.add_argument("--save_field", type=int, default=0)
    p.add_argument("--verbose", type=int, default=0)
    p.add_argument("--tag", default="")
    p.add_argument("--fp64", type=int, default=0)
    p.add_argument("--refine", type=int, default=0, help="number of frame-refinement rounds (sparse regression of drift)")
    p.add_argument("--refine_thresh", type=float, default=0.05)
    p.add_argument("--c0_init", type=float, default=None)
    p.add_argument("--wind_warmup", type=int, default=0, help="steps with the wind frozen at its initial value")
    p.add_argument("--alpha_init", type=float, nargs="*", default=None)
    p.add_argument("--beta_init", type=float, nargs="*", default=None)
    p.add_argument("--gauge", type=float, default=0.0, help="weight of the gauge-fixing (frame phase) penalty")
    p.add_argument("--layout_seed", type=int, default=1234, help="seed of the fixed sensor layout")
    p.add_argument("--pdebench", default="", help="PDEBench advection .npz (pdebench_data.py); overrides the problem")
    p.add_argument("--pdebench_sample", type=int, default=0)
    p.add_argument("--lbfgs_steps", type=int, default=0)
    p.add_argument("--causal", type=int, default=0)
    p.add_argument("--causal_bins", type=int, default=32)
    p.add_argument("--causal_eps", type=float, default=1.0)
    p.add_argument("--out", default="results")
    return p


if __name__ == "__main__":
    run(parser().parse_args())
