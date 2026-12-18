"""2D extension: co-moving low-rank PINN for a pollutant plume advected by an unknown uniform wind vector.

PDE (periodic [0,1)^2):  u_t + cx u_x + cy u_y = kappa (u_xx + u_yy)
Data: n_sensors fixed sensors, t <= t_obs, 2% noise. Unknown (cx, cy, kappa). Forecast t in (t_obs, 1].
Models: data_only, dense (fixed frame MLP), dense_ff (fixed frame, Fourier features), sep (separable fixed frame),
        frame_mlp (co-moving MLP), colr (co-moving low rank, ours). +fs: 2D frame search on (cx, cy).
"""
import argparse, copy, json, math, os, time

import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(1)
DT = torch.float32
TWO_PI = 2 * math.pi


def exact_solution_2d(cx, cy, kappa, n=64, nt=101, T=1.0):
    x = np.arange(n) / n
    X, Y = np.meshgrid(x, x, indexing="ij")
    def g(x0, y0, w):
        out = 0
        for sx in (-1, 0, 1):
            for sy in (-1, 0, 1):
                out = out + np.exp(-((X - x0 + sx) ** 2 + (Y - y0 + sy) ** 2) / (2 * w ** 2))
        return out
    u0 = 1.0 * g(0.25, 0.3, 0.06) + 0.7 * g(0.65, 0.7, 0.09)
    t = np.linspace(0, T, nt)
    k = TWO_PI * np.fft.fftfreq(n, d=1.0 / n)
    KX, KY = np.meshgrid(k, k, indexing="ij")
    U0 = np.fft.fft2(u0)
    u = np.stack([np.real(np.fft.ifft2(U0 * np.exp(-1j * (KX * cx + KY * cy) * tt - kappa * (KX ** 2 + KY ** 2) * tt)))
                  for tt in t])
    return x, t, u  # (nt, n, n)


def load_wind(path, hour0, hours, L_km, nt_fine=2001, rng=None, noise=0.0):
    """Hourly 10 m wind (Open-Meteo archive JSON) -> nondimensional uniform wind on t in [0,1].
    Time scale T = `hours`, length scale L. Returns fine time grid, true (cx, cy) and measured (cx, cy) with noise."""
    d = json.load(open(path))["hourly"]
    spd = np.array(d["wind_speed_10m"], float)[hour0:hour0 + hours + 1]
    th = np.deg2rad(np.array(d["wind_direction_10m"], float)[hour0:hour0 + hours + 1])
    u, v = -spd * np.sin(th), -spd * np.cos(th)            # direction is where wind comes FROM
    scale = hours * 3600.0 / (L_km * 1000.0)              # (m/s) -> domain lengths per unit time
    th_h = np.linspace(0, 1, hours + 1)
    tf = np.linspace(0, 1, nt_fine)
    cx, cy = np.interp(tf, th_h, u * scale), np.interp(tf, th_h, v * scale)
    if noise and rng is not None:   # hourly measurement noise, relative to the wind's std
        un = u + noise * u.std() * rng.standard_normal(u.shape)
        vn = v + noise * v.std() * rng.standard_normal(v.shape)
        mx, my = np.interp(tf, th_h, un * scale), np.interp(tf, th_h, vn * scale)
    else:
        mx, my = cx.copy(), cy.copy()
    return tf, (cx, cy), (mx, my)


def cumtrapz(t, c):
    return np.concatenate([[0.0], np.cumsum(0.5 * (c[1:] + c[:-1]) * np.diff(t))])


def exact_solution_2d_series(tf, cx, cy, kappa, n=64, nt=51):
    x = np.arange(n) / n
    X, Y = np.meshgrid(x, x, indexing="ij")
    def g(x0, y0, w):
        return sum(np.exp(-((X - x0 + a) ** 2 + (Y - y0 + b) ** 2) / (2 * w ** 2)) for a in (-1, 0, 1) for b in (-1, 0, 1))
    u0 = 1.0 * g(0.25, 0.3, 0.06) + 0.7 * g(0.65, 0.7, 0.09)
    t = np.linspace(0, 1, nt)
    PX, PY = np.interp(t, tf, cumtrapz(tf, cx)), np.interp(t, tf, cumtrapz(tf, cy))
    k = TWO_PI * np.fft.fftfreq(n, d=1.0 / n)
    KX, KY = np.meshgrid(k, k, indexing="ij")
    U0 = np.fft.fft2(u0)
    u = np.stack([np.real(np.fft.ifft2(U0 * np.exp(-1j * (KX * px + KY * py) - kappa * (KX ** 2 + KY ** 2) * tt)))
                  for tt, px, py in zip(t, PX, PY)])
    return x, t, u


def fourier2(x, y, K):
    f = [torch.ones_like(x)]
    for k in range(1, K + 1):
        f += [torch.sin(TWO_PI * k * x), torch.cos(TWO_PI * k * x), torch.sin(TWO_PI * k * y), torch.cos(TWO_PI * k * y)]
    return torch.cat(f, 1)


class MLP(nn.Module):
    def __init__(self, d_in, d_out, width, depth):
        super().__init__()
        dims = [d_in] + [width] * depth
        self.hidden = nn.ModuleList([nn.Linear(dims[i], dims[i + 1]) for i in range(depth)])
        self.out = nn.Linear(width, d_out)

    def forward(self, h):
        for l in self.hidden:
            h = torch.tanh(l(h))
        return self.out(h)


class Physics(nn.Module):
    """Uniform wind. Constant mode: learnable (cx, cy). Series mode: measured wind series (fixed) + learnable bias."""
    def __init__(self, cx=0.5, cy=0.5, kappa0=0.02, series=None):
        super().__init__()
        self.cx = nn.Parameter(torch.tensor(float(cx)))   # constant wind, or bias in series mode
        self.cy = nn.Parameter(torch.tensor(float(cy)))
        self.log_kappa = nn.Parameter(torch.tensor(math.log(kappa0)))
        self.series = series is not None
        if self.series:
            tf, mx, my = series
            self.register_buffer("tf_dt", torch.tensor(float(tf[1] - tf[0])))
            self.register_buffer("mx", torch.tensor(mx, dtype=DT)); self.register_buffer("my", torch.tensor(my, dtype=DT))
            self.register_buffer("PX", torch.tensor(cumtrapz(tf, mx), dtype=DT))
            self.register_buffer("PY", torch.tensor(cumtrapz(tf, my), dtype=DT))

    @property
    def kappa(self):
        return self.log_kappa.exp()

    def _interp(self, arr, t):
        s = (t / self.tf_dt).clamp(0, arr.numel() - 1 - 1e-4)
        i = s.floor().long(); w = s - i
        return arr[i] * (1 - w) + arr[i + 1] * w

    def wind(self, t):
        if not self.series:
            return self.cx, self.cy
        return self._interp(self.mx, t) + self.cx, self._interp(self.my, t) + self.cy

    def disp(self, t):  # X(t) = integral of the wind
        if not self.series:
            return self.cx * t, self.cy * t
        return self._interp(self.PX, t) + self.cx * t, self._interp(self.PY, t) + self.cy * t


class FieldMLP(nn.Module):
    def __init__(self, phys, K=2, width=64, depth=4, comoving=False):
        super().__init__()
        self.phys, self.K, self.comoving = phys, K, comoving
        self.net = MLP(1 + 4 * K + 1, 1, width, depth)

    def forward(self, x, y, t):
        if self.comoving:
            dx, dy = self.phys.disp(t)
            x, y = x - dx, y - dy
        return self.net(torch.cat([t, fourier2(x, y, self.K)], 1))


class Separable(nn.Module):
    """u = sum_r a_r(t) phi_r(xi, eta), phi = MLP on the K=2 periodic embedding (learned spatial basis)."""
    def __init__(self, phys, R=16, comoving=True, x_width=48, t_width=16):
        super().__init__()
        self.phys, self.comoving = phys, comoving
        self.phi = MLP(9, R, x_width, 2)
        self.a = MLP(1, R, t_width, 2)

    def forward(self, x, y, t):
        if self.comoving:
            dx, dy = self.phys.disp(t)
            x, y = x - dx, y - dy
        return (self.a(t) * self.phi(fourier2(x, y, 2))).sum(1, keepdim=True)


def build(model, phys, args):
    if model in ("data_only", "dense"):
        return FieldMLP(phys, K=2)
    if model == "dense_ff":
        return FieldMLP(phys, K=8)
    if model == "frame_mlp":
        return FieldMLP(phys, K=2, comoving=True)
    if model == "sep":
        return Separable(phys, R=args.R, comoving=False, x_width=args.x_width, t_width=args.t_width)
    if model == "colr":
        return Separable(phys, R=args.R, comoving=True, x_width=args.x_width, t_width=args.t_width)
    raise ValueError(model)


def net_params(m):
    return [p for n, p in m.named_parameters() if not n.startswith("phys.")]


def residual(model, phys, x, y, t):
    x = x.clone().requires_grad_(True); y = y.clone().requires_grad_(True); t = t.clone().requires_grad_(True)
    u = model(x, y, t)
    g = lambda a, b: torch.autograd.grad(a.sum(), b, create_graph=True)[0]
    ux, uy = g(u, x), g(u, y)
    wx, wy = phys.wind(t)
    return g(u, t) + wx * ux + wy * uy - phys.kappa * (g(ux, x) + g(uy, y))


def train(model, phys, data, args, steps, lr, physics=True, train_phys=True, lam=None):
    xd, yd, td, ud = data
    lam = args.lam if lam is None else lam
    params = net_params(model) + (list(phys.parameters()) if (physics and train_phys) else [])
    opt = torch.optim.Adam(params, lr=lr)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=max(1, steps // 3), gamma=0.3)
    last = None
    for it in range(steps):
        opt.zero_grad()
        ld = ((model(xd, yd, td) - ud) ** 2).mean()
        loss = ld
        if physics:
            n = args.n_coll
            r = residual(model, phys, torch.rand(n, 1), torch.rand(n, 1), torch.rand(n, 1) * args.t_end)
            loss = loss + lam * (r ** 2).mean()
        loss.backward(); opt.step(); sched.step()
        last = loss.item()
        if args.verbose and it % 1000 == 0:
            print(f"  {it} loss={last:.3e} data={ld.item():.3e} c=({phys.cx.item():.3f},{phys.cy.item():.3f}) "
                  f"k={phys.kappa.item():.4f}", flush=True)
    return last


def frame_search(args, data):
    def scan(cands, steps):
        out = []
        for cx, cy in cands:
            torch.manual_seed(0)
            phys = Physics(cx, cy, 0.01)
            m = Separable(phys, R=8, comoving=True, x_width=32)
            out.append(((cx, cy), train(m, phys, data, args, steps, 1e-2, True, False, lam=args.fs_lam)))
        return out
    orng = np.random.default_rng(10_000 + args.seed)   # random grid offsets: the true wind is never on the grid
    ox, oy = (orng.uniform(0, args.c_step, 2) if args.fs_offset else (0.0, 0.0))
    gx0 = np.arange(-args.c_max + ox, args.c_max + 1e-9, args.c_step); gy0 = np.arange(-args.c_max + oy, args.c_max + 1e-9, args.c_step)
    coarse = scan([(a, b) for a in gx0 for b in gy0], args.fs_steps)
    (c1x, c1y), _ = min(coarse, key=lambda z: z[1])
    f = args.c_step / 5
    gx = np.arange(c1x - args.c_step, c1x + args.c_step + 1e-9, f)
    gy = np.arange(c1y - args.c_step, c1y + args.c_step + 1e-9, f)
    fine = scan([(a, b) for a in gx for b in gy], 2 * args.fs_steps)
    return min(fine, key=lambda z: z[1])[0]


def fit_var2d(args, phys, data, xg, tg, ng=32, K=8):
    """Strong-constraint 4D-Var with the EXACT Fourier propagator of the constant-kappa, uniform-wind PDE:
    U(t) = U0 exp(-i k.X(t) - kappa |k|^2 t). Unknowns: low-pass initial condition on an ng x ng grid (|k| <= K
    per axis), wind (or wind bias in series mode) and kappa. Fitted to the same sensor data."""
    xd, yd, td, ud = data
    k1 = TWO_PI * torch.fft.fftfreq(ng, d=1.0 / ng).to(DT)
    KX, KY = torch.meshgrid(k1, k1, indexing="ij")
    mask = ((KX.abs() <= TWO_PI * K) & (KY.abs() <= TWO_PI * K)).to(torch.complex64)
    ic = nn.Parameter(torch.full((ng, ng), float(ud.mean())))
    opt = torch.optim.Adam([ic] + list(phys.parameters()), lr=args.var_lr)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=max(1, args.var_steps // 3), gamma=0.3)
    tq, inv = torch.unique(td[:, 0], return_inverse=True)

    def field_hat(times):
        U0 = torch.fft.fft2(ic.to(torch.complex64)) * mask
        dx, dy = phys.disp(times[:, None])
        ph = -1j * (KX[None] * dx[:, :, None] + KY[None] * dy[:, :, None]) - phys.kappa * (KX ** 2 + KY ** 2)[None] * times[:, None, None]
        return U0[None] * torch.exp(ph)            # (T, ng, ng)

    def at_points(Uh, xs, ys, tid):  # trigonometric interpolation at (xs, ys) for time index tid
        C = Uh[tid] / ng ** 2                     # (P, ng, ng)
        ex = torch.exp(1j * k1[None, :] * xs.to(torch.complex64))   # (P, ng)
        ey = torch.exp(1j * k1[None, :] * ys.to(torch.complex64))
        return torch.einsum("pij,pi,pj->p", C, ex, ey).real

    for it in range(args.var_steps):
        opt.zero_grad()
        pred = at_points(field_hat(tq), xd, yd, inv)
        loss = ((pred - ud[:, 0]) ** 2).mean()
        if args.var_reg:   # Sobolev-H1 background penalty on the initial condition
            U0 = torch.fft.fft2(ic.to(torch.complex64)) * mask / ng ** 2
            loss = loss + args.var_reg * ((KX ** 2 + KY ** 2) * U0.abs() ** 2).sum()
        loss.backward(); opt.step(); sched.step()
    with torch.no_grad():
        Uh = field_hat(torch.tensor(tg, dtype=DT))
        n = len(xg)
        big = torch.zeros(len(tg), n, n, dtype=torch.complex64)   # zero-pad spectrum to the evaluation grid
        h = ng // 2
        big[:, :h, :h] = Uh[:, :h, :h]; big[:, -h:, :h] = Uh[:, -h:, :h]
        big[:, :h, -h:] = Uh[:, :h, -h:]; big[:, -h:, -h:] = Uh[:, -h:, -h:]
        up = torch.fft.ifft2(big).real.numpy() * (n / ng) ** 2
    return up, ic.numel()


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def run(args):
    torch.manual_seed(args.seed)
    series = None
    if args.wind_file:
        wrng = np.random.default_rng(10_000 + args.seed)
        tf, (tcx, tcy), (mcx, mcy) = load_wind(args.wind_file, args.hour0, args.hours, args.L_km, rng=wrng,
                                                noise=args.wind_noise)
        xg, tg, ug = exact_solution_2d_series(tf, tcx, tcy, args.kappa, n=args.n, nt=args.nt)
        series = (tf, mcx, mcy)
        args.cx, args.cy = float(tcx.mean()), float(tcy.mean())
    else:
        xg, tg, ug = exact_solution_2d(args.cx, args.cy, args.kappa, n=args.n, nt=args.nt)
    n = len(xg)
    srng = np.random.default_rng(1234)
    sidx = srng.choice(n * n, args.n_sensors, replace=False)
    sx, sy = xg[sidx // n], xg[sidx % n]
    tidx = np.where(tg <= args.t_obs + 1e-9)[0]
    rng = np.random.default_rng(args.seed)
    obs = ug[tidx][:, sidx // n, sidx % n]
    obs = obs + args.noise * np.abs(ug).max() * rng.standard_normal(obs.shape)
    TT = np.repeat(tg[tidx][:, None], len(sidx), 1)
    col = lambda a: torch.tensor(np.asarray(a, dtype=np.float64).reshape(-1, 1), dtype=DT)
    data = (col(np.tile(sx, (len(tidx), 1))), col(np.tile(sy, (len(tidx), 1))), col(TT), col(obs))

    t0 = time.time()
    c_init = (0.0, 0.0) if series is not None else (0.5, 0.5)
    if args.frame_search and series is None:
        c_init = frame_search(args, data)
    torch.manual_seed(args.seed)
    phys = Physics(*c_init, 0.02, series=series)
    physics = args.model != "data_only"
    if args.model == "var":
        up_var, n_var = fit_var2d(args, phys, data, xg, tg, K=args.var_K)
        model = None
    else:
        model = build(args.model, phys, args)
        train(model, phys, data, args, args.steps, args.lr, physics)
    tt = time.time() - t0

    X, Y = np.meshgrid(xg, xg, indexing="ij")
    up = np.zeros_like(ug)
    if model is None:
        up = up_var
    else:
        with torch.no_grad():
            for i, t in enumerate(tg):
                up[i] = model(col(X), col(Y), col(np.full(X.size, t))).numpy().reshape(n, n)
    interp = tg <= args.t_obs + 1e-9
    res = {"model": args.model, "fs": args.frame_search, "seed": args.seed, "cx_true": args.cx, "cy_true": args.cy,
           "kappa_true": args.kappa, "noise": args.noise, "n_sensors": args.n_sensors,
           "err_interp": rel(up[interp], ug[interp]), "err_extrap": rel(up[~interp], ug[~interp]),
           "err_final": rel(up[-1], ug[-1]), "n_params": n_var if model is None else sum(p.numel() for p in net_params(model)),
           "train_time_s": tt, "c_init": list(map(float, c_init)), "tag": args.tag, "lam": args.lam,
           "var_K": args.var_K if args.model == "var" else None}
    if physics:
        cv = np.array([phys.cx.item(), phys.cy.item()]); ct = np.array([args.cx, args.cy])
        if series is not None:   # report learned bias; true bias is zero (noise is zero-mean)
            cv = cv + ct
        res.update({"cx_hat": cv[0], "cy_hat": cv[1], "wind_relerr": float(np.linalg.norm(cv - ct) / np.linalg.norm(ct)),
                    "kappa_hat": phys.kappa.item(), "kappa_relerr": abs(phys.kappa.item() - args.kappa) / args.kappa})
    os.makedirs(args.out, exist_ok=True)
    name = f"{args.model}{'+fs' if args.frame_search else ''}{args.tag}_cx{args.cx}_cy{args.cy}_n{args.noise}_S{args.n_sensors}_s{args.seed}"
    if series is not None:
        name = f"{args.model}{args.tag}_real_h{args.hour0}_wn{args.wind_noise}_S{args.n_sensors}_s{args.seed}"
        res.update({"hour0": args.hour0, "wind_noise": args.wind_noise, "real_wind": 1})
    with open(os.path.join(args.out, name + ".json"), "w") as f:
        json.dump({k: (float(v) if isinstance(v, np.floating) else v) for k, v in res.items()}, f, indent=1)
    if args.save_field:
        np.save(os.path.join(args.out, "field_" + name + ".npy"), np.stack([up, ug]).astype(np.float32))
    print(json.dumps({k: (float(v) if isinstance(v, np.floating) else v) for k, v in res.items()}), flush=True)


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="colr")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cx", type=float, default=3.0)
    p.add_argument("--cy", type=float, default=1.5)
    p.add_argument("--kappa", type=float, default=0.005)
    p.add_argument("--noise", type=float, default=0.02)
    p.add_argument("--n_sensors", type=int, default=16)
    p.add_argument("--n", type=int, default=64)
    p.add_argument("--nt", type=int, default=51)
    p.add_argument("--t_obs", type=float, default=0.5)
    p.add_argument("--t_end", type=float, default=1.0)
    p.add_argument("--R", type=int, default=16)
    p.add_argument("--x_width", type=int, default=48)
    p.add_argument("--t_width", type=int, default=16)
    p.add_argument("--steps", type=int, default=8000)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--lam", type=float, default=0.1)
    p.add_argument("--n_coll", type=int, default=2048)
    p.add_argument("--frame_search", type=int, default=1)
    p.add_argument("--c_max", type=float, default=4.0)
    p.add_argument("--c_step", type=float, default=1.0)
    p.add_argument("--fs_offset", type=int, default=1)
    p.add_argument("--fs_steps", type=int, default=200)
    p.add_argument("--fs_lam", type=float, default=0.1)
    p.add_argument("--save_field", type=int, default=0)
    p.add_argument("--verbose", type=int, default=0)
    p.add_argument("--tag", default="")
    p.add_argument("--var_steps", type=int, default=3000)
    p.add_argument("--var_lr", type=float, default=2e-2)
    p.add_argument("--var_K", type=int, default=8)
    p.add_argument("--var_reg", type=float, default=0.0)
    p.add_argument("--wind_file", default="")
    p.add_argument("--hour0", type=int, default=0)
    p.add_argument("--hours", type=int, default=48)
    p.add_argument("--L_km", type=float, default=72.0)
    p.add_argument("--wind_noise", type=float, default=0.1)
    p.add_argument("--out", default="results2d")
    return p


if __name__ == "__main__":
    run(parser().parse_args())
