"""Flow-map low-rank PINN (FM-LR) prototype: transport by a spatially varying, unknown wind.

PDE on the periodic unit square:  u_t + v(x,t).grad u = kappa lap u,   v = (cx, cy) + curl psi(x, y)
Flows (ground truth, steady):
  swirl : LeVeque (1996) deformational vortex  psi = A/pi sin^2(pi x) sin^2(pi y), carried by a uniform wind
  shear : sheared wind u = cx + s sin(2 pi y), v = cy
Learned velocity (shared by every model's residual): uniform (cx, cy) + stream function on the 8 lowest real Fourier
modes |m|,|n| <= 1 (divergence-free by construction).
Data: n_sensors fixed noisy sensors on t <= t_obs; reconstruct t <= t_obs and forecast t in (t_obs, 1].

Models (all with the same learned velocity in the residual):
  dense    fixed-frame MLP PINN
  colr     co-moving low-rank PINN: frame translates with the uniform part (cx, cy) only
  fmlr     OURS: u = sum_r a_r(t) phi_r(Xi(x, t)), Xi = back-trajectory of the full learned velocity to t = 0
           (RK4, n_rk steps), so advection by the whole field cancels from the residual
"""
import argparse, json, math, os, time

import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(1)
TWO_PI = 2 * math.pi
MODES = [(1, 0), (0, 1), (1, 1), (1, -1)]           # (m, n); cos and sin of each -> 8 stream-function modes


# ------------------------------------------------------------------------------------------------ ground truth
def true_psi_coefs(flow, A, s):
    """Coefficients of the true stream function on [cos, sin] x MODES (exact for both flows)."""
    c = np.zeros(2 * len(MODES))
    if flow == "swirl":   # A/pi sin^2 sin^2 = A/(4 pi) [1 - cos2pi x - cos2pi y + (cos2pi(x+y) + cos2pi(x-y))/2]
        k = A / (4 * math.pi)
        c[0], c[1], c[2], c[3] = -k, -k, k / 2, k / 2
    elif flow == "shear":  # u = s sin(2 pi y) = d psi/dy  ->  psi = -s/(2 pi) cos(2 pi y)
        c[1] = -s / TWO_PI
    return c


def velocity_np(X, Y, cx, cy, coefs):
    u = np.full_like(X, cx, dtype=float); v = np.full_like(X, cy, dtype=float)
    for j, (m, n) in enumerate(MODES):
        ph = TWO_PI * (m * X + n * Y)
        a, b = coefs[j], coefs[len(MODES) + j]              # psi += a cos(ph) + b sin(ph)
        dpsi = -a * np.sin(ph) + b * np.cos(ph)              # d psi / d ph
        u += dpsi * TWO_PI * n                               # u =  d psi / dy
        v -= dpsi * TWO_PI * m                               # v = -d psi / dx
    return u, v


def initial_condition(X, Y, x0=0.3, y0=0.5, w=0.08):
    out = 0.0
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            out = out + np.exp(-((X - x0 - i) ** 2 + (Y - y0 - j) ** 2) / (2 * w ** 2))
    return out


def solve(a, n=128, nt=51, dt=5e-4):
    """Pseudo-spectral (2/3 dealiased) RK4 solution on an n x n grid, saved at nt times in [0, 1]."""
    x = np.arange(n) / n
    X, Y = np.meshgrid(x, x, indexing="ij")
    coefs = true_psi_coefs(a.flow, a.A, a.s)
    U, V = velocity_np(X, Y, a.cx, a.cy, coefs)
    kk = np.fft.fftfreq(n, 1.0 / n)
    KX, KY = np.meshgrid(kk * TWO_PI, kk * TWO_PI, indexing="ij")
    mask = (np.abs(kk)[:, None] < n / 3) & (np.abs(kk)[None, :] < n / 3)
    lap = -(KX ** 2 + KY ** 2)

    def rhs(uh):
        ux = np.real(np.fft.ifft2(1j * KX * uh)); uy = np.real(np.fft.ifft2(1j * KY * uh))
        return mask * (-np.fft.fft2(U * ux + V * uy)) + a.kappa * lap * uh

    uh = np.fft.fft2(initial_condition(X, Y))
    nsteps = int(round(1.0 / dt)); save_every = nsteps // (nt - 1)
    out = [np.real(np.fft.ifft2(uh))]
    for i in range(1, nsteps + 1):
        k1 = rhs(uh); k2 = rhs(uh + 0.5 * dt * k1); k3 = rhs(uh + 0.5 * dt * k2); k4 = rhs(uh + dt * k3)
        uh = uh + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        if i % save_every == 0:
            out.append(np.real(np.fft.ifft2(uh)))
    return x, np.linspace(0, 1, nt), np.stack(out)        # (nt, n, n), indices [t, ix, iy]


# ------------------------------------------------------------------------------------------------ models
def fourier2(x, y, K=2):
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


class Flow(nn.Module):
    """v = (cx, cy) + curl psi, psi = sum_j a_j cos(2pi(m_j x + n_j y)) + b_j sin(...); kappa > 0."""
    def __init__(self, cx=0.0, cy=0.0, kappa0=0.01, learn_psi=True):
        super().__init__()
        self.cx = nn.Parameter(torch.tensor(float(cx))); self.cy = nn.Parameter(torch.tensor(float(cy)))
        self.psi = nn.Parameter(torch.zeros(2 * len(MODES)), requires_grad=learn_psi)
        self.log_kappa = nn.Parameter(torch.tensor(math.log(kappa0)))
        self.register_buffer("mn", torch.tensor(MODES, dtype=torch.float32))

    @property
    def kappa(self):
        return self.log_kappa.exp()

    def forward(self, x, y):
        ph = TWO_PI * (x * self.mn[:, 0] + y * self.mn[:, 1])            # (N, M)
        nm = len(MODES)
        dpsi = -self.psi[:nm] * torch.sin(ph) + self.psi[nm:] * torch.cos(ph)
        u = self.cx + (dpsi * TWO_PI * self.mn[:, 1]).sum(1, keepdim=True)
        v = self.cy - (dpsi * TWO_PI * self.mn[:, 0]).sum(1, keepdim=True)
        return u, v

    def backtrace(self, x, y, t, n_rk):
        """Position at time 0 of the particle at (x, y) at time t (RK4, n_rk steps of size t / n_rk). Steady flow."""
        h = -t / n_rk
        for _ in range(n_rk):
            u1, v1 = self(x, y)
            u2, v2 = self(x + 0.5 * h * u1, y + 0.5 * h * v1)
            u3, v3 = self(x + 0.5 * h * u2, y + 0.5 * h * v2)
            u4, v4 = self(x + h * u3, y + h * v3)
            x = x + h / 6 * (u1 + 2 * u2 + 2 * u3 + u4)
            y = y + h / 6 * (v1 + 2 * v2 + 2 * v3 + v4)
        return x, y


class Dense(nn.Module):
    def __init__(self, flow, width=64, depth=4):
        super().__init__()
        self.flow = flow; self.net = MLP(10, 1, width, depth)

    def forward(self, x, y, t):
        return self.net(torch.cat([t, fourier2(x, y)], 1))


class Separable(nn.Module):
    """u = sum_r a_r(t) phi_r(xi, eta). frame: 'colr' translates with (cx, cy); 'fmlr' back-traces the full flow."""
    def __init__(self, flow, frame, R=16, x_width=48, t_width=16, n_rk=8):
        super().__init__()
        self.flow, self.frame, self.n_rk = flow, frame, n_rk
        self.phi = MLP(9, R, x_width, 2)
        self.a = MLP(1, R, t_width, 2)

    def forward(self, x, y, t):
        if self.frame == "colr":
            x, y = x - self.flow.cx * t, y - self.flow.cy * t
        else:
            x, y = self.flow.backtrace(x, y, t, self.n_rk)
        return (self.a(t) * self.phi(fourier2(x, y))).sum(1, keepdim=True)


def residual(model, flow, x, y, t):
    x = x.clone().requires_grad_(True); y = y.clone().requires_grad_(True); t = t.clone().requires_grad_(True)
    u = model(x, y, t)
    g = lambda a, b: torch.autograd.grad(a.sum(), b, create_graph=True)[0]
    ux, uy = g(u, x), g(u, y)
    vx, vy = flow(x, y)
    return g(u, t) + vx * ux + vy * uy - flow.kappa * (g(ux, x) + g(uy, y))


def net_params(m):
    return [p for n, p in m.named_parameters() if not n.startswith("flow.")]


def train(model, flow, data, a, steps, lr, train_flow=True, lam=None, l1=None):
    xd, yd, td, ud = data
    lam = a.lam if lam is None else lam
    l1 = a.l1 if l1 is None else l1
    params = net_params(model) + ([p for p in flow.parameters() if p.requires_grad] if train_flow else [])
    opt = torch.optim.Adam(params, lr=lr)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=max(1, steps // 3), gamma=0.3)
    last = None
    for it in range(steps):
        opt.zero_grad()
        ld = ((model(xd, yd, td) - ud) ** 2).mean()
        n = a.n_coll
        r = residual(model, flow, torch.rand(n, 1), torch.rand(n, 1), torch.rand(n, 1) * a.t_end)
        loss = ld + lam * (r ** 2).mean() + l1 * flow.psi.abs().sum()
        loss.backward(); opt.step(); sched.step()
        last = loss.item()
        if a.verbose and it % 500 == 0:
            print(f"  {it} loss={last:.3e} data={ld.item():.3e} c=({flow.cx.item():.2f},{flow.cy.item():.2f}) "
                  f"psi={np.round(flow.psi.detach().numpy(), 3).tolist()} k={flow.kappa.item():.4f}", flush=True)
    return last


def flow_frame_search(a, data, c_prior, psi_prior):
    """Generalised frame search: scan the uniform wind around the prior with the prior stream function held fixed,
    scoring short fits of a small flow-map model (velocity frozen); coarse then fine grid. Returns (cx, cy)."""
    def scan(cands, steps):
        out = []
        for cx, cy in cands:
            torch.manual_seed(0)
            fl = Flow(cx, cy, 0.01)
            with torch.no_grad():
                fl.psi.copy_(torch.tensor(psi_prior, dtype=torch.float32))
            m = Separable(fl, "fmlr", R=8, x_width=32, n_rk=4)
            out.append(((cx, cy), train(m, fl, data, a, steps, 1e-2, train_flow=False, lam=a.fs_lam, l1=0.0)))
        return out
    st = a.ffs_step
    g = np.arange(-a.ffs_range, a.ffs_range + 1e-9, st)
    coarse = scan([(c_prior[0] + p, c_prior[1] + q) for p in g for q in g], a.fs_steps)
    (c1x, c1y), _ = min(coarse, key=lambda z: z[1])
    f = st / 5
    gx = np.arange(c1x - st, c1x + st + 1e-9, f); gy = np.arange(c1y - st, c1y + st + 1e-9, f)
    fine = scan([(p, q) for p in gx for q in gy], 2 * a.fs_steps)
    return min(fine, key=lambda z: z[1])[0]


def frame_search(a, data):
    """Uniform-wind scan with a small co-moving model (as in study2d.py); returns (cx, cy)."""
    def scan(cands, steps):
        out = []
        for cx, cy in cands:
            torch.manual_seed(0)
            fl = Flow(cx, cy, 0.01, learn_psi=False)
            m = Separable(fl, "colr", R=8, x_width=32)
            out.append(((cx, cy), train(m, fl, data, a, steps, 1e-2, train_flow=False, lam=a.fs_lam, l1=0.0)))
        return out
    g = np.arange(-a.c_max, a.c_max + 1e-9, a.c_step)
    coarse = scan([(p, q) for p in g for q in g], a.fs_steps)
    (c1x, c1y), _ = min(coarse, key=lambda z: z[1])
    f = a.c_step / 5
    gx = np.arange(c1x - a.c_step, c1x + a.c_step + 1e-9, f); gy = np.arange(c1y - a.c_step, c1y + a.c_step + 1e-9, f)
    fine = scan([(p, q) for p in gx for q in gy], 2 * a.fs_steps)
    return min(fine, key=lambda z: z[1])[0]


# ------------------------------------------------------------------------------------------------ run
def run(a):
    torch.manual_seed(a.seed)
    xg, tg, ug = solve(a)
    n = len(xg)
    srng = np.random.default_rng(a.layout_seed)
    sx, sy = srng.integers(0, n, a.n_sensors), srng.integers(0, n, a.n_sensors)
    tidx = np.where(tg <= a.t_obs + 1e-9)[0]
    obs = ug[tidx][:, sx, sy]
    obs = obs + a.noise * np.abs(ug).max() * np.random.default_rng(a.seed).standard_normal(obs.shape)
    TT = np.repeat(tg[tidx][:, None], a.n_sensors, 1)
    f32 = lambda z: torch.tensor(np.asarray(z, dtype=np.float32).reshape(-1, 1))
    data = (f32(np.broadcast_to(xg[sx], TT.shape)), f32(np.broadcast_to(xg[sy], TT.shape)), f32(TT), f32(obs))
    t0 = time.time()
    c0 = (0.0, 0.0)
    if a.frame_search:
        c0 = frame_search(a, data)
    if a.oracle:
        c0 = (a.cx, a.cy)
    psi_prior = (1 + a.prior_scale) * true_psi_coefs(a.flow, a.A, a.s)
    if a.prior:   # imperfect prior velocity (stands in for reanalysis): offset uniform wind, scaled stream function
        c0 = (a.cx + a.prior_dc[0], a.cy + a.prior_dc[1])
        if a.c_init2 is not None:
            c0 = tuple(a.c_init2)
        elif a.flow_fs:   # flow-aware frame search around the prior (shared by every model)
            c0 = tuple(float(v) for v in flow_frame_search(a, data, c0, psi_prior))
    torch.manual_seed(a.seed)
    flow = Flow(*c0, kappa0=0.01, learn_psi=a.model != "colr_uniform")
    if a.oracle:
        with torch.no_grad():
            flow.psi.copy_(torch.tensor(true_psi_coefs(a.flow, a.A, a.s), dtype=torch.float32))
            flow.log_kappa.fill_(math.log(a.kappa))
        for p in flow.parameters():
            p.requires_grad_(False)
    if a.prior and not a.oracle:
        with torch.no_grad():
            flow.psi.copy_(torch.tensor(psi_prior, dtype=torch.float32))
    model = Dense(flow) if a.model == "dense" else Separable(flow, "colr" if a.model.startswith("colr") else "fmlr",
                                                             R=a.R, n_rk=a.n_rk)
    if a.flow_warmup:   # variable-projection style: fit the field with the velocity frozen, then train jointly
        train(model, flow, data, a, a.flow_warmup, a.lr, train_flow=False)
        if a.steps > a.flow_warmup:
            train(model, flow, data, a, a.steps - a.flow_warmup, a.lr * a.joint_lr_scale)
    else:
        train(model, flow, data, a, a.steps, a.lr)
    train_time = time.time() - t0
    sub = slice(None, None, n // 64)                     # evaluate on a 64 x 64 sub-grid at all saved times
    Xe, Ye = np.meshgrid(xg[sub], xg[sub], indexing="ij")
    ue = ug[:, sub, sub]
    preds = []
    with torch.no_grad():
        for tk in tg:
            preds.append(model(f32(Xe), f32(Ye), f32(np.full(Xe.size, tk))).numpy().reshape(Xe.shape))
    up = np.stack(preds)
    rel = lambda p, q: float(np.linalg.norm(p - q) / np.linalg.norm(q))
    interp = tg <= a.t_obs + 1e-9
    true_c = true_psi_coefs(a.flow, a.A, a.s)
    Ut, Vt = velocity_np(Xe, Ye, a.cx, a.cy, true_c)
    Uh, Vh = velocity_np(Xe, Ye, flow.cx.item(), flow.cy.item(), flow.psi.detach().numpy())
    res = dict(model=a.model, flow=a.flow, seed=a.seed, A=a.A, s=a.s, cx_true=a.cx, cy_true=a.cy, kappa_true=a.kappa,
               n_sensors=a.n_sensors, noise=a.noise, fs=a.frame_search, oracle=a.oracle, tag=a.tag, prior=a.prior,
               n_rk=a.n_rk,
               err_interp=rel(up[interp], ue[interp]), err_extrap=rel(up[~interp], ue[~interp]),
               vel_relerr=float(np.sqrt(((Uh - Ut) ** 2 + (Vh - Vt) ** 2).mean() / (Ut ** 2 + Vt ** 2).mean())),
               c_hat=[flow.cx.item(), flow.cy.item()], psi_hat=flow.psi.detach().numpy().tolist(),
               psi_true=true_c.tolist(), kappa_hat=flow.kappa.item(), c_init=list(c0),
               n_params=sum(p.numel() for p in net_params(model)), train_time_s=train_time)
    os.makedirs(a.out, exist_ok=True)
    name = f"{a.flow}_{a.model}{a.tag}_A{a.A}_s{a.s}_S{a.n_sensors}_seed{a.seed}"
    json.dump(res, open(os.path.join(a.out, name + ".json"), "w"), indent=1)
    if a.save_field:
        np.save(os.path.join(a.out, name + "_field.npy"), np.stack([up, ue]).astype(np.float32))
    print(json.dumps({k: res[k] for k in ("flow", "model", "err_interp", "err_extrap", "vel_relerr", "c_hat",
                                          "kappa_hat", "n_params", "train_time_s")}), flush=True)


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="fmlr", choices=["dense", "colr", "colr_uniform", "fmlr"])
    p.add_argument("--flow", default="swirl", choices=["swirl", "shear"])
    p.add_argument("--A", type=float, default=1.0, help="swirl strength (max speed ~ A)")
    p.add_argument("--s", type=float, default=1.0, help="shear amplitude")
    p.add_argument("--cx", type=float, default=1.0)
    p.add_argument("--cy", type=float, default=0.5)
    p.add_argument("--kappa", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--layout_seed", type=int, default=1234)
    p.add_argument("--n_sensors", type=int, default=25)
    p.add_argument("--noise", type=float, default=0.02)
    p.add_argument("--t_obs", type=float, default=0.5)
    p.add_argument("--t_end", type=float, default=1.0)
    p.add_argument("--R", type=int, default=16)
    p.add_argument("--n_rk", type=int, default=8)
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--lam", type=float, default=0.1)
    p.add_argument("--l1", type=float, default=1e-5)
    p.add_argument("--n_coll", type=int, default=2048)
    p.add_argument("--frame_search", type=int, default=1)
    p.add_argument("--c_max", type=float, default=2.0)
    p.add_argument("--c_step", type=float, default=0.5)
    p.add_argument("--fs_steps", type=int, default=150)
    p.add_argument("--fs_lam", type=float, default=0.1)
    p.add_argument("--oracle", type=int, default=0)
    p.add_argument("--prior", type=int, default=0, help="initialise the flow at an imperfect prior (no frame search)")
    p.add_argument("--prior_dc", type=float, nargs=2, default=[-0.3, 0.2])
    p.add_argument("--prior_scale", type=float, default=-0.3, help="relative error of the prior stream function")
    p.add_argument("--flow_fs", type=int, default=0, help="flow-aware frame search around the prior")
    p.add_argument("--c_init2", type=float, nargs=2, default=None, help="explicit uniform-wind init (skips the search)")
    p.add_argument("--flow_warmup", type=int, default=0, help="steps with the velocity frozen before joint training")
    p.add_argument("--joint_lr_scale", type=float, default=1.0)
    p.add_argument("--ffs_range", type=float, default=0.5)
    p.add_argument("--ffs_step", type=float, default=0.125)
    p.add_argument("--save_field", type=int, default=0)
    p.add_argument("--verbose", type=int, default=0)
    p.add_argument("--tag", default="")
    p.add_argument("--out", default="results_flow")
    return p


if __name__ == "__main__":
    run(parser().parse_args())
