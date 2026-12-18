"""ETEX-1 real-tracer experiment: identify transport from station data and forecast the plume.

Data: data/etex/etex1.csv (etex_data.py). 3-hour-average PMCH concentrations (ng/m3) at 168 stations.
Release: 23 Oct 1994 16:00 - 24 Oct 03:50 UTC (t = 0 .. 11.8 h). We model the plume after the release has ended:
  fit window      : samples with t_start >= T_FIT0 and t_end <= T_FIT1   (default 14 h .. 35 h)
  forecast window : samples with t_start >= T_FIT1 and t_end <= T_FC1    (default 35 h .. 65 h)
PDE (source-free, after the release):  u_t + c(t) . grad u = kappa Lap u - mu u.
Coordinates: x, y in units of L = 1000 km (local projection about the source), t in units of T = 24 h from T_FIT0.

Wind models (shared by all field models):
  learned : c(t) = c0 + c1 (t - t_mid)           (2+2 parameters, identified from the tracer; frame search on c0)
  met     : c(t) = (1-w) c100(X(t),t) + w c850(X(t),t) + b,  w = sigmoid(.), b in R^2; reanalysis winds evaluated
            along the frame centre X(t) (dX/dt = c), i.e. a learned effective transport height. ERA5 100 m (Open-Meteo)
            and NCEP/NCAR 850 hPa. The reanalysis stands in for a weather forecast in the forecast window.
Field models:
  dense   : MLP(t, x, y)                     fixed frame
  comlp   : MLP(t, xi, eta)                  co-moving
  colr    : sum_r a_r(t) phi_r(xi, eta)      co-moving low rank (ours)
  puff    : single Gaussian puff, mass M(t)=M0 exp(-mu t), centre X(t), variance s0^2 + 2 kappa t  (classical baseline)
Observation operator: average of the model at 4 times inside each 3-hour sampling interval.
Metrics on the forecast window (DATEM / Draxler): NMSE, R, FB, FMS, KSP, RANK; and relative L2.
"""
import argparse, json, math, os, time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import xarray as xr

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "data", "etex")
L_KM, T_H = 1000.0, 24.0
SRC_LAT, SRC_LON, R_E = 48 + 3.5 / 60, -(2 + 0.5 / 60), 6371.0
# dataset configuration (set by configure(); defaults = ETEX-1)
CFG = dict(csv="etex1.csv", era5="era5_grid.npz", ncep="ncep_850_700_1994-10-23_27.nc",
           ref="1994-10-23T16:00", era5_offset_h=0.0, box=((-0.6, -0.8), (2.2, 1.6)), prefix="etex")


def configure(a):
    """Switch between ETEX-1 and CAPTEX (one release per run; data/captex/, captex_data.py)."""
    global D, SRC_LAT, SRC_LON
    if a.dataset == "captex":
        D = os.path.join(HERE, "data", "captex")
        rel = pd.read_csv(os.path.join(D, "releases.csv")).set_index("release").loc[a.release]
        SRC_LAT, SRC_LON = float(rel.lat), float(rel.lon)
        ref = np.datetime64(pd.Timestamp(rel.t).to_datetime64(), "m")
        CFG.update(csv="captex.csv", era5="era5_grid.npz", ncep="ncep_850_700_1983-09-18_11-01.nc", ref=str(ref),
                   era5_offset_h=float((ref - np.datetime64("1983-09-18T00:00")) / np.timedelta64(1, "h")),
                   box=((-0.3, -0.8), (1.3, 0.8)), prefix=f"captex_r{a.release}")


# ----------------------------------------------------------------------------------------------- data
def load_obs(a):
    df = pd.read_csv(os.path.join(D, CFG["csv"]))
    if "release" in df:
        df = df[df.release == a.release]
    df = df[df.valid == 1].copy()
    df["x"], df["y"] = df.x_km / L_KM, df.y_km / L_KM
    df["ts"], df["te"] = (df.t_start_h - a.t_fit0) / T_H, (df.t_end_h - a.t_fit0) / T_H
    fit = df[(df.t_start_h >= a.t_fit0) & (df.t_end_h <= a.t_fit1)]
    fc = df[(df.t_start_h >= a.t_fit1) & (df.t_end_h <= a.t_fc1)]
    if a.n_stations > 0:   # sparse-sensor variant: train on a random subset of stations, evaluate on all
        rng = np.random.default_rng(a.station_seed)
        keep = rng.choice(sorted(fit.station.unique()), a.n_stations, replace=False)
        fit = fit[fit.station.isin(keep)]
    return fit, fc


def tens(d, col):
    return torch.tensor(d[col].values, dtype=torch.float64)


class MetWind:
    """Reanalysis winds (m/s) on regular lat/lon grids -> domain units per unit model time, trilinear in torch."""
    def __init__(self, a):
        z = np.load(os.path.join(D, CFG["era5"]))
        self.g100 = self._grid(z["U"], z["V"], z["th"] - CFG["era5_offset_h"], z["lats"], z["lons"])
        ds = xr.open_dataset(os.path.join(D, CFG["ncep"]))
        th = (ds.time.values - np.datetime64(CFG["ref"])) / np.timedelta64(1, "h")
        U = ds.uwnd.sel(level=850).values[:, ::-1, :]; V = ds.vwnd.sel(level=850).values[:, ::-1, :]
        self.g850 = self._grid(U, V, th, ds.lat.values[::-1], ds.lon.values)
        U7 = ds.uwnd.sel(level=700).values[:, ::-1, :]; V7 = ds.vwnd.sel(level=700).values[:, ::-1, :]
        self.g700 = self._grid(U7, V7, th, ds.lat.values[::-1], ds.lon.values)
        self.t0 = a.t_fit0

    @staticmethod
    def _grid(U, V, th, lats, lons):
        s = 3600.0 * T_H / (L_KM * 1000.0)
        U, V, lats, lons = (np.ascontiguousarray(z) for z in (U, V, lats, lons))
        return dict(U=torch.tensor(U * s), V=torch.tensor(V * s), th=torch.tensor(th, dtype=torch.float64),
                    lat=torch.tensor(lats, dtype=torch.float64), lon=torch.tensor(lons, dtype=torch.float64))

    @staticmethod
    def _interp(g, t_h, lat, lon):
        def idx(axis, v):
            v = v.clamp(axis[0], axis[-1] - 1e-9)
            i = torch.searchsorted(axis, v.detach(), right=True).clamp(1, len(axis) - 1) - 1
            return i, (v - axis[i]) / (axis[i + 1] - axis[i])
        it, wt = idx(g["th"], t_h); ia, wa = idx(g["lat"], lat); io, wo = idx(g["lon"], lon)
        out = []
        for F in (g["U"], g["V"]):
            acc = 0
            for dt_, wt_ in ((0, 1 - wt), (1, wt)):
                for da, wa_ in ((0, 1 - wa), (1, wa)):
                    for do, wo_ in ((0, 1 - wo), (1, wo)):
                        acc = acc + wt_ * wa_ * wo_ * F[it + dt_, ia + da, io + do]
            out.append(acc)
        return out

    def __call__(self, which, t, x, y):
        """t in model units, (x, y) domain units -> (u, v) domain units / model time."""
        lat = SRC_LAT + torch.rad2deg(y * L_KM / R_E)
        lon = SRC_LON + torch.rad2deg(x * L_KM / (R_E * math.cos(math.radians(SRC_LAT))))
        g = {100: self.g100, 850: self.g850, 700: self.g700}[which]
        return self._interp(g, t * T_H + self.t0, lat, lon)


class Transport(nn.Module):
    """Frame centre X(t) (tabulated on a fine grid by explicit integration), wind c(t), kappa, mu."""
    def __init__(self, a, c_init, x_init, met=None):
        super().__init__()
        self.mode, self.met = a.wind, met
        self.c0 = nn.Parameter(torch.tensor(c_init))
        self.c1 = nn.Parameter(torch.zeros(2))
        self.x0 = nn.Parameter(torch.tensor(x_init))          # frame centre at t = 0 (start of fit window)
        self.wlogit = nn.Parameter(torch.tensor(0.0))
        self.affine = bool(a.affine)
        self.G0 = nn.Parameter(torch.zeros(2, 2)); self.G1 = nn.Parameter(torch.zeros(2, 2))
        self.log_kappa = nn.Parameter(torch.tensor(math.log(a.kappa0)))
        self.mu = nn.Parameter(torch.tensor(0.0))
        self.tgrid = torch.linspace(-0.2, a.t_end + 0.2, a.n_tgrid)
        self.tmid = 0.5 * a.t_fit_len
        # bound on the learned correction to reanalysis winds (m/s per component; 0 = unbounded)
        self.bmax = a.bias_max_ms * 3600.0 * T_H / (L_KM * 1000.0) if getattr(a, "bias_max_ms", 0) else 0.0

    def bias(self):
        return self.bmax * torch.tanh(self.c0 / self.bmax) if self.bmax else self.c0

    @property
    def kappa(self):
        return self.log_kappa.exp()

    def wind_at(self, t, X):
        if self.mode == "learned":
            return self.c0 + self.c1 * (t - self.tmid)
        w = torch.sigmoid(self.wlogit)
        u1, v1 = self.met(100, t, X[..., 0], X[..., 1]); u2, v2 = self.met(850, t, X[..., 0], X[..., 1])
        return torch.stack([(1 - w) * u1 + w * u2, (1 - w) * v1 + w * v2], -1) + self.bias()

    def grad_at(self, t, X):
        """velocity gradient G(t) (2x2) of the affine flow c(x,t) = c(t) + G(t)(x - X(t))."""
        G = self.G0 + self.G1 * (t - self.tmid)
        if self.mode == "met":   # reanalysis wind gradient along the frame centre (central differences, 50 km)
            h = 0.05
            ex, ey = torch.tensor([h, 0.0]), torch.tensor([0.0, h])
            gx = (self.wind_at(t, X + ex) - self.wind_at(t, X - ex)) / (2 * h)
            gy = (self.wind_at(t, X + ey) - self.wind_at(t, X - ey)) / (2 * h)
            G = G + torch.stack([gx, gy], -1)          # G[i, j] = d c_i / d x_j
        return G

    def table(self):
        """Integrate dX/dt = c(t, X) and dA/dt = G(t) A (affine frame) on tgrid (Heun), from t = 0 both ways."""
        tg = self.tgrid; i0 = int(torch.searchsorted(tg, torch.tensor(0.0)))
        n = len(tg)
        X = [None] * n; C = [None] * n; A = [None] * n; Gs = [None] * n
        tg0 = tg.clone(); tg0[i0] = 0.0
        X[i0] = self.x0; A[i0] = torch.eye(2)
        eye = torch.eye(2)

        def rates(t, Xv, Av):
            c = self.wind_at(t, Xv)
            G = self.grad_at(t, Xv) if self.affine else torch.zeros(2, 2)
            return c, G, G @ Av

        for rng_ in (range(i0, n - 1), range(i0, 0, -1)):
            for i in rng_:
                j = i + 1 if rng_.step == 1 else i - 1
                h = tg0[j] - tg0[i]
                c1, G1, dA1 = rates(tg0[i], X[i], A[i])
                c2, _, dA2 = rates(tg0[j], X[i] + h * c1, A[i] + h * dA1)
                X[j] = X[i] + 0.5 * h * (c1 + c2); A[j] = A[i] + 0.5 * h * (dA1 + dA2)
                C[i], Gs[i] = c1, G1
        for k in (0, n - 1):
            C[k], Gs[k], _ = rates(tg0[k], X[k], A[k])
        self._tg, self._X, self._C = tg0, torch.stack(X), torch.stack(C)
        self._A, self._G = torch.stack(A), torch.stack(Gs)

    def lookup(self, t):
        """piecewise-linear X(t) and c(t) from the table (differentiable in t and in parameters)."""
        tg = self._tg
        tt = t.clamp(tg[0], tg[-1] - 1e-9)
        i = (torch.searchsorted(tg, tt.detach(), right=True) - 1).clamp(0, len(tg) - 2)
        w = ((tt - tg[i]) / (tg[i + 1] - tg[i])).unsqueeze(-1)
        X = self._X[i] * (1 - w) + self._X[i + 1] * w
        C = self._C[i] * (1 - w) + self._C[i + 1] * w
        if not getattr(self, "affine", False):
            return X, C
        w2 = w.unsqueeze(-1)
        A = self._A[i] * (1 - w2) + self._A[i + 1] * w2
        G = self._G[i] * (1 - w2) + self._G[i + 1] * w2
        return X, C, A, G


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


class Field(nn.Module):
    def __init__(self, kind, tr, a):
        super().__init__()
        self.kind, self.tr = kind, tr
        if kind == "dense":
            self.net = MLP(3, 1, a.width, a.depth)
        elif kind == "comlp":
            self.net = MLP(3, 1, a.width, a.depth)
        elif kind == "colr":
            self.phi = MLP(2, a.R, a.x_width, 2); self.a = MLP(1, a.R, 16, 2)
        elif kind == "puff":
            s0 = 0.15   # initial plume radius 150 km; mass chosen so the initial peak equals the scaled data peak (1)
            self.logM = nn.Parameter(torch.tensor(math.log(2 * math.pi * s0 ** 2)))
            self.logs0 = nn.Parameter(torch.tensor(math.log(s0)))

    def forward(self, t, x, y):
        if self.kind == "dense":
            return self.net(torch.stack([t, x, y], -1))[..., 0]
        out = self.tr.lookup(t)
        X = out[0]
        dx, dy = x - X[..., 0], y - X[..., 1]
        if len(out) == 4:   # affine frame: (xi, eta) = A^{-1} (x - X)
            A = out[2]
            det = A[..., 0, 0] * A[..., 1, 1] - A[..., 0, 1] * A[..., 1, 0]
            xi = (A[..., 1, 1] * dx - A[..., 0, 1] * dy) / det
            eta = (-A[..., 1, 0] * dx + A[..., 0, 0] * dy) / det
        else:
            xi, eta = dx, dy
        if self.kind == "comlp":
            return self.net(torch.stack([t, xi, eta], -1))[..., 0]
        if self.kind == "colr":
            return (self.a(t.unsqueeze(-1)) * self.phi(torch.stack([xi, eta], -1))).sum(-1)
        s2 = self.logs0.exp() ** 2 + 2 * self.tr.kappa * t.clamp(min=0) + 1e-6
        return self.logM.exp() * torch.exp(-self.tr.mu * t) / (2 * math.pi * s2) * torch.exp(-(xi ** 2 + eta ** 2) / (2 * s2))


class MultiLayerFrames(nn.Module):
    """Multi-layer Lagrangian frames from reanalysis (MLF).
    u(x, t) = sum_l g_l(Xi_l(x, t), t), where Xi_l is the back-trajectory to t = 0 (start of the fit window) of the
    reanalysis wind of layer l (ERA5 100 m, NCEP 850 hPa, NCEP 700 hPa) plus a learned, bounded constant correction b_l,
    and g_l is a small network of (t, label). Each component is advected exactly by its layer's wind, so its residual
    reduces to diffusion/decay in label coordinates (label-space Laplacian, exact for translating flow)."""
    LAYERS = (100, 850, 700)

    def __init__(self, a, met, tr, x0):
        super().__init__()
        self.met, self.tr, self.n_rk = met, tr, a.n_rk
        self.braw = nn.Parameter(torch.zeros(len(self.LAYERS), 2))
        self.bmax = (a.bias_max_ms or 3.0) * 3600.0 * T_H / (L_KM * 1000.0)
        self.x0 = torch.tensor(x0)
        self.nets = nn.ModuleList([MLP(3, 1, a.mlf_width, a.mlf_depth) for _ in self.LAYERS])

    def bias(self):
        return self.bmax * torch.tanh(self.braw / self.bmax)

    def trace(self, l, t, x, y):
        """label (position at t = 0) of the parcel at (x, y) at time t; Heun with n_rk steps of size -t / n_rk."""
        b = self.bias()[l]; layer = self.LAYERS[l]
        h = -t / self.n_rk; s = t.clone()
        for _ in range(self.n_rk):
            u1, v1 = self.met(layer, s, x, y); u1, v1 = u1 + b[0], v1 + b[1]
            xp, yp = x + h * u1, y + h * v1
            u2, v2 = self.met(layer, s + h, xp, yp); u2, v2 = u2 + b[0], v2 + b[1]
            x, y = x + 0.5 * h * (u1 + u2), y + 0.5 * h * (v1 + v2); s = s + h
        return x, y

    def g(self, l, t, xi, eta):
        return self.nets[l](torch.stack([t, xi - self.x0[0], eta - self.x0[1]], -1))[..., 0]

    def forward(self, t, x, y):
        out = 0
        for l in range(len(self.LAYERS)):
            xi, eta = self.trace(l, t, x, y)
            out = out + self.g(l, t, xi, eta)
        return out

    def residual_loss(self, n, t_end, gen):
        loss = 0
        for l in range(len(self.LAYERS)):
            t = (torch.rand(n, generator=gen) * t_end).requires_grad_(True)
            xi = (self.x0[0] + (torch.rand(n, generator=gen) - 0.5) * 1.6).requires_grad_(True)
            eta = (self.x0[1] + (torch.rand(n, generator=gen) - 0.5) * 1.6).requires_grad_(True)
            u = self.g(l, t, xi, eta)
            gr = lambda a_, b_: torch.autograd.grad(a_.sum(), b_, create_graph=True)[0]
            ux, uy = gr(u, xi), gr(u, eta)
            r = gr(u, t) - self.tr.kappa * (gr(ux, xi) + gr(uy, eta)) + self.tr.mu * u
            loss = loss + (r ** 2).mean()
        return loss / len(self.LAYERS)


def residual(field, tr, t, x, y):
    t = t.clone().requires_grad_(True); x = x.clone().requires_grad_(True); y = y.clone().requires_grad_(True)
    u = field(t, x, y)
    g = lambda a_, b_: torch.autograd.grad(a_.sum(), b_, create_graph=True)[0]
    ux, uy = g(u, x), g(u, y)
    out = tr.lookup(t)
    C = out[1]
    vx, vy = C[..., 0], C[..., 1]
    if len(out) == 4:   # c(x,t) = c(t) + G(t) (x - X(t))
        X, G = out[0], out[3]
        dx, dy = x - X[..., 0], y - X[..., 1]
        vx = vx + G[..., 0, 0] * dx + G[..., 0, 1] * dy
        vy = vy + G[..., 1, 0] * dx + G[..., 1, 1] * dy
    return g(u, t) + vx * ux + vy * uy - tr.kappa * (g(ux, x) + g(uy, y)) + tr.mu * u


def window_mean(field, d, n_sub=4):
    ts, te = tens(d, "ts"), tens(d, "te"); x, y = tens(d, "x"), tens(d, "y")
    acc = 0
    for j in range(n_sub):
        acc = acc + field(ts + (j + 0.5) / n_sub * (te - ts), x, y)
    return acc / n_sub


# ----------------------------------------------------------------------------------------------- metrics
def datem(P, M, thr=0.01):
    P, M = np.asarray(P, float), np.asarray(M, float)
    nmse = float(np.mean((P - M) ** 2) / (np.mean(P) * np.mean(M))) if np.mean(P) > 0 else float("inf")
    R = float(np.corrcoef(P, M)[0, 1]) if P.std() > 0 else 0.0
    FB = float(2 * (P.mean() - M.mean()) / (P.mean() + M.mean()))
    both, either = ((P > thr) & (M > thr)).sum(), ((P > thr) | (M > thr)).sum()
    FMS = float(100 * both / max(either, 1))
    grid = np.sort(np.concatenate([P, M]))
    KSP = float(100 * np.max(np.abs(np.searchsorted(np.sort(P), grid, "right") / len(P)
                                    - np.searchsorted(np.sort(M), grid, "right") / len(M))))
    RANK = R ** 2 + (1 - abs(FB / 2)) + FMS / 100 + (1 - KSP / 100)
    relL2 = float(np.linalg.norm(P - M) / np.linalg.norm(M))
    return dict(NMSE=nmse, R=R, FB=FB, FMS=FMS, KSP=KSP, RANK=RANK, relL2=relL2)


# ----------------------------------------------------------------------------------------------- training
def plume_moments(fit):
    nz = fit[fit.conc_ngm3 > 0]
    early = nz[nz.ts <= nz.ts.min() + 0.13]
    x0 = [np.average(early.x, weights=early.conc_ngm3), np.average(early.y, weights=early.conc_ngm3)]
    return x0


def frame_search(a, fit, scale, x0):
    """Grid over a constant wind (domain units/model time) with a short co-moving fit; returns best c0."""
    best = None
    g = np.arange(-a.c_max, a.c_max + 1e-9, a.c_step)
    for cx in g:
        for cy in g:
            torch.manual_seed(0)
            aa = argparse.Namespace(**vars(a)); aa.wind = "learned"; aa.affine = 0   # search only the mean wind
            tr = Transport(aa, [float(cx), float(cy)], x0)
            for p in (tr.c0, tr.c1, tr.x0, tr.wlogit, tr.mu):
                p.requires_grad_(False)
            f = Field("colr", tr, aa)
            tr.table()
            opt = torch.optim.Adam(f.parameters(), lr=1e-2)
            y = tens(fit, "conc_ngm3") / scale
            for _ in range(a.fs_steps):
                opt.zero_grad(); loss = ((window_mean(f, fit) - y) ** 2).mean(); loss.backward(); opt.step()
            if best is None or loss.item() < best[1]:
                best = ((float(cx), float(cy)), loss.item())
    return list(best[0])


def run(a):
    configure(a)
    torch.manual_seed(a.seed)
    fit, fc = load_obs(a)
    a.t_fit_len = (a.t_fit1 - a.t_fit0) / T_H
    a.t_end = (a.t_fc1 - a.t_fit0) / T_H
    scale = float(fit.conc_ngm3.max())
    x0 = plume_moments(fit)
    met = MetWind(a) if a.wind == "met" else None
    t_start = time.time()
    if a.wind == "learned" and a.frame_search:
        c_init = frame_search(a, fit, scale, x0)
    else:
        c_init = [0.0, 0.0] if a.wind == "met" else [0.6, 0.3]
    tr = Transport(a, c_init, x0, met)
    if a.model == "mlf":
        for p_ in (tr.c0, tr.c1, tr.x0, tr.wlogit):   # MLF uses its own layer winds; keep kappa, mu from Transport
            p_.requires_grad_(False)
        field = MultiLayerFrames(a, met, tr, x0)
        field.tr_params = nn.ParameterList([tr.log_kappa, tr.mu])
    else:
        field = Field(a.model, tr, a)
    y = tens(fit, "conc_ngm3") / scale
    params = list(field.parameters())
    params = list({id(p): p for p in params}.values())
    opt = torch.optim.Adam(params, lr=a.lr)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=max(1, a.steps // 3), gamma=0.3)
    gen = torch.Generator().manual_seed(a.seed)
    lo, hi = torch.tensor(CFG["box"][0]), torch.tensor(CFG["box"][1])
    for it in range(a.steps):
        opt.zero_grad()
        tr.table()
        loss = ((window_mean(field, fit) - y) ** 2).mean()
        if a.lam > 0 and a.model == "mlf":
            loss = loss + a.lam * field.residual_loss(a.n_coll, a.t_end, gen)
        elif a.lam > 0 and a.model != "puff":
            n = a.n_coll
            tc = torch.rand(n, generator=gen) * a.t_end
            if a.model == "dense":
                xy = lo + (hi - lo) * torch.rand(n, 2, generator=gen)
            else:   # sample around the frame centre, same physical box size
                X = tr.lookup(tc)[0]
                xy = X.detach() + (torch.rand(n, 2, generator=gen) - 0.5) * torch.tensor([1.6, 1.6])
            r = residual(field, tr, tc, xy[:, 0], xy[:, 1])
            loss = loss + a.lam * (r ** 2).mean()
        loss.backward(); opt.step(); sched.step()
        if a.verbose and it % 500 == 0:
            print(f"{it} loss={loss.item():.4e} c0={tr.c0.detach().numpy().round(3)} kappa={tr.kappa.item():.4f} "
                  f"mu={tr.mu.item():.3f} w={torch.sigmoid(tr.wlogit).item():.2f}", flush=True)
    with torch.no_grad():
        tr.table()
        P_fit = (window_mean(field, fit) * scale).clamp(min=0).numpy()
        P_fc = (window_mean(field, fc) * scale).clamp(min=0).numpy()
    kappa_m2s = tr.kappa.item() * (L_KM * 1000) ** 2 / (T_H * 3600)
    res = dict(model=a.model, wind=a.wind, affine=a.affine, seed=a.seed, n_stations=a.n_stations, lam=a.lam,
               fit=datem(P_fit, fit.conc_ngm3.values), forecast=datem(P_fc, fc.conc_ngm3.values),
               n_fit=len(fit), n_fc=len(fc), kappa_m2s=kappa_m2s, mu_per_h=tr.mu.item() / T_H,
               w850=float(torch.sigmoid(tr.wlogit).item()) if a.wind == "met" else None,
               c0=tr.c0.detach().numpy().tolist(), c1=tr.c1.detach().numpy().tolist(),
               bias_eff_ms=(tr.bias().detach() * L_KM * 1000.0 / (3600.0 * T_H)).numpy().tolist() if a.wind == "met" else None,
               bias_max_ms=a.bias_max_ms,
               n_params=(sum(p.numel() for p in field.nets.parameters()) if a.model == "mlf" else
                         sum(p.numel() for p in field.parameters()) - sum(p.numel() for p in tr.parameters())),
               mlf_bias_ms=((field.bias().detach() * L_KM * 1000.0 / (3600.0 * T_H)).numpy().tolist()
                            if a.model == "mlf" else None),
               train_time_s=time.time() - t_start, t_fit=[a.t_fit0, a.t_fit1], t_fc1=a.t_fc1, tag=a.tag,
               dataset=a.dataset, release=a.release)
    os.makedirs(a.out, exist_ok=True)
    name = f"{CFG['prefix']}_{a.model}_{a.wind}{'_aff' if a.affine else ''}{a.tag}_N{a.n_stations}_s{a.seed}"
    json.dump(res, open(os.path.join(a.out, name + ".json"), "w"), indent=1)
    if a.save_pred:
        fc2 = fc.copy(); fc2["pred"] = P_fc; fc2.to_csv(os.path.join(a.out, name + "_fc.csv"), index=False)
    f = res["forecast"]
    print(json.dumps(dict(model=a.model, wind=a.wind, fc_R=round(f["R"], 3), fc_FMS=round(f["FMS"], 1),
                          fc_FB=round(f["FB"], 3), fc_NMSE=round(f["NMSE"], 2), fc_RANK=round(f["RANK"], 3),
                          fc_relL2=round(f["relL2"], 3), fit_R=round(res["fit"]["R"], 3), kappa=round(kappa_m2s),
                          mu_h=round(res["mu_per_h"], 4), w850=res["w850"], P=res["n_params"])), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="etex", choices=["etex", "captex"])
    p.add_argument("--release", type=int, default=1, help="CAPTEX release (1-5, 7)")
    p.add_argument("--model", default="colr", choices=["dense", "comlp", "colr", "puff", "mlf"])
    p.add_argument("--n_rk", type=int, default=12, help="MLF back-trajectory steps")
    p.add_argument("--mlf_width", type=int, default=32)
    p.add_argument("--mlf_depth", type=int, default=3)
    p.add_argument("--wind", default="met", choices=["learned", "met"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--t_fit0", type=float, default=14.0)
    p.add_argument("--t_fit1", type=float, default=35.0)
    p.add_argument("--t_fc1", type=float, default=65.0)
    p.add_argument("--n_stations", type=int, default=0, help="0 = all stations in the fit window")
    p.add_argument("--station_seed", type=int, default=0)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--R", type=int, default=8)
    p.add_argument("--x_width", type=int, default=32)
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--lam", type=float, default=0.1)
    p.add_argument("--n_coll", type=int, default=1024)
    p.add_argument("--n_tgrid", type=int, default=121)
    p.add_argument("--kappa0", type=float, default=0.01)
    p.add_argument("--frame_search", type=int, default=1)
    p.add_argument("--c_max", type=float, default=1.2)
    p.add_argument("--c_step", type=float, default=0.2)
    p.add_argument("--fs_steps", type=int, default=150)
    p.add_argument("--save_pred", type=int, default=0)
    p.add_argument("--affine", type=int, default=0, help="co-moving AND co-deforming (affine) frame")
    p.add_argument("--bias_max_ms", type=float, default=0.0, help="bound on learned reanalysis-wind correction (m/s)")
    p.add_argument("--verbose", type=int, default=0)
    p.add_argument("--tag", default="")
    p.add_argument("--out", default="results_etex")
    a = p.parse_args()
    if a.dataset == "captex":   # defaults for CAPTEX: 3-h release; fit 3-24 h, forecast 24-60 h (unless overridden)
        for k, v in dict(t_fit0=3.0, t_fit1=24.0, t_fc1=60.0).items():
            if getattr(a, k) == p.get_default(k):
                setattr(a, k, v)
        if a.out == p.get_default("out"):
            a.out = "results_captex"
    run(a)
