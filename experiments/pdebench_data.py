"""Extract samples of the PDEBench 1D advection dataset (Takamoto et al., NeurIPS 2022 D&B; DaRUS doi:10.18419/darus-2986)
into a small .npz used by study.py (--pdebench). The PDE is u_t + beta u_x = 0 on x in (0, 1), periodic, t in [0, 2],
with random multi-sinusoid initial conditions. We keep the first N samples, subsample x to nx points (exact grid values,
no interpolation) and keep all saved times.
    python pdebench_data.py --h5 1D_Advection_Sols_beta4.0.hdf5 --beta 4.0 --n 10 --nx 256 --out data/pdebench_adv_beta4.npz
"""
import argparse
import numpy as np
import h5py


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5", required=True); ap.add_argument("--beta", type=float, required=True)
    ap.add_argument("--n", type=int, default=10); ap.add_argument("--nx", type=int, default=256)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    with h5py.File(a.h5, "r") as f:
        print({k: f[k].shape for k in f.keys()})
        U = f["tensor"][: a.n]                       # (n, nt, nx_full)
        x = f["x-coordinate"][:]; t = f["t-coordinate"][:]
    step = U.shape[2] // a.nx
    U = U[:, :, ::step]; x = x[::step]
    t = t[: U.shape[1]]
    np.savez_compressed(a.out, u=U.astype(np.float32), x=x.astype(np.float64), t=t.astype(np.float64), beta=a.beta)
    print("saved", a.out, U.shape, "x", x[:3], "...", "t", t[:3], "...", t[-1])


if __name__ == "__main__":
    main()
