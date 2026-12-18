# Learning in the Frame of the Wind

Code, results and paper source for

> **Learning in the Frame of the Wind: Why Physics-Informed Networks Fail to Forecast Transport from Sparse
> Sensors, and a One-Line Fix.** Manan Arora, University of Michigan. Preprint, 2026.

Physics-informed neural networks (PINNs) fail to forecast advection-dominated transport from a few sensors with
an unknown wind. The paper shows why (in a fixed frame an advected plume has fast temporal oscillations and high
rank, which networks fit poorly) and gives a one-line fix: evaluate any network in the frame that moves with the
**learned** wind, the same wind that enters the PDE residual,

    u(x, t) = N_theta(t, x - X(t)),   X'(t) = learned wind

CoLR-PINN is the low-rank instance, `u = sum_r a_r(t) phi_r(x - X(t))`. A two-stage frame search initialises the
wind. The paper also reports where the method does **not** help: on real tracer campaigns and river dye releases
no learned model beats persistence or a fitted physical model.

## Layout

| Path | What it is |
|---|---|
| `experiments/study.py` | 1D problem; all models (CoLR-PINN, frame plug-ins, PINN, Fourier-feature, small, pruned, low-rank, separable, co-moving MLP, 4D-Var), frame search, causal training, FP64/L-BFGS, PDEBench mode |
| `experiments/study2d.py` | 2D problem with constant or measured wind |
| `experiments/lpinn.py`, `tinn.py` | Lagrangian PINN and time-induced network (TINN) baselines, with frame variants |
| `experiments/convection_bench.py` | Standard 1D convection benchmark (forward and inverse) |
| `experiments/etex.py` | Real tracer campaigns ETEX-1 and CAPTEX (DATEM metrics) |
| `experiments/dye.py` | USGS river dye-tracer releases |
| `experiments/crb.py`, `rank_law.py`, `spectral_bias.py` | Cramér–Rao bound, rank law and spectral-bias analyses |
| `experiments/*_data.py` | Data preparation (ETEX, CAPTEX, dye, PDEBench) |
| `experiments/sweep*.sh`, `sweep.py`, `sweep2d.py` | Every configuration reported in the paper |
| `experiments/*table*.py`, `*analyze*.py` | Build `paper/tab_*.tex` and figures from the result JSONs |
| `experiments/paper_numbers.py` | Writes `paper/numbers.tex`: every number quoted in the text comes from the result JSONs |
| `experiments/results*/` | One JSON per run |
| `experiments/flowmap.py`, `sri.py` | Variants that did not work (reported in the appendix) |
| `experiments/legacy/` | Early pilot scripts (not used for reported results) |
| `paper/` | LaTeX source (`main.tex`; `make_icml.py` builds the ICML-style preprint `main_preprint.tex`) |

## Reproduce

```bash
make env              # Python 3.12 venv with pinned CPU PyTorch (requirements.txt)
make data             # hourly wind record used in the 2D experiments (Open-Meteo archive)
make sweep1d WORKERS=40
make sweep2d WORKERS=16
make tables figures   # regenerate tables and figures from the JSONs
make arxiv            # build the preprint and its arXiv source package
```

The other experiment families are run by the `experiments/sweep_*.sh` scripts (one line per run, fed to
`xargs -P`). All runs use the CPU, one thread per run, and fixed seeds; a run takes 1–15 minutes on one core.
The reported results were produced on a 112-core server.

## Data

| Data | Source | In this repo |
|---|---|---|
| CAPTEX tracer measurements and releases | NOAA ARL (US public domain) | `experiments/data/captex/` |
| NCEP/NCAR reanalysis 850/700 hPa winds | NOAA PSL | subsets in `experiments/data/captex/` |
| ERA5-based winds | Open-Meteo archive API (CC BY 4.0) | subsets in `experiments/data/` |
| USGS river dye-tracer releases | USGS (US public domain) | `experiments/data/dye/` |
| PDEBench 1D advection (beta = 1, 4) | DaRUS, doi:10.18419/darus-2986 (CC BY 4.0) | **not included**: download the two HDF5 files, then `PDEB_DIR=<folder> bash experiments/sweep_pdebench.sh` |
| ETEX-1 tracer data | European Commission JRC, <https://remon.jrc.ec.europa.eu/past_activities/etex/site/datasets.htm> | **not included**: download `pmch.dat`, `pmch.cod` and `stationlist.950130` into `experiments/data/etex/`, then run `experiments/etex_data.py` |

Please cite the original data providers when using these data.

## Citation

```bibtex
@misc{arora2026frame,
  title  = {Learning in the Frame of the Wind: Why Physics-Informed Networks Fail to Forecast Transport
            from Sparse Sensors, and a One-Line Fix},
  author = {Arora, Manan},
  year   = {2026},
  note   = {Preprint}
}
```

## License

Code: MIT (see `LICENSE`). Third-party data keep their original terms (table above).
