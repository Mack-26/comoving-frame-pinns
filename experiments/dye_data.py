"""USGS river dye-tracer releases (ScienceBase) -> tidy per-station breakthrough curves (data/dye/events.npz).

Events (single slug injections of Rhodamine WT; distance along the channel given in the files):
  umor : 2016 Upper Missouri River below Fort Peck Dam, 8 stations 4.0-133.7 km (doi:10.5066/F7R20ZHF)
  ysr  : 2017 Yellowstone River, 4 stations 20.3-68.9 km (sciencebase item 5fda1cdad34e30b9123ce3bc)
  bpr  : 2021 Big Piney River, 3 transects 1.49-3.67 km, left/right bank averaged (item 68519976d4be027dac17ddd1)
Each station keeps (time since injection [h], RWT concentration [ppb]); background (median of the first 30 samples
of each station) is subtracted and values are clipped at 0.
    ../.venv/bin/python -I dye_data.py
"""
import os
import numpy as np
import pandas as pd

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "dye")


def clean(t, c):
    o = np.argsort(t); t, c = np.asarray(t, float)[o], np.asarray(c, float)[o]
    ok = np.isfinite(t) & np.isfinite(c)
    t, c = t[ok], c[ok]
    bg = np.median(c[:30]) if len(c) > 30 else 0.0
    return t, np.clip(c - bg, 0, None)


def umor():
    d = pd.read_csv(os.path.join(D, "umor.csv"))
    out = []
    for sid, g in d.groupby("Station ID"):
        t, c = clean(g.HrsPostInj.values, g.Rhodamine.values)
        out.append((g.disMeters.iloc[0] / 1000.0, t, c))
    return out


def ysr():
    d = pd.read_csv(os.path.join(D, "ysr.txt"), sep="\t")
    out = []
    for sid, g in d.groupby("StationID"):
        t, c = clean(g.HoursPI.values, g.Rhodamine.values)
        out.append((g.disMeters.iloc[0] / 1000.0, t, c))
    return out


def bpr():
    d = pd.read_csv(os.path.join(D, "bigpiney.csv"))
    out = []
    for tid, g in d.groupby("transect_ID"):
        tt = np.round(g.hrs_pst_rel.values * 120) / 120          # average left/right bank on the 30-s grid
        gg = pd.DataFrame(dict(t=tt, c=g.rwt_ppb.values)).groupby("t").c.mean()
        t, c = clean(gg.index.values, gg.values)
        out.append((g.distdnst_m.iloc[0] / 1000.0, t, c))
    return out


def main():
    ev = {"umor": umor(), "ysr": ysr(), "bpr": bpr()}
    flat = {}
    for name, sts in ev.items():
        sts = sorted(sts, key=lambda z: z[0])
        for j, (x, t, c) in enumerate(sts):
            flat[f"{name}/{j}/x"] = np.array([x]); flat[f"{name}/{j}/t"] = t; flat[f"{name}/{j}/c"] = c
            ip = int(np.argmax(c))
            print(f"{name} st{j}: x={x:7.2f} km  n={len(t):5d}  t=[{t.min():6.2f},{t.max():6.2f}] h  "
                  f"peak {c[ip]:7.2f} ppb at {t[ip]:6.2f} h")
    np.savez_compressed(os.path.join(D, "events.npz"), **flat)


if __name__ == "__main__":
    main()
