"""Parse ETEX-1 (JRC release files, version etex1_v1.1.960505) into a tidy table.

Inputs (experiments/data/etex/): pmch.dat (ng/m3, background removed), pmch.cod (quality flags),
stationlist.950130 (lat/lon in degree.minutes). Interval k (1..30) covers 23 Oct 1994 15 UTC + 3(k-1) h .. +3k h.
Output: data/etex/etex1.csv with columns
  station, lat, lon, x_km, y_km, k, t_start_h, t_end_h, t_mid_h, conc_ngm3, flag, valid
Times are hours after the release start (23 Oct 1994 16:00 UTC). x, y: local equirectangular projection (km) about
the source (48.0583 N, 2.0083 W).
Valid samples: flags 01 (no tracer), 11 (tracer), 21 (within 2 std of background), 31 (given or higher).
Excluded: not sampled / lost (00, 10, 20, 30) and 41 (detected but not quantified, value -0.88).
"""
import math, os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "data", "etex")
SRC_LAT, SRC_LON = 48 + 3.5 / 60, -(2 + 0.5 / 60)          # Monterfil, 48 03'30" N, 2 00'30" W
R_EARTH = 6371.0


def dm_to_deg(v):
    """degree.minutes -> decimal degrees (e.g. 47.30 -> 47.5, -2.05 -> -2.0833)."""
    s = -1 if v < 0 else 1
    v = abs(v)
    d = math.floor(v + 1e-9)
    return s * (d + round((v - d) * 100, 4) / 60)


def project(lat, lon):
    x = np.deg2rad(lon - SRC_LON) * R_EARTH * math.cos(math.radians(SRC_LAT))
    y = np.deg2rad(lat - SRC_LAT) * R_EARTH
    return x, y


def read_stations():
    rows = []
    for line in open(os.path.join(D, "stationlist.950130"), encoding="latin-1"):
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4 or len(parts[0]) not in (3, 4) or not parts[0][0].isalpha():
            continue
        try:
            lat, lon = dm_to_deg(float(parts[2])), dm_to_deg(float(parts[3]))
        except ValueError:
            continue
        rows.append((parts[0], parts[1], lat, lon))
    return pd.DataFrame(rows, columns=["station", "name", "lat", "lon"]).drop_duplicates("station")


def read_matrix(fname, cast):
    out = {}
    for line in open(os.path.join(D, fname), encoding="latin-1"):
        tok = line.split()
        if len(tok) == 32 and tok[0].isdigit() and tok[1][0].isalpha():
            out[tok[1]] = [cast(v) for v in tok[2:]]
    return out


def build():
    st = read_stations()
    conc = read_matrix("pmch.dat", float)
    flag = read_matrix("pmch.cod", lambda v: int(float(v)))
    rows = []
    for _, s in st.iterrows():
        if s.station not in conc:
            continue
        for k in range(30):
            c, f = conc[s.station][k], flag[s.station][k]
            t0 = -1.0 + 3 * k                       # 15 UTC is 1 h before release start (16 UTC)
            rows.append((s.station, s.lat, s.lon, k + 1, t0, t0 + 3, t0 + 1.5, c, f,
                         int(f in (1, 11, 21, 31) and c >= 0)))
    df = pd.DataFrame(rows, columns=["station", "lat", "lon", "k", "t_start_h", "t_end_h", "t_mid_h",
                                     "conc_ngm3", "flag", "valid"])
    df["x_km"], df["y_km"] = project(df.lat.values, df.lon.values)
    df.to_csv(os.path.join(D, "etex1.csv"), index=False)
    v = df[df.valid == 1]
    print(f"stations in list {len(st)}, with data {df.station.nunique()}; samples {len(df)}, valid {len(v)}, "
          f"nonzero {int((v.conc_ngm3 > 0).sum())}; max {v.conc_ngm3.max():.2f} ng/m3")
    return df


if __name__ == "__main__":
    build()
