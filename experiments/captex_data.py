"""CAPTEX (Cross-Appalachian Tracer Experiment, Sep-Oct 1983; DATEM release files) -> tidy table + reanalysis winds.

Inputs (experiments/data/captex/, NOAA ARL DATEM archive): meas-t1.txt (PMCH, pg/m3, 3- or 6-h samples), emit-t1.txt
(7 releases), stations.txt. Output data/captex/captex.csv with the same columns as data/etex/etex1.csv plus `release`:
times in hours after each release start, x/y in km in a local equirectangular projection about that release's source,
concentrations converted to ng/m3 (same units as ETEX). Release 6 (32 kg, 30 min) is excluded by convention (DATEM).
Winds: ERA5 100 m (Open-Meteo archive, gridded request) and NCEP/NCAR R1 850/700 hPa (NOAA PSL OPeNDAP), as for ETEX.
    ../.venv/bin/python captex_data.py [--winds 1]
"""
import argparse, json, math, os, time, urllib.request

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "data", "captex")
R_E = 6371.0
EXCLUDE = {6}


def read(name):
    return pd.read_csv(os.path.join(D, name), sep=r"\s+", skiprows=1)


def stamp(df):
    return pd.to_datetime(dict(year=df.year, month=df.mn, day=df.dy, hour=df.shr // 100, minute=df.shr % 100))


def releases():
    e = read("emit-t1.txt")
    e["t"] = stamp(e); e["release"] = np.arange(1, len(e) + 1)
    e["dur_h"] = e.dur // 100 + (e.dur % 100) / 60
    return e


def build():
    e = releases()
    m = read("meas-t1.txt")
    m["t"] = stamp(m)
    m["release"] = m.t.apply(lambda t: int((e.t <= t).sum()))
    rows = []
    for _, r in e.iterrows():
        g = m[m.release == r.release].copy()
        ts = (g.t - r.t).dt.total_seconds() / 3600.0
        dur = g.dur // 100 + (g.dur % 100) / 60
        lat0, lon0 = r.lat, r.lon
        g["x_km"] = np.deg2rad(g.lon - lon0) * R_E * math.cos(math.radians(lat0))
        g["y_km"] = np.deg2rad(g.lat - lat0) * R_E
        g["t_start_h"], g["t_end_h"] = ts, ts + dur
        g["t_mid_h"] = ts + dur / 2
        g["conc_ngm3"] = g.pmch / 1000.0
        g["station"] = g.stn.astype(str)
        g["valid"] = int(r.release not in EXCLUDE)
        rows.append(g[["release", "station", "lat", "lon", "x_km", "y_km", "t_start_h", "t_end_h", "t_mid_h",
                       "conc_ngm3", "valid"]])
    df = pd.concat(rows)
    df.to_csv(os.path.join(D, "captex.csv"), index=False)
    e[["release", "t", "dur_h", "lat", "lon", "pmch"]].to_csv(os.path.join(D, "releases.csv"), index=False)
    for rr, g in df[df.valid == 1].groupby("release"):
        print(f"R{rr}: {len(g)} samples, {(g.conc_ngm3 > 0).sum()} nonzero, {g.station.nunique()} stations, "
              f"max {g.conc_ngm3.max():.2f} ng/m3")
    return df


def fetch_era5(lats, lons, start, end):
    """ERA5 100 m wind on a lat/lon grid from the Open-Meteo archive (chunks of 50 points, request order kept)."""
    pts = [(la, lo) for la in lats for lo in lons]
    out = {}
    for i in range(0, len(pts), 50):
        ch = pts[i:i + 50]
        url = ("https://archive-api.open-meteo.com/v1/archive?latitude=" + ",".join(f"{p[0]:.2f}" for p in ch) +
               "&longitude=" + ",".join(f"{p[1]:.2f}" for p in ch) +
               f"&start_date={start}&end_date={end}&hourly=wind_speed_100m,wind_direction_100m"
               "&models=era5&wind_speed_unit=ms&timezone=GMT")
        req = urllib.request.Request(url, headers={"User-Agent": "research-script/0.1 (python urllib)"})
        js = json.loads(urllib.request.urlopen(req, timeout=180).read())
        js = js if isinstance(js, list) else [js]
        for p, j in zip(ch, js):
            out[p] = j["hourly"]
        time.sleep(2)
    times = pd.to_datetime(out[pts[0]]["time"])
    Uu = np.zeros((len(times), len(lats), len(lons))); Vv = np.zeros_like(Uu)
    for a, la in enumerate(lats):
        for b, lo in enumerate(lons):
            sp = np.array(out[(la, lo)]["wind_speed_100m"], dtype=float)
            di = np.deg2rad(np.array(out[(la, lo)]["wind_direction_100m"], dtype=float))
            Uu[:, a, b] = -sp * np.sin(di); Vv[:, a, b] = -sp * np.cos(di)   # meteorological "from" direction
    return times, Uu, Vv


def fetch_ncep(lat_rng, lon_rng, start, end):
    import xarray as xr
    base = "https://psl.noaa.gov/thredds/dodsC/Datasets/ncep.reanalysis/pressure/{}.1983.nc"
    sel = dict(level=[850, 700], time=slice(start, end), lat=slice(lat_rng[1], lat_rng[0]),
               lon=slice(lon_rng[0] % 360, lon_rng[1] % 360))
    u = xr.open_dataset(base.format("uwnd")).sel(**sel).load()
    v = xr.open_dataset(base.format("vwnd")).sel(**sel).load()
    ds = xr.merge([u, v])
    return ds.assign_coords(lon=(((ds.lon + 180) % 360) - 180))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--winds", type=int, default=0)
    a = ap.parse_args()
    build()
    if a.winds:
        lats = np.arange(36.0, 49.01, 1.5); lons = np.arange(-89.0, -66.99, 1.5)
        times, U, V = fetch_era5(lats, lons, "1983-09-18", "1983-11-01")
        th = ((times.values - np.datetime64("1983-09-18T00:00")) / np.timedelta64(1, "h")).astype(float)
        np.savez(os.path.join(D, "era5_grid.npz"), U=U, V=V, th=th, lats=lats, lons=lons)
        print("ERA5 grid", U.shape)
        ds = fetch_ncep((35.0, 50.0), (-90.0, -65.0), "1983-09-18", "1983-11-01T18:00")
        ds.to_netcdf(os.path.join(D, "ncep_850_700_1983-09-18_11-01.nc"))
        print("NCEP", dict(ds.sizes))
