"""Step 1: split the hourly 5-m temperature into 5-day windows and compute anomalies.

Input : data/input/ICON_LES_SSP370_<tag>_t5m_latlon_100x100.nc
Output: data/processed/anomalies_<experiment>.nc
        t_filled  gap-filled temperature (window, hour, lat, lon)
        t_anom    anomalies after removing the mean diurnal cycle and a linear trend

Usage : python scripts/01_preprocess.py [--experiments Current No_Ice] [--overwrite]
"""
import argparse

import numpy as np
import xarray as xr

from hefnet.config import experiments, load_config, processed_file
from hefnet.io import read_temperature
from hefnet.preprocessing import compute_anomalies, split_windows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiments", nargs="+")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    pp = cfg["preprocessing"]
    # all experiments must share one hourly time axis, so that the windows cover the same hours
    ref = None
    for exp in experiments(cfg):
        t_axis = read_temperature(cfg, exp)["time"].values
        if ref is None:
            ref = t_axis
        elif not np.array_equal(t_axis, ref):
            raise SystemExit(f"{exp}: time axis differs from {experiments(cfg)[0]} "
                             f"({t_axis[0]}..{t_axis[-1]}, {t_axis.size} steps)")
    for exp in experiments(cfg, args.experiments):
        out = processed_file(cfg, "anomalies", exp)
        if out.exists() and not args.overwrite:
            print(f"{exp}: {out.name} exists, skipped")
            continue
        t = read_temperature(cfg, exp)
        windows, times = split_windows(t.values, t["time"].values, pp["skip_hours"], pp["window_hours"])
        filled, anom = compute_anomalies(windows)

        dims = ("window", "hour", "lat", "lon")
        ds = xr.Dataset(
            {
                "t_filled": (dims, filled, {"long_name": "air temperature at 5 m, gaps filled",
                                            "units": "K"}),
                "t_anom": (dims, anom, {"long_name": "air temperature anomaly at 5 m",
                                        "units": "K",
                                        "comment": "mean diurnal cycle and linear trend of the "
                                                   "window removed"}),
            },
            coords={"window": np.arange(1, windows.shape[0] + 1), "hour": np.arange(windows.shape[1]),
                    "time": (("window", "hour"), times), "lat": t["lat"], "lon": t["lon"]},
            attrs={"experiment": exp, "skip_hours": pp["skip_hours"], "window_hours": pp["window_hours"]},
        )
        enc = {v: {"zlib": True, "complevel": 4} for v in ("t_filled", "t_anom")}
        ds.to_netcdf(out, encoding=enc)
        print(f"{exp}: {windows.shape[0]} windows -> {out.name}")


if __name__ == "__main__":
    main()
