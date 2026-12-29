"""Step 0 (documentation only): how the input files of record A were made from the raw ICON-LES output.

Not needed to reproduce the article (record A contains the result); requires the raw model output,
which is not published. Ported from prepare_datasets.py of the original analysis; missing hourly
steps (model restarts) are now found from the time stamps instead of hard-coded indices.

Raw input (per experiment tag): v370_<tag>_LES_51m_ml__lowest5_latlon_100x100.nc
    temp (time, level, lat, lon): air temperature of the five lowest model levels, already remapped
    with CDO remapcon to the 100 x 100 lat/lon grid; the lowest level (index -1) is 5 m above ground.
    time: float yyyymmdd.fraction_of_day
External parameters: external_parameter_icon_hef_51m_DOM07_<tag>_tiles_latlon_100x100.nc
    topography_c, ICE

Output: ICON_LES_SSP370_<tag>_t5m_latlon_100x100.nc and ExtParam_ICON_SSP370_latlon_100x100.nc

Usage : python scripts/00_prepare_inputs.py --raw-dir <dir> --grid-dir <dir> --out-dir data/input
"""
import argparse
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from hefnet.config import load_config

ATTRS = {"institution": "Humboldt-Universität zu Berlin", "source": "ICON-LES v2024.10",
         "contact": "alexander.georgi.1@geo.hu-berlin.de"}


def float_to_datetime(x):
    """yyyymmdd.fraction_of_day -> datetime (UTC, naive)."""
    day = int(x)
    return datetime.strptime(str(day), "%Y%m%d") + timedelta(seconds=round((x - day) * 86400))


def temperature(raw_file, tag):
    ds = xr.open_dataset(raw_file)
    data = ds["temp"].values[:, -1, :, :]
    time = pd.DatetimeIndex([float_to_datetime(f) for f in ds["time"].values])
    da = xr.DataArray(data, dims=("time", "lat", "lon"), name="t_5m",
                      coords={"time": time, "lat": ds["lat"].values, "lon": ds["lon"].values},
                      attrs={"long_name": "Temperature at 5m", "standard_name": "air_temperature", "units": "K"})
    full = pd.date_range(time[0], time[-1], freq="h")
    missing = full.difference(time)
    da = da.reindex(time=full)          # missing hourly steps (model restarts) as NaN layers
    da["time"].attrs = {"long_name": "Timestamp in UTC"}
    da["lat"].attrs = {"long_name": "Latitude", "units": "degrees_north"}
    da["lon"].attrs = {"long_name": "Longitude", "units": "degrees_east"}
    out = da.to_dataset()
    out.attrs = {"title": "HEFEX II dataset of air temperature, interpolated to 100x100 lat/lon grid", **ATTRS,
                 "history": f"Created {datetime.now():%Y-%m-%d}"
                            + (f"; missing hourly steps {', '.join(f'{m:%Y-%m-%d %H:%M}' for m in missing)} UTC "
                               "inserted as NaN" if len(missing) else ""),
                 "comment": f"Based on glacier outlines from OGGM SSP370, year {tag}"}
    return out, missing


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", type=Path, required=True)
    ap.add_argument("--grid-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("data/input"))
    args = ap.parse_args()
    cfg = load_config()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for tag in cfg["experiments"].values():
        out, missing = temperature(args.raw_dir / f"v370_{tag}_LES_51m_ml__lowest5_latlon_100x100.nc", tag)
        name = cfg["input_files"]["temperature"].format(tag=tag)
        out.to_netcdf(args.out_dir / name, encoding={"t_5m": {"zlib": True, "complevel": 4}})
        print(f"{tag}: {out.sizes['time']} hourly steps, {len(missing)} inserted as NaN -> {name}")
        print("Missing hourly steps:", ", ".join(f"{m:%Y-%m-%d %H:%M}" for m in missing) if len(missing) else "none")

    ext = xr.Dataset()
    for i, tag in enumerate(cfg["experiments"].values()):
        ds = xr.open_dataset(args.grid_dir / f"external_parameter_icon_hef_51m_DOM07_{tag}_tiles_latlon_100x100.nc")
        coords = {"lat": ("lat", ds["lat"].values, {"long_name": "Latitude", "units": "degrees_north"}),
                  "lon": ("lon", ds["lon"].values, {"long_name": "Longitude", "units": "degrees_east"})}
        if i == 0:      # topography is the same in all experiments
            ext["topo"] = xr.DataArray(ds["topography_c"].values, dims=("lat", "lon"), coords=coords,
                                       attrs={"long_name": "geometric height of the earths surface above sea level",
                                              "standard_name": "surface_altitude"})
        ext[f"ice_{tag}"] = xr.DataArray(ds["ICE"].values, dims=("lat", "lon"), coords=coords,
                                         attrs={"long_name": f"Glacier extent year {tag}", "standard_name": "ice_fraction"})
    ext.attrs = {"title": "Topography and ice extent for HEFEX II datasets, interpolated to 100x100 lat/lon grid",
                 **ATTRS, "history": f"Created {datetime.now():%Y-%m-%d}",
                 "comment": "Based on glacier outlines from OGGM SSP370"}
    ext.to_netcdf(args.out_dir / cfg["input_files"]["extpar"])


if __name__ == "__main__":
    main()
