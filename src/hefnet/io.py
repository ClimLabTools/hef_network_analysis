"""Reading the model output, the external parameters and the station coordinates."""
import numpy as np
import pandas as pd
import xarray as xr


def _input(cfg, key, **fmt):
    return cfg["paths"]["input"] / cfg["input_files"][key].format(**fmt)


def read_temperature(cfg, exp):
    """Air temperature 5 m above the surface of one experiment as an xarray.DataArray (time, lat, lon)."""
    tag = cfg["experiments"][exp]
    with xr.open_dataset(_input(cfg, "temperature", tag=tag)) as ds:
        return ds["t_5m"].load()


def read_extpar(cfg):
    """Surface elevation and ice fraction of all experiments on the 100 x 100 grid.

    Returns a Dataset with ``topo`` (lat, lon) and ``ice_fraction`` (experiment, lat, lon),
    the latter renamed from ``ice_<tag>`` to the manuscript experiment names.
    """
    with xr.open_dataset(_input(cfg, "extpar")) as ds:
        ds = ds.load()
    ice = xr.concat([ds[f"ice_{tag}"] for tag in cfg["experiments"].values()], dim="experiment")
    ice = ice.assign_coords(experiment=list(cfg["experiments"]))
    ice.attrs = {"long_name": "glacier ice fraction", "units": "1"}
    return xr.Dataset({"topo": ds["topo"], "ice_fraction": ice})


def read_stations(cfg, lat, lon):
    """Flowline stations with coordinates from the station file and their grid indices.

    ``row`` indexes ``lat`` and ``col`` indexes ``lon`` (nearest grid point).
    """
    src = pd.read_csv(_input(cfg, "stations")).drop_duplicates("Name").set_index("Name")
    rows = []
    for name, src_name in cfg["stations"].items():
        s = src.loc[src_name]
        rows.append({
            "name": name, "source_name": src_name, "lat": s.Lat, "lon": s.Lon, "elevation": s.Elev,
            "row": int(np.abs(np.asarray(lat) - s.Lat).argmin()),
            "col": int(np.abs(np.asarray(lon) - s.Lon).argmin()),
        })
    return pd.DataFrame(rows).set_index("name")
