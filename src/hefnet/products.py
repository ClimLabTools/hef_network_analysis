"""Derived quantities: masks, window statistics, BC*, classes, footprints and indicators.

All functions work on plain numpy arrays on the (lat, lon) grid, row = lat index, col = lon index.
"""
import numpy as np
import pandas as pd
from scipy import ndimage

CLASS_NAMES = {0: "high degree, high clustering", 1: "high degree, low clustering",
               2: "low degree, high clustering", 3: "low degree, low clustering"}


# --------------------------------------------------------------------------- masks
def clean_ice_fraction(ice):
    """Ice fraction limited to [0, 1]; values below 0.01 are set to 0."""
    ice = np.asarray(ice, dtype=float).copy()
    ice[ice > 1] = 1
    ice[ice < 0.01] = 0
    return ice


def lake_mask(elev, max_elevation=1690, buffer=3, buffer_max_elevation=1800):
    """Lake in the south-east corner of the domain plus a buffer around it."""
    rr, cc = np.indices(elev.shape)
    lake = (elev < max_elevation) & (rr < 15) & (cc > 65)
    dist = ndimage.distance_transform_edt(~lake)
    return lake | ((dist <= buffer) & (elev < buffer_max_elevation))


def disk(center, radius, shape):
    """Grid points within ``radius`` grid points of ``center`` (row, col)."""
    rr, cc = np.indices(shape)
    return np.hypot(rr - center[0], cc - center[1]) <= radius


# --------------------------------------------------------------------------- measures
def bc_star(betweenness, degree):
    """BC* = log10(BC / k) per window; undefined (NaN) where BC = 0."""
    with np.errstate(divide="ignore", invalid="ignore"):
        x = np.log10(betweenness / degree)
    x[~np.isfinite(x)] = np.nan
    return x


def mean_over_windows(x):
    """Mean over the window axis, ignoring NaN; NaN where all windows are NaN."""
    n = np.isfinite(x).sum(axis=0)
    with np.errstate(invalid="ignore"):
        m = np.nanmean(x, axis=0)
    m[n == 0] = np.nan
    return m


def network_classes(mean_degree, mean_clustering):
    """Four classes from a median split of mean degree and mean clustering (domain medians)."""
    md, mc = np.nanmedian(mean_degree), np.nanmedian(mean_clustering)
    cls = np.full(mean_degree.shape, np.nan)
    cls[(mean_degree >= md) & (mean_clustering >= mc)] = 0
    cls[(mean_degree >= md) & (mean_clustering < mc)] = 1
    cls[(mean_degree < md) & (mean_clustering >= mc)] = 2
    cls[(mean_degree < md) & (mean_clustering < mc)] = 3
    return cls


def elevation_bands(elev, mask, width):
    """Elevation band [lower, upper) of every grid point in ``mask``; bands start at a multiple of ``width``."""
    e = elev[mask]
    lower = np.floor(e.min() / width) * width
    upper = np.ceil(e.max() / width) * width
    edges = np.arange(lower, upper + width, width)
    return pd.cut(pd.Series(elev.ravel()), bins=edges, right=False).to_numpy().reshape(elev.shape)


def class_composition(classes, elev, mask, width):
    """Share (%) of each class and number of grid points per elevation band within ``mask``."""
    bands = elevation_bands(elev, mask, width)
    df = pd.DataFrame({"band": bands[mask], "cls": classes[mask]}).dropna()
    counts = pd.crosstab(df["band"], df["cls"]).reindex(columns=[0.0, 1.0, 2.0, 3.0], fill_value=0)
    share = counts.div(counts.sum(axis=1), axis=0) * 100
    out = share.rename(columns=lambda c: f"class_{int(c)}_pct")
    out["n"] = counts.sum(axis=1)
    out.index = pd.Index([f"{iv.left:.0f}-{iv.right:.0f}" for iv in out.index], name="elevation_band_m")
    return out


# --------------------------------------------------------------------------- footprints
def edge_persistence(edges, node, n_nodes):
    """Fraction of windows in which each node is connected to ``node`` (P_ij for fixed i)."""
    w, i, j = (np.asarray(edges[k]).astype(np.int64) for k in ("window", "node_i", "node_j"))
    n_windows = np.unique(w).size
    p = np.zeros(n_nodes)
    np.add.at(p, j[i == node], 1)
    np.add.at(p, i[j == node], 1)
    return p / n_windows


def footprint(persistence_map, station_rc, threshold):
    """Footprint mask: persistence at or above ``threshold``, station grid point excluded."""
    fp = persistence_map >= threshold - 1e-9
    fp[station_rc] = False
    return fp


# --------------------------------------------------------------------------- BC* hotspots
def hotspots(mean_bc_star, valid, percentile):
    ok = valid & np.isfinite(mean_bc_star)
    return ok & (mean_bc_star > np.percentile(mean_bc_star[ok], percentile))
