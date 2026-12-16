"""Robustness tests: block bootstrap in time, Spearman networks and a distance-only null model.

Only degree and station footprints are recomputed, which keeps each network at a few seconds.
"""
import numpy as np
from scipy.optimize import curve_fit

from .network import correlation_matrix, degree_from_edges, neighbors, threshold_edges

EARTH_RADIUS_M = 6371008.8


def standardize(x):
    """(T, N) -> zero mean, unit variance per column (float32)."""
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean(0)
    s = x.std(0)
    s[s == 0] = 1.0
    return (x / s).astype(np.float32)


def lag1_autocorrelation(x):
    z = standardize(x)
    return (z[1:] * z[:-1]).mean(0)


def grid_spacing_m(lat, lon):
    """Mean grid spacing (dx, dy) in m of a regular lat/lon grid."""
    dy = EARTH_RADIUS_M * np.radians(np.diff(lat).mean())
    dx = EARTH_RADIUS_M * np.radians(np.diff(lon).mean()) * np.cos(np.radians(np.mean(lat)))
    return dx, dy


def window_network(x, station_nodes, density):
    """Network of one window from (T, N) values: degree, station adjacency rows and edges."""
    n = x.shape[1]
    ni, nj, _ = threshold_edges(correlation_matrix(x), density)
    deg = degree_from_edges(ni, nj, n)
    rows = np.array([neighbors(ni, nj, s, n) for s in station_nodes])
    return deg, rows, (ni, nj)


def indicators(deg, rows, station_names, station_nodes, glacier, elev, bands, p_min, px_area):
    """Footprint areas and high-degree shares from per-window degree (W, N) and station rows (W, S, N)."""
    out = {}
    P = rows.mean(0)
    for k, (name, node) in enumerate(zip(station_names, station_nodes)):
        p = P[k].copy()
        p[node] = 0.0
        out[f"footprint_{name}_km2"] = (p >= p_min - 1e-9).sum() * px_area
    mean_deg = deg.mean(0)
    high = mean_deg >= np.median(mean_deg)
    for lo, hi in zip(bands[:-1], bands[1:]):
        m = glacier & (elev >= lo) & (elev < hi)
        out[f"highdeg_share_{lo}-{hi}_pct"] = 100 * high[m].mean() if m.any() else np.nan
    return out, mean_deg


def block_indices(rng, T, B):
    """Moving-block bootstrap: time indices of ceil(T/B) blocks of length B with random starts."""
    starts = rng.integers(0, T - B + 1, size=int(np.ceil(T / B)))
    return np.concatenate([np.arange(s, s + B) for s in starts])[:T]


def powered_exp(d, L, p):
    return np.exp(-(d / L) ** p)


def fit_decay(x, xy, rng, dmin, n_pairs, n_bins):
    """Fit exp(-(d/L)^p) to the median correlation in distance bins; also return the median lag-1 r."""
    z = standardize(x)
    n = z.shape[1]
    i = rng.integers(0, n, n_pairs)
    j = rng.integers(0, n, n_pairs)
    keep = i != j
    i, j = i[keep], j[keep]
    r = (z[:, i] * z[:, j]).mean(0)
    d = np.hypot(*(xy[i] - xy[j]).T)
    bins = np.linspace(0, d.max(), n_bins + 1)
    k = np.digitize(d, bins) - 1
    dc = np.array([d[k == b].mean() for b in range(n_bins) if (k == b).sum() > 50])
    rc = np.array([np.median(r[k == b]) for b in range(n_bins) if (k == b).sum() > 50])
    (L, p), _ = curve_fit(powered_exp, dc, np.clip(rc, 1e-3, 1), p0=[2000, 1.0],
                          bounds=([dmin, 0.3], [1e6, 2.0]))
    a = np.median((z[1:] * z[:-1]).mean(0))
    return L, p, a


def grf_sqrt_spectrum(L, p, ny, nx, dx, dy):
    """Square root of the spectrum for circulant embedding on a 2x padded torus."""
    ky = np.minimum(np.arange(2 * ny), 2 * ny - np.arange(2 * ny)) * dy
    kx = np.minimum(np.arange(2 * nx), 2 * nx - np.arange(2 * nx)) * dx
    cov = powered_exp(np.hypot(*np.meshgrid(ky, kx, indexing="ij")), L, p)
    lam = np.clip(np.fft.fft2(cov).real, 0, None)
    return np.sqrt(lam)


def simulate_surrogate(rng, sq, a, T, ny, nx):
    """Isotropic Gaussian random field with AR(1) time dependence, shape (T, ny * nx)."""
    eps = rng.standard_normal((T, 2 * ny, 2 * nx))
    g = np.fft.ifft2(sq * np.fft.fft2(eps), axes=(1, 2)).real[:, :ny, :nx].reshape(T, -1)
    y = np.empty_like(g)
    y[0] = g[0]
    for t in range(1, T):
        y[t] = a * y[t - 1] + np.sqrt(1 - a ** 2) * g[t]
    return y
