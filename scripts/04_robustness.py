"""Step 4: robustness of degree and footprints (Appendix B of the manuscript).

Checks
  autocorr   lag-1 autocorrelation of the anomalies and its relation to the mean degree
  spearman   networks from Spearman rank correlation instead of Pearson correlation
  bootstrap  moving-block bootstrap in time (24-h blocks); the same time indices are used
             for all grid points and all experiments (paired design)
  null       distance-only null model: Gaussian random fields with the fitted
             correlation-distance decay and the lag-1 autocorrelation of each window

Input : data/processed/anomalies_*.nc, data/products/hef_static.nc, hef_network_*.nc
Output: data/products/robustness/*.csv and robustness_maps.nc

Runtime: about 3 s per network; bootstrap 1275 networks, null model 750 networks.

Usage : python scripts/04_robustness.py [--checks autocorr spearman bootstrap null]
"""
import argparse
import time

import numpy as np
import pandas as pd
import xarray as xr
from scipy.stats import rankdata, spearmanr

from hefnet import robustness as rb
from hefnet.config import load_config, processed_file

CHECKS = ["autocorr", "spearman", "bootstrap", "null"]


class Setup:
    """Everything the checks share: anomalies, masks, stations and settings."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.rc = cfg["robustness"]
        self.out = cfg["paths"]["products"] / "robustness"
        self.out.mkdir(exist_ok=True)
        self.exps = list(cfg["experiments"])
        st = xr.open_dataset(cfg["paths"]["products"] / "hef_static.nc")
        self.lat, self.lon = st["lat"].values, st["lon"].values
        self.ny, self.nx = self.lat.size, self.lon.size
        self.elev = st["elevation"].values.ravel()
        self.glacier = st["glacier_mask"].values.ravel().astype(bool)
        self.stations = list(st["station"].values)
        self.station_nodes = (st["station_row"].values * self.nx + st["station_col"].values).astype(int)
        self.px_area = st.attrs["pixel_area_km2"]
        self.density = cfg["network"]["edge_density"]
        self.anom = {}
        self.obs_deg = {}
        for e in self.exps:
            with xr.open_dataset(processed_file(cfg, "anomalies", e)) as ds:
                self.anom[e] = ds["t_anom"].values.reshape(ds.sizes["window"], ds.sizes["hour"], -1)
            with xr.open_dataset(cfg["paths"]["products"] / f"hef_network_{e}.nc") as ds:
                self.obs_deg[e] = ds["degree_mean"].values.ravel()
        self.n_win, self.T = self.anom[self.exps[0]].shape[:2]

    def indicators(self, deg, rows):
        return rb.indicators(deg, rows, self.stations, self.station_nodes, self.glacier, self.elev,
                             self.rc["elevation_bands"], self.cfg["analysis"]["footprint_persistence"],
                             self.px_area)

    def run_experiment(self, e, transform=None, time_idx=None):
        n = self.ny * self.nx
        deg = np.zeros((self.n_win, n), np.int32)
        rows = np.zeros((self.n_win, len(self.stations), n), bool)
        edges = []
        for w in range(self.n_win):
            x = self.anom[e][w]
            if time_idx is not None:
                x = x[time_idx[w]]
            if transform is not None:
                x = transform(x)
            deg[w], rows[w], ed = rb.window_network(x, self.station_nodes, self.density)
            edges.append(ed)
        return deg, rows, edges

    def map_da(self, values, name, attrs):
        return xr.DataArray(np.asarray(values).reshape(-1, self.ny, self.nx), name=name, attrs=attrs,
                            dims=("experiment", "lat", "lon"),
                            coords={"experiment": self.exps, "lat": self.lat, "lon": self.lon})


def check_autocorr(s, maps):
    res, lag = [], []
    for e in s.exps:
        a = np.mean([rb.lag1_autocorrelation(s.anom[e][w]) for w in range(s.n_win)], axis=0)
        med = np.median(a)
        res.append({"experiment": e, "median_lag1_glacier": np.median(a[s.glacier]),
                    "median_lag1_icefree": np.median(a[~s.glacier]),
                    "rho_lag1_vs_degree_domain": spearmanr(a, s.obs_deg[e])[0],
                    "rho_lag1_vs_degree_glacier": spearmanr(a[s.glacier], s.obs_deg[e][s.glacier])[0],
                    "n_eff_at_median_lag1": s.T * (1 - med ** 2) / (1 + med ** 2)})
        lag.append(a)
    pd.DataFrame(res).to_csv(s.out / "autocorr.csv", index=False)
    maps["lag1"] = s.map_da(lag, "lag1", {"long_name": "lag-1 autocorrelation of the hourly anomalies, "
                                                       "mean over windows"})
    print(pd.DataFrame(res).round(3).to_string(index=False))


def check_spearman(s, maps):
    res, jac, md_s = [], [], []
    n = s.ny * s.nx
    rank = lambda x: rankdata(x, axis=0)
    for e in s.exps:
        degP, rowsP, edP = s.run_experiment(e)
        degS, rowsS, edS = s.run_experiment(e, transform=rank)
        for w in range(s.n_win):
            kp = edP[w][0].astype(np.int64) * n + edP[w][1]
            ks = edS[w][0].astype(np.int64) * n + edS[w][1]
            shared = np.intersect1d(kp, ks, assume_unique=True).size
            jac.append({"experiment": e, "window": w + 1, "jaccard_edges": shared / (kp.size + ks.size - shared)})
        indP, mdP = s.indicators(degP, rowsP)
        indS, mdS = s.indicators(degS, rowsS)
        res += [{"experiment": e, "indicator": k, "pearson": indP[k], "spearman": indS[k]} for k in indP]
        res.append({"experiment": e, "indicator": "rho_mean_degree_maps", "pearson": 1.0,
                    "spearman": spearmanr(mdP, mdS)[0]})
        md_s.append(mdS)
        print(f"spearman {e} done", flush=True)
    pd.DataFrame(jac).to_csv(s.out / "spearman_jaccard.csv", index=False)
    pd.DataFrame(res).to_csv(s.out / "spearman_indicators.csv", index=False)
    maps["degree_mean_spearman"] = s.map_da(md_s, "degree_mean_spearman",
                                            {"long_name": "mean node degree of the Spearman networks"})


def check_bootstrap(s, maps):
    rng = np.random.default_rng(s.rc["seed"])
    orig = {e: s.indicators(*s.run_experiment(e)[:2])[0] for e in s.exps}
    recs = []
    for b in range(s.rc["bootstrap_replicates"]):
        t0 = time.time()
        tidx = [rb.block_indices(rng, s.T, s.rc["bootstrap_block_hours"]) for _ in range(s.n_win)]
        for e in s.exps:
            ind, _ = s.indicators(*s.run_experiment(e, time_idx=tidx)[:2])
            recs += [{"replicate": b, "experiment": e, "indicator": k, "value": v} for k, v in ind.items()]
        print(f"bootstrap {b + 1}/{s.rc['bootstrap_replicates']} ({time.time() - t0:.0f} s)", flush=True)
    boot = pd.DataFrame(recs)
    boot.to_csv(s.out / "bootstrap_replicates.csv", index=False)

    summ = (boot.groupby(["experiment", "indicator"], sort=False)["value"].quantile([0.025, 0.975])
            .unstack().rename(columns={0.025: "q025", 0.975: "q975"}).reset_index())
    summ["original"] = [orig[e][k] for e, k in zip(summ.experiment, summ.indicator)]
    summ.to_csv(s.out / "bootstrap_summary.csv", index=False)

    # paired changes between experiments: relative to Current and between consecutive experiments
    wide = boot.pivot_table(index=["replicate", "indicator"], columns="experiment", values="value").reset_index()
    ch = []
    pairs = [("Current", e) for e in s.exps[1:]] + list(zip(s.exps[:-1], s.exps[1:]))[1:]
    for a, e in pairs:
        for k, g in wide.groupby("indicator"):
            d = (g[e] - g[a]).to_numpy()
            d0 = orig[e][k] - orig[a][k]
            lo, hi = np.nanquantile(d, [0.025, 0.975])
            ch.append({"from": a, "to": e, "indicator": k, "change_original": d0, "q025": lo, "q975": hi,
                       "robust": bool(lo > 0 or hi < 0),
                       "frac_same_sign": np.nanmean(np.sign(d) == np.sign(d0))})
    pd.DataFrame(ch).to_csv(s.out / "bootstrap_changes.csv", index=False)


def check_null(s, maps):
    rng = np.random.default_rng(s.rc["seed"] + 1)
    dx, dy = rb.grid_spacing_m(s.lat, s.lon)
    r, c = np.meshgrid(np.arange(s.ny), np.arange(s.nx), indexing="ij")
    xy = np.column_stack([c.ravel() * dx, r.ravel() * dy])
    params = []
    for e in s.exps:
        for w in range(s.n_win):
            L, p, a = rb.fit_decay(s.anom[e][w], xy, rng, min(dx, dy), s.rc["decay_pairs"], s.rc["decay_bins"])
            params.append({"experiment": e, "window": w + 1, "L_m": L, "p": p, "lag1": a})
    params = pd.DataFrame(params)
    params.to_csv(s.out / "null_params.csv", index=False)
    print(params.round(2).to_string(index=False))

    n_null, bands = s.rc["null_surrogates"], s.rc["elevation_bands"]
    fp_rec, band_rec, med, q025, q975 = [], [], [], [], []
    for e in s.exps:
        pe = params[params.experiment == e].reset_index(drop=True)
        sq = [rb.grf_sqrt_spectrum(pe.L_m[w], pe.p[w], s.ny, s.nx, dx, dy) for w in range(s.n_win)]
        null_deg = np.zeros((n_null, s.ny * s.nx), np.float32)
        for k in range(n_null):
            deg = np.zeros((s.n_win, s.ny * s.nx), np.int32)
            rows = np.zeros((s.n_win, len(s.stations), s.ny * s.nx), bool)
            lag1 = np.zeros(s.ny * s.nx)
            for w in range(s.n_win):
                y = rb.simulate_surrogate(rng, sq[w], pe.lag1[w], s.T, s.ny, s.nx)
                deg[w], rows[w], _ = rb.window_network(y, s.station_nodes, s.density)
                lag1 += rb.lag1_autocorrelation(y) / s.n_win
            ind, null_deg[k] = s.indicators(deg, rows)
            ind["rho_lag1_vs_degree_domain"] = spearmanr(lag1, null_deg[k])[0]
            fp_rec += [{"experiment": e, "surrogate": k, "indicator": key, "value": v}
                       for key, v in ind.items() if key.startswith(("footprint", "rho"))]
            print(f"null {e} {k + 1}/{n_null}", flush=True)
        lo_q, hi_q = np.quantile(null_deg, [0.025, 0.975], axis=0)
        med.append(np.median(null_deg, 0)); q025.append(lo_q); q975.append(hi_q)
        od = s.obs_deg[e]
        for lo, hi in zip(bands[:-1], bands[1:]):
            m = s.glacier & (s.elev >= lo) & (s.elev < hi)
            band_rec.append({"experiment": e, "band": f"{lo}-{hi}", "n": int(m.sum()),
                             "obs_median_degree": np.median(od[m]),
                             "null_median_degree": np.median(np.median(null_deg, 0)[m]),
                             "pct_below_null": 100 * (od[m] < lo_q[m]).mean(),
                             "pct_above_null": 100 * (od[m] > hi_q[m]).mean()})
    fp = pd.DataFrame(fp_rec)
    fp.to_csv(s.out / "null_footprints_all.csv", index=False)
    fps = fp.groupby(["experiment", "indicator"], sort=False)["value"].quantile([0.025, 0.5, 0.975]).unstack()
    fps.columns = ["null_q025", "null_median", "null_q975"]
    fps.to_csv(s.out / "null_footprints_summary.csv")
    pd.DataFrame(band_rec).to_csv(s.out / "null_degree_bands.csv", index=False)
    for name, v, ln in [("null_degree_median", med, "median"), ("null_degree_q025", q025, "2.5th percentile"),
                        ("null_degree_q975", q975, "97.5th percentile")]:
        maps[name] = s.map_da(v, name, {"long_name": f"mean node degree in the null model, {ln} of the surrogates"})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checks", nargs="+", default=CHECKS, choices=CHECKS)
    args = ap.parse_args()
    s = Setup(load_config())
    maps_file = s.out / "robustness_maps.nc"
    maps = {}
    if maps_file.exists():
        with xr.open_dataset(maps_file) as ds:
            maps = {k: ds[k].load() for k in ds.data_vars}
    for c in args.checks:
        t0 = time.time()
        print(f"===== {c} =====", flush=True)
        globals()[f"check_{c}"](s, maps)
        print(f"{c}: {time.time() - t0:.0f} s", flush=True)
        xr.Dataset(maps).to_netcdf(maps_file)


if __name__ == "__main__":
    main()
