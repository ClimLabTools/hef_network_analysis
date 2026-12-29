"""Step 6: every data-derived number in the text of the manuscript, recomputed from the products.

Each entry gives the section of the manuscript, the quantity, its value (formatted as in the text)
and, where needed, its definition.

Input : data/products/*, data/products/robustness/*, data/processed/anomalies_*.nc
Output: tables/manuscript_numbers.csv and tables/manuscript_numbers.md

Usage : python scripts/06_manuscript_numbers.py
"""
import warnings

import numpy as np
import pandas as pd
import xarray as xr
from scipy import ndimage
from scipy.stats import spearmanr

from hefnet import products as pr
from hefnet.config import load_config, processed_file
from hefnet.robustness import grid_spacing_m

S8 = np.ones((3, 3))  # 8-connectivity
ROWS = []


def add(section, quantity, value, definition=""):
    ROWS.append({"section": section, "quantity": quantity, "value": str(value), "definition": definition})


def f0(x):
    return f"{x:.0f}"


def f1(x):
    return f"{x:.1f}"


def rng(values, fmt=f0, sep="--"):
    v = [fmt(x) for x in (np.nanmin(values), np.nanmax(values))]
    return v[0] if v[0] == v[1] else f"{v[0]}{sep}{v[1]}"


def main():
    warnings.filterwarnings("ignore")
    cfg = load_config()
    P = cfg["paths"]["products"]
    an = cfg["analysis"]
    exps = list(cfg["experiments"])
    st = xr.open_dataset(P / "hef_static.nc")
    elev = st["elevation"].values
    shape = elev.shape
    ice = {e: st["ice_fraction"].sel(experiment=e).values for e in exps}
    glacier = st["glacier_mask"].values.astype(bool)
    icefree = st["icefree_mask"].values.astype(bool)
    valid_bc = ~st["lake_mask"].values.astype(bool)
    term = {n: tuple(rc) for n, rc in an["termini"].items()}
    term_area = {n: st[f"terminus_{n.lower()}"].values.astype(bool) for n in term}
    stations = list(st["station"].values)
    srow = dict(zip(stations, zip(st["station_row"].values, st["station_col"].values)))
    px_area = st.attrs["pixel_area_km2"]
    dx, dy = grid_spacing_m(st["lat"].values, st["lon"].values)
    rr, cc = np.indices(shape)

    def dist_km(rc):
        return np.hypot((rr - rc[0]) * dy, (cc - rc[1]) * dx) / 1000

    net = {e: xr.open_dataset(P / f"hef_network_{e}.nc") for e in exps}
    ind = pd.read_csv(P / "indicators.csv").set_index("experiment").loc[exps]
    comp = pd.read_csv(P / "class_composition.csv")
    bcs = pd.read_csv(P / "bc_change_summary.csv").set_index("quantity")["value"]
    rob = P / "robustness"

    def cls(mask, e, band, classes):
        r = comp[(comp["mask"] == mask) & (comp.experiment == e) & (comp.elevation_band_m == band)].iloc[0]
        return sum(r[f"class_{c}_pct"] for c in classes)

    def hd(mask, e, band):
        return ind.loc[e, f"high_degree_share_{mask}_{band}_pct"]

    # ------------------------------------------------------------------ 2 Data and methods
    s = "2.1 Model / analysis grid"
    add(s, "grid spacing (m)", f"{np.sqrt(px_area) * 1000:.0f}", "sqrt(pixel area); pixel area = domain area (QGIS) / 10^4")
    add(s, "area per grid point (km2)", f"{px_area:.3f}")
    t0 = pd.Timestamp(xr.open_dataset(processed_file(cfg, "anomalies", "Current"))["time"].values.min())
    t1 = pd.Timestamp(xr.open_dataset(processed_file(cfg, "anomalies", "Current"))["time"].values.max())
    add(s, "analysis period (hourly values, start-end)", f"{t0 - pd.Timedelta('1h'):%d %b %H:%M}-{t1:%d %b %H:%M}", "hourly values from 01:00 on 17 Aug to 00:00 on 11 Sep")
    add(s, "number of days", f0((t1 - t0 + pd.Timedelta("1h")).total_seconds() / 86400))

    s = "2.2 Network construction"
    n_nodes = elev.size
    add(s, "average node degree", f0(cfg["network"]["edge_density"] * (n_nodes - 1)), "density x (N - 1)")
    thr = np.concatenate([net[e]["threshold"].values for e in exps])
    add(s, "correlation thresholds |R| (all windows)", rng(thr, lambda x: f"{x:.2f}"))

    s = "2.3 Network measures"
    rho = []
    for e in exps:
        m, k = net[e]["bc_star_mean"].values, net[e]["degree_mean"].values
        ok = valid_bc & np.isfinite(m)
        rho.append(spearmanr(m[ok], k[ok])[0])
    add(s, "Spearman(mean BC*, mean degree)", rng(rho, lambda x: f"{x:.2f}"))

    s = "2.4 Synthesis"
    add(s, "glacier grid points (ice fraction > 0.5, Current)", glacier.sum())
    add(s, "ice-free grid points (Current)", icefree.sum())
    add(s, "intermediate grid points", n_nodes - glacier.sum() - icefree.sum())
    nan_c = [int(((np.isnan(net[e]["clustering"].values).sum(0) > 0)).sum()) for e in exps]
    add(s, "grid points with undefined clustering in some windows", rng(nan_c))
    part, allw = [], []
    for e in exps:
        n = np.isnan(net[e]["bc_star"].values).sum(0)
        part.append(int(((n > 0) & (n < n.max()) & valid_bc).sum()))
        allw.append(int(((n == net[e].sizes["window"]) & valid_bc).sum()))
    add(s, "grid points with BC = 0 in some (not all) windows", rng(part))
    add(s, "grid points with BC = 0 in all windows (max)", max(allw), "at most one per experiment")
    nh = [int(pr.hotspots(net[e]["bc_star_mean"].values, valid_bc, an["bc_hotspot_percentile"]).sum()) for e in exps]
    add(s, "hotspots per experiment", rng(nh))
    add(s, "grid points per terminus area", rng([m.sum() for m in term_area.values()]))
    add(s, "terminus radius (km)", f1(an["terminus_radius"] * np.sqrt(dx * dy) / 1000))
    add(s, "hotspots expected by chance per terminus area", f0(81 * (100 - an["bc_hotspot_percentile"]) / 100))
    add(s, "S245 adjacent to lowest ice-covered grid point of HEF",
        "yes" if max(abs(srow["S245"][0] - term["Hintereisferner"][0]), abs(srow["S245"][1] - term["Hintereisferner"][1])) <= 1 else "no")
    for name, e_txt in zip(stations, ["2451", "2671", "2854", "3160"]):
        add(s, f"elevation {name} (m)", f0(float(st["station_elevation"].sel(station=name))))
    first_free = [next(e for e in exps if ice[e][srow[n]] == 0) for n in stations]
    add(s, "experiment in which each station becomes ice-free", ", ".join(first_free), "ice fraction of the station grid point = 0")

    s = "2.5 Robustness (summary)"
    ac = pd.read_csv(rob / "autocorr.csv").set_index("experiment")
    a = ac[["median_lag1_glacier", "median_lag1_icefree"]].values
    add(s, "median lag-1 autocorrelation", rng(a, lambda x: f"{x:.1f}"))
    add(s, "effective number of values per window", rng(ac["n_eff_at_median_lag1"]))
    tau = -1 / np.log(a.mean())
    add(s, "decorrelation time (h)", f0(tau), "-1/ln(a), a = mean of the median lag-1 values")

    # ------------------------------------------------------------------ 3 Results
    s = "3.1 Node degree"
    nb = pd.read_csv(rob / "null_degree_bands.csv").set_index(["experiment", "band"])
    add(s, "Current: % glacier grid points below null range, 2500-2750 m",
        f0(nb.loc[("Current", "2500-2750"), "pct_below_null"]))
    add(s, "Current: % glacier grid points above null range, 3250-3500 m",
        f0(nb.loc[("Current", "3250-3500"), "pct_above_null"]))

    s = "3.3 Classes, glacier area"
    add(s, "Current low-degree share 2500-2750 / 2750-3000 (%)",
        f"{100 - hd('glacier', 'Current', '2500-2750'):.0f} / {100 - hd('glacier', 'Current', '2750-3000'):.0f}")
    add(s, "Current low degree + high clustering 2500-2750 / 2750-3000 (%)",
        f"{cls('glacier', 'Current', '2500-2750', [2]):.0f} / {cls('glacier', 'Current', '2750-3000', [2]):.0f}")
    add(s, "Current high-degree share 3000-3250 / 3250-3500 (%)",
        f"{hd('glacier', 'Current', '3000-3250'):.0f} / {hd('glacier', 'Current', '3250-3500'):.0f}")
    add(s, "Current high degree + low clustering 3000-3250 (%)", f0(cls("glacier", "Current", "3000-3250", [1])))
    add(s, "Current high/high and high/low 3250-3500 (%)",
        f"{cls('glacier', 'Current', '3250-3500', [0]):.0f} / {cls('glacier', 'Current', '3250-3500', [1]):.0f}")
    v = [hd("glacier", e, "2750-3000") for e in exps]
    add(s, "high-degree share 2750-3000, Current -> No_Ice (%)", f"{v[0]:.0f} -> {v[-1]:.0f}")
    add(s, "fraction of this increase between Exp2050 and Exp2075", f"{(v[3] - v[2]) / (v[-1] - v[0]):.2f}")
    add(s, "high/high 2750-3000, Current -> No_Ice (%)",
        f"{cls('glacier', 'Current', '2750-3000', [0]):.0f} -> {cls('glacier', 'No_Ice', '2750-3000', [0]):.0f}")
    add(s, "low-degree share 2500-2750, No_Ice (%)", f0(100 - hd("glacier", "No_Ice", "2500-2750")))
    add(s, "low-clustering share 2500-2750, Current -> No_Ice (%)",
        f"{cls('glacier', 'Current', '2500-2750', [1, 3]):.0f} -> {cls('glacier', 'No_Ice', '2500-2750', [1, 3]):.0f}")
    add(s, "high-degree share 3250-3500, Current -> No_Ice (%)",
        f"{hd('glacier', 'Current', '3250-3500'):.0f} -> {hd('glacier', 'No_Ice', '3250-3500'):.0f}")
    add(s, "low/low 3250-3500, all experiments (%)",
        ", ".join(f0(cls("glacier", e, "3250-3500", [3])) for e in exps))
    add(s, "high/high 3250-3500, Current -> Exp2040 (%)",
        f"{cls('glacier', 'Current', '3250-3500', [0]):.0f} -> {cls('glacier', 'Exp2040', '3250-3500', [0]):.0f}")
    v = [hd("glacier", e, "3000-3250") for e in exps]
    add(s, "high-degree share 3000-3250: Current -> Exp2050; range afterwards (%)",
        f"{v[0]:.0f} -> {v[2]:.0f}; {rng(v[2:])}")
    add(s, "grid points in 3500-3750 m band", int(comp[(comp["mask"] == "glacier") & (comp.elevation_band_m == "3500-3750")].n.iloc[0]))

    s = "3.3 Classes, ice-free control"
    ci = comp[comp["mask"] == "icefree"].copy()
    ci["lower"] = ci.elevation_band_m.str.split("-").str[0].astype(int)
    cols = [f"class_{c}_pct" for c in range(4)]
    below = ci[ci.lower < 3250].set_index(["elevation_band_m", "experiment"])
    d_end = (below.xs("No_Ice", level=1)[cols] - below.xs("Current", level=1)[cols]).abs().values.max()
    d_mid = max((below.xs(e, level=1)[cols] - below.xs("Current", level=1)[cols]).abs().values.max() for e in exps[1:4])
    add(s, "max |class share change| below 3250 m, Current vs No_Ice (pp)", f0(d_end))
    add(s, "max |class share deviation| below 3250 m, intermediate exps vs Current (pp)", f0(d_mid))
    add(s, "grid points 3250-3500 m", int(ci[(ci.lower == 3250)].n.iloc[0]))
    add(s, "high-degree share 3250-3500, Current -> No_Ice (%)",
        f"{hd('icefree', 'Current', '3250-3500'):.0f} -> {hd('icefree', 'No_Ice', '3250-3500'):.0f}")
    add(s, "low/low 3250-3500, Current -> No_Ice (%)",
        f"{cls('icefree', 'Current', '3250-3500', [3]):.0f} -> {cls('icefree', 'No_Ice', '3250-3500', [3]):.0f}")
    hh = max(cls("icefree", e, b, [0]) for e in exps for b in ["3000-3250", "3250-3500"])
    add(s, "max high/high share above 3000 m, all experiments (%)", f0(hh))

    s = "3.4 Betweenness"
    hot = {e: pr.hotspots(net[e]["bc_star_mean"].values, valid_bc, an["bc_hotspot_percentile"]) for e in exps}
    for n in term:
        add(s, f"hotspots in terminus area {n}", ", ".join(f0((hot[e] & term_area[n]).sum()) for e in exps))
    m = net["Current"]["bc_star_mean"].values
    ok = valid_bc & np.isfinite(m)
    top1 = ok & (m > np.percentile(m[ok], 99))
    add(s, "top-1 % grid points (Current) / in both terminus areas",
        f"{top1.sum()} / {(top1 & (term_area['Hintereisferner'] | term_area['Kesselwandferner'])).sum()}")
    tongue_lab, _ = ndimage.label(glacier & (elev < 3000), structure=S8)
    tongue = tongue_lab == tongue_lab[term["Hintereisferner"]]
    band = hot["Current"] & (ndimage.distance_transform_edt(~tongue) <= 1)
    add(s, "extent of the hotspot band along the HEF tongue (km)", f1(dist_km(term["Hintereisferner"])[band].max()),
        "farthest Current hotspot within 1 grid point of the HEF tongue (glacier mask below 3000 m "
        "connected to the terminus), distance from the terminus")
    for n, exps_n, txt in [("Hintereisferner", ["Exp2040", "Exp2050"], "1.3, 1.9"),
                           ("Kesselwandferner", ["Exp2040", "Exp2050", "Exp2075"], "0.5, 0.8, 2.2")]:
        d = [dist_km(term[n])[ice[e] > an["glacier_threshold"]].min() for e in exps_n]
        add(s, f"distance terminus {n} -> nearest ice (km)", ", ".join(f1(x) for x in d),
            "nearest grid point with ice fraction > 0.5")
    dec_txt = (f"{int(bcs['n_decrease_within_3_of_glacier'])} of {int(bcs['n_decrease'])}")
    add(s, "decreases within 3 grid points (~0.5 km) of the Current glacier", dec_txt)
    add(s, "decreases in terminus areas HEF, KWF",
        f"{int(bcs['n_decrease_terminus_Hintereisferner'])}, {int(bcs['n_decrease_terminus_Kesselwandferner'])}")
    add(s, "decreases expected by chance per terminus area", f0(81 * 0.025), "81 x 2.5 %")
    add(s, "largest contiguous area of decrease (grid points)", int(bcs["largest_contiguous_decrease"]))
    mc, mn = net["Current"]["bc_star_mean"].values, net["No_Ice"]["bc_star_mean"].values
    dd = mn - mc
    okd = valid_bc & np.isfinite(dd)
    dec = okd & (dd < bcs["reference_p2.5"])
    lab, _ = ndimage.label(dec, structure=S8)
    big = lab == np.argmax(np.bincount(lab.ravel())[1:]) + 1
    add(s, "extent of the largest decrease area from the HEF terminus (km)",
        f1(dist_km(term["Hintereisferner"])[big].max()))
    inc = okd & (dd > bcs["reference_p97.5"])
    labi, _ = ndimage.label(inc, structure=S8)
    add(s, "increases: number / largest contiguous area (grid points)",
        f"{inc.sum()} / {np.bincount(labi.ravel())[1:].max()}")
    hef = term["Hintereisferner"]
    sel = (ndimage.distance_transform_edt(~(lambda L: L == L[hef])(ndimage.label(ice["Current"] > 0.5, structure=S8)[0])) == 0)
    rise, nh_end = [], []
    for e in ["Exp2040", "Exp2050"]:
        m_e = (ice[e] > an["glacier_threshold"]) & (dist_km(hef) < 3.5) & (cc <= hef[1])
        k = np.unravel_index(np.argmin(np.where(m_e, elev, np.inf)), shape)
        rise.append(elev[k] - elev[hef])
        nh_end.append(int((hot[e] & pr.disk(k, an["terminus_radius"], shape) & valid_bc).sum()))
        if e == "Exp2040":
            d_end40 = dist_km(hef)[k]
    add(s, "rise of the lowest ice-covered grid point of the HEF tongue (m)", ", ".join(f"{x:.0f}" for x in rise),
        definition="lowest grid point with ice fraction > 0.5 within 3.5 km of the terminus, up-valley side")
    add(s, "hotspots within 5 grid points of the new tongue end", ", ".join(map(str, nh_end)))

    s = "3.5 Footprints"
    fp = {e: net[e]["footprint"].values.astype(bool) for e in exps}
    km2 = {n: [ind.loc[e, f"footprint_{n}_km2"] for e in exps] for n in stations}
    add(s, "Current footprints S245, S267, S285, S316 (km2)", ", ".join(f1(km2[n][0]) for n in stations))
    nf = pd.read_csv(rob / "null_footprints_all.csv")
    q = nf[nf.indicator.str.startswith("footprint")].groupby(["experiment", "indicator"]).value.quantile([.025, .975]).unstack()
    lower = q.loc["Current"].drop("footprint_S316_km2")
    add(s, "null-model range of the lower stations, Current (km2)", f"{lower[0.025].min():.0f}--{lower[0.975].max():.0f}")
    q316 = q.loc[("Current", "footprint_S316_km2")]
    add(s, "S316 Current relative to null range", "above" if km2["S316"][0] > q316[0.975] else "inside/below")
    add(s, "S285 / S245 footprint ratio, Current", f0(km2["S285"][0] / km2["S245"][0]))
    add(s, "No_Ice footprints S245, S267, S285 (km2)", ", ".join(f1(km2[n][-1]) for n in stations[:3]))
    add(s, "Exp2040 footprints S267, S285 (km2)", f"{km2['S267'][1]:.1f}, {km2['S285'][1]:.1f}")
    t = srow["S245"]
    east = []
    for e in ["Exp2050", "Exp2075", "No_Ice"]:
        lab, _ = ndimage.label(fp[e][stations.index("S245")], structure=S8)
        f = fp[e][stations.index("S245")]
        main_c = lab == lab[np.unravel_index(np.argmin(np.where(f, dist_km(t), 99)), shape)]
        ea = f & ~main_c & (cc > t[1] + 8)
        east.append(np.hypot((rr[ea].mean() - t[0]) * dy, (cc[ea].mean() - t[1]) * dx) / 1000)
    add(s, "S245: distance of the eastern patch (centroid, km), Exp2050..No_Ice", rng(east, f1),
        "footprint grid points outside the station's contiguous area and east of the station")
    t = srow["S316"]
    k316 = stations.index("S316")
    lab, _ = ndimage.label(fp["Current"][k316], structure=S8)
    sz = np.bincount(lab.ravel())[1:]
    main_c = lab == np.argmax(sz) + 1
    add(s, "S316 Current: largest contiguous area (km2) / its extent (km)",
        f"{sz.max() * px_area:.1f} / {dist_km(t)[main_c].max():.0f}")
    east_ids = [i for i in np.argsort(sz)[::-1][1:] if cc[lab == i + 1].mean() > t[1] + 30]
    ridge = lab == east_ids[0] + 1     # largest footprint area east of the glacier
    add(s, "S316 Current: distance of the ridge east of the glacier (km)", f"{dist_km(t)[ridge].mean():.0f}",
        "mean distance of the largest separate footprint area east of the glacier")
    add(s, "S316 Exp2040, Exp2050 (km2)", f"{km2['S316'][1]:.1f}, {km2['S316'][2]:.1f}")
    ridge_conn = [bool((fp[e][k316] & (cc > t[1] + 30) & (rr < t[0])).sum() >= 10) for e in exps]
    add(s, "S316: east ridge part of the footprint (>= 10 grid points)", ", ".join(map(str, ridge_conn)))
    d75 = dist_km(t)[fp["Exp2075"][k316]]
    add(s, "S316 Exp2075: footprint (km2) / share within 1.5 km", f"{km2['S316'][3]:.1f} / {100 * (d75 <= 1.5).mean():.0f} %")
    lost = fp["Exp2050"][k316] & ~fp["Exp2075"][k316]
    add(s, "S316: share of the footprint lost 2050->2075 still ice-covered in Exp2075",
        f"{100 * (lost & (ice['Exp2075'] > 0)).sum() / lost.sum():.0f} %", "ice fraction > 0")
    add(s, "glacier area Exp2050 -> Exp2075 (km2)", f"{ind.loc['Exp2050', 'glacier_area_km2']:.1f} -> "
        f"{ind.loc['Exp2075', 'glacier_area_km2']:.1f}")

    # ------------------------------------------------------------------ 4 Discussion
    s = "4.2 Bridges"
    add(s, "new end of the HEF tongue in Exp2040: distance (km) / rise (m)", f"{d_end40:.1f} / {rise[0]:.0f}")
    s = "4.3 Threshold-like behavior"
    add(s, "S316 decrease Exp2050 -> Exp2075 (%)", f0(100 * (1 - km2["S316"][3] / km2["S316"][2])))
    add(s, "S316 change Exp2075 -> No_Ice (km2)", f1(km2["S316"][4] - km2["S316"][3]))
    add(s, "low/low 3250-3500 until Exp2050 (%)", rng([cls("glacier", e, "3250-3500", [3]) for e in exps[:3]]))
    s = "4.5 Limitations (diurnal temperature range)"
    dtr = {}
    for e in exps:
        a_ = xr.open_dataset(processed_file(cfg, "anomalies", e))
        tt = a_["t_filled"].values.reshape(-1, *shape)
        hrs = pd.DatetimeIndex(a_["time"].values.ravel()).hour
        cyc = np.array([tt[hrs == h].mean(0) for h in range(24)])
        dtr[e] = cyc.max(0) - cyc.min(0)
    add(s, "Current median DTR over ice / ice-free (K)",
        f"{np.median(dtr['Current'][ice['Current'] > 0]):.1f} / {np.median(dtr['Current'][ice['Current'] == 0]):.1f}",
        "max - min of the mean diurnal cycle over the 25 days; ice: ice fraction > 0")
    gone = [np.median(dtr[e][(ice["Current"] > 0) & (ice[e] == 0)]) for e in exps[1:]]
    rem = [np.median(dtr[e][ice[e] > 0]) for e in exps[1:4]]
    add(s, "median DTR where the ice disappeared (K)", rng(gone, f1))
    add(s, "median DTR over the remaining ice (K)", rng(rem, f1))

    # ------------------------------------------------------------------ Appendix B
    s = "B1 Null model"
    add(s, "null median degree of the glacier bands", rng(nb["null_median_degree"]))
    add(s, "null footprint 95 % ranges (km2)", rng(np.r_[q[0.025].values, q[0.975].values]))
    no = nb.xs("No_Ice")
    add(s, "No_Ice: % outside the null range per band", rng(no.pct_below_null + no.pct_above_null))
    bs = pd.read_csv(rob / "bootstrap_summary.csv").set_index(["experiment", "indicator"])
    out = sum(not (q.loc[(e, i), 0.025] <= bs.loc[(e, i), "original"] <= q.loc[(e, i), 0.975])
              for e in exps for i in [f"footprint_{n}_km2" for n in stations])
    add(s, "footprints outside the null range (of 20)", out)
    pp = pd.read_csv(rob / "null_params.csv")
    for w, txt in [(3, "0.9"), (4, "0.2")]:
        x = pp[pp.window == w]
        r20 = np.exp(-(20000 / x.L_m) ** x.p)
        add(s, f"window {w}: fitted correlation at 20 km", rng(r20, lambda v: f"{v:.2f}"))
    s = "B2 Bootstrap"
    add(s, "median lag-1 autocorrelation", rng(a, lambda x: f"{x:.2f}"))
    ch = pd.read_csv(rob / "bootstrap_changes.csv")
    fpc = ch[ch.indicator.str.startswith("footprint")]
    nr = fpc[(fpc["from"] == "Current") & ~fpc.robust]
    add(s, "footprint changes from Current that are not robust",
        ", ".join(f"{r.indicator[10:14]} {r.to}" for r in nr.itertuples()))
    rho_null = nf[nf.indicator == "rho_lag1_vs_degree_domain"].groupby("experiment").value.quantile(.975)
    obs = ac["rho_lag1_vs_degree_domain"]
    stronger = [e for e in exps if obs[e] > rho_null[e]]
    add(s, "experiments with lag-1/degree relation above null", ", ".join(stronger))
    add(s, "lag-1/degree rank correlation in these / null upper end",
        f"{rng(obs[stronger], lambda x: f'{x:.2f}')} / {rng(rho_null[stronger], lambda x: f'{x:.2f}')}")
    s = "B3 Spearman"
    sj = pd.read_csv(rob / "spearman_jaccard.csv")
    add(s, "shared edges (Jaccard), all windows (%)", rng(100 * sj.jaccard_edges))
    si = pd.read_csv(rob / "spearman_indicators.csv")
    rc = si[si.indicator == "rho_mean_degree_maps"].spearman
    add(s, "rank correlation of mean-degree maps", rng(rc, lambda x: f"{x:.2f}"))
    w = si[si.indicator != "rho_mean_degree_maps"].pivot(index="indicator", columns="experiment")
    same = all(np.sign(w[("pearson", "No_Ice")] - w[("pearson", "Current")]) ==
               np.sign(w[("spearman", "No_Ice")] - w[("spearman", "Current")]))
    add(s, "all changes Current -> No_Ice have the same sign", same)

    df = pd.DataFrame(ROWS)
    out_dir = cfg["paths"]["tables"]
    df.to_csv(out_dir / "manuscript_numbers.csv", index=False)
    md = ["| Section | Quantity | Value |", "|---|---|---|"]
    md += [f"| {r.section} | {r.quantity} | {r.value} |" for r in df.itertuples()]
    (out_dir / "manuscript_numbers.md").write_text("\n".join(md) + "\n")
    print(df[["section", "quantity", "value"]].to_string(index=False))

if __name__ == "__main__":
    main()
