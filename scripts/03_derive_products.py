"""Step 3: derive all quantities used in the manuscript from the networks.

Input : data/input (external parameters, stations), data/processed/network_*.nc, edges_*.nc
Output: data/products/
        hef_static.nc                 elevation, ice fraction of all experiments, analysis masks, stations
        hef_network_<experiment>.nc   per-window measures, window mean/std, BC*, classes,
                                      edge persistence and coherence footprints of the stations
        indicators.csv                glacier area, BC* hotspots at the termini, footprint areas,
                                      high-degree shares per elevation band
        class_composition.csv         class shares per elevation band (glacier and ice-free masks)
        bc_change_summary.csv         No_Ice - Current change of BC* (reference range and counts)

Usage : python scripts/03_derive_products.py
"""
import warnings

import numpy as np
import pandas as pd
import xarray as xr
from scipy import ndimage

from hefnet import products as pr
from hefnet.config import load_config, processed_file
from hefnet.io import read_extpar, read_stations

ZLIB = {"zlib": True, "complevel": 4}


def main():
    warnings.filterwarnings("ignore", "Mean of empty slice")
    warnings.filterwarnings("ignore", "Degrees of freedom")
    cfg = load_config()
    an = cfg["analysis"]
    out = cfg["paths"]["products"]
    exps = list(cfg["experiments"])
    px_area = cfg["grid"]["domain_area_km2"] / 1e4

    # ------------------------------------------------------------------ static fields and masks
    ext = read_extpar(cfg)
    lat, lon = ext["lat"].values, ext["lon"].values
    shape, n_nodes = (lat.size, lon.size), lat.size * lon.size
    elev = ext["topo"].values.astype(float)
    ice = {e: pr.clean_ice_fraction(ext["ice_fraction"].sel(experiment=e).values) for e in exps}
    glacier = ice["Current"] > an["glacier_threshold"]
    icefree = ice["Current"] == 0
    lake = pr.lake_mask(elev, an["lake"]["max_elevation"], an["lake"]["buffer"],
                        an["lake"]["buffer_max_elevation"])
    valid_bc = ~lake
    termini = {name: valid_bc & pr.disk(rc, an["terminus_radius"], shape) for name, rc in an["termini"].items()}
    dist_glacier = ndimage.distance_transform_edt(~glacier)
    bc_reference = valid_bc & (dist_glacier > an["bc_control_distance"])
    stations = read_stations(cfg, lat, lon)

    d2 = ("lat", "lon")
    static = xr.Dataset(
        {
            "elevation": (d2, elev, {"standard_name": "surface_altitude", "units": "m"}),
            "ice_fraction": (("experiment",) + d2, np.array([ice[e] for e in exps]),
                             {"long_name": "glacier ice fraction of the grid cell", "units": "1"}),
            "glacier_mask": (d2, glacier.astype("i1"),
                             {"long_name": "glacier area in Current (ice fraction > 0.5)", "units": "1"}),
            "icefree_mask": (d2, icefree.astype("i1"),
                             {"long_name": "grid points without ice in Current (ice fraction < 0.01)"}),
            "lake_mask": (d2, lake.astype("i1"), {"long_name": "lake and buffer, excluded from BC* analysis"}),
            **{f"terminus_{n.lower()}": (d2, m.astype("i1"),
                                         {"long_name": f"terminus area of {n} ({an['terminus_radius']} "
                                                       "grid points around the lowest ice-covered grid point)"})
               for n, m in termini.items()},
            "bc_reference_mask": (d2, bc_reference.astype("i1"),
                                  {"long_name": "reference grid points for BC* changes (more than "
                                                f"{an['bc_control_distance']} grid points from the Current glacier)"}),
            "station_lat": ("station", stations.lat.values, {"units": "degrees_north"}),
            "station_lon": ("station", stations.lon.values, {"units": "degrees_east"}),
            "station_elevation": ("station", stations.elevation.values, {"units": "m"}),
            "station_row": ("station", stations.row.values, {"long_name": "lat index of the station grid point"}),
            "station_col": ("station", stations.col.values, {"long_name": "lon index of the station grid point"}),
        },
        coords={"experiment": exps, "lat": ext["lat"], "lon": ext["lon"], "station": stations.index.values},
        attrs={"title": "Hintereisferner ICON-LES network analysis: static fields and analysis masks",
               "pixel_area_km2": px_area},
    )
    static.to_netcdf(out / "hef_static.nc")

    # ------------------------------------------------------------------ per experiment
    ind_rows, comp_rows, mean_bcs = [], [], {}
    width = an["elevation_band_m"]
    for e in exps:
        net = xr.open_dataset(processed_file(cfg, "network", e)).load()
        edges = xr.open_dataset(processed_file(cfg, "edges", e)).load()
        k, c, b = net["degree"].values.astype(float), net["clustering"].values, net["betweenness"].values
        bcs = pr.bc_star(b, k)
        m = {"degree_mean": k.mean(0), "degree_std": k.std(0),
             "clustering_mean": pr.mean_over_windows(c), "clustering_std": np.nanstd(c, axis=0),
             "bc_star_mean": pr.mean_over_windows(bcs)}
        mean_bcs[e] = m["bc_star_mean"]
        classes = pr.network_classes(m["degree_mean"], m["clustering_mean"])

        # station edge persistence and footprints
        P = np.array([pr.edge_persistence(edges, r.row * lon.size + r.col, n_nodes).reshape(shape)
                      for r in stations.itertuples()])
        FP = np.array([pr.footprint(P[s], (r.row, r.col), an["footprint_persistence"])
                       for s, r in enumerate(stations.itertuples())])

        dw = ("window",) + d2
        ds = xr.Dataset(
            {
                "degree": (dw, net["degree"].values, net["degree"].attrs),
                "clustering": (dw, c, net["clustering"].attrs),
                "betweenness": (dw, b, net["betweenness"].attrs),
                "bc_star": (dw, bcs, {"long_name": "degree-corrected betweenness log10(BC/k)", "units": "1"}),
                "degree_mean": (d2, m["degree_mean"], {"long_name": "node degree, mean over windows"}),
                "degree_std": (d2, m["degree_std"], {"long_name": "node degree, standard deviation over windows"}),
                "clustering_mean": (d2, m["clustering_mean"],
                                    {"long_name": "clustering coefficient, mean over windows",
                                     "comment": "windows with degree < 2 (clustering undefined) are left out"}),
                "clustering_std": (d2, m["clustering_std"],
                                   {"long_name": "clustering coefficient, standard deviation over windows"}),
                "bc_star_mean": (d2, m["bc_star_mean"],
                                 {"long_name": "BC*, mean over windows with BC > 0"}),
                "network_class": (d2, classes, {"long_name": "class of mean degree and clustering",
                                                "flag_values": "0 1 2 3",
                                                "flag_meanings": " | ".join(pr.CLASS_NAMES.values()),
                                                "comment": "split at the domain medians of the experiment"}),
                "edge_persistence": (("station",) + d2, P,
                                     {"long_name": "fraction of windows in which the grid point is connected "
                                                   "to the station grid point"}),
                "footprint": (("station",) + d2, FP.astype("i1"),
                              {"long_name": f"coherence footprint (edge persistence >= {an['footprint_persistence']})"}),
                "threshold": ("window", net["threshold"].values, net["threshold"].attrs),
                "transitivity": ("window", net["transitivity"].values, net["transitivity"].attrs),
            },
            coords={"window": net["window"].values, "lat": ext["lat"], "lon": ext["lon"],
                    "station": stations.index.values},
            attrs={"title": f"Hintereisferner ICON-LES network analysis: experiment {e}",
                   "experiment": e, "edge_density": cfg["network"]["edge_density"]},
        )
        ds.to_netcdf(out / f"hef_network_{e}.nc",
                     encoding={v: ZLIB for v in ds.data_vars if ds[v].ndim >= 2})

        # indicators
        hot = pr.hotspots(m["bc_star_mean"], valid_bc, an["bc_hotspot_percentile"])
        row = {"experiment": e, "glacier_area_km2": np.nansum(ice[e]) * px_area}
        for n, tm in termini.items():
            row[f"hotspots_terminus_{n}"] = int((hot & tm).sum())
        for s, name in enumerate(stations.index):
            row[f"footprint_{name}_n"] = int(FP[s].sum())
            row[f"footprint_{name}_km2"] = FP[s].sum() * px_area
            row[f"ice_fraction_{name}"] = ice[e][stations.loc[name, "row"], stations.loc[name, "col"]]
        comp = {}
        for mask_name, mask in [("glacier", glacier), ("icefree", icefree)]:
            comp[mask_name] = pr.class_composition(classes, elev, mask, width)
            comp_rows.append(comp[mask_name].reset_index().assign(experiment=e, mask=mask_name))
        # share of grid points with mean degree at or above the domain median (fixed Current glacier mask)
        for mask_name, mask in [("glacier", glacier), ("icefree", icefree)]:
            bands = pr.elevation_bands(elev, mask, width)
            for band in pd.unique(bands[mask]):
                sel = mask & (bands == band)
                hi = (m["degree_mean"] >= np.median(m["degree_mean"])) & sel
                row[f"high_degree_share_{mask_name}_{band.left:.0f}-{band.right:.0f}_pct"] = 100 * hi.sum() / sel.sum()
        ind_rows.append(row)
        print(f"{e}: products written")

    ind = pd.DataFrame(ind_rows).set_index("experiment")
    ind.round(4).to_csv(out / "indicators.csv")
    cols = ["experiment", "mask", "elevation_band_m", "n"] + [f"class_{i}_pct" for i in range(4)]
    pd.concat(comp_rows)[cols].round(4).to_csv(out / "class_composition.csv", index=False)

    # ------------------------------------------------------------------ BC* change No_Ice - Current
    d = mean_bcs["No_Ice"] - mean_bcs["Current"]
    ok = valid_bc & np.isfinite(d)
    lo, hi = np.percentile(d[bc_reference & ok], [2.5, 97.5])
    dec, inc = ok & (d < lo), ok & (d > hi)
    lab, n_lab = ndimage.label(dec, structure=np.ones((3, 3)))  # 8-connectivity
    largest = int(np.bincount(lab.ravel())[1:].max()) if n_lab else 0
    summary = {"reference_p2.5": lo, "reference_p97.5": hi, "n_decrease": int(dec.sum()),
               "n_increase": int(inc.sum()), "n_decrease_within_3_of_glacier": int((dec & (dist_glacier <= 3)).sum()),
               "largest_contiguous_decrease": largest}
    for n, tm in termini.items():
        summary[f"n_decrease_terminus_{n}"] = int((dec & tm).sum())
    pd.Series(summary).to_csv(out / "bc_change_summary.csv", header=["value"], index_label="quantity")
    print(ind.T.round(2).to_string())
    print(pd.Series(summary).round(3).to_string())


if __name__ == "__main__":
    main()
