"""Step 2: build one correlation network per window and compute the network measures.

Input : data/processed/anomalies_<experiment>.nc
Output: data/processed/network_<experiment>.nc
        degree, clustering, betweenness (window, lat, lon); threshold, transitivity, n_edges (window)
        data/processed/edges_<experiment>.nc
        all edges as (window, node_i, node_j), node = row * n_lon + col

Runtime is dominated by the betweenness centrality (10,000 nodes, about 2.5 million edges
per window). Memory peaks at about 2 GB per window.

Usage : python scripts/02_build_networks.py [--experiments Current] [--windows 1 2] [--overwrite]
        [--no-betweenness]   quick run for testing (betweenness set to NaN)
"""
import argparse
import time

import numpy as np
import xarray as xr

from hefnet.config import experiments, load_config, processed_file
from hefnet.network import correlation_matrix, network_measures, threshold_edges


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiments", nargs="+")
    ap.add_argument("--windows", nargs="+", type=int, help="1-based window numbers (default: all)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--no-betweenness", action="store_true")
    ap.add_argument("--suffix", default="", help="appended to output names, e.g. for test runs")
    args = ap.parse_args()

    cfg = load_config()
    density = cfg["network"]["edge_density"]
    for exp in experiments(cfg, args.experiments):
        out_net = processed_file(cfg, "network" + args.suffix, exp)
        out_edges = processed_file(cfg, "edges" + args.suffix, exp)
        if out_net.exists() and not args.overwrite:
            print(f"{exp}: {out_net.name} exists, skipped")
            continue
        with xr.open_dataset(processed_file(cfg, "anomalies", exp)) as ds:
            anom = ds["t_anom"].load()
        windows = args.windows or list(anom["window"].values)
        n_lat, n_lon = anom.sizes["lat"], anom.sizes["lon"]
        N = n_lat * n_lon

        maps = {k: [] for k in ("degree", "clustering", "betweenness")}
        scalars = {k: [] for k in ("threshold", "transitivity", "n_edges")}
        e_win, e_i, e_j = [], [], []
        for w in windows:
            t0 = time.time()
            C = correlation_matrix(anom.sel(window=w).values)
            ni, nj, thr = threshold_edges(C, density)
            del C
            m = network_measures(ni, nj, N, betweenness=not args.no_betweenness)
            m.setdefault("betweenness", np.full(N, np.nan))
            for k in maps:
                maps[k].append(m[k].reshape(n_lat, n_lon))
            scalars["threshold"].append(thr)
            scalars["transitivity"].append(m["transitivity"])
            scalars["n_edges"].append(ni.size)
            e_win.append(np.full(ni.size, w, dtype=np.int8))
            e_i.append(ni)
            e_j.append(nj)
            print(f"{exp} window {w}: threshold |R| = {thr:.4f}, {ni.size} edges, {time.time() - t0:.0f} s",
                  flush=True)

        coords = {"window": windows, "lat": anom["lat"], "lon": anom["lon"]}
        d3 = ("window", "lat", "lon")
        net = xr.Dataset(
            {
                "degree": (d3, np.array(maps["degree"]), {"long_name": "node degree", "units": "1"}),
                "clustering": (d3, np.array(maps["clustering"]),
                               {"long_name": "local clustering coefficient", "units": "1"}),
                "betweenness": (d3, np.array(maps["betweenness"]),
                                {"long_name": "betweenness centrality (unnormalized)", "units": "1"}),
                "threshold": ("window", scalars["threshold"],
                              {"long_name": "correlation threshold |R|", "units": "1"}),
                "transitivity": ("window", scalars["transitivity"],
                                 {"long_name": "global transitivity", "units": "1"}),
                "n_edges": ("window", scalars["n_edges"], {"long_name": "number of edges"}),
            },
            coords=coords,
            attrs={"experiment": exp, "edge_density": density},
        )
        net.to_netcdf(out_net, encoding={v: {"zlib": True, "complevel": 4} for v in maps})

        edges = xr.Dataset(
            {"window": ("edge", np.concatenate(e_win)),
             "node_i": ("edge", np.concatenate(e_i)),
             "node_j": ("edge", np.concatenate(e_j))},
            attrs={"experiment": exp, "edge_density": density,
                   "comment": f"node = row * {n_lon} + col (row indexes lat, col indexes lon); node_i < node_j"},
        )
        edges.to_netcdf(out_edges, encoding={v: {"zlib": True, "complevel": 4} for v in edges.data_vars})
        print(f"{exp}: -> {out_net.name}, {out_edges.name}")


if __name__ == "__main__":
    main()
