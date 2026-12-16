"""Step 5: LaTeX tables of the manuscript.

Input : data/products/indicators.csv, data/products/robustness/*.csv
Output: tables/table1_indicators.tex   Table 1  (key indicators, bootstrap ranges)
        tables/tableA1_spearman.tex    Table A1 (Pearson vs Spearman networks)

Usage : python scripts/05_make_tables.py
"""
import pandas as pd

from hefnet.config import load_config

STATIONS = ["S245", "S267", "S285", "S316"]
BANDS = ["2500-2750", "2750-3000", "3000-3250", "3250-3500"]


def header(exps):
    names = " & ".join(r"\expname{" + e.replace("_", r"\_") + "}" for e in exps)
    return [r"\begin{tabular}{lccccc}", r"\tophline", f" & {names} \\\\", r"\middlehline"]


def footer():
    return [r"\bottomhline", r"\end{tabular}"]


def row(label, cells):
    return f"{label} & " + " & ".join(cells) + r" \\"


def table1(cfg, exps):
    prod = cfg["paths"]["products"]
    ind = pd.read_csv(prod / "indicators.csv").set_index("experiment").loc[exps]
    boot = pd.read_csv(prod / "robustness" / "bootstrap_summary.csv").set_index(["experiment", "indicator"])
    area0 = ind.loc["Current", "glacier_area_km2"]
    cells = []
    for e in exps:
        a = ind.loc[e, "glacier_area_km2"]
        cells.append(f"{a:.1f}" if e == "Current" else
                     f"{a:.1f} (${100 * (a - area0) / area0:.0f}$\\,\\%)".replace("0.0 (", "0 ("))
    lines = header(exps) + [row(r"Glacier area (km$^2$)", cells)]
    for name, col in [("Hintereisferner", "hotspots_terminus_Hintereisferner"),
                      ("Kesselwandferner", "hotspots_terminus_Kesselwandferner")]:
        lines.append(row(rf"Top-5\,\% $BC^{{*}}$, terminus {name}", [f"{ind.loc[e, col]:.0f}" for e in exps]))
    for s in STATIONS:
        cells = []
        for e in exps:
            b = boot.loc[(e, f"footprint_{s}_km2")]
            cells.append(f"{ind.loc[e, f'footprint_{s}_km2']:.1f} ({b.q025:.1f}--{b.q975:.1f})")
        lines.append(row(f"Footprint {s} (km$^2$)", cells))
    return lines + footer()


def tableA1(cfg, exps):
    rob = cfg["paths"]["products"] / "robustness"
    si = pd.read_csv(rob / "spearman_indicators.csv").set_index(["indicator", "experiment"])
    jac = pd.read_csv(rob / "spearman_jaccard.csv").groupby("experiment")["jaccard_edges"].agg(["mean", "min", "max"])
    pair = lambda ind, fmt: [f"{si.loc[(ind, e), 'pearson']:{fmt}} / {si.loc[(ind, e), 'spearman']:{fmt}}"
                             for e in exps]
    lines = header(exps)
    for s in STATIONS:
        lines.append(row(f"Footprint {s} (km$^2$)", pair(f"footprint_{s}_km2", ".1f")))
    for b in BANDS:
        lines.append(row(f"High-degree share, {b.replace('-', '--')}\\,m (\\%)", pair(f"highdeg_share_{b}_pct", ".0f")))
    lines.append(r"\middlehline")
    lines.append(row("Rank correlation of mean-degree maps",
                     [f"{si.loc[('rho_mean_degree_maps', e), 'spearman']:.2f}" for e in exps]))
    lines.append(row("Shared edges, Jaccard index",
                     [f"{jac.loc[e, 'mean']:.2f} ({jac.loc[e, 'min']:.2f}--{jac.loc[e, 'max']:.2f})" for e in exps]))
    return lines + footer()


def main():
    cfg = load_config()
    exps = list(cfg["experiments"])
    out = cfg["paths"]["tables"]
    for name, lines in [("table1_indicators.tex", table1(cfg, exps)), ("tableA1_spearman.tex", tableA1(cfg, exps))]:
        (out / name).write_text("\n".join(lines) + "\n")
        print(f"--- {name}\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
