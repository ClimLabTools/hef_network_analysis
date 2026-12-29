"""Step 7: all figures of the manuscript in one style (except the site map, Fig. 1).

Input : data/products/*, data/products/robustness/*, data/processed/anomalies_*.nc
Output: figures/<name>.pdf (manuscript) and figures/<name>.png (preview)

Usage : python scripts/07_make_figures.py [--figures f02 f05]
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib import colors as mpl_colors
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

from hefnet.config import load_config, processed_file
from hefnet.plotting import style
from hefnet.plotting.maps import Domain

EXPS = style.EXPERIMENTS
SHOW_CURRENT_REF = True   # test: Current glacier outline as dotted gray reference in Figs. 5 and A1
REF_OUTLINE = dict(colors="0", linewidths=0.6, linestyles="-")


def map_grid(nrows, ncols, width="full", cbar=True, hspace=0.08, wspace=0.04, top_pad=0.35,
             bottom_pad=0.1, left_pad=0.4, cbar_width=0.012, cbar_pad=0.012, cbar_len=0.84):
    """Figure with a grid of equally sized map panels and (optionally) one colorbar axis per row."""
    W = style.WIDTH[width]
    right = 0.9 if cbar else 0.995
    pw = W * (right - left_pad / W) / (ncols + (ncols - 1) * wspace)
    ph = pw  # the domain is about 15 x 15 km
    H = nrows * ph + (nrows - 1) * hspace * ph + top_pad + bottom_pad
    fig = plt.figure(figsize=(W, H))
    axs = np.empty((nrows, ncols), dtype=object)
    caxs = []
    for i in range(nrows):
        y0 = H - top_pad - (i + 1) * ph - i * hspace * ph
        for j in range(ncols):
            x0 = left_pad + j * pw * (1 + wspace)
            axs[i, j] = fig.add_axes([x0 / W, y0 / H, pw / W, ph / H])
        if cbar:
            caxs.append(fig.add_axes([right + cbar_pad, (y0 + (1 - cbar_len) / 2 * ph) / H, cbar_width,
                                      cbar_len * ph / H]))
    return fig, axs, caxs


def fig02_glacier_extents(cfg, d):
    fig, axs, caxs = map_grid(1, 5, top_pad=0.42, bottom_pad=0.3, left_pad=0.1)
    for ax, e in zip(axs[0], EXPS):
        im = d.show(ax, d.elev, cmap=style.CMAPS["topography"], vmin=1500, vmax=3500, alpha=0.8)
        d.show(ax, d.hillshade, cmap="gray", vmin=0, vmax=1, alpha=0.3)
        d.base(ax, e, hillshade=False)
        if e != "Current":
            d.outline(ax, e, colors=style.OKABE["blue"], linewidths=0.5)
        d.outline(ax, "Current")
        d.station_markers(ax)
        ax.set_title(f"{e}\n{np.nansum(d.ice[e]) * d.px_area:.1f} km$^2$", linespacing=1.3)
    d.scale_bar(axs[0, 0], 2, loc=(0.06, 0.05))
    cb = fig.colorbar(im, cax=caxs[0], ticks=[1500, 2000, 2500, 3000, 3500])
    cb.set_label("Elevation (m)")
    handles = [Line2D([], [], color="k", lw=0.6, label="Glacier outline of Current (reference)"),
               plt.Rectangle((0, 0), 1, 1, fc=style.ICE_COLOR, ec=style.OKABE["blue"], lw=0.5, label="Glacier extent of experiment"),
               Line2D([], [], ls="", marker="^", ms=4.5, mfc=style.STATION_COLORS["S285"], mec="w", label="Stations")]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.47, 0.0))
    return fig


def fig05_degree_maps(cfg, d):
    net = {e: xr.open_dataset(cfg["paths"]["products"] / f"hef_network_{e}.nc") for e in EXPS}
    fig, axs, caxs = map_grid(2, 5, top_pad=0.3, bottom_pad=0.05, cbar_len=0.6)
    specs = [("degree_mean", style.CMAPS["mean"], np.arange(0, 1001, 250), r"$\overline{k}$",
              ("highly\nconnected", "isolated")),
             ("degree_std", style.CMAPS["std"], np.arange(0, 601, 150), r"$\sigma_k$",
              ("highly\nvariable", "stable"))]
    for i, (var, cmap, levels, label, ends) in enumerate(specs):
        norm = BoundaryNorm(levels, cmap.N, extend="max")
        for j, e in enumerate(EXPS):
            ax = axs[i, j]
            im = d.show(ax, net[e][var].values, cmap=cmap, norm=norm)
            d.clean(ax)
            if SHOW_CURRENT_REF:
                d.outline(ax, "Current", **REF_OUTLINE)
            # d.outline(ax, e, colors="white", linewidths=0.5)
            if i == 0:
                ax.set_title(e)
        cb = fig.colorbar(im, cax=caxs[i], ticks=levels[::2])
        cb.set_label(label)
        style.cbar_ends(cb, *ends)
        style.panel_label(axs[i, 0], "ab"[i], x=-0.2, y=1.0, va="top")
    return fig


def fig03_window_timeseries(cfg, d, station="S267"):
    import matplotlib.dates as mdates
    from hefnet.preprocessing import remove_diurnal_cycle
    r, c = d.station_rc[station]
    an = {e: xr.open_dataset(processed_file(cfg, "anomalies", e)) for e in EXPS}
    times = pd.to_datetime(an["Current"]["time"].values.ravel()).values.reshape(an["Current"]["time"].shape)
    nw = times.shape[0]
    net = xr.open_dataset(cfg["paths"]["products"] / "hef_network_Current.nc")
    W = style.WIDTH["full"]
    fig = plt.figure(figsize=(W, 0.62 * W))
    gs = fig.add_gridspec(3, nw, height_ratios=[1, 1, 1.15], hspace=0.16, wspace=0.06,
                          left=0.075, right=0.82, top=0.95, bottom=0.03)
    axs = np.array([[fig.add_subplot(gs[i, w]) for w in range(nw)] for i in range(3)])
    for w in range(nw):
        t = times[w]
        for i, e in enumerate(EXPS):
            t_e = pd.to_datetime(an[e]["time"].values[w]).values      # each experiment with its own time stamps
            axs[0, w].plot(t_e, an[e]["t_filled"].values[w, :, r, c] - 273.15, color=style.EXP_COLORS[e],
                           lw=0.9 if e == "Current" else 0.6, zorder=len(EXPS) - i, label=e)
        filled = an["Current"]["t_filled"].values[w, :, r, c].copy()[:, None, None]
        nd = remove_diurnal_cycle(filled)[:, 0, 0]
        axs[1, w].plot(t, nd, color="0.55", lw=0.7, ls="--", label="Diurnal cycle\nremoved")
        axs[1, w].plot(t, an["Current"]["t_anom"].values[w, :, r, c], color=style.EXP_COLORS["Current"], lw=0.9,
                       label="+ detrended")
        for i, ax in enumerate(axs[:2, w]):
            ax.set_xlim(t[0] - np.timedelta64(1, "h"), t[-1])
            start = pd.Timestamp(t[0]).floor("D")
            ax.set_xticks([start] + ([pd.Timestamp(t[-1])] if w == nw - 1 else []))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%-d %b"))
            ax.xaxis.set_minor_locator(mdates.DayLocator())
            ax.tick_params(labelbottom=(i == 1), labelleft=(w == 0))
            ax.grid(axis="x", which="both")
            ax.grid(axis="y")
            ax.spines["right"].set_visible(False)
        axs[0, w].set_ylim(-5, 20)
        axs[1, w].set_ylim(-8, 8)
        axs[0, w].set_title(f"Window {w + 1}")
        ax = axs[2, w]
        im = d.show(ax, net["degree"].values[w], cmap=style.CMAPS["mean"],
                    norm=BoundaryNorm(np.arange(0, 1501, 250), style.CMAPS["mean"].N, extend="max"))
        d.clean(ax)
        d.outline(ax, "Current", colors="w", linewidths=0.5)
        d.station_markers(ax, [station])
    axs[0, 0].set_ylabel("Temperature (°C)")
    axs[1, 0].set_ylabel("Anomaly (K)")
    fig.align_ylabels(axs[:2, 0])
    axs[0, -1].legend(loc="center left", bbox_to_anchor=(1.03, 0.5), title=f"Station {station}", alignment="left")
    axs[1, -1].legend(loc="center left", bbox_to_anchor=(1.03, 0.5), title="Current", alignment="left")
    pos = axs[2, -1].get_position()
    cax = fig.add_axes([pos.x1 + 0.015, pos.y0 + 0.1 * pos.height, 0.012, 0.8 * pos.height])
    fig.colorbar(im, cax=cax, label="Node degree $k$", ticks=np.arange(0, 1501, 500))
    for i, letter in enumerate("abc"):
        p = axs[i, 0].get_position()
        fig.text(0.005, p.y1, f"({letter})", fontsize=style.PANEL_SIZE, fontweight="bold", va="top")
    return fig


def fig04_network_measures(cfg, d):
    import itertools
    import networkx as nx
    from matplotlib.patches import Ellipse
    C_FOCAL, C_NEIGH, C_OTHER, C_EDGE, C_PATH = (style.OKABE["vermillion"], style.OKABE["blue"], "#B8B8B8",
                                                  "#9A9A9A", style.OKABE["orange"])
    GRAY, NS = "#555555", 46
    W, H = 12.0, 5.0
    fig = plt.figure(figsize=(W * style.CM, H * style.CM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_aspect("equal"); ax.axis("off")

    def edges(pos, elist, color=C_EDGE, lw=0.8, ls="-", z=1):
        for a, b in elist:
            ax.plot([pos[a][0], pos[b][0]], [pos[a][1], pos[b][1]], color=color, lw=lw, ls=ls, zorder=z,
                    solid_capstyle="round")

    def nodes(pos, names, color, size=NS, z=3):
        xy = np.array([pos[n] for n in names])
        ax.scatter(xy[:, 0], xy[:, 1], s=size, c=color, edgecolors="white", linewidths=0.6, zorder=z)

    def label(pos, n, text, **kw):
        ax.text(pos[n][0], pos[n][1], text, ha="center", va="center", zorder=5, **kw)

    def place(p, x0, y0, sc):
        return {k: (x0 + sc * v[0], y0 + sc * v[1]) for k, v in p.items()}

    def title(x, letter, text):
        ax.text(x, H - 0.3, f"({letter})", fontsize=style.PANEL_SIZE, fontweight="bold", ha="left", va="center")
        ax.text(x + 0.48, H - 0.3, text, ha="left", va="center")

    def note(x, y, text, color=GRAY, **kw):
        ax.text(x, y, text, ha=kw.pop("ha", "center"), va="center", color=color, **kw)

    YC = 2.95
    xa = 1.65
    pos = place({"i": (0, 0), "n1": (-1.0, 0.75), "n2": (0.1, 1.15), "n3": (1.05, 0.5), "n4": (0.8, -0.85),
                 "n5": (-0.75, -0.9), "j": (1.75, -1.3), "o1": (-1.7, -0.15), "o2": (1.45, 1.4)}, xa - 0.05, YC + 0.05, 0.72)
    Ef = [("i", n) for n in ["n1", "n2", "n3", "n4", "n5"]]
    Eo = [("n1", "n2"), ("n3", "n4"), ("n4", "j"), ("o1", "n1"), ("o1", "n5"), ("o2", "n3"), ("o2", "n2")]
    Ga = nx.Graph(Ef + Eo)
    edges(pos, Eo); edges(pos, Ef, color=C_NEIGH, lw=1.4, z=2)
    nodes(pos, ["o1", "o2", "j"], C_OTHER); nodes(pos, ["n1", "n2", "n3", "n4", "n5"], C_NEIGH)
    nodes(pos, ["i"], C_FOCAL, size=NS * 1.5)
    label(pos, "i", r"$i$", color="white"); label(pos, "j", r"$j$")
    note(xa, 1.2, rf"$k_i={Ga.degree('i')}$", C_FOCAL); note(xa, 0.75, rf"$k_j={Ga.degree('j')}$")
    title(0.15, "a", r"Node degree $k_i$")

    xb = 5.35
    ang = np.deg2rad([162, 114, 66, 18])
    pairs = list(itertools.combinations(range(4), 2))
    pitch = 1.42
    for c, present in enumerate([[], [(0, 1), (1, 2), (2, 3)], pairs]):
        x0 = xb + (c - 1) * pitch
        p = {"i": (0, 0)}
        p.update({m: (np.cos(a), np.sin(a)) for m, a in enumerate(ang)})
        p = place(p, x0, YC - 0.3, 0.6)
        G = nx.Graph([("i", m) for m in range(4)] + present)
        edges(p, [q for q in pairs if q not in present], color="#C4C4C4", lw=0.5, ls=(0, (2, 2)))
        edges(p, [("i", m) for m in range(4)])
        edges(p, present, color=C_NEIGH, lw=1.3, z=2)
        nodes(p, list(range(4)), C_NEIGH, size=NS * 0.6); nodes(p, ["i"], C_FOCAL, size=NS * 1.5)
        label(p, "i", r"$i$", color="white")
        note(x0, 1.65, rf"$E_i={len(present)}$", C_NEIGH); note(x0, 1.2, rf"$C_i={nx.clustering(G, 'i'):g}$", C_FOCAL)
    ax.annotate("", xy=(xb + pitch + 0.55, 0.82), xytext=(xb - pitch - 0.55, 0.82),
                arrowprops=dict(arrowstyle="-|>", color=GRAY, lw=0.6, shrinkA=0, shrinkB=0))
    note(xb, 0.42, "neighbors increasingly connected\nto each other", fontsize=style.FONT_SIZE - 0.5, linespacing=1.15)
    title(3.3, "b", r"Local clustering coefficient $C_i$")

    xc = 9.85
    pos = place({"s": (-2.55, 0.7), "j": (-2.55, -0.7), "a": (-1.35, 0.7), "a2": (-1.35, -0.7), "i": (0, 0),
                 "b": (1.35, -0.7), "b2": (1.35, 0.7), "t": (2.55, -0.7), "u": (2.55, 0.7)}, xc, YC, 0.66)
    left, right = ["s", "j", "a", "a2"], ["b", "b2", "t", "u"]
    Ec = list(itertools.combinations(left, 2)) + list(itertools.combinations(right, 2)) + [("a", "i"), ("i", "b")]
    Gc = nx.Graph(Ec)
    bc = nx.betweenness_centrality(Gc, normalized=False)
    path = [("s", "a"), ("a", "i"), ("i", "b"), ("b", "t")]
    for sgn in (-1, 1):
        ax.add_patch(Ellipse((xc + sgn * 1.95 * 0.66, YC), 1.45, 1.7, fc="#EAF0F5", ec="none", zorder=0))
        note(xc + sgn * 1.95 * 0.66, YC + 1.08, "group A" if sgn < 0 else "group B", fontsize=style.FONT_SIZE - 0.5)
    edges(pos, [e for e in Ec if e not in path]); edges(pos, path, color=C_PATH, lw=1.8, z=2)
    nodes(pos, ["a", "a2", "b", "b2", "u", "j", "s", "t"], C_OTHER); nodes(pos, ["i"], C_FOCAL, size=NS * 1.5)
    label(pos, "i", r"$i$", color="white")
    for n in ["s", "t", "j"]:
        label(pos, n, rf"${n}$")
    note(xc, YC + 0.45, "bridge", C_FOCAL, fontsize=style.FONT_SIZE - 0.5)
    note(xc, 1.2, rf"$k_i={Gc.degree('i')}$,  $BC_i={bc['i']:.0f}$", C_FOCAL)
    note(xc, 0.75, rf"$k_j={Gc.degree('j')}$,  $BC_j={bc['j']:.0f}$")
    ax.plot([xc - 1.25, xc - 0.85], [0.3, 0.3], color=C_PATH, lw=1.8, solid_capstyle="round")
    note(xc - 0.72, 0.3, r"shortest path from $s$ to $t$", fontsize=style.FONT_SIZE - 0.5, ha="left")
    title(7.85, "c", r"Betweenness centrality $BC_i$")
    return fig


def elevation_boxplot(ax, data, d, mask, cmap, norm, width_m=250):
    """Horizontal box plots of ``data`` per 250 m elevation band within ``mask``; boxes colored by the median."""
    from hefnet.products import elevation_bands
    bands = elevation_bands(d.elev, mask, width_m)
    ivs = sorted(pd.unique(bands[mask]), key=lambda iv: iv.left)
    vals = [data[mask & (bands == iv) & np.isfinite(data)] for iv in ivs]
    centers = [iv.left + width_m / 2 for iv in ivs]
    bp = ax.boxplot(vals, positions=centers, widths=width_m * 0.7, vert=False, patch_artist=True,
                    showfliers=False, showmeans=True, meanline=True, manage_ticks=False,
                    medianprops=dict(lw=1.0, color="k"), meanprops=dict(lw=0.7, color="k", ls=":"),
                    whiskerprops=dict(lw=0.5), capprops=dict(lw=0.5))
    for box, v in zip(bp["boxes"], vals):
        box.set_facecolor(cmap(norm(np.median(v))))
        box.set_linewidth(0.5)
    # ax.axvline(0, color="k", lw=0.5, zorder=0)
    ax.axhline(3000, color="0.5", lw=0.5, ls="--", zorder=0)
    ax.set_yticks([iv.left for iv in ivs] + [ivs[-1].right])
    ax.set_ylim(ivs[0].left, ivs[-1].right)
    ax.grid(axis="x")
    return ivs


def fig06_change_maps(cfg, d):
    from matplotlib.lines import Line2D as _L
    net = {e: xr.open_dataset(cfg["paths"]["products"] / f"hef_network_{e}.nc") for e in ["Current", "No_Ice"]}
    diff = lambda v: net["No_Ice"][v].values - net["Current"][v].values
    specs = [("degree_mean", r"$\Delta\overline{k}$", 800, "Mean", ("more\nconnected", "less\nconnected"),
              style.CMAPS["change"]),
             ("degree_std", r"$\Delta\sigma_k$", 400, "Standard deviation", ("less\nstable", "more\nstable"),
              style.CMAPS["change_std"]),
             ("clustering_mean", r"$\Delta\overline{C}$", 0.2, "Mean", ("more\nclustered", "less\nclustered"),
              style.CMAPS["change"])]
    groups = [("Node degree", (0, 1)), ("Clustering coefficient", (2,))]
    W = style.WIDTH["full"]
    fig = plt.figure(figsize=(W, 0.6 * W))
    # spacer column between the node-degree group and the clustering column
    gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 0.04, 1], height_ratios=[1.15, 1], hspace=0.2, wspace=0.32,
                          left=0.025, right=0.92, top=0.9, bottom=0.085)
    cols = [0, 1, 3]
    maps, cbs = [], []
    for j, (var, label, vmax, title, ends, cmap) in enumerate(specs):
        data = diff(var)
        levels = np.linspace(-vmax, vmax, 9)
        norm = BoundaryNorm(levels, cmap.N, extend="both")
        ax = fig.add_subplot(gs[0, cols[j]])
        d.base(ax, None)
        im = d.show(ax, np.where(d.glacier, data, np.nan), cmap=cmap, norm=norm)
        d.outline(ax, "Current", threshold=0.5, lw=.5)
        d.clean(ax)
        ax.set_title(title, pad=5)
        cb = fig.colorbar(im, ax=ax, shrink=0.65, pad=0.025, ticks=levels[::2])
        cb.set_label(label)
        style.cbar_ends(cb, *ends)
        style.panel_label(ax, "abc"[j], x=-0.1, y=1.04, va="bottom")
        maps.append(ax); cbs.append(cb)
        bx = fig.add_subplot(gs[1, cols[j]])
        elevation_boxplot(bx, data, d, d.glacier, cmap, norm)
        bx.set_xlim(-vmax * 1.6, vmax * 1.6)
        bx.set_xlabel(label)
        bx.tick_params(left=False, labelleft=False, right=True, labelright=(j == 2))
        bx.spines["left"].set_visible(False)
        bx.spines["right"].set_visible(True)
        if j == 2:
            bx.yaxis.set_label_position("right")
            bx.set_ylabel("Elevation band (m)")
        style.panel_label(bx, "def"[j], x=-0.1, y=1.05)
    # shorten each colorbar so that its end captions stay within the height of the map
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    for ax, cb in zip(maps, cbs):
        p, c = ax.get_position(), cb.ax.get_position()
        ys = [inv.transform(t.get_window_extent(r))[:, 1] for t in cb.ax.texts]
        d_top = max(y[1] for y in ys) - c.y1
        d_bot = c.y0 - min(y[0] for y in ys)
        cb.ax.set_position([c.x0, p.y0 + d_bot, c.width, p.height - d_top - d_bot])
    # group headings with a line, and a vertical separator between the groups
    y_top = max(ax.get_position().y1 for ax in maps)
    y_line = y_top + 0.055
    for name, idx in groups:
        x0 = maps[idx[0]].get_position().x0
        x1 = cbs[idx[-1]].ax.get_position().x1 + 0.03
        fig.add_artist(_L([x0, x1], [y_line, y_line], transform=fig.transFigure, color="0.3", lw=0.6))
        fig.text((x0 + x1) / 2, y_line + 0.01, name, ha="center", va="bottom", fontsize=style.FONT_SIZE + 0.5)
    _, _, lefts, rights = gs.get_grid_positions(fig)
    x_sep = (lefts[2] + rights[2]) / 2 + 0.01
    fig.add_artist(_L([x_sep, x_sep], [0.02, y_line + 0.035], transform=fig.transFigure, color="0.6", lw=0.5))
    return fig


def _class_composition(cfg, mask, width="full"):
    comp = pd.read_csv(cfg["paths"]["products"] / "class_composition.csv")
    comp = comp[comp["mask"] == mask]
    bands = list(dict.fromkeys(comp["elevation_band_m"]))
    nb = len(bands)
    W = style.WIDTH[width]
    fig, axs = plt.subplots(1, nb, figsize=(W, 0.36 * W), sharey=True,
                            gridspec_kw=dict(wspace=0.08, left=0.065, right=0.995, top=0.86, bottom=0.28))
    labels = ["high degree, high clustering", "high degree, low clustering",
              "low degree, high clustering", "low degree, low clustering"]
    for ax, band in zip(np.atleast_1d(axs), bands):
        sub = comp[comp.elevation_band_m == band].set_index("experiment").loc[EXPS]
        bottom = np.zeros(len(EXPS))
        for k in range(4):
            v = sub[f"class_{k}_pct"].values
            ax.bar(np.arange(len(EXPS)), v, bottom=bottom, width=0.75, color=style.CLASS_COLORS[k], label=labels[k],
                   lw=0)
            for x, (val, b) in enumerate(zip(v, bottom)):
                if val >= (12 if nb > 5 else 9):
                    ax.text(x, b + val / 2, f"{val:.0f}", ha="center", va="center",
                            fontsize=style.FONT_SIZE - (2 if nb > 5 else 1.5),
                            color="w" if k in (0, 3) else "k")
            bottom += v
        lo, hi = band.split("-")
        ax.set_title(f"{lo}–{hi} m\n$N$ = {int(sub['n'].iloc[0])}", linespacing=1.3,
                     fontsize=style.FONT_SIZE - (0.5 if nb > 5 else 0))
        ax.set_xticks(np.arange(len(EXPS)), EXPS, rotation=60, ha="right", rotation_mode="anchor",
                      fontsize=style.FONT_SIZE - (1.5 if nb > 5 else 1))
        ax.set_ylim(0, 100)
        first = ax is np.atleast_1d(axs)[0]
        ax.spines["left"].set_visible(first)
        ax.tick_params(axis="x", length=0)
        ax.set_yticks(np.arange(0, 101, 20))
        ax.grid(axis="y", color="0.8", lw=0.5, zorder=0)
        ax.set_axisbelow(True)
        if not first:
            ax.tick_params(axis="y", length=0)
    np.atleast_1d(axs)[0].set_ylabel("Share of grid points (%)")
    h, lab = np.atleast_1d(axs)[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, bbox_to_anchor=(0.53, 0.0), handlelength=1.0)
    return fig


def fig07_class_composition_glacier(cfg, d):
    return _class_composition(cfg, "glacier")


def figA2_class_composition_icefree(cfg, d):
    return _class_composition(cfg, "icefree")


def figA1_clustering_maps(cfg, d):
    net = {e: xr.open_dataset(cfg["paths"]["products"] / f"hef_network_{e}.nc") for e in EXPS}
    fig, axs, caxs = map_grid(1, 5, top_pad=0.3, bottom_pad=0.05, left_pad=0.1, cbar_len=0.6)
    levels = np.arange(0.4, 0.91, 0.1)
    norm = BoundaryNorm(levels, style.CMAPS["mean"].N, extend="both")
    for ax, e in zip(axs[0], EXPS):
        im = d.show(ax, net[e]["clustering_mean"].values, cmap=style.CMAPS["mean"], norm=norm)
        d.clean(ax)
        if SHOW_CURRENT_REF:
            d.outline(ax, "Current", **REF_OUTLINE)
        # d.outline(ax, e, colors="k", linewidths=0.5)
        ax.set_title(e)
    cb = fig.colorbar(im, cax=caxs[0], ticks=levels)
    cb.set_label(r"$\overline{C}$")
    style.cbar_ends(cb, "strongly\nclustered", "weakly\nclustered")
    return fig


def _bc(cfg, d):
    """Mean BC*, hotspots per experiment, BC* change and reference range (as in 03_derive_products)."""
    from hefnet import products as pr
    an = cfg["analysis"]
    st = d.st
    valid = ~st["lake_mask"].values.astype(bool)
    m = {e: xr.open_dataset(cfg["paths"]["products"] / f"hef_network_{e}.nc")["bc_star_mean"].values for e in EXPS}
    hot = {e: pr.hotspots(m[e], valid, an["bc_hotspot_percentile"]) for e in EXPS}
    summ = pd.read_csv(cfg["paths"]["products"] / "bc_change_summary.csv").set_index("quantity")["value"]
    diff = m["No_Ice"] - m["Current"]
    ok = valid & np.isfinite(diff)
    outside = ok & ((diff < summ["reference_p2.5"]) | (diff > summ["reference_p97.5"]))
    return hot, np.where(outside, diff, np.nan), valid


def _termini(ax, cfg, d):
    from matplotlib.patches import Ellipse
    an = cfg["analysis"]
    dlat, dlon = np.diff(d.lat).mean(), np.diff(d.lon).mean()
    for (name, (r, c)), ls in zip(an["termini"].items(), ["--", ":"]):
        rad = an["terminus_radius"]
        ax.add_patch(Ellipse((d.lon[c], d.lat[r]), 2 * rad * dlon, 2 * rad * dlat, fill=False, ls=ls, lw=0.8,
                             ec="k", zorder=9))


def _hotspot_layer(ax, d, mask):
    rgba = np.zeros(mask.shape + (4,))
    rgba[mask] = mpl_colors.to_rgba(style.HOTSPOT_COLOR)
    d.show(ax, rgba, zorder=5)


def fig08_bc_change(cfg, d):
    hot, change, valid = _bc(cfg, d)
    W = style.WIDTH["full"]
    pw = 0.40 * W
    H = pw + 0.30 + 0.42
    fig = plt.figure(figsize=(W, H))
    axs = np.array([[fig.add_axes([x0, 0.42 / H, pw / W, pw / H]) for x0 in (0.03, 0.48)]])
    a, b = axs[0]
    d.base(a, "Current")
    _hotspot_layer(a, d, hot["Current"])
    d.outline(a, "Current")
    _termini(a, cfg, d)
    #d.station_markers(a, ["S245"])
    a.set_title("Current, hotspots")
    style.panel_label(a, "a", y=1.01)
    d.base(b, None)
    bounds = [-2, -1.5, -1, -0.5, 0.5, 1, 1.5, 2]
    cm_ = style.CMAPS["change"]
    cols = cm_(np.linspace(0.02, 0.98, 9))
    cols[4] = (1, 1, 1, 1)
    cmap = ListedColormap(cols[1:8])
    cmap.set_under(cols[0]); cmap.set_over(cols[-1])
    norm = BoundaryNorm(bounds, cmap.N)
    im = d.show(b, np.where(np.abs(change) >= 0.5, change, np.nan), cmap=cmap, norm=norm, zorder=5)
    d.outline(b, "Current")
    _termini(b, cfg, d)
    b.set_title("No_Ice − Current, change of mean $BC^{*}$")
    style.panel_label(b, "b", y=1.01)
    pos = b.get_position()
    cax = fig.add_axes([pos.x1 + 0.012, pos.y0 + 0.17 * pos.height, 0.015, 0.66 * pos.height])
    cb = fig.colorbar(im, cax=cax, ticks=bounds, extend="both")
    cb.set_label(r"$\Delta BC^{*}$")
    style.cbar_ends(cb, "stronger\nbridge", "weaker\nbridge")
    handles = [Patch(fc=style.HOTSPOT_COLOR, label=r"top 5 % $BC^{*}$"),
               Line2D([], [], c="k", lw=0.6, label="Glacier, Current"),
               Line2D([], [], c="k", ls="--", lw=0.8, label="Terminus Hintereisferner"),
               Line2D([], [], c="k", ls=":", lw=0.8, label="Terminus Kesselwandferner")]
               #Line2D([], [], ls="", marker="^", ms=4.5, mfc=style.STATION_COLORS["S245"], mec="w", label="S245")]
    fig.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(0.5, 0.0), columnspacing=1.0)
    return fig


def figA3_bc_hotspots(cfg, d):
    hot, _, _ = _bc(cfg, d)
    fig, axs, caxs = map_grid(1, 5, top_pad=0.3, bottom_pad=0.3, left_pad=0.1, cbar=False)
    for ax, e, letter in zip(axs[0], EXPS, "abcde"):
        d.base(ax, e)
        _hotspot_layer(ax, d, hot[e])
        d.outline(ax, "Current")
        if e != "Current":
            d.outline(ax, e, colors=style.OKABE["blue"], linewidths=0.5)
        _termini(ax, cfg, d)
        ax.set_title(e)
        style.panel_label(ax, letter, y=1.02)
    handles = [Patch(fc=style.HOTSPOT_COLOR, label=r"top 5 % $BC^{*}$"),
               Line2D([], [], c="k", lw=0.6, label="Glacier, Current"),
               Patch(fc=style.ICE_COLOR, ec=style.OKABE["blue"], lw=0.5, label="Glacier, experiment"),
               Line2D([], [], c="k", ls="--", lw=0.8, label="Terminus Hintereisferner"),
               Line2D([], [], c="k", ls=":", lw=0.8, label="Terminus Kesselwandferner")]
    fig.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(0.5, 0.0), columnspacing=1.0)
    return fig


def figA4_station_persistence(cfg, d):
    net = {e: xr.open_dataset(cfg["paths"]["products"] / f"hef_network_{e}.nc") for e in EXPS}
    fig, axs, _ = map_grid(4, 5, top_pad=0.2, bottom_pad=0.3, left_pad=0.3, cbar=False, hspace=0.06)
    levels = [0.3, 0.5, 0.7, 0.9, 1.1]
    cmap = ListedColormap(style.CMAPS["persistence"](np.linspace(0.25, 0.8, 4)))
    norm = BoundaryNorm(levels, cmap.N)
    for i, s_ in enumerate(d.stations):
        for j, e in enumerate(EXPS):
            ax = axs[i, j]
            d.base(ax, e)
            p = net[e]["edge_persistence"].sel(station=s_).values
            im = d.show(ax, np.where(p >= 0.4 - 1e-9, p, np.nan), cmap=cmap, norm=norm, zorder=5)
            d.outline(ax, e, colors="k", linewidths=0.4)
            d.station_markers(ax, [s_])
            if i == 0:
                ax.set_title(e)
            if j == 0:
                ax.text(-0.06, 0.5, s_, transform=ax.transAxes, rotation=90, ha="right", va="center")
    # horizontal colorbar under the panels, class values written inside the bins
    W, H = fig.get_size_inches()
    x0, x1 = axs[-1, 0].get_position().x0, axs[-1, -1].get_position().x1
    cw, ch = 0.3, 0.13 / H
    cax = fig.add_axes([(x0 + x1) / 2 - cw / 2 + 0.06, 0.07 / H, cw, ch])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_ticks([])
    cb.minorticks_off()
    cb.outline.set_linewidth(0.5)
    for k, v in enumerate([0.4, 0.6, 0.8, 1.0]):
        cax.text(v, 0.5, f"{v:.1f}", ha="center", va="center", fontsize=style.FONT_SIZE - 1,
                 color="w" if k >= 2 else "k", transform=cax.get_xaxis_transform())
    cax.text(-0.02, 0.5, "Edge persistence $P$", ha="right", va="center", transform=cax.transAxes)
    return fig


def fig09_footprints(cfg, d):
    P = cfg["paths"]["products"]
    net = {e: xr.open_dataset(P / f"hef_network_{e}.nc") for e in ["Current", "No_Ice"]}
    ind = pd.read_csv(P / "indicators.csv").set_index("experiment").loc[EXPS]
    rob = P / "robustness"
    nf = pd.read_csv(rob / "null_footprints_all.csv")
    nq = nf[nf.indicator.str.startswith("footprint")].groupby(["experiment", "indicator"]).value.quantile([.025, .975]).unstack()
    ch = pd.read_csv(rob / "bootstrap_changes.csv").set_index(["from", "to", "indicator"])["robust"]
    W = style.WIDTH["full"]
    fig = plt.figure(figsize=(W, 0.67 * W))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.1], hspace=0.36, wspace=0.06,
                          left=0.07, right=0.995, top=0.95, bottom=0.07)
    maps = []
    cmap = ListedColormap([style.FOOTPRINT_COLORS[k] for k in ("lost", "retained", "gained")])
    for j, s_ in enumerate(d.stations):
        ax = fig.add_subplot(gs[0, j])
        maps.append(ax)
        cur = net["Current"]["footprint"].sel(station=s_).values.astype(bool)
        fin = net["No_Ice"]["footprint"].sel(station=s_).values.astype(bool)
        cls = np.full(cur.shape, np.nan)
        cls[cur & ~fin], cls[cur & fin], cls[~cur & fin] = 0, 1, 2
        d.base(ax, None)
        d.show(ax, cls, cmap=cmap, vmin=-0.5, vmax=2.5, zorder=5)
        d.outline(ax, "Current", linewidths=0.4)
        d.station_markers(ax, [s_], size=5)
        ax.set_title(f"{s_}, {d.station_elev[s_]:.0f} m", color=style.STATION_COLORS[s_] if s_ != "S245" else "0.35")
        style.panel_label(ax, "abcd"[j], y=1.02)
        if j == 0:
            d.scale_bar(ax, 2, loc=(0.06, 0.05))
    gsb = gs[1, :].subgridspec(1, 2, width_ratios=[2.6, 1], wspace=0.22)
    ax = fig.add_subplot(gsb[0])
    ax2 = ax.twinx()
    x = np.arange(len(EXPS))
    area = ind["glacier_area_km2"].values
    ax2.bar(x, area, width=0.55, color=style.ICE_COLOR, ec="#8aaed1", lw=0.5, zorder=0)
    ax2.set_ylabel("Glacier area (km$^2$)", color="#5a7fa8")
    ax2.tick_params(axis="y", colors="#5a7fa8")
    ax2.spines["right"].set_visible(True)
    ax2.set_ylim(0, 60)
    ax.set_zorder(ax2.get_zorder() + 1)
    ax.patch.set_visible(False)
    for s_ in d.stations:
        y = ind[f"footprint_{s_}_km2"].values
        icef = ind[f"ice_fraction_{s_}"].values
        col = style.STATION_COLORS[s_]
        for i in range(len(EXPS) - 1):
            robust = ch.get((EXPS[i], EXPS[i + 1], f"footprint_{s_}_km2"), False)
            ax.plot(x[i:i + 2], y[i:i + 2], color=col, lw=1.2, ls="-" if robust else (0, (2.5, 1.5)))
        for i, e in enumerate(EXPS):
            lo, hi = nq.loc[(e, f"footprint_{s_}_km2")]
            inside = lo <= y[i] <= hi
            ax.plot(x[i], y[i], "s" if inside else "o", ms=4.5, mec=col, mew=1.0,
                    mfc=col if icef[i] > 0 else "w", zorder=5)
    ax.set_xticks(x, EXPS)
    ax.set_xlim(-0.5, len(EXPS) - 0.5)
    ax.set_ylim(0, 30)
    ax.set_ylabel("Footprint area (km$^2$)")
    ax.grid(axis="y")
    style.panel_label(ax, "e", y=1.02)
    lax = fig.add_subplot(gsb[1]); lax.axis("off")
    # legend of the footprint maps (a-d): one row directly under the maps
    h1 = [Patch(fc=style.FOOTPRINT_COLORS[k], label=f"Footprint {k}") for k in ("lost", "retained", "gained")] + \
         [Line2D([], [], c="k", lw=0.6, label="Glacier outline, Current")]
    for m in maps:
        m.apply_aspect()
    x0, x1 = maps[0].get_position().x0, maps[-1].get_position().x1
    y0 = min(m.get_position().y0 for m in maps)
    fig.legend(handles=h1, loc="upper center", bbox_to_anchor=((x0 + x1) / 2, y0 - 0.012), ncol=4,
               borderaxespad=0, handlelength=1.4, columnspacing=1.5)
    h2 = [Line2D([], [], color=style.STATION_COLORS[s_], lw=1.2, label=s_) for s_ in d.stations]
    h3 = [Line2D([], [], ls="", marker="o", ms=4.5, mfc="0.3", mec="0.3", label="Ice-covered"),
          Line2D([], [], ls="", marker="o", ms=4.5, mfc="w", mec="0.3", label="Ice-free")]
    h4 = [Line2D([], [], ls="", marker="s", ms=4.5, mfc="0.65", mec="0.3", label="Within null-model range"),
          Line2D([], [], color="0.3", lw=1.2, label="Robust change"),
          Line2D([], [], color="0.3", lw=1.2, ls=(0, (2.5, 1.5)), label="Within noise level")]
    kw = dict(alignment="left", borderaxespad=0, handlelength=1.4, labelspacing=0.3, columnspacing=1.0,
              loc="upper left")
    # legends of panel e, stacked from the top of its y axis downwards
    y, gap = 1.0, 0.06
    r = fig.canvas.get_renderer()
    for handles, title, ncol in [(h2, "Station", 2), (h3, "Station surface", 2), (h4, "Robustness", 1)]:
        leg = lax.legend(handles=handles, title=title, bbox_to_anchor=(0.0, y), ncol=ncol, **kw)
        lax.add_artist(leg)
        bb = leg.get_window_extent(r).transformed(lax.transAxes.inverted())
        y = bb.y0 - gap
    return fig


def figB1_robustness(cfg, d):
    import matplotlib.ticker as mt
    P = cfg["paths"]["products"]
    rob = P / "robustness"
    params = pd.read_csv(rob / "null_params.csv")
    bands = pd.read_csv(rob / "null_degree_bands.csv")
    bsum = pd.read_csv(rob / "bootstrap_summary.csv").set_index(["experiment", "indicator"])
    nf = pd.read_csv(rob / "null_footprints_all.csv")
    nq = nf[nf.indicator.str.startswith("footprint")].groupby(["experiment", "indicator"]).value.quantile([.025, .975]).unstack()
    ch = pd.read_csv(rob / "bootstrap_changes.csv").set_index(["from", "to", "indicator"])["robust"]
    ind = pd.read_csv(P / "indicators.csv").set_index("experiment")
    wcol = [style.OKABE[k] for k in ("blue", "orange", "green", "purple", "black")]
    NULLC = "0.82"
    W = style.WIDTH["full"]
    fig = plt.figure(figsize=(W, 0.78 * W))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.1, 1], hspace=0.62, left=0.075, right=0.975, top=0.95, bottom=0.2)
    top = outer[0].subgridspec(1, 2, wspace=0.38)
    bot = outer[1].subgridspec(1, 4, wspace=0.1)
    axa, axb = fig.add_subplot(top[0]), fig.add_subplot(top[1])
    axs = [fig.add_subplot(bot[0])]
    axs += [fig.add_subplot(bot[i], sharey=axs[0]) for i in (1, 2, 3)]

    dist = np.linspace(0, 20, 300)
    ends = {}
    for w in range(1, 6):
        for e in EXPS:
            r = params[(params.experiment == e) & (params.window == w)].iloc[0]
            axa.plot(dist, np.exp(-((dist * 1000) / r.L_m) ** r.p), color=wcol[w - 1], lw=0.7, alpha=0.85)
        sel = params[params.window == w]
        ends[w] = np.median(np.exp(-(20000 / sel.L_m) ** sel.p))
    last = -1
    for w in sorted(ends, key=ends.get):
        y = max(ends[w], last + 0.08)
        last = y
        axa.text(20.4, y, f"W{w}", color=wcol[w - 1], va="center", clip_on=False)
    axa.set_xlim(0, 20); axa.set_ylim(0, 1.02); axa.set_xticks([0, 5, 10, 15, 20])
    axa.set_xlabel("Distance (km)"); axa.set_ylabel("Fitted correlation")
    axa.set_title("Distance dependence of the correlations", loc="left")
    style.panel_label(axa, "a", x=-0.17, y=1.0)

    bl = ["2500-2750", "2750-3000", "3000-3250", "3250-3500"]
    xb = np.arange(len(bl))
    get = lambda e, b, col: bands[(bands.experiment == e) & (bands.band == b)][col].iloc[0]
    nullmat = np.array([[get(e, b, "null_median_degree") for b in bl] for e in EXPS])
    axb.fill_between(xb, nullmat.min(0), nullmat.max(0), color=NULLC, lw=0, zorder=0)
    axb.plot(xb, np.median(nullmat, 0), color="0.5", lw=0.8, ls="--", zorder=1)
    for e in EXPS:
        axb.plot(xb, [get(e, b, "obs_median_degree") for b in bl], "-o", color=style.EXP_COLORS[e], ms=3,
                 lw=1.0, label=e, zorder=3)
    h, lab = axb.get_legend_handles_labels()
    h.append((Patch(color=NULLC, lw=0), Line2D([], [], color="0.5", ls="--", lw=0.8)))
    lab.append("Null model")
    axb.legend(h, lab, loc="upper left", ncol=3, handlelength=1.6, borderaxespad=0.1, columnspacing=1.0)
    axb.set_xticks(xb, [f"{b.replace('-', '–')}\n($n$ = {int(get('Current', b, 'n'))})" for b in bl])
    axb.set_xlabel("Elevation band (m)"); axb.set_ylabel("Median node degree")
    axb.set_ylim(0, 1200); axb.set_yticks(np.arange(0, 1001, 200)); axb.set_xlim(-0.4, len(bl) - 0.6)
    axb.set_title("Node degree of the glacier area and null model", loc="left")
    style.panel_label(axb, "b", x=-0.2, y=1.0)

    desc = {"S245": "terminus", "S267": "lower tongue", "S285": "mid-glacier", "S316": "upper glacier"}
    x = np.arange(len(EXPS))
    for k, (ax, s_) in enumerate(zip(axs, d.stations)):
        key = f"footprint_{s_}_km2"
        for i, e in enumerate(EXPS):
            lo, hi = nq.loc[(e, key)]
            ax.add_patch(plt.Rectangle((i - 0.32, lo), 0.64, hi - lo, color=NULLC, lw=0, zorder=0))
        o = np.array([bsum.loc[(e, key), "original"] for e in EXPS])
        for i in range(len(EXPS) - 1):
            robust = ch.get((EXPS[i], EXPS[i + 1], key), False)
            ax.plot(x[i:i + 2], o[i:i + 2], color="0.15" if robust else "0.55", lw=1.1 if robust else 0.8,
                    ls="-" if robust else (0, (2.5, 2)), zorder=1)
        for i, e in enumerate(EXPS):
            lo, hi = nq.loc[(e, key)]
            q = bsum.loc[(e, key)]
            ax.errorbar(i, o[i], yerr=[[o[i] - q.q025], [q.q975 - o[i]]], fmt="s" if lo <= o[i] <= hi else "o",
                        ms=3.8, color="k", mfc="k" if ind.loc[e, f"ice_fraction_{s_}"] > 0 else "w", mew=0.8,
                        elinewidth=0.8, capsize=0, zorder=3)
        ax.set_yscale("log"); ax.set_ylim(0.2, 40)
        ax.yaxis.set_major_locator(mt.FixedLocator([0.3, 1, 3, 10, 30]))
        ax.yaxis.set_major_formatter(mt.FixedFormatter(["0.3", "1", "3", "10", "30"]))
        ax.yaxis.set_minor_locator(mt.NullLocator())
        ax.set_xticks(x, EXPS, rotation=50, ha="right", rotation_mode="anchor")
        ax.set_xlim(-0.5, len(EXPS) - 0.5)
        ax.set_title(f"{s_} ({desc[s_]})", loc="left", x=0.0 if k == 0 else 0.07)
        if k == 0:
            ax.set_ylabel("Footprint area (km$^2$)")
        else:
            ax.tick_params(labelleft=False)
        style.panel_label(ax, "cdef"[k], x=-0.3 if k == 0 else -0.1, y=1.0)
    handles = [Line2D([], [], marker="o", color="k", ls="none", ms=3.8, label="Station ice-covered"),
               Line2D([], [], marker="o", color="k", mfc="w", ls="none", ms=3.8, label="Station ice-free"),
               Line2D([], [], marker="s", color="k", mfc="0.6", ls="none", ms=3.8, label="Within null-model range"),
               Line2D([], [], color="k", marker="|", ms=8, mew=0.8, ls="none", label="Bootstrap 95 % range"),
               Patch(color=NULLC, label="Null-model 95 % range"),
               Line2D([], [], ls="none", label=" "),
               Line2D([], [], color="0.15", lw=1.1, label="Robust change"),
               Line2D([], [], color="0.55", lw=0.8, ls=(0, (2.5, 2)), label="Change within noise level")]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.53, 0.0), handlelength=2.0)
    return fig


FIGURES = {
    "f02_glacier_extents": fig02_glacier_extents,
    "f03_window_timeseries": fig03_window_timeseries,
    "f04_network_measures": fig04_network_measures,
    "f05_degree_maps": fig05_degree_maps,
    "f06_change_maps": fig06_change_maps,
    "f07_class_composition_glacier": fig07_class_composition_glacier,
    "f08_bc_change": fig08_bc_change,
    "f09_footprints": fig09_footprints,
    "fA1_clustering_maps": figA1_clustering_maps,
    "fA2_class_composition_icefree": figA2_class_composition_icefree,
    "fA3_bc_hotspots": figA3_bc_hotspots,
    "fA4_station_persistence": figA4_station_persistence,
    "fB1_robustness": figB1_robustness,
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--figures", nargs="+", help="figure keys or prefixes, e.g. f02 f05 (default: all)")
    ap.add_argument("--outdir", help="output folder (default: figures/ from config.yaml)")
    args = ap.parse_args()
    cfg = load_config()
    font = style.setup()
    print(f"font: {font}")
    d = Domain(cfg)
    outdir = Path(args.outdir) if args.outdir else cfg["paths"]["figures"]
    report = []
    for name, func in FIGURES.items():
        if args.figures and not any(name.startswith(k) for k in args.figures):
            continue
        out = style.save(func(cfg, d), outdir, name)
        report.append({"figure": out.name, **style.check_pdf(out)})
    rep = pd.DataFrame(report)
    print(rep.to_string(index=False))
    family = font.replace(" ", "")
    other = rep.fonts.apply(lambda f: any(not x.startswith(family) for x in f.split(", ")))
    problems = rep[rep.type3_fonts | ~rep.truetype_embedded | (rep.size_mb > 2) | (rep.width_cm < 8) | other]
    print(f"all figures OK (only {font}, embedded as TrueType, < 2 MB, width >= 8 cm)" if problems.empty
          else f"CHECK: {list(problems.figure)}")


if __name__ == "__main__":
    main()
