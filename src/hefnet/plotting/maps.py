"""Map layers shared by all map figures: hillshade, ice, glacier outlines, stations, scale bar."""
import numpy as np
import xarray as xr
from matplotlib.colors import LightSource, ListedColormap

from . import style


class Domain:
    """Static fields of the model domain (from data/products/hef_static.nc)."""

    def __init__(self, cfg):
        st = xr.open_dataset(cfg["paths"]["products"] / "hef_static.nc").load()
        self.st = st
        self.lat, self.lon = st["lat"].values, st["lon"].values
        self.elev = st["elevation"].values.astype(float)
        self.ice = {e: st["ice_fraction"].sel(experiment=e).values for e in st["experiment"].values}
        self.glacier = st["glacier_mask"].values.astype(bool)
        self.stations = list(st["station"].values)
        self.station_rc = dict(zip(self.stations, zip(st["station_row"].values, st["station_col"].values)))
        self.station_lonlat = dict(zip(self.stations, zip(st["station_lon"].values, st["station_lat"].values)))
        self.station_elev = dict(zip(self.stations, st["station_elevation"].values))
        self.px_area = st.attrs["pixel_area_km2"]
        dlat, dlon = np.diff(self.lat).mean(), np.diff(self.lon).mean()
        self.extent = [self.lon[0] - dlon / 2, self.lon[-1] + dlon / 2, self.lat[0] - dlat / 2, self.lat[-1] + dlat / 2]
        self.aspect = 1 / np.cos(np.radians(self.lat.mean()))
        self.dx_m = 6371008.8 * np.radians(dlon) * np.cos(np.radians(self.lat.mean()))
        self.dy_m = 6371008.8 * np.radians(dlat)
        ls = LightSource(azdeg=315, altdeg=40)
        self.hillshade = ls.hillshade(self.elev, vert_exag=1.5, dx=self.dx_m, dy=self.dy_m)

    # ------------------------------------------------------------------ layers
    def show(self, ax, data, **kw):
        kw = {"origin": "lower", "extent": self.extent, "interpolation": "nearest", **kw}
        im = ax.imshow(data, **kw)
        ax.set_aspect(self.aspect)
        return im

    def base(self, ax, exp=None, hillshade=True, ice=True, alpha_elev=.6, alpha_shade=0.3, elev_range=(1500, 3700)):
        """Gray elevation (dark valleys, bright summits) with hillshade, and the ice of ``exp`` as a light tint."""
        if hillshade:
            self.show(ax, self.elev, cmap="gray", vmin=elev_range[0], vmax=elev_range[1], alpha=alpha_elev)
            self.show(ax, self.hillshade, cmap="gray", vmin=0, vmax=1, alpha=alpha_shade)
        if ice and exp is not None:
            frac = np.clip(self.ice[exp], 0, 1)
            rgba = np.zeros(frac.shape + (4,))
            rgba[..., :3] = np.array([int(style.ICE_COLOR[i:i + 2], 16) / 255 for i in (1, 3, 5)])
            rgba[..., 3] = 0.95 * frac
            self.show(ax, rgba)
        self.clean(ax)

    def outline(self, ax, exp="Current", threshold=0.5, **kw):
        """Glacier outline as the contour of the ice fraction (default 0.5)."""
        kw = {**(style.OUTLINE_CURRENT if exp == "Current" else style.OUTLINE_EXP), **kw}
        if np.nanmax(self.ice[exp]) <= threshold:
            return None
        return ax.contour(self.lon, self.lat, self.ice[exp], [threshold], **kw)

    def contours(self, ax, levels=(3000,), **kw):
        kw = {"colors": "0.3", "linewidths": 0.4, "linestyles": ":", **kw}
        return ax.contour(self.lon, self.lat, self.elev, list(levels), **kw)

    def station_markers(self, ax, names=None, size=4.5, color=None, labels=False, **kw):
        names = names or self.stations
        for n in names:
            lon, lat = self.station_lonlat[n]
            c = color or style.STATION_COLORS[n]
            ax.plot(lon, lat, "^", ms=size, mfc=c, mec="w", mew=0.5, zorder=10, **kw)
            if labels:
                ax.annotate(n, (lon, lat), xytext=(3, 2), textcoords="offset points", fontsize=style.FONT_SIZE - 1)

    def scale_bar(self, ax, km=2, loc=(0.06, 0.06), color="k"):
        """Horizontal scale bar of ``km`` kilometers in axes coordinates ``loc`` (lower left)."""
        dlon = km * 1000 / (6371008.8 * np.cos(np.radians(self.lat.mean()))) * 180 / np.pi
        x0 = self.extent[0] + loc[0] * (self.extent[1] - self.extent[0])
        y0 = self.extent[2] + loc[1] * (self.extent[3] - self.extent[2])
        ax.plot([x0, x0 + dlon], [y0, y0], color=color, lw=1.5, solid_capstyle="butt", zorder=11)
        ax.text(x0 + dlon / 2, y0 + 0.012 * (self.extent[3] - self.extent[2]), f"{km} km", ha="center",
                va="bottom", fontsize=style.FONT_SIZE - 1, color=color, zorder=11)

    def clean(self, ax):
        ax.set_xlim(self.extent[:2])
        ax.set_ylim(self.extent[2:])
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(True)
            s.set_linewidth(0.4)
            s.set_color("0.4")


def discrete(cmap, n):
    """``n`` discrete colors sampled from ``cmap``."""
    return ListedColormap(cmap(np.linspace(0, 1, n)))
