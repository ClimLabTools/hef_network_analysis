"""One style for all figures: fonts, sizes, colors and panel labels.

Figures are drawn at their final printed width (Copernicus two-column layout), so that
LaTeX includes them without scaling and all text has the same size in every figure.
Colormaps are from the Scientific colour maps (Crameri et al., 2020; cmcrameri package),
categorical colors from Okabe and Ito (2008); both are readable with color-vision deficiency.
"""
import io
import warnings

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from cmcrameri import cm as cmc
from matplotlib.colors import ListedColormap

CM = 1 / 2.54
WIDTH = {"full": 16 * CM, "medium": 12 * CM, "single": 8.3 * CM}   # widths used in the manuscript

EXPERIMENTS = ["Current", "Exp2040", "Exp2050", "Exp2075", "No_Ice"]
# experiments: one sequential color each, dark (Current) to light (No_Ice)
EXP_COLORS = dict(zip(EXPERIMENTS, [cmc.lapaz(x) for x in (0.05, 0.25, 0.42, 0.58, 0.75)]))
# stations: ordered by elevation, light (terminus) to dark (upper glacier)
STATION_COLORS = {"S245": "#b79fcb", "S267": "#8e63a8", "S285": "#5e2a7e", "S316": "#2a0a40"}

# Okabe-Ito
OKABE = {"orange": "#E69F00", "skyblue": "#56B4E9", "green": "#009E73", "yellow": "#F0E442",
         "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7", "black": "#000000"}
FOOTPRINT_COLORS = {"lost": OKABE["vermillion"], "retained": OKABE["blue"], "gained": OKABE["green"]}
HOTSPOT_COLOR = OKABE["purple"]
# network classes: high degree in blues, low degree in oranges/reds (from vik)
CLASS_COLORS = [cmc.vik(x) for x in (0.05, 0.35, 0.65, 0.95)]

CMAPS = {
    "mean": cmc.roma,       # window means (degree, clustering)
    "std": cmc.bilbao_r,       # standard deviation over windows
    "change": cmc.vik_r,      # all differences (No_Ice minus Current): increase blue, decrease red
    "change_std": cmc.bam,    # change of the standard deviation (Fig. 6b, e): increase pink, decrease green
    "persistence": cmc.oslo_r,
    "elevation": cmc.grayC_r,           # map background: dark valleys, bright summits
    "topography": ListedColormap(cmc.oleron(np.linspace(0.5, 1.0, 256))),  # land part of oleron (Fig. 2)
}

ICE_COLOR = "#f2f8fd"
OUTLINE_CURRENT = dict(colors="k", linewidths=0.6)
OUTLINE_EXP = dict(colors="0.35", linewidths=0.5, linestyles="-")

FONT_SIZE = 7
PANEL_SIZE = 8


def _embeds_as_truetype(family):
    """True if regular, bold and italic of ``family`` are installed and embedded as separate TrueType faces.

    On macOS, Helvetica is a .ttc collection of which matplotlib can only use the regular face, so bold
    and italic text would silently fall back to the regular face; such a family is rejected.
    """
    import re
    try:
        path = font_manager.findfont(font_manager.FontProperties(family=family), fallback_to_default=False)
    except ValueError:
        return False
    if font_manager.FontProperties(fname=path).get_name() != family:
        return False
    with mpl.rc_context({"font.family": "sans-serif", "font.sans-serif": [family], "pdf.fonttype": 42}):
        fig = plt.figure(figsize=(1, 1))
        fig.text(0.1, 0.7, "Test 123")
        fig.text(0.1, 0.5, "Test 123", fontweight="bold")
        fig.text(0.1, 0.3, "Test 123", fontstyle="italic")
        buf = io.BytesIO()
        try:
            fig.savefig(buf, format="pdf")
        except Exception:
            return False
        finally:
            plt.close(fig)
    pdf = buf.getvalue()
    names = {n.decode().split("+")[-1] for n in re.findall(rb"/BaseFont\s*/([\w+-]+)", pdf)}
    key = family.replace(" ", "")
    return b"/FontFile2" in pdf and len({n for n in names if n.startswith(key)}) >= 3


def choose_font():
    """Helvetica if it embeds as TrueType, otherwise Arial, otherwise a metric-compatible substitute."""
    for family in ("Helvetica", "Arial", "Liberation Sans", "Nimbus Sans"):
        if _embeds_as_truetype(family):
            return family
    return "DejaVu Sans"


def setup(font=None):
    """Apply the figure style; returns the font family in use."""
    font = font or choose_font()
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": [font], "mathtext.fontset": "custom",
        "mathtext.rm": font, "mathtext.it": f"{font}:italic", "mathtext.bf": f"{font}:bold",
        "font.size": FONT_SIZE, "axes.titlesize": FONT_SIZE, "axes.labelsize": FONT_SIZE,
        "xtick.labelsize": FONT_SIZE - 0.5, "ytick.labelsize": FONT_SIZE - 0.5,
        "legend.fontsize": FONT_SIZE - 0.5, "legend.frameon": False, "legend.handlelength": 1.5,
        "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
        "lines.linewidth": 1.0, "patch.linewidth": 0.5, "grid.linewidth": 0.4, "grid.color": "0.85",
        "axes.spines.top": False, "axes.spines.right": False, "axes.titlepad": 3,
        "savefig.dpi": 300, "pdf.fonttype": 42, "ps.fonttype": 42, "image.interpolation": "nearest",
        "figure.dpi": 150,
    })
    return font


def panel_label(ax, letter, x=0.0, y=1.0, **kw):
    """Copernicus panel label "(a)", bold, at the top left outside the axes."""
    kw = {"fontsize": PANEL_SIZE, "fontweight": "bold", "ha": "left", "va": "bottom", **kw}
    return ax.text(x, y, f"({letter})", transform=ax.transAxes, **kw)


def cbar_ends(cb, top, bottom, extended=True):
    """Short descriptions of the colorbar ends, above (high values) and below (low values) the bar."""
    off = 6 if extended else 2
    kw = dict(xycoords="axes fraction", textcoords="offset points", ha="left", fontsize=FONT_SIZE - 2,
              fontstyle="italic", linespacing=1.1, annotation_clip=False)
    cb.ax.annotate(top, xy=(0, 1), xytext=(0, off), va="bottom", **kw)
    cb.ax.annotate(bottom, xy=(0, 0), xytext=(0, -off), va="top", **kw)


def save(fig, out, name):
    """Save as vector PDF (out/pdf, for the manuscript) and PNG (out/png, for quick viewing)."""
    for sub in ("pdf", "png"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "pdf" / f"{name}.pdf")
    fig.savefig(out / "png" / f"{name}.png", dpi=200)
    plt.close(fig)
    return out / "pdf" / f"{name}.pdf"


def check_pdf(path):
    """Width, file size and fonts of a figure PDF (Copernicus: fonts embedded, < 2 MB, width >= 8 cm)."""
    import re
    raw = path.read_bytes()
    box = [float(v) for v in re.search(rb"/MediaBox\s*\[\s*([\d.\s-]+)\]", raw).group(1).split()]
    fonts = sorted({f.decode().split("+")[-1] for f in re.findall(rb"/BaseFont\s*/([\w+-]+)", raw)})
    return {"width_cm": round((box[2] - box[0]) / 72 * 2.54, 1), "height_cm": round((box[3] - box[1]) / 72 * 2.54, 1),
            "size_mb": round(len(raw) / 1e6, 2), "fonts": ", ".join(fonts),
            "truetype_embedded": b"/FontFile2" in raw, "type3_fonts": b"/Type3" in raw}
