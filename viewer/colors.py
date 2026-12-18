"""Color palette assignment for arbitrary obs fields and gene/pathway RGB blending.

No obs/uns column names are hardcoded here beyond the scanpy convention of looking up
``adata.uns[f"{colname}_colors"]`` for a pre-existing categorical color scheme.
"""
from __future__ import annotations

import numpy as np
from bokeh.colors import named
from bokeh.palettes import Category20_20, Category20b_20, Turbo256

GRAY = "#BEBEBE"


# ---- packed colors: the plots get one uint32 per cell (0xRRGGBBAA), sent as a binary
# buffer instead of a list of hex strings ----

def pack_rgb(r: np.ndarray, g: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Opaque packed colors from 0-255 channel arrays, in BokehJS's uint32 layout."""
    abgr = np.empty((len(r), 4), dtype=np.uint8)  # little-endian bytes of 0xRRGGBBAA
    abgr[:, 0], abgr[:, 1], abgr[:, 2], abgr[:, 3] = 255, b, g, r
    return abgr.view("<u4").ravel()


def pack_color(color: str) -> np.uint32:
    """A hex (#rgb, #rrggbb, #rrggbbaa) or CSS-named color as one packed opaque color."""
    color = color.strip().lower()
    if color.startswith("#"):
        h = color[1:]
        if len(h) in (3, 4):
            h = "".join(c * 2 for c in h)
        rgb = [int(h[i:i + 2], 16) for i in (0, 2, 4)]
    else:
        c = getattr(named, color, None)
        rgb = [c.r, c.g, c.b] if c is not None else [190, 190, 190]
    return pack_rgb(*(np.array([v]) for v in rgb))[0]


GRAY_RGBA = pack_color(GRAY)


def _to_rgb_hex(color: str) -> str:
    """Strip an alpha channel from an 8-digit ``#rrggbbaa`` hex color.

    Panel's ColorPicker only accepts 6-digit RGB hex codes or named colors, but
    scanpy/matplotlib sometimes store ``*_colors`` with an alpha channel.
    """
    if isinstance(color, str) and color.startswith("#") and len(color) == 9:
        return color[:7]
    return color


def default_categorical_palette(n: int) -> list[str]:
    base = list(Category20_20) + list(Category20b_20)
    if n <= len(base):
        return base[:n]
    idxs = np.linspace(0, 255, n).astype(int)
    return [Turbo256[i] for i in idxs]


def existing_uns_scheme(adata, colname: str) -> dict[str, str] | None:
    """Look up a pre-existing scanpy-convention color scheme for a categorical column.

    Scanpy/squidpy store this as ``adata.uns[f"{colname}_colors"]``, a list of hex colors
    aligned positionally with ``adata.obs[colname].cat.categories``.
    """
    uns_key = f"{colname}_colors"
    if uns_key not in adata.uns:
        return None
    raw = list(adata.uns[uns_key])
    col = adata.obs[colname]
    if not hasattr(col, "cat"):
        return None
    cat_order = [str(c) for c in col.cat.categories]
    if len(raw) != len(cat_order):
        return None
    return {cat: _to_rgb_hex(color) for cat, color in zip(cat_order, raw)}


def assign_categorical_colors(adata, colname: str, categories: list[str]) -> dict[str, str]:
    scheme = existing_uns_scheme(adata, colname)
    palette = default_categorical_palette(len(categories))
    colors = {}
    for i, cat in enumerate(categories):
        if scheme is not None and cat in scheme:
            colors[cat] = scheme[cat]
        else:
            colors[cat] = palette[i % len(palette)]
    return colors


# ---- continuous fields: values along a palette -----------------------------------------

#: palettes offered for continuous fields: name shown -> matplotlib colormap. Diverging ones
#: are centered on 0 when their range is automatic.
PALETTES = {
    "Viridis": "viridis", "Magma": "magma", "Plasma": "plasma", "Inferno": "inferno",
    "Cividis": "cividis", "Turbo": "turbo", "Greys": "Greys", "Blues": "Blues", "Reds": "Reds",
    "Red-blue (diverging)": "RdBu_r", "Cool-warm (diverging)": "coolwarm",
}
DEFAULT_PALETTE = "Viridis"
DIVERGING = {"Red-blue (diverging)", "Cool-warm (diverging)"}
#: colors per palette
LUT_SIZE = 256
_luts: dict[tuple[str, bool], np.ndarray] = {}


def palette_lut(name: str, reverse: bool = False) -> np.ndarray:
    """(LUT_SIZE, 3) uint8 colors of palette `name` (PALETTES), low to high."""
    key = (name if name in PALETTES else DEFAULT_PALETTE, reverse)
    if key not in _luts:
        from matplotlib import colormaps
        rgb = colormaps[PALETTES[key[0]]](np.linspace(0, 1, LUT_SIZE))[:, :3]
        _luts[key] = np.round((rgb[::-1] if reverse else rgb) * 255).astype(np.uint8)
    return _luts[key]


def palette_hex(name: str, reverse: bool = False) -> list[str]:
    """palette_lut as "#rrggbb" strings (figures, the HTML export, the sidebar's color bar)."""
    return ["#%02x%02x%02x" % tuple(int(c) for c in rgb) for rgb in palette_lut(name, reverse)]


def continuous_range(values: np.ndarray, diverging: bool = False) -> tuple[float, float]:
    """The automatic color range of a continuous field: its finite values' 1st to 99th
    percentile (so a few extreme values don't wash the rest out) - symmetric around 0 for a
    diverging palette whose values have both signs."""
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if not finite.size:
        return 0.0, 1.0
    lo, hi = (float(v) for v in np.percentile(finite, [1, 99]))
    if hi <= lo:
        lo, hi = float(finite.min()), float(finite.max())
    if diverging and lo < 0 < hi:
        lo, hi = -max(-lo, hi), max(-lo, hi)
    return (lo, hi) if hi > lo else (lo, lo + 1.0)


def continuous_colors(values: np.ndarray, low: float, high: float, lut: np.ndarray,
                      shown: np.ndarray | None = None) -> np.ndarray:
    """Packed colors of `values` along `lut` (palette_lut) from `low` to `high` (clipped);
    missing values - and, given a boolean `shown`, those not shown - are gray."""
    values = np.asarray(values, dtype=float)
    out = np.full(len(values), GRAY_RGBA, dtype=np.uint32)
    ok = np.isfinite(values) if shown is None else np.isfinite(values) & shown
    if ok.any():
        t = np.clip((values[ok] - low) / max(high - low, 1e-12), 0, 1)
        rgb = lut[np.rint(t * (len(lut) - 1)).astype(int)]
        out[ok] = pack_rgb(rgb[:, 0], rgb[:, 1], rgb[:, 2])
    return out


def field_fill_colors(field_spec, active_labels: set[str], codes: np.ndarray | None = None) -> np.ndarray:
    """Vectorized per-cell packed color array for a categorical/binned FieldSpec.

    Rows whose category/bin is not in ``active_labels`` (or missing) are gray.
    ``codes`` overrides the spec's own per-cell codes (e.g. per-hex-bin codes).
    """
    categories = field_spec.categories
    lut = [pack_color(field_spec.colors.get(c, GRAY)) if c in active_labels else GRAY_RGBA
           for c in categories]
    lut.append(GRAY_RGBA)  # code == -1 (missing) maps here
    lut_arr = np.array(lut, dtype=np.uint32)
    codes = field_spec.codes if codes is None else codes
    idx = np.where(codes < 0, len(categories), codes)
    return lut_arr[idx]


# ---- RGB gene / pathway channel blending (ported from the TNBC viewer's approach) ----

CHANNEL_VECTORS = {
    "R": (np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 1.0])),  # red <-> cyan
    "G": (np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 1.0])),  # green <-> magenta
    "B": (np.array([0.0, 0.0, 1.0]), np.array([1.0, 1.0, 0.0])),  # blue <-> yellow
}


def _automatic_range(values: np.ndarray) -> tuple[float, float]:
    """(0, the 99th percentile of the values above 0); for values never above 0, from their
    1st percentile up to the 99th percentile of those above it."""
    above = values[values > 0]
    if above.size:
        return 0.0, float(np.percentile(above, 99))
    vmin = float(np.percentile(values, 1)) if values.size else 0.0
    above = values[values > vmin]
    return vmin, float(np.percentile(above, 99)) if above.size else vmin


def compute_rgb_colors(n: int, channels: dict[str, tuple[np.ndarray | None, bool]],
                       ranges: dict[str, tuple[float, float] | None] | None = None,
                       used: dict | None = None) -> np.ndarray:
    """Blend up to three channels ('R', 'G', 'B') of per-cell values into packed colors.

    ``channels`` maps a channel label to (values, bipolar). ``values`` is a length-n
    array or None (channel unused). Automatically, values are scaled linearly from 0 up to
    the 99th percentile of the values above 0 - so a gene expressed in under 1% of the cells
    still shows, and for pathway scores (``bipolar``) only cells scoring above their
    control genes are colored. Values that are never above 0 fall back to their own range.

    ``ranges`` (per label: (low, high), or None for the automatic range above) sets the
    values a channel's colors run between instead - e.g. a lower top for heavy-tailed
    values. For bipolar values a range across 0 gives the color above 0 (brightest at
    high) and the opposite color below (brightest at low); one entirely above 0 colors
    only what's above low, and one below 0 only what's below high. ``used``, if given, gets
    each drawn channel's (low, high).
    """
    rgb = np.zeros((n, 3))
    for label, (values, bipolar) in channels.items():
        if values is None:
            continue
        primary, complement = CHANNEL_VECTORS[label]
        values = np.nan_to_num(values.astype(float))
        chosen = (ranges or {}).get(label)
        if chosen is None:
            chosen = _automatic_range(values)
        if bipolar:
            low, high = chosen
            if used is not None:
                used[label] = (float(low), float(high))
            span = max(high - low, 1e-12)
            if low >= 0:  # only what's above low, in the channel's color
                pos, neg = np.clip((values - low) / span, 0, 1), 0.0 * values
            elif high <= 0:  # only what's below high, in the opposite color
                pos, neg = 0.0 * values, np.clip((high - values) / span, 0, 1)
            else:
                pos = np.clip(values / max(high, 1e-12), 0, 1)
                neg = np.clip(values / min(low, -1e-12), 0, 1)
            rgb += pos[:, None] * primary[None, :] + neg[:, None] * complement[None, :]
        else:
            vmin, vmax = chosen
            if used is not None:
                used[label] = (float(vmin), float(vmax))
            if vmax > vmin:
                t = np.clip((values - vmin) / (vmax - vmin), 0, 1)
            else:
                t = np.zeros_like(values)
            rgb += t[:, None] * primary[None, :]
    rgb = np.clip(rgb, 0, 1)
    rgb = (rgb * 255).astype(np.uint8)
    return pack_rgb(rgb[:, 0], rgb[:, 1], rgb[:, 2])
