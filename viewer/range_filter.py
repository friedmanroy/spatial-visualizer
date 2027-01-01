"""A range filter: a double-ended slider with the values' histogram above it (on the same axis,
the kept range in color) - the Preprocessing filters' (genes: cells detected in, total counts;
cells: genes detected, total counts, % of counts from mitochondrial / ribosomal / hemoglobin
genes) and Xenium transcripts' depth. Counts are on a log scale (the slider runs over
log10(value + 1)); percentages and depths on a linear one (`log=False`, with their `unit`)."""
from __future__ import annotations

import base64

import numpy as np
import panel as pn
from bokeh.models import CustomJSTickFormatter

from .histogram import AXIS_INSET_PX, WIDTH_PX
from .tooltips import with_tooltip

_HEIGHT_PX = 54
_N_BINS = 48
#: the kept range's bars; the rest are gray
_KEPT_COLOR = "#3b7dd8"
_LEFT_OUT_COLOR = "#9e9e9e"
#: the slider shows log10(value + 1) as the value itself
_FORMAT = CustomJSTickFormatter(code="""
const v = Math.pow(10, tick) - 1;
return v < 10 ? v.toFixed(1).replace(/\\.0$/, '') : Math.round(v).toLocaleString();
""")


def _linear_format(unit: str) -> CustomJSTickFormatter:
    """A linear slider's values, with their unit ('%', ' µm')."""
    return CustomJSTickFormatter(code=f"return tick.toFixed(1).replace(/\\.0$/, '') + {unit!r};")


def to_log(values) -> np.ndarray:
    return np.log10(np.maximum(np.asarray(values, dtype=float), 0) + 1)


class LogRangeFilter:
    """`on_change()` is called when the slider is let go (or set_values changes what's kept)."""

    def __init__(self, name: str, description: str, on_change=None, log: bool = True, unit: str = "%",
                 from_zero: bool = True):
        """`log`: values are counts, on a log scale; else on a linear one, in `unit` ('%',
        ' µm'), starting at 0 if `from_zero`, else at the lowest value."""
        self.on_change = on_change or (lambda: None)
        self.is_log = log
        self.unit = unit
        self.from_zero = from_zero or log
        self.slider = pn.widgets.RangeSlider(
            name=name, start=0.0, end=1.0, value=(0.0, 1.0), step=0.01,
            format=_FORMAT if log else _linear_format(unit),
            sizing_mode="stretch_width", margin=(0, 10, 6, 10),
        )
        row, _ = with_tooltip(self.slider, description, sizing_mode="stretch_width", icon_top=4)
        self.histogram = pn.pane.HTML("", sizing_mode="stretch_width", margin=(4, 34, 0, 10))
        self.layout = pn.Column(self.histogram, row, sizing_mode="stretch_width", margin=0)
        self._log: np.ndarray | None = None  # each gene's / cell's value on the slider's scale
        self.slider.param.watch(lambda e: self._draw(), "value")
        self.slider.param.watch(lambda e: self.on_change(), "value_throttled")

    # -- the values -------------------------------------------------------------------------

    def set_values(self, values: np.ndarray):
        """The genes' / cells' values to filter. The range chosen is kept (clamped to the new
        values'), except a bound at the slider's end, which follows the new end."""
        log = to_log(values) if self.is_log else np.nan_to_num(np.asarray(values, dtype=float))
        first = self._log is None
        old_start, old_end = self.slider.start, self.slider.end
        lo, hi = self.slider.value
        start = 0.0 if self.from_zero or not len(log) else float(log.min())
        end = max(float(log.max(initial=0.0)), start + 0.01)
        self._log = log
        lo = start if first or lo <= old_start + 1e-9 else min(max(lo, start), end)
        hi = end if first or hi >= old_end - 1e-9 else min(max(hi, lo), end)
        self.slider.param.update(start=start, end=end, step=(end - start) / 1000, value=(lo, hi))
        self._draw()

    def reset(self):
        """Keeps everything (the slider over its whole range)."""
        self.slider.value = (self.slider.start, self.slider.end)

    def bounds(self) -> tuple[float | None, float | None]:
        """(lowest, highest) value kept, on the slider's scale - None for a bound at the slider's end (no limit)."""
        lo, hi = self.slider.value
        return (None if lo <= self.slider.start + 1e-9 else lo,
                None if hi >= self.slider.end - 1e-9 else hi)

    def keep(self, log: np.ndarray | None = None) -> np.ndarray:
        """Mask of the values (on the slider's scale; default: set_values') within the range."""
        log = self._log if log is None else log
        if log is None:
            return np.zeros(0, dtype=bool)
        lo, hi = self.bounds()
        keep = np.ones(len(log), dtype=bool)
        if lo is not None:
            keep &= log >= lo - 1e-9
        if hi is not None:
            keep &= log <= hi + 1e-9
        return keep

    def describe(self) -> str:
        """The range kept, in the values' own units ("" if everything is)."""
        lo, hi = self.bounds()
        if self.is_log:
            fmt = lambda v: f"{10 ** v - 1:,.0f}" if 10 ** v - 1 >= 10 else f"{10 ** v - 1:.1f}".rstrip("0").rstrip(".")
        else:
            fmt = lambda v: f"{v:.1f}".rstrip("0").rstrip(".") + self.unit
        if lo is None and hi is None:
            return ""
        if hi is None:
            return f"at least {fmt(lo)}"
        if lo is None:
            return f"at most {fmt(hi)}"
        return f"{fmt(lo)} to {fmt(hi)}"

    # -- the histogram ----------------------------------------------------------------------

    def _draw(self):
        if self._log is None or not len(self._log):
            self.histogram.object = ""
            return
        start, end = self.slider.start, self.slider.end
        edges = np.linspace(start, end, _N_BINS + 1)
        counts = np.histogram(np.clip(self._log, start, end), bins=edges)[0]
        lo, hi = self.slider.value
        w, h = WIDTH_PX, _HEIGHT_PX
        x0, x1, y_top, y_axis = AXIS_INSET_PX, w - AXIS_INSET_PX, 2.0, h - 2.0
        top = float(np.log1p(counts.max())) or 1.0  # log heights, so the tails show
        sx = lambda v: x0 + (v - start) / max(end - start, 1e-9) * (x1 - x0)
        paths = {_KEPT_COLOR: [], _LEFT_OUT_COLOR: []}
        for i in np.flatnonzero(counts):
            mid = (edges[i] + edges[i + 1]) / 2
            color = _KEPT_COLOR if lo - 1e-9 <= mid <= hi + 1e-9 else _LEFT_OUT_COLOR
            bar = max(np.log1p(counts[i]) / top * (y_axis - y_top), 1.0)
            left, right = sx(edges[i]), sx(edges[i + 1]) - 0.6
            paths[color].append(f"M{left:.2f} {y_axis:.2f}V{y_axis - bar:.2f}H{right:.2f}V{y_axis:.2f}Z")
        parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">']
        for color, path in paths.items():
            if path:
                parts.append(f'<path d="{"".join(path)}" fill="{color}"/>')
        parts.append("</svg>")
        b64 = base64.b64encode("".join(parts).encode()).decode()
        self.histogram.object = (f'<img src="data:image/svg+xml;base64,{b64}" '
                                 f'style="width:100%;height:auto;display:block" />')
