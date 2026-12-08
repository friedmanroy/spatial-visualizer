"""The Spatial tab's Xenium layers, for data read from a Xenium output folder (xenium.py):
the morphology image, the cell / nucleus outlines and the transcripts - each drawn for the
view (plus a margin around it, so small pans need nothing new) once it has settled.

- The image: a whole-slide copy from a coarse pyramid level is always under the cells; zoomed
  in, the finest level the screen can show is read for the view and drawn over it.
- Outlines: drawn while at most outline_max() cells are in view (one line, broken between
  polygons, so tens of thousands of them stay quick).
- Transcripts: those of the genes in the Gene view's channels, in the channel's color, or all
  of them in black - drawn while at most the view budget of them are in view.

Nothing is drawn with all samples side by side, or for a sample moved on the Align image tab
(the layers are in the run's own microns).
"""
from __future__ import annotations

import html

import numpy as np
import panel as pn
from bokeh.models import ColumnDataSource

from . import alignment, background
from .color_controls import HINT_STYLE
from .colors import pack_color
from .state import ALL_SAMPLES

#: outline choices
OUTLINES_CELLS, OUTLINES_BOTH, OUTLINES_NUCLEI, OUTLINES_NONE = "Cells", "Cells and nuclei", "Nuclei", "None"
#: transcript choices
TX_CHANNELS, TX_ALL, TX_NONE = "Of the genes in the Gene channels", "All genes", "None"
#: the Gene view's channels' transcript colors (as the channels' own)
_CHANNEL_DOT_COLORS = {"R": "#ff2a2a", "G": "#22dd22", "B": "#3377ff"}
#: each stain's color when several are shown together (one alone is shown in gray)
_STAIN_COLORS = [(0.25, 0.45, 1.0), (0.2, 1.0, 0.25), (1.0, 0.25, 0.25), (1.0, 0.85, 0.1),
                 (1.0, 0.3, 1.0), (0.2, 1.0, 1.0)]
#: the whole-slide copy's longest side (px)
_OVERVIEW_SIDE = 4000
#: the zoomed-in image's longest side at most (px); a coarser level is read past it
_DETAIL_MAX_SIDE = 4096
#: image px read per screen px across the view (a little over 1 for sharp edges on HiDPI screens)
_IMAGE_OVERSAMPLE = 1.5
#: what's read for the layers: the view plus this fraction of its size on each side
_MARGIN = 0.25
#: outlines are drawn for cells within this many microns of the view (a cell's centroid can
#: be outside it while its outline reaches in)
_CELL_REACH = 30.0


class XeniumLayers:
    def __init__(self, fig, dataset, run, get_sample, get_box, view_budget, channel_genes, on_note):
        """`channel_genes()`: [(channel label, gene name)] of the Gene view's channels (empty
        outside it); `on_note()`: called when note() changed after a background step."""
        self.fig, self.dataset, self.run = fig, dataset, run
        self.get_sample, self.get_box = get_sample, get_box
        self.view_budget, self.channel_genes, self.on_note = view_budget, channel_genes, on_note
        empty_img = {"image": [], "x": [], "y": [], "dw": [], "dh": []}
        self.lo_src = ColumnDataSource(data=dict(empty_img))
        self.hi_src = ColumnDataSource(data=dict(empty_img))
        fig.image_rgba(image="image", x="x", y="y", dw="dw", dh="dh", source=self.lo_src, level="image")
        fig.image_rgba(image="image", x="x", y="y", dw="dw", dh="dh", source=self.hi_src, level="image")
        self.cell_src = ColumnDataSource(data=_empty_line())
        self.nuc_src = ColumnDataSource(data=_empty_line())
        self.cell_lines = fig.line("x", "y", source=self.cell_src, line_color="#222222", line_width=1,
                                   line_alpha=0.9)
        self.nuc_lines = fig.line("x", "y", source=self.nuc_src, line_color="#222222", line_width=1,
                                  line_alpha=0.7, line_dash="dotted")
        self.tx_src = ColumnDataSource(data={"x": np.zeros(0, np.float32), "y": np.zeros(0, np.float32), "c": np.zeros(0, np.uint32)})
        self.tx_dots = fig.scatter("x", "y", source=self.tx_src, size=3, fill_color="c", line_color="#000000",
                                   line_width=0.3, marker="circle")

        channels = run.channels()
        self.channels = {c.name: c for c in channels}
        self.image_select = pn.widgets.MultiChoice(
            name="Morphology image" if channels else "Morphology image (none found)",
            options=list(self.channels), value=[], disabled=not channels, sizing_mode="stretch_width",
            description="Xenium's morphology stains, shown under the cells - lower the cell opacity to see "
                        "them. Several are blended, each in its own color; zooming in reads a sharper level "
                        "of the image for the view.",
        )
        self.brightness = pn.widgets.FloatSlider(name="Image brightness", start=0.25, end=4.0, step=0.05,
                                                 value=1.0, sizing_mode="stretch_width", visible=False)
        has_cells = run.has("cell_boundaries.parquet")
        has_nuclei = run.has("nucleus_boundaries.parquet")
        outline_options = ([OUTLINES_CELLS] if has_cells else []) + (
            [OUTLINES_BOTH] if has_cells and has_nuclei else []) + (
            [OUTLINES_NUCLEI] if has_nuclei else []) + [OUTLINES_NONE]
        self.outline_mode = pn.widgets.Select(
            name="Segmentation outlines (when zoomed in)", options=outline_options, value=outline_options[0],
            sizing_mode="stretch_width",
            description="Xenium's cell (solid) and nucleus (dotted) boundaries, drawn once few enough "
                        "cells are in view.",
        )
        self.outline_color = pn.widgets.ColorPicker(name="Outline color", value="#222222", width=110)
        has_tx = run.has("transcripts.parquet")
        self.tx_mode = pn.widgets.Select(
            name="Transcripts (when zoomed in)", options=[TX_CHANNELS, TX_ALL, TX_NONE] if has_tx else [TX_NONE],
            value=TX_CHANNELS if has_tx else TX_NONE, sizing_mode="stretch_width",
            description="Each transcript (quality score 20 or more) as a dot where it was read: those of the "
                        "genes colored in the Gene view, in their channel's color, or all of them in black. "
                        "Drawn once at most 'Objects in view at most' of them are in view.",
        )
        self.tx_size = pn.widgets.IntSlider(name="Transcript dot size (px)", start=1, end=10, value=3,
                                            sizing_mode="stretch_width")
        self.hint = pn.pane.HTML("", styles=HINT_STYLE, sizing_mode="stretch_width", margin=(0, 5, 4, 5))
        info = run.folder.rstrip("/").split("/")[-1]
        self.layout = pn.Column(
            pn.pane.HTML(f"<b>Xenium</b> <span style='color:#777'>({html.escape(info)})</span>",
                         margin=(10, 5, 0, 5), sizing_mode="stretch_width"),
            self.image_select, self.brightness,
            pn.Row(self.outline_mode, self.outline_color, sizing_mode="stretch_width", margin=0),
            self.tx_mode, self.tx_size, self.hint,
            sizing_mode="stretch_width", margin=0,
        )

        self._notes = {"image": "", "outlines": "", "transcripts": ""}
        self._covered = {"outlines": None, "transcripts": None, "image": None}  # (key, box) drawn
        self._tokens = {"transcripts": 0, "image": 0, "overview": 0}
        self.image_select.param.watch(self._on_image_change, "value")
        self.brightness.param.watch(self._on_image_change, "value")
        self.outline_mode.param.watch(lambda e: self.update(force=True), "value")
        self.outline_color.param.watch(self._on_outline_color, "value")
        self.tx_mode.param.watch(lambda e: self.update(force=True), "value")
        self.tx_size.param.watch(lambda e: setattr(self.tx_dots.glyph, "size", e.new), "value")
        self._on_outline_color(None)
        self._update_hint()

    # -- public ---------------------------------------------------------------------------

    def update(self, box=None, force: bool = False):
        """Draws the layers for the view `box` (the current view if None)."""
        box = box if box is not None else self.get_box()
        sample = self.get_sample()
        if box is None or not self._usable(sample):
            self._clear_all()
            return
        self._update_outlines(sample, box, force)
        self._update_transcripts(box, force)
        self._update_image(box, force)
        self._update_hint()

    def refresh_transcripts(self):
        """The colored genes may have changed (a recolor)."""
        box = self.get_box()
        if box is not None and self._usable(self.get_sample()):
            self._update_transcripts(box, force=False)
            self._update_hint()

    def note(self) -> str:
        """One line for the plot's header: what the Xenium layers show."""
        parts = [n for n in (self._notes["outlines"], self._notes["transcripts"], self._notes["image"]) if n]
        return " · ".join(parts)

    def figure_image(self):
        """(uint8 (h, w, 4) image, x, y, dw, dh) of the image drawn (the sharper one if any), for
        saving the figure; None if none is."""
        for src in (self.hi_src, self.lo_src):
            d = src.data
            if len(d["image"]):
                img = np.ascontiguousarray(d["image"][0])
                return (img.view(np.uint8).reshape(*img.shape, 4), float(d["x"][0]), float(d["y"][0]),
                        float(d["dw"][0]), float(d["dh"][0]))
        return None

    # -- what's drawable -------------------------------------------------------------------

    def _usable(self, sample) -> bool:
        return sample != ALL_SAMPLES and alignment.records(self.dataset).get(sample) is None

    def _clear_all(self):
        for name in ("outlines", "transcripts", "image"):
            self._covered[name] = None
            self._notes[name] = ""
        for k in self._tokens:
            self._tokens[k] += 1
        self._set_lines(_empty_line(), _empty_line())
        if len(self.tx_src.data["x"]):
            self.tx_src.data = {"x": np.zeros(0, np.float32), "y": np.zeros(0, np.float32), "c": np.zeros(0, np.uint32)}
        for src in (self.lo_src, self.hi_src):
            if len(src.data["image"]):
                src.data = {"image": [], "x": [], "y": [], "dw": [], "dh": []}

    def _update_hint(self):
        self.brightness.visible = bool(self.image_select.value)
        self.tx_size.visible = self.tx_mode.value != TX_NONE
        self.outline_color.visible = self.outline_mode.value != OUTLINES_NONE
        sample = self.get_sample()
        if sample == ALL_SAMPLES:
            self.hint.object = "Not shown with all samples side by side."
        elif not self._usable(sample):
            self.hint.object = "Not shown for a sample moved on the Align image tab."
        else:
            self.hint.object = (f"Outlines are drawn with at most {self._outline_max():,} cells in view, "
                                f"transcripts with at most {self.view_budget():,} in view.")

    def _outline_max(self) -> int:
        return max(2_000, int(self.view_budget()) // 10)

    # -- outlines ----------------------------------------------------------------------------

    def _on_outline_color(self, event):
        self.cell_lines.glyph.line_color = self.outline_color.value
        self.nuc_lines.glyph.line_color = self.outline_color.value

    def _set_lines(self, cells: dict, nuclei: dict):
        for src, data in ((self.cell_src, cells), (self.nuc_src, nuclei)):
            if len(data["x"]) or len(src.data["x"]):
                src.data = data

    def _update_outlines(self, sample, box, force: bool):
        mode = self.outline_mode.value
        if mode == OUTLINES_NONE:
            self._covered["outlines"] = None
            self._notes["outlines"] = ""
            self._set_lines(_empty_line(), _empty_line())
            return
        idx = self.dataset.sample_indices(sample)
        coords = self.dataset.sample_coords(sample)
        n_view = int(np.count_nonzero(_in_box(coords, _grow(box, _CELL_REACH))))
        what = {OUTLINES_CELLS: "cell", OUTLINES_NUCLEI: "nucleus", OUTLINES_BOTH: "cell and nucleus"}[mode]
        key = (sample, mode)
        cov = self._covered["outlines"]
        if not force and cov is not None and cov[0] == key and _contains(cov[1], box):
            self._notes["outlines"] = f"{what} outlines of {n_view:,} cells"
            return
        if n_view > self._outline_max():
            self._covered["outlines"] = None
            self._notes["outlines"] = "zoom in for cell outlines"
            self._set_lines(_empty_line(), _empty_line())
            return
        wide = _widen(box)
        rows = np.asarray(idx)[_in_box(coords, _grow(wide, _CELL_REACH))]
        obs_names = self.dataset.adata.obs_names
        cells = nuclei = _empty_line()
        if mode in (OUTLINES_CELLS, OUTLINES_BOTH):
            outlines = self.run.outlines("cell", obs_names)
            if outlines is not None:
                x, y = outlines.lines(rows)
                cells = {"x": x, "y": y}
        if mode in (OUTLINES_NUCLEI, OUTLINES_BOTH):
            outlines = self.run.outlines("nucleus", obs_names)
            if outlines is not None:
                x, y = outlines.lines(rows)
                nuclei = {"x": x, "y": y}
        self._set_lines(cells, nuclei)
        self._covered["outlines"] = (key, wide)
        self._notes["outlines"] = f"{what} outlines of {n_view:,} cells"

    # -- transcripts -------------------------------------------------------------------------

    def _tx_request(self):
        """(genes' codes or None for all, per-code color or one color, label) - None if nothing to show."""
        index = self.run.transcripts()
        if index is None or self.tx_mode.value == TX_NONE:
            return None
        if self.tx_mode.value == TX_ALL:
            return index, None, None, "all genes"
        pairs = [(label, gene) for label, gene in self.channel_genes() if gene in index.gene_code]
        if not pairs:
            return index, (), None, ""
        codes = np.array([index.gene_code[g] for _, g in pairs], dtype=np.int32)
        colors = {index.gene_code[g]: _CHANNEL_DOT_COLORS.get(label, "#000000") for label, g in pairs}
        return index, codes, colors, ", ".join(g for _, g in pairs)

    def _update_transcripts(self, box, force: bool):
        req = self._tx_request()
        if req is None or (req[1] is not None and len(req[1]) == 0):
            self._tokens["transcripts"] += 1
            self._covered["transcripts"] = None
            self._notes["transcripts"] = ("" if req is None else
                                          "color genes in the Gene view to see their transcripts")
            if len(self.tx_src.data["x"]):
                self.tx_src.data = {"x": np.zeros(0, np.float32), "y": np.zeros(0, np.float32), "c": np.zeros(0, np.uint32)}
            return
        index, codes, colors, label = req
        key = (None if codes is None else tuple(int(c) for c in codes), tuple(sorted((colors or {}).items())))
        cov = self._covered["transcripts"]
        if not force and cov is not None and cov[0] == key and _contains(cov[1], box):
            # What's drawn covers the view: only the count in view changed.
            d = self.tx_src.data
            n_view = int(np.count_nonzero(_in_box(np.column_stack([d["x"], d["y"]]), box))) if len(d["x"]) else 0
            self._notes["transcripts"] = f"{n_view:,} transcripts ({label}) in view"
            return
        budget = int(self.view_budget())
        self._tokens["transcripts"] += 1
        token = self._tokens["transcripts"]
        if index.count_upper(box, codes) > 4 * budget:  # surely too many: don't read them
            self._covered["transcripts"] = None
            self._notes["transcripts"] = f"zoom in to see the transcripts ({label})"
            if len(self.tx_src.data["x"]):
                self.tx_src.data = {"x": np.zeros(0, np.float32), "y": np.zeros(0, np.float32), "c": np.zeros(0, np.uint32)}
            return
        wide = _widen(box)

        def compute():
            if token != self._tokens["transcripts"]:  # the view moved on while this waited
                return None
            x, y, g = index.query(wide, codes)
            n_view = int(np.count_nonzero(_in_box(np.column_stack([x, y]), box))) if len(x) else 0
            return x, y, g, n_view

        def apply(result):
            if result is None or token != self._tokens["transcripts"]:
                return
            x, y, g, n_view = result
            if n_view > budget:
                self._covered["transcripts"] = None
                self._notes["transcripts"] = f"{n_view:,} transcripts ({label}) in view · zoom in to see them"
                x, y, g = x[:0], y[:0], g[:0]
            else:
                self._covered["transcripts"] = (key, wide)
                self._notes["transcripts"] = f"{n_view:,} transcripts ({label}) in view"
            if colors is None:
                c = np.full(len(x), pack_color("#111111"), dtype=np.uint32)
            else:
                lut = np.full(int(max(colors) + 1), pack_color("#000000"), dtype=np.uint32)
                for code, col in colors.items():
                    lut[code] = pack_color(col)
                c = lut[g.astype(np.int64)]
            self.tx_src.data = {"x": x.astype(np.float32), "y": y.astype(np.float32), "c": c}
            self.on_note()

        background.run_later(compute, apply, doc=self.fig.document or pn.state.curdoc)

    # -- the morphology image ------------------------------------------------------------------

    def _on_image_change(self, event):
        self._covered["image"] = None
        self._update_hint()
        box = self.get_box()
        if box is not None and self._usable(self.get_sample()):
            self._update_image(box, force=True, overview=True)
        else:
            self._clear_all()

    def _chosen(self):
        return [(self.channels[n], _STAIN_COLORS[list(self.channels).index(n) % len(_STAIN_COLORS)])
                for n in self.image_select.value if n in self.channels]

    def _update_image(self, box, force: bool, overview: bool = False):
        chosen = self._chosen()
        if not chosen:
            self._tokens["image"] += 1
            self._tokens["overview"] += 1
            self._covered["image"] = None
            self._notes["image"] = ""
            for src in (self.lo_src, self.hi_src):
                if len(src.data["image"]):
                    src.data = {"image": [], "x": [], "y": [], "dw": [], "dh": []}
            return
        pyr = chosen[0][0].pyramid
        k_lo = pyr.level_for_side(_OVERVIEW_SIDE)
        brightness = self.brightness.value
        doc = self.fig.document or pn.state.curdoc
        ps = self.run.pixel_size
        if overview or not len(self.lo_src.data["image"]):
            self._tokens["overview"] += 1
            otoken = self._tokens["overview"]
            lv = pyr.levels[k_lo]

            def compute_lo():
                return _compose(chosen, k_lo, 0, lv.width, 0, lv.height, brightness)

            def apply_lo(img):
                if img is None or otoken != self._tokens["overview"]:
                    return
                d = lv.downsample * ps
                self.lo_src.data = {"image": [img], "x": [0.0], "y": [0.0],
                                    "dw": [img.shape[1] * d], "dh": [img.shape[0] * d]}

            background.run_later(compute_lo, apply_lo, doc=doc)
        # The level whose px are about as small as the screen's over the view.
        width_px = float(getattr(self.fig, "inner_width", None) or 900) * _IMAGE_OVERSAMPLE
        wanted = (box[1] - box[0]) / ps / width_px  # full-res px per screen px
        k = 0
        for j, lv in enumerate(pyr.levels):
            if lv.downsample <= max(wanted, 1.0):
                k = j
        wide = _widen(box)
        while k < k_lo:
            ds = pyr.levels[k].downsample * ps
            if max(wide[1] - wide[0], wide[3] - wide[2]) / ds <= _DETAIL_MAX_SIDE:
                break
            k += 1
        res = "full resolution" if k == 0 else f"1/{pyr.levels[k].downsample:.0f} resolution"
        names = " + ".join(c.name for c, _ in chosen)
        if k >= k_lo:
            self._tokens["image"] += 1
            self._covered["image"] = None
            if len(self.hi_src.data["image"]):
                self.hi_src.data = {"image": [], "x": [], "y": [], "dw": [], "dh": []}
            self._notes["image"] = f"{names} image, 1/{pyr.levels[k_lo].downsample:.0f} resolution"
            return
        key = (tuple(c.name for c, _ in chosen), brightness, k)
        cov = self._covered["image"]
        if not force and cov is not None and cov[0] == key and _contains(cov[1], box):
            return
        lv = pyr.levels[k]
        ds = lv.downsample * ps
        px0, px1 = int(np.floor(wide[0] / ds)), int(np.ceil(wide[1] / ds))
        py0, py1 = int(np.floor(wide[2] / ds)), int(np.ceil(wide[3] / ds))
        px0, py0 = max(0, px0), max(0, py0)
        px1, py1 = min(lv.width, px1), min(lv.height, py1)
        self._tokens["image"] += 1
        token = self._tokens["image"]
        self._notes["image"] = f"{names} image, {res} (loading)"
        if px1 <= px0 or py1 <= py0:
            self.hi_src.data = {"image": [], "x": [], "y": [], "dw": [], "dh": []}
            self._notes["image"] = f"{names} image"
            return

        def compute():
            return _compose(chosen, k, px0, px1, py0, py1, brightness)

        def apply(img):
            if img is None or token != self._tokens["image"]:
                return
            self.hi_src.data = {"image": [img], "x": [px0 * ds], "y": [py0 * ds],
                                "dw": [(px1 - px0) * ds], "dh": [(py1 - py0) * ds]}
            self._covered["image"] = (key, (px0 * ds, px1 * ds, py0 * ds, py1 * ds))
            self._notes["image"] = f"{names} image, {res}"
            self.on_note()

        background.run_later(compute, apply, doc=doc)


def _compose(chosen, k: int, x0: int, x1: int, y0: int, y1: int, brightness: float) -> np.ndarray:
    """The stains `chosen` ([(channel, rgb)]) over px [y0:y1, x0:x1] of level `k`, as the packed
    (h, w) uint32 RGBA Bokeh draws: one stain in gray, several blended in their colors."""
    rgb = None
    for channel, color in chosen:
        arr = channel.pyramid.read_region(k, x0, x1, y0, y1).astype(np.float32)
        if arr.ndim == 3:  # an RGB(A) image (e.g. H&E) is shown as it is
            img = arr[..., :3] / (255.0 if arr.max() > 1 else 1.0)
            img = np.clip(img * brightness, 0, 1)
            rgb = img if rgb is None else np.maximum(rgb, img)
            continue
        lo, hi = channel.display_range()
        v = np.clip((arr - lo) / (hi - lo) * brightness, 0.0, 1.0)
        tint = (1.0, 1.0, 1.0) if len(chosen) == 1 else color
        layer = v[..., None] * np.asarray(tint, dtype=np.float32)
        rgb = layer if rgb is None else rgb + layer
    rgb = np.clip(rgb, 0.0, 1.0)
    h, w = rgb.shape[:2]
    out = np.empty((h, w, 4), dtype=np.uint8)
    out[..., :3] = (rgb * 255).astype(np.uint8)
    out[..., 3] = 255
    return out.view(np.uint32).reshape(h, w)


def _empty_line() -> dict:
    return {"x": np.zeros(0, np.float32), "y": np.zeros(0, np.float32)}


def _in_box(coords: np.ndarray, box) -> np.ndarray:
    x0, x1, y0, y1 = box
    x, y = coords[:, 0], coords[:, 1]
    return (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)


def _grow(box, d: float):
    x0, x1, y0, y1 = box
    return x0 - d, x1 + d, y0 - d, y1 + d


def _widen(box):
    """`box` with _MARGIN of its size added on every side."""
    x0, x1, y0, y1 = box
    mx, my = (x1 - x0) * _MARGIN, (y1 - y0) * _MARGIN
    return x0 - mx, x1 + mx, y0 - my, y1 + my


def _contains(outer, inner) -> bool:
    return outer[0] <= inner[0] and inner[1] <= outer[1] and outer[2] <= inner[2] and inner[3] <= outer[3]
