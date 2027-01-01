"""The Spatial tab's Xenium layers, for data read from a Xenium output folder (xenium.py):
the morphology image, the cell / nucleus outlines and the transcripts - each drawn for the
view (plus a margin around it, so small pans need nothing new) once it has settled.

- The image: a whole-slide copy from a coarse pyramid level is always under the cells; zoomed
  in, the finest level the screen can show is read for the view and drawn over it.
- Filled cells: each segmented cell filled with its color (as its dot would be), drawn as an
  image of the cells - a whole-sample one, and zoomed in a sharper one of the view - so it
  costs the same however many cells there are. The dots are then hidden (kept for the tooltip).
- Outlines: drawn while at most outline_max() cells are in view (one line, broken between
  polygons, so tens of thousands of them stay quick).
- Transcripts: those of the genes in the Gene view's channels, in the channel's color, or all
  of them in black - drawn while at most the view budget of them are in view. Where the files
  give their depth in the section (z), the Transcript depth panel shows only those within a range.

Nothing is drawn with all samples side by side, or for a sample moved on the Align image tab
(the layers are in the run's own microns).
"""
from __future__ import annotations

import html

import numpy as np
import panel as pn
from bokeh.models import ColumnDataSource

from . import alignment, background, xenium
from .collapsible import Collapsible
from .color_controls import HINT_STYLE
from .range_filter import LogRangeFilter
from .colors import pack_color
from .state import ALL_SAMPLES

#: outline choices
OUTLINES_CELLS, OUTLINES_BOTH, OUTLINES_NUCLEI, OUTLINES_NONE = "Cells", "Cells and nuclei", "Nuclei", "None"
#: transcript choices
TX_CHANNELS, TX_ALL, TX_NONE = "Of the colored genes (all genes if none)", "All genes", "None"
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
#: the whole-sample image of the filled cells: px on its longest side
_FILL_OVERVIEW_SIDE = 2048
#: outlines are drawn for cells within this many microns of the view (a cell's centroid can
#: be outside it while its outline reaches in)
_CELL_REACH = 30.0


class XeniumLayers:
    def __init__(self, fig, dataset, runs, get_sample, get_box, view_budget, channel_genes, on_note,
                 on_cells_hidden=None, get_cell_colors=None):
        """`channel_genes()`: [(channel label, gene name)] of the Gene view's channels (empty
        outside it); `on_note()`: called when note() changed after a background step;
        `on_cells_hidden(hidden)`: called when the cell markers should be hidden (zoomed in to
        the transcripts, which then stand for the cells with the outlines) or shown again;
        `get_cell_colors()`: (the sample's cell rows, their packed colors as drawn - 0 for a
        cell left out) for filling the segmented cells."""
        self.get_cell_colors = get_cell_colors
        self.on_cells_hidden = on_cells_hidden or (lambda hidden: None)
        self.cells_hidden = False
        self._n_cells_view = 0
        self.fig, self.dataset = fig, dataset
        self.runs = list(runs)  # the Xenium runs of the dataset's samples (one per folder loaded)
        self.get_sample, self.get_box = get_sample, get_box
        self.view_budget, self.channel_genes, self.on_note = view_budget, channel_genes, on_note
        empty_img = {"image": [], "x": [], "y": [], "dw": [], "dh": []}
        self.lo_src = ColumnDataSource(data=dict(empty_img))
        self.hi_src = ColumnDataSource(data=dict(empty_img))
        self.images = [
            fig.image_rgba(image="image", x="x", y="y", dw="dw", dh="dh", source=src, level="image")
            for src in (self.lo_src, self.hi_src)
        ]
        # The filled cells: over the morphology image, under the outlines and transcripts.
        self.fill_lo_src = ColumnDataSource(data=dict(empty_img))
        self.fill_hi_src = ColumnDataSource(data=dict(empty_img))
        self.fill_images = [
            fig.image_rgba(image="image", x="x", y="y", dw="dw", dh="dh", source=src, level="image")
            for src in (self.fill_lo_src, self.fill_hi_src)
        ]
        self._fill = {"lut": None, "over": None, "detail": None}  # see _update_fill
        self.tx_level = False
        self.cell_src = ColumnDataSource(data=_empty_line())
        self.nuc_src = ColumnDataSource(data=_empty_line())
        self.cell_lines = fig.line("x", "y", source=self.cell_src, line_color="#222222", line_width=1,
                                   line_alpha=0.9)
        self.nuc_lines = fig.line("x", "y", source=self.nuc_src, line_color="#222222", line_width=1,
                                  line_alpha=0.7, line_dash="dotted")
        self.tx_src = ColumnDataSource(data={"x": np.zeros(0, np.float32), "y": np.zeros(0, np.float32), "c": np.zeros(0, np.uint32)})
        self.tx_dots = fig.scatter("x", "y", source=self.tx_src, size=3, fill_color="c", line_color="#000000",
                                   line_width=0.3, marker="circle")

        # The stains of every run, by name (a sample's own run supplies its image: see _chosen).
        self.channel_names = list(dict.fromkeys(c.name for r in self.runs for c in r.channels()))
        channels = self.channel_names
        self.image_select = pn.widgets.MultiChoice(
            name="Morphology image" if channels else "Morphology image (none found)",
            options=self.channel_names, value=[], disabled=not channels, sizing_mode="stretch_width",
            description="Xenium's morphology stains, shown under the cells - lower the cell opacity to see "
                        "them. Several are blended, each in its own color; zooming in reads a sharper level "
                        "of the image for the view.",
        )
        self.brightness = pn.widgets.FloatSlider(name="Image brightness", start=0.25, end=4.0, step=0.05,
                                                 value=1.0, sizing_mode="stretch_width", visible=False)
        self.image_opacity = pn.widgets.FloatSlider(name="Image opacity", start=0.0, end=1.0, step=0.05,
                                                    value=1.0, sizing_mode="stretch_width", visible=False)
        has_cells = any(r.has("cell_boundaries.parquet") for r in self.runs)
        has_nuclei = any(r.has("nucleus_boundaries.parquet") for r in self.runs)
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
        self.fill_cells = pn.widgets.Checkbox(
            name="Fill the segmented cells (instead of dots)", value=has_cells and get_cell_colors is not None,
            disabled=not has_cells or get_cell_colors is None, margin=(8, 5, 0, 5),
        )
        self.fill_hint = pn.pane.HTML(
            "Each cell's segmented area in its color, at every zoom level. Cell opacity applies; the cell "
            "shape and size don't.", styles=HINT_STYLE, sizing_mode="stretch_width", margin=(0, 5, 4, 25),
        )
        has_tx = any(r.has("transcripts.parquet") for r in self.runs)
        self.tx_mode = pn.widgets.Select(
            name="Transcripts (when zoomed in)", options=[TX_CHANNELS, TX_ALL, TX_NONE] if has_tx else [TX_NONE],
            value=TX_CHANNELS if has_tx else TX_NONE, sizing_mode="stretch_width",
            description="Each transcript (quality score 20 or more) as a dot where it was read: those of the "
                        "genes colored in the Gene view, in their channel's color - or, with no gene colored "
                        "(e.g. coloring by a field), all of them in black. Drawn once at most 'Objects in view "
                        "at most' transcripts of all genes are in view; zoomed out further, the cells are "
                        "shown instead.",
        )
        self.tx_size = pn.widgets.IntSlider(name="Transcript dot size (px)", start=1, end=10, value=3,
                                            sizing_mode="stretch_width")
        self.hide_cells = pn.widgets.Checkbox(
            name="Hide the cell dots where transcripts are shown", value=True, margin=(8, 5, 0, 5),
        )
        self.hide_cells_hint = pn.pane.HTML(
            "Zoomed in to the transcripts (and outlines), the cells' dots are left out so they don't cover them.",
            styles=HINT_STYLE, sizing_mode="stretch_width", margin=(0, 5, 4, 25),
        )
        self.hint = pn.pane.HTML("", styles=HINT_STYLE, sizing_mode="stretch_width", margin=(0, 5, 4, 5))
        self.title = pn.pane.HTML("", margin=(10, 5, 0, 5), sizing_mode="stretch_width")
        self.layout = pn.Column(
            self.title,
            self.fill_cells, self.fill_hint,
            self.image_select, self.brightness, self.image_opacity,
            pn.Row(self.outline_mode, self.outline_color, sizing_mode="stretch_width", margin=0),
            self.tx_mode, self.tx_size, self.hide_cells, self.hide_cells_hint, self.hint,
            sizing_mode="stretch_width", margin=0,
        )

        self._notes = {"image": "", "outlines": "", "transcripts": ""}
        self._covered = {"outlines": None, "transcripts": None, "image": None}  # (key, box) drawn
        self._image_run = None  # the run the image drawn is of
        self._tokens = {"transcripts": 0, "image": 0, "overview": 0, "fill_over": 0, "fill_detail": 0}
        self.image_select.param.watch(self._on_image_change, "value")
        self.brightness.param.watch(self._on_image_change, "value")
        self.image_opacity.param.watch(self._on_image_opacity, "value")
        self.outline_mode.param.watch(lambda e: self.update(force=True), "value")
        self.outline_color.param.watch(self._on_outline_color, "value")
        self.tx_mode.param.watch(lambda e: self.update(force=True), "value")
        self.tx_size.param.watch(lambda e: setattr(self.tx_dots.glyph, "size", e.new), "value")
        self.hide_cells.param.watch(lambda e: self._sync_cells_hidden(), "value")
        self.fill_cells.param.watch(self._on_fill_toggle, "value")
        self._on_outline_color(None)
        self._update_hint()
        self._build_depth()

    # -- public ---------------------------------------------------------------------------

    @property
    def run(self):
        """The Xenium run of the selected sample (None for all samples side by side, or a sample
        that isn't from a run)."""
        sample = self.get_sample()
        return None if sample == ALL_SAMPLES else xenium.run_for(self.dataset, sample)

    def _cell_names(self, run):
        """The dataset's cell names as the run's files call its cells - a placeholder for the
        cells of other runs, which so match none of its outlines."""
        obs = np.asarray(self.dataset.adata.obs_names).astype(str).astype(object)
        if run.samples is None:
            return obs
        names = np.array([f"\x00{i}" for i in range(len(obs))], dtype=object)
        have = set(self.dataset.sample_ids)
        for sample in run.samples:
            if sample in have:
                rows = np.asarray(self.dataset.sample_indices(sample))
                own = obs[rows]
                if run.prefix:
                    own = np.array([n[len(run.prefix):] if n.startswith(run.prefix) else n for n in own], dtype=object)
                names[rows] = own
        return names

    def update(self, box=None, force: bool = False):
        """Draws the layers for the view `box` (the current view if None)."""
        box = box if box is not None else self.get_box()
        sample = self.get_sample()
        if box is None or not self._usable(sample):
            self._clear_all()
            return
        self._n_cells_view = int(np.count_nonzero(_in_box(self.dataset.sample_coords(sample), box)))
        self._update_outlines(sample, box, force)
        self._update_transcripts(box, force)
        self._update_image(box, force)
        self._update_fill(sample, box)
        self._update_hint()
        self._sync_cells_hidden()

    def _sync_cells_hidden(self):
        """Hides the cell markers while the filled cells stand for them, or while zoomed in to
        the transcripts (outline level) - where the filled cells are hidden too - else shows them."""
        self.tx_level = bool(self.hide_cells.value and len(self.tx_src.data["x"]) > 0)
        filled = self._fill["over"] is not None and self._fill_active(self.get_sample())
        for r in self.fill_images:
            r.visible = not self.tx_level
        hidden = self.tx_level or filled
        if hidden != self.cells_hidden:
            self.cells_hidden = hidden
            self.on_cells_hidden(hidden)

    def recolor_cells(self):
        """The cells' colors changed: refills the segmented cells with them."""
        if self.get_cell_colors is None or not self._fill_active(self.get_sample()):
            return
        self._build_lut()
        for name, src in (("over", self.fill_lo_src), ("detail", self.fill_hi_src)):
            part = self._fill[name]
            if part is not None:
                src.data = {**src.data, "image": [self._colored(part["label"])]}

    def set_fill_alpha(self, alpha: float):
        for r in self.fill_images:
            r.glyph.global_alpha = alpha

    def refresh_transcripts(self):
        """The colored genes may have changed (a recolor)."""
        box = self.get_box()
        if box is not None and self._usable(self.get_sample()):
            self._update_transcripts(box, force=False)
            self._update_hint()
            self._sync_cells_hidden()

    def note(self) -> str:
        """One line for the plot's header: what the Xenium layers show."""
        parts = [n for n in (self._notes["outlines"], self._notes["transcripts"], self._notes["image"]) if n]
        if self.tx_level:
            parts.append("cells hidden under the transcripts (zoom out to see them)")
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
        return (sample != ALL_SAMPLES and alignment.records(self.dataset).get(sample) is None
                and xenium.run_for(self.dataset, sample) is not None)

    def _clear_all(self):
        for name in ("outlines", "transcripts", "image"):
            self._covered[name] = None
            self._notes[name] = ""
        for k in self._tokens:
            self._tokens[k] += 1
        self._set_lines(_empty_line(), _empty_line())
        if len(self.tx_src.data["x"]):
            self.tx_src.data = {"x": np.zeros(0, np.float32), "y": np.zeros(0, np.float32), "c": np.zeros(0, np.uint32)}
        for src in (self.lo_src, self.hi_src, self.fill_lo_src, self.fill_hi_src):
            if len(src.data["image"]):
                src.data = {"image": [], "x": [], "y": [], "dw": [], "dh": []}
        self._fill["over"] = self._fill["detail"] = None
        self._sync_cells_hidden()

    # -- the filled cells -----------------------------------------------------------------------

    def _fill_active(self, sample) -> bool:
        return bool(self.fill_cells.value and self.get_cell_colors is not None and self._usable(sample))

    def _on_fill_toggle(self, event):
        if not event.new:
            for k in ("fill_over", "fill_detail"):
                self._tokens[k] += 1
            self._fill["over"] = self._fill["detail"] = None
            for src in (self.fill_lo_src, self.fill_hi_src):
                src.data = {"image": [], "x": [], "y": [], "dw": [], "dh": []}
            self._sync_cells_hidden()
        else:
            self.update(force=True)

    def _build_lut(self):
        """Packed RGBA (image byte order) per cell row + 1; 0 (transparent) for cells not drawn."""
        idx, colors = self.get_cell_colors()
        lut = np.zeros(self.dataset.adata.n_obs + 1, dtype=np.uint32)
        lut[np.asarray(idx, dtype=np.int64) + 1] = np.asarray(colors, dtype=np.uint32).byteswap()
        self._fill["lut"] = lut

    def _colored(self, label: np.ndarray) -> np.ndarray:
        if self._fill["lut"] is None:
            self._build_lut()
        return self._fill["lut"][label]

    def _update_fill(self, sample, box):
        """The whole sample's filled cells (made once per sample), and zoomed in further than it
        shows sharply, the view's (and a margin's) at the screen's resolution."""
        if not self._fill_active(sample):
            return
        run = self.run
        outlines = run.outlines("cell", self._cell_names(run))
        if outlines is None:
            return
        doc = self.fig.document or pn.state.curdoc
        over = self._fill["over"]
        if over is None or over["sample"] != sample:
            self._fill["over"] = self._fill["detail"] = None
            self._tokens["fill_over"] += 1
            token = self._tokens["fill_over"]
            rows = np.asarray(self.dataset.sample_indices(sample))
            coords = self.dataset.sample_coords(sample)
            if not len(coords):
                return
            (x0, y0), (x1, y1) = coords.min(axis=0) - _CELL_REACH, coords.max(axis=0) + _CELL_REACH
            scale = _FILL_OVERVIEW_SIDE / max(x1 - x0, y1 - y0, 1e-6)
            w, h = int(np.ceil((x1 - x0) * scale)), int(np.ceil((y1 - y0) * scale))

            def compute_over():
                if token != self._tokens["fill_over"]:
                    return None
                return outlines.rasterize(rows, x0, y0, scale, w, h)

            def apply_over(label):
                if label is None or token != self._tokens["fill_over"]:
                    return
                self._build_lut()
                self._fill["over"] = {"label": label, "sample": sample, "scale": scale}
                self.fill_lo_src.data = {"image": [self._colored(label)], "x": [float(x0)], "y": [float(y0)],
                                         "dw": [w / scale], "dh": [h / scale]}
                self._sync_cells_hidden()
                box_now = self.get_box()
                if box_now is not None:
                    self._update_fill(sample, box_now)

            background.run_later(compute_over, apply_over, doc=doc)
            return
        # Sharper than the whole-sample image, in steps of 2, once the screen shows more.
        width_px = float(getattr(self.fig, "inner_width", None) or 900) * _IMAGE_OVERSAMPLE
        needed = width_px / max(box[1] - box[0], 1e-6)  # px per micron
        if needed <= over["scale"] * 1.25:
            self._tokens["fill_detail"] += 1
            self._fill["detail"] = None
            if len(self.fill_hi_src.data["image"]):
                self.fill_hi_src.data = {"image": [], "x": [], "y": [], "dw": [], "dh": []}
            return
        scale = 2.0 ** np.ceil(np.log2(needed))
        wide = _widen(box)
        while max(wide[1] - wide[0], wide[3] - wide[2]) * scale > _DETAIL_MAX_SIDE and scale > needed / 2:
            scale /= 2
        detail = self._fill["detail"]
        key = (sample, scale)
        if detail is not None and detail["key"] == key and _contains(detail["box"], box):
            return
        self._tokens["fill_detail"] += 1
        token = self._tokens["fill_detail"]
        x0, y0 = wide[0], wide[2]
        w, h = int(np.ceil((wide[1] - wide[0]) * scale)), int(np.ceil((wide[3] - wide[2]) * scale))
        idx = np.asarray(self.dataset.sample_indices(sample))
        rows = idx[_in_box(self.dataset.sample_coords(sample), _grow(wide, _CELL_REACH))]

        def compute():
            if token != self._tokens["fill_detail"]:
                return None
            return outlines.rasterize(rows, x0, y0, scale, w, h)

        def apply(label):
            if label is None or token != self._tokens["fill_detail"]:
                return
            self._fill["detail"] = {"label": label, "key": key, "box": wide}
            self.fill_hi_src.data = {"image": [self._colored(label)], "x": [float(x0)], "y": [float(y0)],
                                     "dw": [w / scale], "dh": [h / scale]}

        background.run_later(compute, apply, doc=doc)

    def _update_hint(self):
        self.brightness.visible = self.image_opacity.visible = bool(self.image_select.value)
        self.tx_size.visible = self.tx_mode.value != TX_NONE
        self.outline_color.visible = self.outline_mode.value != OUTLINES_NONE
        sample = self.get_sample()
        run = self.run
        info = "" if run is None else (f" <span style='color:var(--sv-text-faint)'>"
                                       f"({html.escape(run.folder.rstrip('/').split('/')[-1])})</span>")
        self.title.object = f"<b>Xenium</b>{info}"
        if sample == ALL_SAMPLES:
            self.hint.object = "Not shown with all samples side by side."
        elif not self._usable(sample):
            self.hint.object = "Not shown for a sample moved on the Align image tab."
        else:
            self.hint.object = (f"Outlines are drawn with at most {self._outline_max():,} cells in view, "
                                f"transcripts with at most {self.view_budget():,} of them (all genes) in view.")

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
        run = self.run
        obs_names = self._cell_names(run)
        cells = nuclei = _empty_line()
        if mode in (OUTLINES_CELLS, OUTLINES_BOTH):
            outlines = run.outlines("cell", obs_names)
            if outlines is not None:
                x, y = outlines.lines(rows)
                cells = {"x": x, "y": y}
        if mode in (OUTLINES_NUCLEI, OUTLINES_BOTH):
            outlines = run.outlines("nucleus", obs_names)
            if outlines is not None:
                x, y = outlines.lines(rows)
                nuclei = {"x": x, "y": y}
        self._set_lines(cells, nuclei)
        self._covered["outlines"] = (key, wide)
        self._notes["outlines"] = f"{what} outlines of {n_view:,} cells"

    # -- transcript depth -------------------------------------------------------------------

    def _build_depth(self):
        """The Transcript depth panel (depth_card), only if a run's transcripts have depths
        (z) that differ - else depth_card is None."""
        self.depth = self.depth_card = None
        depth_runs = [r for r in self.runs if xenium.may_have_depth(r.folder)]
        if not depth_runs:
            return
        self.depth = LogRangeFilter(
            "Depth in the section (z)",
            "Each transcript's depth in the tissue section, as Xenium located it (µm); the histogram shows "
            "how many are at each depth. Only the transcripts within the range are drawn - narrow it to "
            "look at one slab of the section at a time. Cells, outlines and the image don't change.",
            on_change=self._on_depth, log=False, unit=" µm", from_zero=False)
        self.depth_info = pn.pane.HTML("", styles=HINT_STYLE, sizing_mode="stretch_width", margin=(0, 5, 4, 10))
        self.depth_card = Collapsible(self.depth.layout, self.depth_info, title="Transcript depth", collapsed=True)

        def compute():
            parts = [index.depth_sample() for r in depth_runs
                     if (index := r.transcripts()) is not None and index.has_depth]
            return np.concatenate(parts) if parts else np.zeros(0, np.float32)

        def apply(z):
            if len(z):
                self.depth.set_values(z)
            self._update_depth_info(z)

        background.run_later(compute, apply, doc=self.fig.document or pn.state.curdoc)

    def _update_depth_info(self, z=None):
        if self.depth is None:
            return
        if z is not None and not len(z):
            self.depth_info.object = "These transcripts all have the same depth: there's nothing to filter."
            return
        kept = self.depth.describe()
        lo, hi = self.depth.slider.start, self.depth.slider.end
        self.depth_info.object = (f"Showing transcripts {kept} deep" if kept else "Showing transcripts at every depth") + (
            f" (they span {lo:.1f} to {hi:.1f} µm).")

    def _z_range(self):
        """(lowest, highest) depth shown (None: no limit), or None for every depth."""
        if self.depth is None:
            return None
        lo, hi = self.depth.bounds()
        return None if lo is None and hi is None else (lo, hi)

    def _on_depth(self):
        self._update_depth_info()
        box = self.get_box()
        if box is not None and self._usable(self.get_sample()):
            self._update_transcripts(box, force=True)
            self._update_hint()
            self._sync_cells_hidden()
            self.on_note()

    # -- transcripts -------------------------------------------------------------------------

    def _tx_request(self):
        """(genes' codes or None for all, per-code color or one color, label) - None if nothing to show."""
        index = self.run.transcripts()
        if index is None or self.tx_mode.value == TX_NONE:
            return None
        if self.tx_mode.value == TX_ALL:
            return index, None, None, "all genes"
        pairs = [(label, gene) for label, gene in self.channel_genes() if gene in index.gene_code]
        if not pairs:  # no genes colored (e.g. coloring by a field): every transcript
            return index, None, None, "all genes"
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
        z_range = self._z_range()
        if z_range is not None and index.has_depth:
            label += f", {self.depth.describe()} deep"
        budget = int(self.view_budget())
        if index.count(box, budget, z_range) > budget:  # zoomed out: the cells, not transcripts
            self._tokens["transcripts"] += 1
            self._covered["transcripts"] = None
            self._notes["transcripts"] = f"zoom in to see the transcripts ({label})"
            if len(self.tx_src.data["x"]):
                self.tx_src.data = {"x": np.zeros(0, np.float32), "y": np.zeros(0, np.float32), "c": np.zeros(0, np.uint32)}
            return
        key = (self.run.folder, None if codes is None else tuple(int(c) for c in codes),
               tuple(sorted((colors or {}).items())), z_range)
        cov = self._covered["transcripts"]
        if not force and cov is not None and cov[0] == key and _contains(cov[1], box):
            # What's drawn covers the view: only the count in view changed.
            d = self.tx_src.data
            n_view = int(np.count_nonzero(_in_box(np.column_stack([d["x"], d["y"]]), box))) if len(d["x"]) else 0
            self._notes["transcripts"] = f"{n_view:,} transcripts ({label}) in view"
            return
        self._tokens["transcripts"] += 1
        token = self._tokens["transcripts"]
        wide = _widen(box)

        def compute():
            if token != self._tokens["transcripts"]:  # the view moved on while this waited
                return None
            x, y, g = index.query(wide, codes, z_range)
            n_view = int(np.count_nonzero(_in_box(np.column_stack([x, y]), box))) if len(x) else 0
            return x, y, g, n_view

        def apply(result):
            if result is None or token != self._tokens["transcripts"]:
                return
            x, y, g, n_view = result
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
            self._sync_cells_hidden()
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

    def _on_image_opacity(self, event):
        for r in self.images:
            r.glyph.global_alpha = event.new

    def _chosen(self):
        """[(the selected sample's run's channel, its color)] of the stains picked."""
        run = self.run
        have = {c.name: c for c in run.channels()} if run is not None else {}
        return [(have[n], _STAIN_COLORS[self.channel_names.index(n) % len(_STAIN_COLORS)])
                for n in self.image_select.value if n in have]

    def _update_image(self, box, force: bool, overview: bool = False):
        chosen = self._chosen()
        run = self.run
        if run is not None and run.folder != self._image_run:  # another sample's image: redo it all
            self._image_run = run.folder
            self._covered["image"] = None
            overview = True
            for src in (self.lo_src, self.hi_src):
                if len(src.data["image"]):
                    src.data = {"image": [], "x": [], "y": [], "dw": [], "dh": []}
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
        ps = run.pixel_size
        if overview or not len(self.lo_src.data["image"]):
            self._tokens["overview"] += 1
            otoken = self._tokens["overview"]
            # (Its own name: the closures below run later, after `lv` is reused further down.)
            overview_lv = pyr.levels[k_lo]

            def compute_lo():
                if otoken != self._tokens["overview"]:
                    return None
                return _compose(chosen, k_lo, 0, overview_lv.width, 0, overview_lv.height, brightness)

            def apply_lo(img):
                if img is None or otoken != self._tokens["overview"]:
                    return
                d = overview_lv.downsample * ps
                self.lo_src.data = {"image": [img], "x": [0.0], "y": [0.0],
                                    "dw": [img.shape[1] * d], "dh": [img.shape[0] * d]}

            background.run_later(compute_lo, apply_lo, doc=doc)
        # The level whose px are about as small as the screen's over the view.
        width_px = float(getattr(self.fig, "inner_width", None) or 900) * _IMAGE_OVERSAMPLE
        wanted = (box[1] - box[0]) / ps / width_px  # full-res px per screen px
        k = 0
        for j, level in enumerate(pyr.levels):
            if level.downsample <= max(wanted, 1.0):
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
        key = (run.folder, tuple(c.name for c, _ in chosen), brightness, k)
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
            if token != self._tokens["image"]:
                return None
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
