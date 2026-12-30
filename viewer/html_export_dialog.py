"""The Spatial tab's "Export HTML…" pop-up: which samples, fields and pathways go into the
standalone page (html_export), and how fine its hexagons are - at most so many per sample, or
the finest that keep the file under a size - with an estimate of the file's size.

Placed once in the app's root (like the DE pop-up) and filled by `open()`.
"""
from __future__ import annotations

import asyncio
import html
import os
import re

import panel as pn

from . import regions as regions_mod
from . import html_export
from .color_controls import HINT_STYLE
from .error_dialog import OVERLAY_STYLES_BASE
from .file_picker import ask_save_path
from .tooltips import with_tooltip
from .version import print_exception

_STYLES = {**OVERLAY_STYLES_BASE, "z-index": "99990"}
_BOX_STYLES = {
    "background": "var(--sv-dialog-bg)", "color": "var(--sv-text)", "padding": "16px 20px", "border-radius": "8px",
    "box-shadow": "0 4px 24px var(--sv-shadow)", "overflow": "auto", "max-height": "92vh", "margin": "auto",
}
_WIDTH = 560
_BY_HEXAGONS, _BY_SIZE = "Hexagons per sample", "File size"


def _checklist(title: str, tip: str) -> tuple[pn.widgets.CheckBoxGroup, pn.Column]:
    """(a checkbox per option, the list under its title with "Select all" / "Select none")."""
    group = pn.widgets.CheckBoxGroup(options=[], value=[], inline=False, margin=(4, 10))
    select_all = pn.widgets.Button(name="Select all", width=90, margin=(0, 5, 0, 10))
    select_none = pn.widgets.Button(name="Select none", width=90, margin=(0, 5))
    select_all.on_click(lambda e: setattr(group, "value", list(group.options)))
    select_none.on_click(lambda e: setattr(group, "value", []))
    label = pn.pane.HTML(f"<b>{html.escape(title)}</b>", margin=(10, 0, 4, 10))
    header = pn.Row(label, pn.widgets.TooltipIcon(value=tip, margin=(10, 0, 0, 0)), margin=0)
    scroller = pn.Column(group, max_height=180, scroll=True, width=_WIDTH - 20, margin=(4, 10),
                         styles={"border": "1px solid var(--sv-border)", "border-radius": "4px"})
    return group, pn.Column(header, pn.Row(select_all, select_none, margin=0), scroller, margin=0)


class HtmlExportDialog:
    def __init__(self, busy=None):
        self.busy = busy
        self.dataset = None
        self.pathways: dict = {}
        self.regions: list = []
        self._estimator = None
        self._estimator_key = None
        self._generation = 0

        close_btn = pn.widgets.Button(name="✕ Close", width=90, margin=(0, 5))
        close_btn.on_click(lambda e: self.hide())
        title = pn.pane.HTML("<h3 style='margin:0'>Export as HTML</h3>", sizing_mode="stretch_width", margin=(0, 5))
        self.samples = pn.widgets.MultiChoice(name="Samples", options=[], width=_WIDTH - 20,
                                              description="The samples in the page, side by side as in “All samples”.")
        self.limit_mode = pn.widgets.RadioButtonGroup(options=[_BY_HEXAGONS, _BY_SIZE], value=_BY_HEXAGONS,
                                                      button_type="light", margin=(10, 10, 0, 10))
        self.max_hexagons = pn.widgets.IntInput(
            name="Hexagons per sample at most", value=html_export.DEFAULT_MAX_HEXAGONS, start=100,
            end=html_export.MAX_HEXAGONS_CEILING, step=5_000, width=220,
            description="Each sample gets the finest hexagons - each level twice as wide as the last - with at "
                        "most this many. More hexagons show more detail and make a bigger file.")
        self.max_megabytes = pn.widgets.FloatInput(
            name="File size at most (MB)", value=html_export.DEFAULT_MAX_MEGABYTES, start=2, step=10, width=220,
            visible=False,
            description="The finest hexagons whose file stays under this size (estimated). Every gene is kept "
                        "either way: the size is mostly hexagons x genes.")
        self.fields, fields_box = _checklist("Fields", "The fields the page can color by. Fields are small.")
        self.pathway_select, self.pathways_box = _checklist(
            "Pathways", "The pathways the page can color by, scored as the plot scores them now. Each adds "
                        "about 4 bytes per hexagon.")
        self.drop_background = pn.widgets.Checkbox(name="Leave out background genes", value=False,
                                                   margin=(10, 10, 0, 10))
        drop_row, _ = with_tooltip(self.drop_background,
                                   "Leaves out the genes the gene filter calls background (mitochondrial by "
                                   "default), for a smaller file.", icon_top=10)
        self.include_regions = pn.widgets.Checkbox(name="Include the drawn regions' outlines", value=True,
                                                   margin=(6, 10, 0, 10))
        self.estimate = pn.pane.HTML("", styles=HINT_STYLE, sizing_mode="stretch_width", margin=(8, 10))
        self.export_btn = pn.widgets.Button(name="Export…", button_type="primary", width=120, margin=(8, 10))
        self.status = pn.pane.HTML("", styles=HINT_STYLE, sizing_mode="stretch_width", margin=(0, 10))
        note = pn.pane.HTML(
            "Every gene is kept and can be picked in the page. Leiden, cell typing, differential expression "
            "and changing the hexagons need the viewer and aren't in the page.",
            styles=HINT_STYLE, width=_WIDTH - 20, margin=(0, 10, 6, 10))

        box = pn.Column(
            pn.Row(title, close_btn, sizing_mode="stretch_width", margin=0),
            note, self.samples, self.limit_mode, pn.Row(self.max_hexagons, self.max_megabytes, margin=0),
            fields_box, self.pathways_box, drop_row, self.include_regions,
            self.estimate, self.export_btn, self.status,
            width=_WIDTH + 40, styles=_BOX_STYLES,
        )
        # Shown/hidden through `display`, as the other overlays (see error_dialog).
        self.layout = pn.Column(box, styles={**_STYLES, "display": "none"})

        self.limit_mode.param.watch(self._on_mode, "value")
        for w in (self.samples, self.max_hexagons, self.max_megabytes, self.fields, self.pathway_select,
                  self.drop_background, self.limit_mode):
            w.param.watch(self._schedule_estimate, "value")
        self.export_btn.on_click(self._on_export)

    # -- showing -------------------------------------------------------------------------
    def open(self, dataset, pathways: dict, regions: list, current_field: str | None, current_pathways: list[str],
             crop: dict | None = None, texts: dict | None = None):
        """Fills the choices in for `dataset` - the field and pathways shown now preselected -
        and shows the pop-up. `regions`: regions.Region items drawn."""
        self.dataset, self.pathways, self.regions = dataset, pathways, regions
        self.crop, self.texts = dict(crop or {}), dict(texts or {})  # (the Export area and Text tools)
        self._estimator = self._estimator_key = None
        fields = dataset.field_options()
        names, _ = html_export.export_pathways(dataset, pathways, html_export.ExportOptions())
        with pn.io.hold():
            self.samples.param.update(options=list(dataset.sample_ids), value=list(dataset.sample_ids),
                                      visible=len(dataset.sample_ids) > 1)
            self.fields.param.update(options=fields, value=[f for f in [current_field] if f in fields])
            self.pathway_select.param.update(options=names, value=[p for p in current_pathways if p in names])
            self.pathways_box.visible = bool(names)
            self.include_regions.visible = bool(regions)
            self.status.object = ""
        self.layout.styles = {**_STYLES, "display": "flex"}
        pn.state.execute(self._schedule_estimate)

    def hide(self):
        self.layout.styles = {**_STYLES, "display": "none"}

    def _on_mode(self, event):
        self.max_hexagons.visible = event.new == _BY_HEXAGONS
        self.max_megabytes.visible = event.new == _BY_SIZE

    # -- what's exported --------------------------------------------------------------------
    def _options(self) -> html_export.ExportOptions:
        by_size = self.limit_mode.value == _BY_SIZE
        return html_export.ExportOptions(
            samples=list(self.samples.value),
            max_hexagons=self.max_hexagons.value or html_export.DEFAULT_MAX_HEXAGONS,
            max_megabytes=self.max_megabytes.value if by_size else None,
            fields=list(self.fields.value), pathways=list(self.pathway_select.value),
            drop_background_genes=self.drop_background.value,
            regions=[(r.name, r.color, r.sample, regions_mod.drawn_outlines(r)) for r in self.regions if r.visible]
            if self.include_regions.value else [],
            crop=self.crop, texts=self.texts,
        )

    def _estimator_for(self, options) -> html_export.SizeEstimator:
        """The size estimator for these genes, kept while they stay the same (its measurements
        are the slow part); the counts of pathways and fields are just updated."""
        key = (id(self.dataset), options.drop_background_genes)
        if self._estimator_key != key:
            genes = html_export.export_genes(self.dataset, options)
            self._estimator = html_export.SizeEstimator(self.dataset, genes, 0, 0)
            self._estimator_key = key
        self._estimator.n_pathways = len(options.pathways)
        self._estimator.n_fields = len(options.fields)
        return self._estimator

    async def _schedule_estimate(self, *events):
        if self.dataset is None or self.layout.styles.get("display") == "none":
            return
        self._generation += 1
        generation = self._generation
        await asyncio.sleep(0.4)  # typing in a number box: wait for the last change
        if generation != self._generation:
            return
        options = self._options()
        if not options.samples:
            self.estimate.object = "Choose at least one sample."
            return
        self.estimate.object = "Estimating the file size…"

        def work():
            estimator = self._estimator_for(options)
            return html_export.plan_levels(self.dataset, options, estimator)

        try:
            choices, size = await asyncio.to_thread(work)
        except Exception as exc:
            print_exception()
            self.estimate.object = f"Couldn't estimate the size: {html.escape(str(exc))}"
            return
        if generation != self._generation:
            return
        n = [int(c.kept.sum()) for c in choices]
        per = f"{n[0]:,} hexagons" if len(n) == 1 else f"{sum(n):,} hexagons ({min(n):,}–{max(n):,} per sample)"
        over = (options.max_megabytes is not None and size > options.max_megabytes * 1e6)
        self.estimate.object = (f"About <b>{size / 1e6:.0f} MB</b> · {per} · "
                                f"{len(self._estimator.genes):,} genes"
                                + (" · <b>over the limit even with the coarsest hexagons</b>" if over else ""))

    # -- exporting ---------------------------------------------------------------------------
    async def _on_export(self, event):
        if self.dataset is None:
            return
        options = self._options()
        if not options.samples:
            self.status.object = "Choose at least one sample."
            return
        stem = re.sub(r"[^\w.-]+", "_", os.path.splitext(self.dataset.name)[0])
        path = await ask_save_path(f"{stem}.html", self.busy)
        if not path:
            return
        if not path.lower().endswith((".html", ".htm")):
            path += ".html"
        try:
            async with self.busy.show("Exporting HTML...", path):
                meta = await asyncio.to_thread(html_export.export, self.dataset, self.pathways, options, path,
                                               self.busy.step)
        except Exception as exc:
            print_exception()
            self.status.object = f"<b>Couldn't export:</b> {html.escape(str(exc))}"
            return
        self.status.object = (f"Saved <code>{html.escape(path)}</code> ({meta['size'] / 1e6:.1f} MB, "
                              f"{meta['n_hexagons']:,} hexagons)")
