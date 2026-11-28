"""The "Compare groups" panel: differential expression between categories of an obs field
(e.g. Leiden clusters 1 + 3 vs cluster 2, or a condition vs all other cells), with the
same scanpy test and results pop-up (de_dialog.DEDialog) as the drawn regions.

Shared by the Spatial and Single cell tabs; each makes its own.
"""
from __future__ import annotations

import asyncio
import html

import numpy as np
import panel as pn

from . import de
from .collapsible import Collapsible
from .color_controls import HINT_STYLE
from .version import print_exception

#: Group B's choice meaning every cell not in group A
REST = "All other cells"
#: ...and one group B category per comparison: group A vs each of them
CHOSEN = "The categories chosen below"


def categorical_fields(dataset) -> list[str]:
    return [c for c in dataset.field_options() if dataset.classify(c).kind == "categorical"]


def cells_in(dataset, field: str, categories: list[str]) -> np.ndarray:
    """obs indices of the cells in any of `categories` of `field`."""
    spec = dataset.classify(field)
    wanted = np.array([c in set(categories) for c in spec.categories] + [False])
    return np.flatnonzero(wanted[spec.codes])  # code -1 (missing) hits the trailing False


def _label(field: str, categories: list[str]) -> str:
    shown = ", ".join(categories[:4]) + (f" +{len(categories) - 4}" if len(categories) > 4 else "")
    return f"{field} {shown}"


class GroupDEPanel:
    """`get_dataset`: () -> Dataset; `color_by_genes`: (genes) -> None, for the results'
    "Color by" buttons; `get_hex_width`: () -> the width (cell spacings) of the hexagons the
    plot bins cells into, or None - with hexagons, each side can be compared as hexagons."""

    def __init__(self, state, get_dataset, color_by_genes, get_hex_width=lambda: None):
        self.state = state
        self.get_dataset = get_dataset
        self.color_by_genes = color_by_genes
        self.get_hex_width = get_hex_width
        self.field = pn.widgets.Select(name="Field", options=[], sizing_mode="stretch_width",
                                       description="A categorical obs column, e.g. clusters, cell types, conditions")
        self.group_a = pn.widgets.MultiChoice(name="Group A (one or more categories)", options=[],
                                              sizing_mode="stretch_width")
        self.b_mode = pn.widgets.RadioButtonGroup(options=[REST, CHOSEN], value=REST, button_type="primary",
                                                  button_style="outline", sizing_mode="stretch_width")
        self.group_b = pn.widgets.MultiChoice(name="Group B (one or more categories)", options=[],
                                              sizing_mode="stretch_width", visible=False)
        self.method = pn.widgets.Select(name="Test", options=list(de.METHODS), sizing_mode="stretch_width")
        self.unit = pn.widgets.Select(name="Compare as", options=list(de.UNITS), value=de.HEXAGONS,
                                      sizing_mode="stretch_width", visible=False)
        self.run_btn = pn.widgets.Button(name="Compare groups", button_type="primary", sizing_mode="stretch_width",
                                         margin=(8, 5, 4, 5), disabled=True)
        self.last_btn = pn.widgets.Button(name="Show last results", button_type="light", visible=False,
                                          sizing_mode="stretch_width", margin=(0, 5, 4, 5))
        self.status = pn.pane.HTML("", styles=HINT_STYLE, sizing_mode="stretch_width", margin=(0, 5))
        hint = pn.pane.HTML(
            "Ranks the genes that differ between the cells in group A and those in group B (or all "
            "other cells), on the normalized data - like the regions' comparison, at most "
            f"{de.DEFAULT_MAX_CELLS:,} random cells per side. A cell in both groups counts for A only.",
            styles=HINT_STYLE, sizing_mode="stretch_width", margin=(0, 5, 4, 5))
        self.field.param.watch(self._on_field, "value")
        self.b_mode.param.watch(self._on_b_mode, "value")
        for w in (self.group_a, self.group_b):
            w.param.watch(self._update_button, "value")
        self.run_btn.on_click(self._on_run)
        self.last_btn.on_click(lambda e: state.de_dialog.open())
        self.card = Collapsible(
            hint, self.field, self.group_a, pn.pane.HTML("<b>Group B</b>", margin=(6, 5, 0, 5)), self.b_mode,
            self.group_b, self.method, self.unit, self.run_btn, self.last_btn, self.status,
            title="Compare groups (differential expression)", collapsed=True,
        )
        self.refresh_fields()
        state.field_listeners.append(lambda ds, field: self.refresh_fields())

    def refresh_fields(self):
        """Re-reads the categorical fields (e.g. after a clustering was added)."""
        ds = self.get_dataset()
        if ds is None:
            return
        options = categorical_fields(ds)
        with pn.io.hold():
            keep = self.field.value
            self.field.options = options
            if keep in options:
                self._on_field()  # its categories may have changed
            elif options:  # the latest clustering, if there is one
                leiden = [o for o in options if o.startswith("leiden")]
                self.field.value = leiden[-1] if leiden else options[0]

    def update_hex_width(self):
        self.unit.visible = self.get_hex_width() is not None

    def _on_field(self, *events):
        ds = self.get_dataset()
        if ds is None or not self.field.value:
            return
        categories = list(ds.classify(self.field.value).categories)
        with pn.io.hold():
            for w in (self.group_a, self.group_b):
                w.options = categories
                w.value = [c for c in w.value if c in categories]
        self._update_button()

    def _on_b_mode(self, event):
        self.group_b.visible = event.new == CHOSEN
        self._update_button()

    def _update_button(self, *events):
        need_b = self.b_mode.value == CHOSEN
        self.run_btn.disabled = not self.group_a.value or (need_b and not self.group_b.value)

    async def _on_run(self, event):
        ds = self.get_dataset()
        field, a_cats = self.field.value, list(self.group_a.value)
        if ds is None or not field or not a_cats:
            return
        a_cells = cells_in(ds, field, a_cats)
        if self.b_mode.value == REST:
            b_label, b_cells = "all other cells", np.setdiff1d(np.arange(ds.adata.n_obs), a_cells)
        else:
            b_cats = list(self.group_b.value)
            b_label, b_cells = _label(field, b_cats), np.setdiff1d(cells_in(ds, field, b_cats), a_cells)
        a_label = _label(field, a_cats)
        width = self.get_hex_width()
        hex_width = width if width is not None and self.unit.visible and self.unit.value == de.HEXAGONS else None
        method = de.METHODS[self.method.value]
        busy = self.state.busy
        try:
            async with busy.show("Comparing groups (differential expression)...",
                                 f"{a_label} ({len(a_cells):,} cells) vs {b_label} ({len(b_cells):,} cells), "
                                 f"{self.method.value}"):
                result = await asyncio.to_thread(de.run, ds, a_label, a_cells, b_label, b_cells, method,
                                                 hex_width=hex_width)
                await busy.step_now("Showing the results")
                self.state.de_dialog.on_color_genes = self.color_by_genes
                self.state.de_dialog.show([result])
        except ValueError as exc:
            self.status.object = html.escape(str(exc))
            return
        except Exception as exc:
            print_exception()
            self.status.object = f"<b>Differential expression failed:</b> {html.escape(str(exc))}"
            return
        self.status.object = ""
        self.last_btn.visible = True
