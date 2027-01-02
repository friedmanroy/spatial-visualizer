"""The Samples panel (plans/editor-layout.md, phase 3): the samples as layers.

Click a sample to show it; double-click to rename it; drag to reorder; the eye leaves it out of
(or puts it back in) All samples side by side. Its ⋯ menu adds samples or deletes it: deleting
removes the sample's cells from the data in this window and every export (never from the file
on disk), and can't be undone.
"""
from __future__ import annotations

import asyncio
import html

import numpy as np
import pandas as pd
import panel as pn

from . import sample_names
from .color_controls import HINT_STYLE
from .dialog import Dialog
from .layer_list import LayerList
from .state import ALL_SAMPLES, Dataset

_ADD, _DELETE = "Add samples…", "Delete…"


def remove_samples(loaded: Dataset, gone: list[str]) -> Dataset:
    """A new Dataset: `loaded` without the samples `gone` (their cells dropped from adata)."""
    col = loaded.sample_col
    adata = loaded.adata
    labels = adata.obs[col].astype("string").to_numpy(dtype=object, na_value=None)
    keep = ~np.isin(labels, list(gone))
    sub = adata[keep].copy()
    if isinstance(sub.obs[col].dtype, pd.CategoricalDtype):
        sub.obs[col] = sub.obs[col].cat.remove_categories([g for g in gone if g in sub.obs[col].cat.categories])
    ds = Dataset(sub, name=loaded.name)
    for attr in ("color_cache", "normalized_spots", "hex_filter", "analysis_width", "gene_filter",
                 "pooled_from", "celltype_results", "hex_clusterings", "hex_cluster_filters", "um_per_unit"):
        setattr(ds, attr, getattr(loaded, attr))
    ds.signed_fields = set(loaded.signed_fields)
    ds.allowed_fields = None if loaded.allowed_fields is None else set(loaded.allowed_fields)
    if loaded.counts is adata.X:
        ds.counts = sub.X
    elif loaded.counts is not None:
        ds.counts = loaded.counts[keep]
    ds.hidden_samples = set(loaded.hidden_samples) - set(gone)
    ds.set_sample_column(col)
    if loaded.hidden is not None:
        ds.set_hidden(loaded.hidden[keep])
    if loaded.filtered is not None:
        ds.set_filtered(loaded.filtered[keep])
    return ds


class SamplesPanel:
    """`sample_select`: the frame's sample picker; `regions`: the spatial regions (those on a
    deleted sample go with it); `redraw_all()`: redraws All samples after one is hidden or
    moved; `hooks["open"](name)`: opens one of the frame's dialogs (set by the frame)."""

    def __init__(self, state, dataset: Dataset, sample_select, regions, redraw_all, hooks: dict):
        self.state, self.dataset = state, dataset
        self.sample_select, self.regions, self.redraw_all, self.hooks = sample_select, regions, redraw_all, hooks
        self.layers = LayerList(on_action=self._on_action, actions=[_ADD, _DELETE], multi_actions=[_DELETE],
                                margin=(4, 4), empty_text="No samples.")
        self.status = pn.pane.HTML("", styles=HINT_STYLE, sizing_mode="stretch_width", margin=(0, 5))
        self.card_items = [self.layers, self.status]
        # Deleting: asked first, as it can't be undone.
        self._pending: list[str] = []
        self.confirm_text = pn.pane.HTML("", sizing_mode="stretch_width", margin=(4, 10))
        go = pn.widgets.Button(name="Delete", button_type="danger", width=90, margin=(5, 5, 5, 10))
        cancel = pn.widgets.Button(name="Cancel", button_type="light", width=80, margin=(5, 5, 5, 0))
        go.on_click(self._on_confirm)
        cancel.on_click(lambda e: self.confirm.hide())
        self.confirm = Dialog("Delete samples", self.confirm_text, pn.Row(go, cancel, margin=0), width=420,
                              modal=True)
        sample_select.param.watch(lambda e: self.refresh(), "value")
        self.refresh()

    def refresh(self):
        ds = self.dataset
        shown = self.sample_select.value
        self.layers.items = [
            {"id": s, "name": s, "visible": s not in ds.hidden_samples, "current": s == shown,
             "note": f"{len(ds._split_indices.get(s, ())):,} cells"}
            for s in ds.sample_ids]
        self.layers.selected = [s for s in self.layers.selected if s in ds.sample_ids]

    def _on_action(self, action: str, ids: list, value):
        ds = self.dataset
        if action == "select" and len(ids) == 1:
            if self.sample_select.value != ids[0]:
                self.sample_select.value = ids[0]
        elif action == "rename" and ids:
            old, new = ids[0], str(value)

            async def rename():  # (an async function: Panel runs a lambda returning a coroutine without awaiting it)
                await self._rename(old, new)

            pn.state.execute(rename)
        elif action == "visible" and ids:
            ds.set_sample_hidden(ids[0], not value)
            self.refresh()
            if self.sample_select.value == ALL_SAMPLES:
                self.redraw_all()
        elif action == "reorder":
            ds.reorder_samples([i for i in ids if i in ds.sample_ids])
            opts = list(self.sample_select.options)
            self.sample_select.options = ([ALL_SAMPLES] if ALL_SAMPLES in opts else []) + list(ds.sample_ids)
            self.refresh()
            if self.sample_select.value == ALL_SAMPLES:
                self.redraw_all()
        elif action == _ADD:
            self.hooks["open"]("add")
        elif action == _DELETE:
            gone = [i for i in ids if i in ds.sample_ids]
            if len(gone) >= len(ds.sample_ids):
                self.status.object = "The last sample can't be deleted: open another file instead."
                return
            self._pending = gone
            names = ", ".join(f"<b>{html.escape(g)}</b>" for g in gone)
            self.confirm_text.object = (
                f"<p>Delete {names}?</p><p>{'Their' if len(gone) > 1 else 'Its'} cells are removed from the data "
                "in this window, and from every export (.h5ad, HTML, images) from now on. The file you opened "
                "isn't changed.</p><p><b>This can't be undone</b>, and the undo history is cleared.</p>")
            self.confirm.show()

    async def _rename(self, old: str, new: str):
        new = new.strip()
        if new == old:
            return
        error = sample_names.rename(self.state, {old: new})
        if error is not None:
            self.status.object = f"<b>{html.escape(error)}</b>"
            self.refresh()
            return
        state = self.state
        shown = self.sample_select.value
        async with state.busy.show("Renaming the sample...", "Rebuilding the viewer"):
            await state.busy.step_now("Opening the viewer with the new name")
            state.start_sample = new if shown == old else shown
            state.rebuild_viewer()

    async def _on_confirm(self, event):
        gone, self._pending = self._pending, []
        self.confirm.hide()
        if not gone:
            return
        state = self.state
        async with state.busy.show("Deleting samples...", ", ".join(gone)):
            for g in gone:
                self.regions.remove_sample(g)
            await state.busy.step_now("Removing their cells")
            new = await asyncio.to_thread(remove_samples, self.dataset, gone)
            await state.busy.step_now("Opening the viewer without them")
            shown = self.sample_select.value
            state.spatial = new
            state.start_sample = shown if shown in new.sample_ids or shown == ALL_SAMPLES else new.sample_ids[0]
            state.rebuild_viewer()
