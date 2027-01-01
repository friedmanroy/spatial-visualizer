"""Widgets choosing which genes to leave out of PCA / Leiden, cell typing and the "most
expressed genes" shown on the plots - broadly expressed "background" genes (mitochondrial,
ribosomal, or detected almost everywhere), and (Preprocessing -> Gene filter) genes outside
a range of cells detected in or of total counts - shared by the landing page and the
viewer, so the choice carries over. The highly variable genes chosen in Preprocessing ->
Highly variable genes (hvg_controls) are kept here too, as part of the same GeneFilter."""
from __future__ import annotations

import html

import numpy as np
import panel as pn

from . import background, clustering, qc
from .color_controls import HINT_STYLE, keep_filled
from .range_filter import LogRangeFilter

#: how many matching gene names the summary lists before "..."
_N_SHOWN = 4


class GeneFilterControls:
    def __init__(self):
        self.mito = pn.widgets.Checkbox(name="Mitochondrial genes (MT-...)", value=True, margin=(2, 5, 0, 25))
        self.ribo = pn.widgets.Checkbox(name="Ribosomal-protein genes (RPS / RPL...)", value=False,
                                        margin=(2, 5, 0, 25))
        self.broad = pn.widgets.Checkbox(name="Genes detected almost everywhere", value=False,
                                         margin=(2, 5, 0, 25))
        self.max_detected = pn.widgets.IntInput(
            name="...in more than this % of the cells / hexagons analysed", value=90, start=10, end=100,
            step=5, sizing_mode="stretch_width", visible=False, margin=(0, 5, 2, 45),
            description="Genes this widespread mostly add ambient / housekeeping signal rather than telling cell types apart.",
        )
        self.info = pn.pane.HTML("", styles=HINT_STYLE, sizing_mode="stretch_width", margin=(0, 5, 4, 25))
        self._var_names = None
        # Called with the new clustering.GeneFilter whenever the choice changes.
        self.listeners: list = []
        # Genes outside a range (set_dataset shows the ranges; they're hidden until then).
        self.cells_range = LogRangeFilter(
            "Cells the gene is detected in", on_change=self._on_ranges,
            description="Keeps only genes detected (count > 0) in a number of cells within this range: raise "
                        "the minimum to drop genes seen in too few cells to be informative. The histogram above "
                        "shows every gene's number of cells, on a log scale; the genes kept are in blue.",
        )
        self.counts_range = LogRangeFilter(
            "Total counts of the gene", on_change=self._on_ranges,
            description="Keeps only genes whose counts summed over all cells are within this range. The "
                        "histogram above shows every gene's total, on a log scale; the genes kept are in blue.",
        )
        self.range_info = pn.pane.HTML("", styles=HINT_STYLE, sizing_mode="stretch_width", margin=(0, 5, 4, 10))
        self.ranges = pn.Column(
            pn.pane.HTML("<b>Keep genes within these ranges</b>", margin=(8, 5, 0, 5)),
            self.cells_range.layout, self.counts_range.layout, self.range_info,
            sizing_mode="stretch_width", margin=0, visible=False,
        )
        self._excluded: frozenset = frozenset()
        self._hvg: frozenset | None = None
        self._dataset = None
        self._stats_key = None  # (dataset, cells left out) the ranges' values are of
        self._range_var = None  # the genes the ranges' values are of
        self._label = "total counts"
        keep_filled(self.max_detected)
        self.broad.param.watch(lambda e: setattr(self.max_detected, "visible", e.new), "value")
        for w in (self.mito, self.ribo):
            w.param.watch(lambda e: self._update_info(), "value")
        for w in (self.mito, self.ribo, self.broad, self.max_detected):
            w.param.watch(self._notify, "value")
        self.layout = pn.Column(
            pn.pane.HTML("<b>Leave out background genes</b> (also from the most expressed genes shown)",
                         margin=(8, 5, 0, 5)),
            self.mito, self.ribo, self.broad, self.max_detected, self.info,
            self.ranges,
            sizing_mode="stretch_width", margin=0,
        )

    @property
    def value(self) -> clustering.GeneFilter:
        return clustering.GeneFilter(
            mito=self.mito.value, ribo=self.ribo.value,
            max_detected=self.max_detected.value / 100 if self.broad.value else None,
            excluded=self._excluded, hvg=self._hvg,
        )

    def set_hvg(self, genes: frozenset | None):
        """The highly variable genes PCA / Leiden use (None: they find their own)."""
        if genes != self._hvg:
            self._hvg = genes
            self._notify()

    # -- the ranges -------------------------------------------------------------------------

    def set_dataset(self, dataset):
        """Shows the ranges for `dataset`'s genes, counted over its cells not left out
        (recounted only if those changed), keeping the ranges chosen."""
        self.ranges.visible = dataset is not None
        if dataset is None:
            return
        left_out = dataset.left_out
        key = (id(dataset), None if left_out is None else int(left_out.sum()),
               None if left_out is None else hash(np.packbits(left_out).tobytes()))
        if key == self._stats_key:
            return
        self._stats_key = key
        self.range_info.object = "Counting each gene's cells and total..."
        rows = None if left_out is None else np.flatnonzero(~left_out)
        label = qc.counts_label(dataset)

        def compute():
            return qc.gene_stats(dataset, rows)

        def apply(result):
            if result is None or key != self._stats_key:
                return
            detected, totals = result
            self.counts_range.slider.name = f"Total {label} of the gene"
            self._label = f"total {label}"
            self._range_var = np.asarray(dataset.adata.var_names).astype(str)
            self.cells_range.set_values(detected)
            self.counts_range.set_values(totals)
            self._on_ranges()

        background.run_later(compute, apply)

    def _on_ranges(self):
        if self._range_var is None:
            return
        keep = self.cells_range.keep() & self.counts_range.keep()
        n, kept = len(keep), int(keep.sum())
        cells, totals = self.cells_range.describe(), self.counts_range.describe()
        limits = ([f"detected in {cells} cells"] if cells else []) + (
            [f"{self._label} {totals}"] if totals else [])
        self.range_info.object = (f"Keeps <b>{kept:,}</b> of {n:,} genes" + (
            f" ({'; '.join(limits)})" if limits else "") + ".")
        excluded = frozenset(self._range_var[~keep])
        if excluded != self._excluded:
            self._excluded = excluded
            self._notify()

    def _notify(self, *events):
        value = self.value
        for listener in self.listeners:
            listener(value)

    def set_genes(self, var_names):
        """Lists which of this dataset's genes the mitochondrial / ribosomal options match."""
        self._var_names = np.asarray([str(v) for v in var_names])
        self._update_info()

    def _update_info(self):
        if self._var_names is None:
            return
        parts = []
        for on, name, prefixes in ((self.mito.value, "mitochondrial", clustering.MITO_PREFIXES),
                                   (self.ribo.value, "ribosomal", clustering.RIBO_PREFIXES)):
            if not on:
                continue
            upper = np.char.upper(self._var_names)
            hits = self._var_names[np.any([np.char.startswith(upper, p) for p in prefixes], axis=0)]
            listed = ", ".join(html.escape(g) for g in hits[:_N_SHOWN]) + (", ..." if len(hits) > _N_SHOWN else "")
            parts.append(f"{len(hits)} {name}" + (f" ({listed})" if len(hits) else ""))
        self.info.object = ("Leaves out " + "; ".join(parts) + " genes in this data.") if parts else ""
