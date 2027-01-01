"""Preprocessing -> Cell filter: keeps only cells whose number of genes detected, total counts
and % of counts from mitochondrial, ribosomal and hemoglobin genes (qc.GENE_GROUPS) are within
ranges, each a double-ended slider over the cells' histogram. Cells
outside are left out of every sample, view, analysis and export, like erased cells, but
kept apart from those (Dataset.filtered): widening the ranges brings them back."""
from __future__ import annotations

import numpy as np
import panel as pn

from . import background, qc
from .color_controls import HINT_STYLE
from .range_filter import LogRangeFilter


#: what each group's genes are, for the sliders' tooltips
_GENE_HINT = {"mitochondrial": "MT-...", "ribosomal": "RPS... / RPL...",
              "hemoglobin": "HBA, HBB, HBD, HBG... - not HBP1 or HBEGF"}


class CellFilterControls:
    def __init__(self, state):
        self.state = state
        self.genes_range = LogRangeFilter(
            "Genes detected in the cell", on_change=self._apply,
            description="Keeps only cells with a number of genes detected (count > 0) within this range: raise "
                        "the minimum to drop empty or damaged cells, lower the maximum to drop likely doublets. "
                        "The histogram above shows every cell's number, on a log scale; the cells kept are in "
                        "blue. Cells left out are hidden everywhere (like erased cells) until the range is widened.",
        )
        self.counts_range = LogRangeFilter(
            "Total counts of the cell", on_change=self._apply,
            description="Keeps only cells whose summed counts are within this range. The histogram above shows "
                        "every cell's total, on a log scale; the cells kept are in blue.",
        )
        why = {
            "mitochondrial": "a high share marks damaged or dying cells, whose cytoplasmic RNA leaked out",
            "ribosomal": "an unusual share can mark low-quality cells, or a technical bias",
            "hemoglobin": "a high share marks red blood cells, or ambient RNA from them",
        }
        self.group_ranges = {
            group: LogRangeFilter(
                f"% of counts from {group} genes", on_change=self._apply, log=False,
                description=f"Keeps only cells whose share of counts from {group} genes "
                            f"({_GENE_HINT[group]}) is within this range: {why[group]}. The histogram above "
                            "shows every cell's share; the cells kept are in blue.",
            )
            for group in qc.GENE_GROUPS
        }
        for f in self.group_ranges.values():
            f.layout.visible = False  # until this data is known to have the group's genes
        self.missing = pn.pane.HTML("", styles=HINT_STYLE, sizing_mode="stretch_width", margin=(0, 5, 0, 10))
        self.info = pn.pane.HTML("", styles=HINT_STYLE, sizing_mode="stretch_width", margin=(0, 5, 4, 10))
        self.layout = pn.Column(self.genes_range.layout, self.counts_range.layout,
                                *(f.layout for f in self.group_ranges.values()), self.missing, self.info,
                                sizing_mode="stretch_width", margin=0)
        self._dataset = None
        self._label = "total counts"

    def show(self):
        """Counts the cells' genes and totals (once per dataset) for the histograms."""
        dataset = self.state.spatial
        if dataset is None or dataset is self._dataset:
            return
        self._dataset = dataset
        self.info.object = "Counting each cell's genes and total..."
        label = qc.counts_label(dataset)

        def compute():
            genes, totals = qc.cell_stats(dataset)
            return genes, totals, qc.cell_group_percents(dataset, totals)

        def apply(result):
            if result is None or dataset is not self._dataset:
                return
            genes, totals, percents = result
            for group, values in percents.items():
                f = self.group_ranges[group]
                f.layout.visible = values is not None
                if values is not None:
                    f.set_values(values)
                elif f._log is not None:  # (none in this data: nothing left out for it)
                    f.reset()
            absent = [g for g, v in percents.items() if v is None]
            self.missing.object = (f"No {' or '.join(absent)} genes in this data." if absent else "")
            self.counts_range.slider.name = f"Total {label} of the cell"
            self._label = f"total {label}"
            self.genes_range.set_values(genes)
            self.counts_range.set_values(totals)
            self._apply()

        background.run_later(compute, apply)

    def _apply(self):
        """Leaves out the cells outside the ranges (if that changed), and redraws."""
        dataset = self._dataset
        if dataset is None or dataset is not self.state.spatial:
            return
        keep = self.genes_range.keep() & self.counts_range.keep()
        if len(keep) != dataset.adata.n_obs:
            return
        groups = {g: f for g, f in self.group_ranges.items() if f.layout.visible}
        for f in groups.values():
            part = f.keep()
            if len(part) == len(keep):
                keep &= part
        n, kept = len(keep), int(keep.sum())
        genes, totals = self.genes_range.describe(), self.counts_range.describe()
        limits = ([f"{genes} genes"] if genes else []) + ([f"{self._label} {totals}"] if totals else []) + [
            f"{text} {g}" for g, f in groups.items() if (text := f.describe())]
        self.info.object = (f"Keeps <b>{kept:,}</b> of {n:,} cells" + (f" ({'; '.join(limits)})" if limits else "")
                            + ("" if kept else ". <b>No cells are left</b> - widen a range") + ".")
        old = dataset.filtered
        new = None if kept == n else ~keep
        if (old is None and new is None) or (old is not None and new is not None and np.array_equal(old, new)):
            return
        if not kept:  # an empty view would break the plots: keep the last cells shown
            return
        dataset.set_filtered(new)
        with pn.io.hold():
            for listener in self.state.erase_listeners:
                listener()
        # The gene filter's numbers are counted over the cells kept: recounted when shown.
        if self.state.gene_filter is not None and self.state.gene_filter.ranges.visible:
            self.state.gene_filter.set_dataset(dataset)
