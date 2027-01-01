"""Preprocessing -> Highly variable genes: how many of the most variable genes PCA / Leiden
(and so cell typing) use, with each gene's normalized dispersion against its mean expression,
those kept highlighted.

The dispersions are scanpy's: sc.pp.highly_variable_genes(flavor="seurat") on the cells'
log-normalized expression (clustering.seurat_hvg), leaving out the genes the Gene filter
does. Given n_top_genes, that flavor keeps the n genes with the highest normalized dispersion
(a gene's dispersion, normalized within the bin of genes of similar mean); the slider picks
that many from scanpy's dispersions the same way, so moving it doesn't run scanpy again. The genes chosen go into the GeneFilter
(gene_filter_controls.set_hvg), which every analysis takes its genes from."""
from __future__ import annotations

import base64
import io
from dataclasses import replace

import anndata as ad
import numpy as np
import pandas as pd
import panel as pn

from . import background, clustering, histogram, themes  # (histogram: sets matplotlib's backend)
from .color_controls import HINT_STYLE
from .tooltips import with_tooltip

#: at most this many cells (picked at random) are used to rank the genes
_MAX_CELLS = 50_000
_DEFAULT_N = 2000
_KEPT_COLOR = "#d6402b"
_OTHER_COLOR = "#9e9e9e"


class HVGControls:
    def __init__(self, state):
        self.state = state
        self.n_top = pn.widgets.IntSlider(
            name="Highly variable genes to keep", start=1, end=_DEFAULT_N, value=_DEFAULT_N, step=1,
            sizing_mode="stretch_width", disabled=True,
        )
        self._n_top_row, _ = with_tooltip(
            self.n_top, sizing_mode="stretch_width", icon_top=4,
            text="PCA, Leiden clustering and cell typing use only this many of the most variable genes "
                 "(those with the highest normalized dispersion, as scanpy's highly_variable_genes "
                 "ranks them), leaving out the genes the Gene filter does. The plot shows each gene's "
                 "normalized dispersion against its mean expression; the genes kept are in red.",
        )
        # An image (matplotlib), not a Bokeh plot: Bokeh plots aren't laid out inside the dialogs' box.
        self.plot = pn.pane.HTML("", sizing_mode="stretch_width", margin=(0, 5))
        self.info = pn.pane.HTML("", styles=HINT_STYLE, sizing_mode="stretch_width", margin=(0, 5, 4, 10))
        self._key = None  # what the ranking was made for
        self._ranked = None  # (gene names, means, normalized dispersions, order: most variable first)
        self.n_top.param.watch(lambda e: self._draw(plot=False), "value")
        self.n_top.param.watch(lambda e: (self._draw(), self._choose()), "value_throttled")
        state.gene_filter.listeners.append(self._on_gene_filter)

    def build(self) -> pn.Column:
        """The dialog's contents."""
        return pn.Column(self._n_top_row, self.info, self.plot, sizing_mode="stretch_width", margin=0)

    def _current_key(self):
        ds = self.state.spatial
        if ds is None:
            return None
        gf = replace(self.state.gene_filter.value, hvg=None)
        out = ds.left_out
        return (id(ds), gf, None if out is None else hash(np.packbits(out).tobytes()))

    def show(self):
        """Ranks the genes (again, if the data or Gene filter changed since)."""
        key = self._current_key()
        if key is None or key == self._key:
            return
        self._key = key
        ds, gene_filter = self.state.spatial, key[1]
        self.info.object = "Finding the highly variable genes (scanpy)..."
        self.n_top.disabled = True

        def compute():
            units = ds.expression()
            rows = ds.visible_cells()
            if len(rows) > _MAX_CELLS:
                rows = np.sort(np.random.default_rng(0).choice(rows, _MAX_CELLS, replace=False))
            genes = ~clustering.background_genes(ds.adata, gene_filter)
            X = units.X[rows][:, genes] if len(rows) < units.n_obs else units.X[:, genes]
            names = np.asarray(ds.adata.var_names).astype(str)[genes]
            sub = ad.AnnData(X, var=pd.DataFrame(index=names))
            df = clustering.seurat_hvg(sub)  # sc.pp.highly_variable_genes(flavor="seurat", inplace=False)
            disp = df["dispersions_norm"].to_numpy(dtype=float)
            order = np.argsort(np.where(np.isfinite(disp), -disp, np.inf), kind="stable")
            return names, df["means"].to_numpy(dtype=float), disp, order

        def apply(result):
            if key != self._key:
                return
            if result is None:
                self.info.object = "Couldn't find the highly variable genes (see the session log)."
                return
            self._ranked = result
            n = len(result[0])
            self.n_top.param.update(end=max(n, 2), value=min(self.n_top.value, n) or n, disabled=n < 2)
            self._draw()
            self._choose()

        background.run_later(compute, apply)

    def _on_gene_filter(self, gene_filter):
        # Genes left out or brought back by the Gene filter: the ranking is redone, if one was made.
        if self._ranked is not None and self._current_key() != self._key:
            self.show()

    def _chosen(self) -> np.ndarray:
        names, _, _, order = self._ranked
        return names[order[:self.n_top.value]]

    def _draw(self, plot: bool = True):
        """The count kept, and (unless `plot` is False, while the slider is dragged) the plot."""
        if self._ranked is None:
            return
        names, means, disp, order = self._ranked
        kept = np.zeros(len(names), dtype=bool)
        kept[order[:self.n_top.value]] = True
        self.info.object = f"Keeps <b>{int(kept.sum()):,}</b> of {len(names):,} genes (in red)."
        if plot:
            self.plot.object = _render(means, disp, kept)

    def _choose(self):
        if self._ranked is not None:
            self.state.gene_filter.set_hvg(frozenset(self._chosen()))


def _render(means: np.ndarray, disp: np.ndarray, kept: np.ndarray) -> str:
    """Each gene's normalized dispersion against its mean expression (log axis), those kept in red."""
    import matplotlib.pyplot as plt

    ink = themes.color("text")
    fig, ax = plt.subplots(figsize=(6.0, 3.6), dpi=100)
    finite = np.isfinite(means) & np.isfinite(disp) & (means > 0)
    for mask, color, label in ((finite & ~kept, _OTHER_COLOR, "other genes"),
                               (finite & kept, _KEPT_COLOR, f"kept ({int((finite & kept).sum()):,})")):
        ax.scatter(means[mask], disp[mask], s=5, c=color, alpha=0.75, linewidths=0, label=label, rasterized=True)
    ax.set_xscale("log")
    ax.set_xlabel("Mean expression", color=ink, fontsize=9)
    ax.set_ylabel("Normalized dispersion", color=ink, fontsize=9)
    ax.tick_params(labelsize=8, colors=ink)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("bottom", "left"):
        ax.spines[side].set_color(ink)
    legend = ax.legend(fontsize=8, frameon=False, markerscale=2, loc="upper right")
    for text in legend.get_texts():
        text.set_color(ink)
    fig.tight_layout(pad=0.4)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, transparent=True)
    plt.close(fig)
    b64 = base64.b64encode(buf.getvalue()).decode()
    return f'<img src="data:image/png;base64,{b64}" style="width:100%;height:auto;display:block" />'
