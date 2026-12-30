"""Saving the open data as one standalone .html file: the samples' coarse hexagons, colored in
the browser by any gene, by the pathways and fields chosen at export, with pan, zoom, hover and
a sample picker - no server, no internet connection.

Nothing in the file computes anything new: every value is worked out here, at export time, the
way the Spatial tab shows hexagons (Dataset.bin_gene_values, score_pathway_bins, majority
categories), with the hexagon filter and normalization in use now.

Hexagons: one display level per sample (Dataset.hex_levels), the finest whose analysed
hexagons are at most `max_hexagons` - or, with a size limit, the finest that keeps the whole
file under it. Genes: per sample and gene, the hexagons' values quantized to one byte and
zlib-compressed; the page unpacks a gene only when it's picked (DecompressionStream).

Used by the Spatial tab's "Export HTML…" button (html_export_dialog) and the command line
(`spatial-visualizer export-html`, cli.py).
"""
from __future__ import annotations

import base64
import datetime
import html
import json
import zlib
from dataclasses import dataclass, field
from importlib import resources

import numpy as np
import scipy.sparse as sp

from . import clustering, colors as colors_mod, sample_grid, spatial_plot
from . import pathways as pathways_mod
from .version import APP_NAME_AND_VERSION

#: hexagons per sample at most, unless chosen otherwise
DEFAULT_MAX_HEXAGONS = 25_000
#: the size limit offered when one is chosen instead (MB)
DEFAULT_MAX_MEGABYTES = 50.0
#: hexagon levels with more analysed hexagons than this are never exported (a size limit
#: alone would otherwise measure levels of millions of hexagons)
MAX_HEXAGONS_CEILING = 500_000
#: genes measured to estimate a level's size (evenly spaced over the exported genes)
_ESTIMATE_GENES = 200
#: dense matrices are pooled this many genes at a time (memory)
_GENE_BLOCK = 1024
#: zlib level of the genes' chunks
_ZLIB_LEVEL = 6
#: what Bokeh's JavaScript, the page and the gene names add, roughly (bytes per gene name)
_NAME_BYTES = 12
#: the page's resources: Bokeh's core and WebGL bundles (no widgets: the controls are plain HTML)
_BOKEH_COMPONENTS = ["bokeh", "bokeh-gl"]


def _no_report(text: str):
    pass


@dataclass
class ExportOptions:
    samples: list[str] | None = None  # None: every sample
    max_hexagons: int | None = DEFAULT_MAX_HEXAGONS  # per sample; ignored if max_megabytes is set
    max_megabytes: float | None = None  # the whole file at most this big (MB)
    fields: list[str] | None = None  # None: every field the viewer offers
    pathways: list[str] | None = None  # None: every pathway with at least 2 matching genes
    drop_background_genes: bool = False  # leave out what the gene filter calls background
    # (name, color, sample, [(xs, ys), ...]) of the region outlines to include
    regions: list[tuple[str, str, str, list]] = field(default_factory=list)
    # sample -> (x0, x1, y0, y1): only the hexagons in this area of the sample (the Export area tool)
    crop: dict[str, tuple] = field(default_factory=dict)
    # sample -> [(x, y, text, font size px, color)]: the Text tool's labels
    texts: dict[str, list] = field(default_factory=dict)


@dataclass
class LevelChoice:
    """The hexagon level exported for one sample."""
    sample: str
    idx: np.ndarray  # the sample's cells (obs rows)
    level: object  # hexbin.HexBinning
    kept: np.ndarray  # boolean mask over the level's hexagons: those exported


# ---- what's exported ---------------------------------------------------------------

def width_factor(dataset) -> float:
    """The analysis hexagons' width (cell spacings) the exported levels are built over."""
    return dataset.analysis_width or dataset.default_hex_factor()


def export_genes(dataset, options: ExportOptions) -> np.ndarray:
    """Column indices (of var_names) of the genes exported."""
    if not options.drop_background_genes:
        return np.arange(dataset.adata.n_vars)
    if dataset.gene_filter is None:
        dataset.gene_filter = clustering.GeneFilter()
    return np.flatnonzero(~dataset.background_mask())


def export_fields(dataset, options: ExportOptions) -> list[str]:
    offered = dataset.field_options()
    if options.fields is None:
        return offered
    return [f for f in options.fields if f in offered]


def export_pathways(dataset, pathways: dict, options: ExportOptions) -> tuple[list[str], list[str]]:
    """(pathways exported, those skipped for matching fewer than 2 genes)."""
    names = list(pathways) if options.pathways is None else [p for p in options.pathways if p in pathways]
    ok = [n for n in names if pathways_mod.pathway_genes(dataset, n, pathways) is not None]
    return ok, [n for n in names if n not in ok]


def _samples(dataset, options: ExportOptions) -> list[str]:
    if options.samples is None:
        return list(dataset.sample_ids)
    return [s for s in dataset.sample_ids if s in options.samples]


def _all_levels(dataset, sid: str) -> list[tuple[object, np.ndarray]]:
    """(level, kept mask) of every hexagon level of the sample, finest first, up to the
    coarsest hexbin makes; levels above MAX_HEXAGONS_CEILING are left out."""
    idx = dataset.sample_indices(sid)
    out = []
    for level in dataset.hex_levels(sid, width_factor(dataset), 1):
        if level.n_bins > 4 * MAX_HEXAGONS_CEILING:  # not worth testing which are kept
            continue
        kept = dataset.kept_bins(idx, level)
        if kept.sum() <= MAX_HEXAGONS_CEILING:
            out.append((level, kept))
    return out


def choose_levels(dataset, samples: list[str], cap: int) -> list[LevelChoice]:
    """Per sample, the finest level with at most `cap` exported hexagons (else the coarsest)."""
    out = []
    for sid in samples:
        levels = _all_levels(dataset, sid)
        if not levels:
            raise ValueError(f"Sample {sid} has too many hexagons to export at any level.")
        level, kept = next(((lv, k) for lv, k in levels if k.sum() <= cap), levels[-1])
        out.append(LevelChoice(sid, dataset.sample_indices(sid), level, kept))
    return out


# ---- gene values ------------------------------------------------------------------

def _matrix(dataset):
    """(the matrix hexagons pool, whether it holds counts to sum), CSR if sparse."""
    summed = dataset.counts is not None
    X = dataset.counts if summed else dataset.adata.X
    if sp.issparse(X) and X.format != "csr":
        X = sp.csr_matrix(X)
    return X, summed


def pooled_values(dataset, choice: LevelChoice, X=None, cols: np.ndarray | None = None):
    """(exported hexagons x genes `cols`, or all) values as Dataset.bin_gene_values gives them:
    with counts kept, each hexagon's summed counts of the gene, over its summed total and
    scaled to the median total of the exported hexagons if hex_filter.normalize, log1p'd;
    otherwise its cells' mean. CSC float32 for a sparse matrix, else a dense float32 array."""
    if X is None:
        X, summed = _matrix(dataset)
    else:
        summed = dataset.counts is not None
    if cols is not None:
        X = X[:, cols]
    rows = np.flatnonzero(choice.kept)
    level = choice.level
    weights = (level.sum_matrix if summed else level.mean_matrix)[rows]
    parts = clustering.pool_chunks(X, choice.idx, weights)
    dense = not sp.issparse(X)
    pooled = (np.vstack(parts).astype(np.float32, copy=False) if dense
              else sp.csr_matrix(clustering._stack_csr(parts, X.shape[1]), dtype=np.float32))
    if summed:
        if dataset.hex_filter.normalize:
            totals = level.sum(dataset.cell_totals()[choice.idx])[rows]
            target = float(np.median(totals[totals > 0])) if (totals > 0).any() else 1.0
            with np.errstate(divide="ignore"):
                scale = np.where(totals > 0, target / totals, 0.0).astype(np.float32)
            pooled = pooled * scale[:, None] if dense else sp.csr_matrix(sp.diags(scale) @ pooled)
        if dense:
            np.log1p(pooled, out=pooled)
        else:
            pooled.data = np.log1p(pooled.data)
    return pooled if dense else pooled.tocsc()


def _quantize(column: np.ndarray) -> tuple[np.ndarray, float, float]:
    """(uint8 codes, low, high): decoded as low + code / 255 * (high - low). For values never
    below 0, low is 0, 0 stays exactly 0 and anything above it gets at least code 1."""
    lo = min(float(column.min()), 0.0) if column.size else 0.0
    hi = float(column.max()) if column.size else 0.0
    if hi <= lo:
        return np.zeros(len(column), dtype=np.uint8), lo, lo
    if lo == 0.0:
        q = np.where(column > 0, np.clip(np.rint(column / hi * 255), 1, 255), 0)
    else:
        q = np.rint((column - lo) / (hi - lo) * 255)
    return q.astype(np.uint8), lo, hi


def _dense_column(m, j: int) -> np.ndarray:
    if not sp.issparse(m):
        return np.ascontiguousarray(m[:, j], dtype=np.float32)
    out = np.zeros(m.shape[0], dtype=np.float32)
    start, end = m.indptr[j], m.indptr[j + 1]
    out[m.indices[start:end]] = m.data[start:end]
    return out


def _encode_genes(pooled) -> tuple[list[bytes], np.ndarray, np.ndarray]:
    """(per gene: its compressed codes, lows, highs) of one sample's pooled values."""
    n = pooled.shape[1]
    chunks, lows, highs = [], np.zeros(n, dtype=np.float32), np.zeros(n, dtype=np.float32)
    for j in range(n):
        q, lows[j], highs[j] = _quantize(_dense_column(pooled, j))
        chunks.append(zlib.compress(q.tobytes(), _ZLIB_LEVEL))
    return chunks, lows, highs


def encode_sample(dataset, choice: LevelChoice, X, genes: np.ndarray) -> tuple[list[bytes], np.ndarray, np.ndarray]:
    """_encode_genes of the sample's pooled `genes` - a dense matrix a block of genes at a time."""
    if sp.issparse(X):
        all_genes = len(genes) == X.shape[1] and np.array_equal(genes, np.arange(X.shape[1]))
        return _encode_genes(pooled_values(dataset, choice, X, None if all_genes else genes))
    chunks, lows, highs = [], [], []
    for start in range(0, len(genes), _GENE_BLOCK):
        c, lo, hi = _encode_genes(pooled_values(dataset, choice, X, genes[start:start + _GENE_BLOCK]))
        chunks += c
        lows.append(lo), highs.append(hi)
    return (chunks, np.concatenate(lows) if lows else np.zeros(0, np.float32),
            np.concatenate(highs) if highs else np.zeros(0, np.float32))


# ---- size ---------------------------------------------------------------------------

def _b64_size(n_bytes: float) -> float:
    return 4 * np.ceil(n_bytes / 3)


def bokeh_js_bytes() -> int:
    from bokeh.resources import Resources
    return sum(len(s) for s in Resources(mode="inline", components=_BOKEH_COMPONENTS).js_raw)


class SizeEstimator:
    """Estimates of the file's size for a choice of levels. A level's gene chunks are measured
    on _ESTIMATE_GENES genes and scaled up; measurements are kept, so trying other levels of
    the same samples only measures what's new."""

    def __init__(self, dataset, genes: np.ndarray, n_pathways: int, n_fields: int):
        self.dataset = dataset
        self.genes = genes
        self.n_pathways, self.n_fields = n_pathways, n_fields
        self._per_gene: dict[tuple[str, int], float] = {}  # (sample, id(level)) -> bytes per gene
        self._X = None
        self._fixed = bokeh_js_bytes() + 40_000 + len(genes) * _NAME_BYTES

    def _gene_bytes(self, choice: LevelChoice) -> float:
        key = (choice.sample, id(choice.level))
        if key not in self._per_gene:
            if self._X is None:
                self._X, _ = _matrix(self.dataset)
            n = len(self.genes)
            pick = self.genes[np.unique(np.linspace(0, n - 1, min(n, _ESTIMATE_GENES)).astype(int))] if n else self.genes
            chunks, _, _ = encode_sample(self.dataset, choice, self._X, pick)
            self._per_gene[key] = float(np.mean([_b64_size(len(c)) + 3 for c in chunks])) if chunks else 0.0
        return self._per_gene[key]

    def estimate(self, choices: list[LevelChoice]) -> float:
        """The file's size in bytes, roughly."""
        n_hex = sum(int(c.kept.sum()) for c in choices)
        genes = sum(self._gene_bytes(c) for c in choices) * len(self.genes)
        # Geometry (x, y, radius, sample, count), pathways (float32), fields (codes + share or mean),
        # every sample's gene scales (2 float32 per gene).
        per_hex = 4 * 3 + 2 + 4 + 4 * self.n_pathways + 6 * self.n_fields
        scales = len(choices) * len(self.genes) * 8
        return self._fixed + genes + _b64_size(n_hex * per_hex + scales)


def plan_levels(dataset, options: ExportOptions, estimator: SizeEstimator,
                report=_no_report) -> tuple[list[LevelChoice], float]:
    """(the level exported for each sample, the estimated file size in bytes): by
    `options.max_hexagons`, or - with `options.max_megabytes` - the finest levels, under one
    cap on the hexagons per sample, whose estimate fits (the coarsest if none does)."""
    samples = _samples(dataset, options)
    if not samples:
        raise ValueError("No samples chosen to export.")
    if options.max_megabytes is None:
        choices = choose_levels(dataset, samples, options.max_hexagons or DEFAULT_MAX_HEXAGONS)
        return choices, estimator.estimate(choices)
    limit = options.max_megabytes * 1e6
    caps = sorted({int(k.sum()) for sid in samples for _, k in _all_levels(dataset, sid)}, reverse=True)
    choices = None
    for cap in caps:
        report(f"Estimating the file size at {cap:,} hexagons per sample at most")
        choices = choose_levels(dataset, samples, cap)
        size = estimator.estimate(choices)
        if size <= limit:
            return choices, size
    return choices, estimator.estimate(choices)


# ---- building the page's data ----------------------------------------------------------

def _b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode("ascii")


def _pathway_values(dataset, name: str, pathways: dict, choice: LevelChoice) -> np.ndarray:
    """The pathway's score per exported hexagon, as the Spatial tab shows hexagons
    (ColorControls._bin_pathway_values): on the analysis hexagons' pooled profiles, averaged
    up to a coarser level; or the mean of the cells' scores."""
    level = choice.level
    if dataset.pools_hexagons:
        base = level.base or level
        scores = pathways_mod.score_pathway_bins(dataset, name, pathways, choice.idx, base)
        if level.base is not None:
            per_cell = scores[base.cell_bin]
            scores = level.mean(per_cell, np.isfinite(per_cell))
    else:
        scores = level.mean(pathways_mod.score_pathway(dataset, name, pathways)[choice.idx])
    return np.asarray(scores, dtype=np.float32)[choice.kept]


def _field_values(dataset, name: str, choice: LevelChoice) -> tuple[np.ndarray, np.ndarray]:
    """(code per exported hexagon, -1 for none; its share for a category) - or, for a
    continuous field, (0, or -1 without a value; its cells' mean) - as the Spatial tab shows
    hexagons with every category selected."""
    spec = dataset.classify(name)
    level, idx = choice.level, choice.idx
    codes = spec.codes[idx].astype(np.int32)
    if spec.kind == "continuous":
        values = spec.values[idx]
        means = level.mean(values, np.isfinite(values))[choice.kept]
        return np.where(np.isfinite(means), 0, -1).astype(np.int16), means.astype(np.float32)
    majority, share = level.majority_share(codes)
    return majority[choice.kept].astype(np.int16), share[choice.kept].astype(np.float32)


def _common_scale(dataset, samples: list[str]) -> float | None:
    """The exported samples' µm per coordinate unit, if known and the same for all of them."""
    scales = {dataset.sample_um_per_unit(s) for s in samples}
    scales = {None if v is None else round(v, 9) for v in scales}
    return scales.pop() if len(scales) == 1 else None


def build_export(dataset, pathways: dict, options: ExportOptions, report=_no_report) -> dict:
    """Everything the page shows, as JSON-ready data (see html_export.js for its layout)."""
    genes = export_genes(dataset, options)
    field_names = export_fields(dataset, options)
    pathway_names, skipped = export_pathways(dataset, pathways, options)
    estimator = SizeEstimator(dataset, genes, len(pathway_names), len(field_names))
    report("Choosing the hexagons")
    choices, estimate = plan_levels(dataset, options, estimator, report)
    for c in choices:  # only what's in a sample's export area, if it has one
        box = options.crop.get(c.sample)
        if box is not None:
            x0, x1, y0, y1 = box
            centers = c.level.centers
            c.kept = c.kept & (centers[:, 0] >= x0) & (centers[:, 0] <= x1) & (centers[:, 1] >= y0) & \
                (centers[:, 1] <= y1)

    def laid_out(c):
        xy = np.asarray(dataset.sample_coords(c.sample))[:, :2]
        box = options.crop.get(c.sample)
        if box is not None:
            inside = (xy[:, 0] >= box[0]) & (xy[:, 0] <= box[1]) & (xy[:, 1] >= box[2]) & (xy[:, 1] <= box[3])
            xy = xy[inside] if inside.any() else xy
        return xy

    # The samples side by side, as "All samples" shows them.
    grid = sample_grid.layout([(c.sample, laid_out(c)) for c in choices])
    labels = {name: (x, y, w) for name, x, y, w in grid.labels}
    xs, ys, radii, sample_of, counts, samples = [], [], [], [], [], []
    start = 0
    for i, c in enumerate(choices):
        centers = c.level.centers[c.kept] + grid.offsets[c.sample]
        n = len(centers)
        xs.append(centers[:, 0]), ys.append(centers[:, 1])
        radii.append(np.full(n, c.level.width / np.sqrt(3)))
        sample_of.append(np.full(n, i)), counts.append(c.level.counts[c.kept])
        r = c.level.width / np.sqrt(3)
        lx, ly, lw = labels[c.sample]
        samples.append({
            "name": str(c.sample), "start": start, "n": n,
            "edge": float(f"{r:.4g}"),
            "box": [float(centers[:, 0].min() - r), float(centers[:, 0].max() + r),
                    float(centers[:, 1].min() - r), float(centers[:, 1].max() + r)] if n else [0, 1, 0, 1],
            "label": [lx, ly, lw],
        })
        start += n
    data = {
        "samples": samples,
        "band": grid.band,
        "x": _b64(np.concatenate(xs).astype(np.float32)),
        "y": _b64(np.concatenate(ys).astype(np.float32)),
        "r": _b64(np.concatenate(radii).astype(np.float32)),
        "sample": _b64(np.concatenate(sample_of).astype(np.uint16)),
        "count": _b64(np.concatenate(counts).astype(np.int32)),
        # µm per coordinate unit, for the scale bar (None: unknown, or samples at different scales)
        "um_per_unit": _common_scale(dataset, [c.sample for c in choices]),
    }

    # Genes, sample by sample (one sample's pooled matrix in memory at a time).
    X, _ = _matrix(dataset)
    gene_data = {"names": [str(g) for g in dataset.adata.var_names[genes]], "chunks": [], "lo": [], "hi": []}
    for i, c in enumerate(choices, 1):
        report(f"Pooling and compressing {len(genes):,} genes over the {int(c.kept.sum()):,} hexagons of {c.sample} "
               f"(sample {i} of {len(choices)})")
        chunks, lows, highs = encode_sample(dataset, c, X, genes)
        gene_data["chunks"].append([base64.b64encode(ch).decode("ascii") for ch in chunks])
        gene_data["lo"].append(_b64(lows))
        gene_data["hi"].append(_b64(highs))
    data["genes"] = gene_data

    data["pathways"] = []
    for i, name in enumerate(pathway_names, 1):
        report(f"Scoring pathway {i} of {len(pathway_names)}: {name}")
        values = np.concatenate([_pathway_values(dataset, name, pathways, c) for c in choices])
        data["pathways"].append({"name": name, "values": _b64(values.astype(np.float32))})

    data["fields"] = []
    for name in field_names:
        report(f"Adding the field {name}")
        spec = dataset.classify(name)
        parts = [_field_values(dataset, name, c) for c in choices]
        continuous = spec.kind == "continuous"
        entry = {
            "name": name, "continuous": continuous,
            "categories": [str(c) for c in spec.categories],
            "colors": [colors_mod._to_rgb_hex(spec.colors.get(c, colors_mod.GRAY)) for c in spec.categories],
            "codes": _b64(np.concatenate([p[0] for p in parts])),
            ("means" if continuous else "share"): _b64(np.concatenate([p[1] for p in parts])),
        }
        if continuous:
            # Its palette as chosen in the viewer, and the automatic range over the cells
            # (colors.continuous_range): of all exported samples, and of each.
            saved = dataset.color_cache.get_palette(name) if dataset.color_cache is not None else None
            palette, reverse = saved or (colors_mod.DEFAULT_PALETTE, False)
            diverging = palette in colors_mod.DIVERGING
            entry["palette"] = colors_mod.palette_hex(palette, reverse)
            entry["range"] = colors_mod.continuous_range(
                np.concatenate([spec.values[c.idx] for c in choices]), diverging)
            entry["sample_ranges"] = [colors_mod.continuous_range(spec.values[c.idx], diverging) for c in choices]
        data["fields"].append(entry)

    exported = {c.sample for c in choices}
    data["regions"] = [
        {"name": name, "color": color, "sample": str(sample),
         "polygons": [[[float(x + grid.offsets[sample][0]) for x in pxs],
                       [float(y + grid.offsets[sample][1]) for y in pys]] for pxs, pys in polygons]}
        for name, color, sample, polygons in options.regions if sample in exported and polygons
    ]
    data["texts"] = [
        {"x": float(x + grid.offsets[sample][0]), "y": float(y + grid.offsets[sample][1]), "text": str(text),
         "size": f"{int(size)}px", "color": str(color)}
        for sample, labels in options.texts.items() if sample in exported for x, y, text, size, color in labels
    ]
    data["meta"] = {
        "title": dataset.name,
        "created": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
        "app": APP_NAME_AND_VERSION,
        "normalize": bool(dataset.hex_filter.normalize) if dataset.counts is not None else None,
        "summed": dataset.counts is not None,
        "n_genes": len(genes), "n_hexagons": start,
        "skipped_pathways": skipped,
        "estimate": estimate,
        "bg_field": spatial_plot.BG_FIELD, "bg_expression": spatial_plot.BG_EXPRESSION,
        "gray": colors_mod.GRAY,
    }
    return data


# ---- the page ---------------------------------------------------------------------------

_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>__TITLE__</title>
<style>__CSS__</style>
__BOKEH_JS__
</head>
<body>
<div id="sv-app">
  <aside id="sv-side"></aside>
  <main id="sv-main">__PLOT_DIV__</main>
</div>
<script type="application/json" id="sv-data">__DATA__</script>
__PLOT_SCRIPT__
<script>__APP_JS__</script>
</body>
</html>
"""


def _figure(data: dict):
    """The Bokeh plot: the hexagons (colored by the page), sample names and region outlines."""
    from bokeh.models import ColumnDataSource, HoverTool, WheelZoomTool
    fig = spatial_plot.make_figure("")
    fig.title.visible = False
    fig.min_border = 0
    fig.toolbar.logo = None
    fig.toolbar.active_scroll = fig.select_one(WheelZoomTool)
    hexes = ColumnDataSource(data={"x": [], "y": [], "r": [], "fill_color": [], "hv": []}, name="sv_hexes")
    renderer = fig.ngon(x="x", y="y", radius="r", n=6, fill_color="fill_color", line_color=None, source=hexes,
                        name="sv_hex_renderer")
    fig.add_tools(HoverTool(renderers=[renderer], tooltips="<div style='font-size:12px'>@hv{safe}</div>"))
    multi = len(data["samples"]) > 1
    names = ColumnDataSource(data={
        "x": [s["label"][0] for s in data["samples"]] if multi else [],
        "y": [s["label"][1] for s in data["samples"]] if multi else [],
        "text": [s["name"] for s in data["samples"]] if multi else [],
    })
    fig.text(x="x", y="y", text="text", source=names, text_align="center", text_baseline="middle",
             text_font_size="14px", text_color="#333333")
    regions = ColumnDataSource(data={"xs": [], "ys": [], "color": []}, name="sv_regions")
    fig.multi_line(xs="xs", ys="ys", line_color="color", line_width=2, source=regions, name="sv_region_renderer")
    texts = data.get("texts") or []
    if texts:  # the Text tool's labels, where they were placed
        labels = ColumnDataSource(data={k: [t[k] for t in texts] for k in ("x", "y", "text", "size", "color")})
        fig.text(x="x", y="y", text="text", source=labels, text_color="color", text_font_size="size",
                 text_align="left", text_baseline="middle", text_font_style="bold")
    if data.get("um_per_unit"):  # under the plot, following its zoom
        spatial_plot.set_scale_bar(spatial_plot.add_scale_bar(fig, outside=True), data["um_per_unit"])
    return fig


def write_html(data: dict, path: str, report=_no_report) -> int:
    """Writes the page to `path`; returns its size in bytes."""
    from bokeh.embed import components
    from bokeh.resources import Resources
    report("Writing the page")
    fig = _figure(data)
    script, div = components(fig)
    bokeh_js = Resources(mode="inline", components=_BOKEH_COMPONENTS).render_js()
    static = resources.files("viewer")
    page = (_PAGE
            .replace("__TITLE__", html.escape(f"{data['meta']['title']} - Spatial Visualizer"))
            .replace("__CSS__", (static / "html_export.css").read_text(encoding="utf-8"))
            .replace("__BOKEH_JS__", bokeh_js)
            .replace("__PLOT_DIV__", div)
            .replace("__PLOT_SCRIPT__", script)
            .replace("__APP_JS__", (static / "html_export.js").read_text(encoding="utf-8")))
    # The data last: it's by far the largest, and must not be searched for placeholders.
    before, after = page.split("__DATA__")
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    with open(path, "w", encoding="utf-8") as f:
        f.write(before)
        f.write(payload)
        f.write(after)
    return len(before.encode()) + len(payload) + len(after.encode())


def export(dataset, pathways: dict, options: ExportOptions, path: str, report=_no_report) -> dict:
    """Builds and writes the page; returns its meta (with the file's `size` in bytes)."""
    data = build_export(dataset, pathways, options, report)
    meta = dict(data["meta"])
    meta["size"] = write_html(data, path, report)
    meta["samples"] = len(data["samples"])
    meta["n_pathways"] = len(data["pathways"])
    meta["n_fields"] = len(data["fields"])
    return meta
