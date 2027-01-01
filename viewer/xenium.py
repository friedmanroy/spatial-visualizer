"""Reading a 10x Genomics Xenium output folder (the one holding `experiment.xenium`).

The cells - Xenium's segmentation, with each cell's transcripts already counted per gene in
`cell_feature_matrix.h5` - become the viewer's AnnData: positions from `cells.parquet` in
microns, the gene expression panel only (control probes and codewords left out), and Xenium's
own graph clustering and UMAP when the run has them. uns['xenium']['path'] remembers the
folder, so the Spatial tab can also show (XeniumRun) the cell and nucleus outlines, the
transcripts and the morphology image pyramid - all in the same micron coordinates:

- outlines: `cell_boundaries.parquet` / `nucleus_boundaries.parquet`, one polygon per cell
  (or nucleus), read once and looked up per cell;
- transcripts: `transcripts.parquet`, the gene-panel transcripts with qv >= MIN_QV, indexed
  once into the cache folder (xy + gene, sorted into tiles) so a view's transcripts are read
  without loading them all;
- morphology: `morphology_focus/` (one OME-TIFF per stain, Xenium Onboard Analysis 2+) or
  `morphology_focus.ome.tif` (all stains in one file), pyramids read tile by tile (ome_tiff).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading

import numpy as np
import pandas as pd

from . import ome_tiff
from .cache import CACHE_DIR

EXPERIMENT_FILE = "experiment.xenium"
#: transcripts below this Phred quality score are left out, as Xenium itself does in its counts
MIN_QV = 20.0
#: the transcript index's tiles: about this many across the sample's longest side
_INDEX_TILES = 160
#: raised when the transcript index layout changes, so older indexes are built again
_INDEX_VERSION = 2  # 2: z (depth) kept too


def xenium_dir(path: str) -> str | None:
    """The Xenium output folder `path` is, or holds `experiment.xenium` of; None if neither."""
    path = os.path.abspath(os.path.expanduser(path))
    if os.path.isdir(path) and os.path.isfile(os.path.join(path, EXPERIMENT_FILE)):
        return path
    if os.path.isfile(path) and path.endswith(".xenium"):
        return os.path.dirname(path)
    return None


def is_xenium(path: str) -> bool:
    return xenium_dir(path) is not None


def _experiment(folder: str) -> dict:
    try:
        with open(os.path.join(folder, EXPERIMENT_FILE)) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}


def read_xenium(path: str, report=None):
    """The cells of the Xenium output folder `path` as an AnnData (see the module docstring);
    also indexes its transcripts the first time (into the cache folder)."""
    import anndata as ad
    import pyarrow.parquet as pq
    import scanpy as sc

    report = report or (lambda text: None)
    folder = xenium_dir(path)
    if folder is None:
        raise ValueError(f"{path} isn't a Xenium output folder (no {EXPERIMENT_FILE} in it)")
    experiment = _experiment(folder)
    report("Reading the cell x gene counts (cell_feature_matrix)")
    h5 = os.path.join(folder, "cell_feature_matrix.h5")
    if os.path.exists(h5):
        adata = sc.read_10x_h5(h5, gex_only=False)
    else:
        adata = sc.read_10x_mtx(os.path.join(folder, "cell_feature_matrix"), gex_only=False)
    if "feature_types" in adata.var:
        adata = adata[:, adata.var["feature_types"] == "Gene Expression"].copy()
    adata.var_names_make_unique()
    adata.var = adata.var.drop(columns=[c for c in ("feature_types", "genome") if c in adata.var])

    report("Reading the cells' positions (cells.parquet)")
    cells_path = os.path.join(folder, "cells.parquet")
    if os.path.exists(cells_path):
        cells = pq.read_table(cells_path).to_pandas()
    else:
        cells = pd.read_csv(os.path.join(folder, "cells.csv.gz"))
    cells["cell_id"] = cells["cell_id"].astype(str)
    cells = cells.set_index("cell_id").reindex(adata.obs_names.astype(str))
    adata.obsm["spatial"] = cells[["x_centroid", "y_centroid"]].to_numpy(dtype=float)
    obs = cells.drop(columns=["x_centroid", "y_centroid"])
    for col in obs.columns:
        if obs[col].dtype == object or str(obs[col].dtype) in ("string", "str", "large_string"):
            obs[col] = obs[col].astype(str).astype("category")
    obs.index = adata.obs_names
    adata.obs = obs

    _add_xenium_analysis(adata, folder)
    adata.uns["xenium"] = {
        "path": folder,
        "pixel_size": float(experiment.get("pixel_size", 0.2125)),
        "run_name": str(experiment.get("run_name", "")),
        "region_name": str(experiment.get("region_name", "")),
        "panel_name": str(experiment.get("panel_name", "")),
    }
    if os.path.exists(os.path.join(folder, "transcripts.parquet")):
        TranscriptIndex.build_if_needed(folder, report)
    return adata


def _add_xenium_analysis(adata, folder: str):
    """Xenium's own graph-based clusters (field 'xenium_graphclust') and UMAP (obsm 'X_umap'),
    if the run has them."""
    analysis = os.path.join(folder, "analysis")
    clusters = os.path.join(analysis, "clustering", "gene_expression_graphclust", "clusters.csv")
    try:
        if os.path.exists(clusters):
            df = pd.read_csv(clusters, index_col=0)
            df.index = df.index.astype(str)
            values = df.iloc[:, 0].reindex(adata.obs_names.astype(str)).to_numpy()
            labels = [str(int(v)) if pd.notna(v) else "Unassigned" for v in values]
            order = sorted(set(labels), key=lambda s: (not s.isdigit(), int(s) if s.isdigit() else 0, s))
            adata.obs["xenium_graphclust"] = pd.Categorical(labels, categories=order)
        umaps = os.path.join(analysis, "umap")
        if os.path.isdir(umaps):
            for name in sorted(os.listdir(umaps)):
                proj = os.path.join(umaps, name, "projection.csv")
                if os.path.exists(proj):
                    df = pd.read_csv(proj, index_col=0)
                    df.index = df.index.astype(str)
                    df = df.reindex(adata.obs_names.astype(str))
                    if not df.isna().all().all():
                        adata.obsm["X_umap"] = df.to_numpy(dtype=np.float32)
                    break
    except Exception as exc:  # nice to have: the cells open without them
        print(f"Xenium's own clusters / UMAP skipped: {exc}")


# -- the folder's other contents, for the Spatial tab --------------------------------------


def _run_infos(dataset) -> list[dict]:
    """The Xenium runs a dataset's cells came from: uns['xenium_runs'] ({n: info with the run's
    'samples' and the 'prefix' put before its cell ids}) when several files were put together,
    else the one in uns['xenium'] (all samples, no prefix)."""
    uns = dataset.adata.uns
    runs = uns.get("xenium_runs")
    if isinstance(runs, dict) and runs:
        return [dict(v) for v in runs.values() if isinstance(v, dict) and v.get("path")]
    info = uns.get("xenium")
    if isinstance(info, dict) and info.get("path"):
        return [{**info, "samples": None, "prefix": ""}]
    return []


def runs_for(dataset) -> list[XeniumRun]:
    """The XeniumRuns of a dataset read from Xenium folders that are still there."""
    cache = getattr(dataset, "_xenium_runs", None)
    if cache is None:
        cache = dataset._xenium_runs = {}
    out = []
    for info in _run_infos(dataset):
        folder = str(info["path"])
        if not os.path.isfile(os.path.join(folder, EXPERIMENT_FILE)):
            continue
        samples = info.get("samples")
        samples = None if samples is None else [str(s) for s in samples]
        prefix = str(info.get("prefix") or "")
        key = (folder, None if samples is None else tuple(samples), prefix)
        run = cache.get(key)
        if run is None:
            run = cache[key] = XeniumRun(folder, float(info.get("pixel_size", 0.2125)), samples, prefix)
        out.append(run)
    return out


def run_for(dataset, sample: str | None = None) -> XeniumRun | None:
    """The XeniumRun `sample`'s cells came from (the first run if `sample` is None), else None."""
    runs = runs_for(dataset)
    if sample is None:
        return runs[0] if runs else None
    for run in runs:
        if run.samples is None or sample in run.samples:
            return run
    return None


class XeniumRun:
    """A Xenium output folder's outlines, transcripts and images, each read when first needed."""

    def __init__(self, folder: str, pixel_size: float, samples: list[str] | None = None, prefix: str = ""):
        self.folder = folder
        self.pixel_size = pixel_size
        self.samples = samples  # the dataset's samples made of this run's cells (None: all of them)
        self.prefix = prefix  # put before this run's cell ids in the dataset's cell names
        self._lock = threading.Lock()
        self._outlines: dict[str, Outlines | None] = {}
        self._transcripts: TranscriptIndex | None | bool = False
        self._channels: list[MorphologyChannel] | None = None

    def has(self, name: str) -> bool:
        return os.path.exists(os.path.join(self.folder, name))

    def outlines(self, kind: str, obs_names) -> Outlines | None:
        """'cell' or 'nucleus' outlines, matched to the cells `obs_names` (None if the run has none)."""
        with self._lock:
            if kind not in self._outlines:
                path = os.path.join(self.folder, f"{kind}_boundaries.parquet")
                self._outlines[kind] = Outlines.read(path, obs_names) if os.path.exists(path) else None
            return self._outlines[kind]

    def transcripts(self) -> TranscriptIndex | None:
        with self._lock:
            if self._transcripts is False:
                self._transcripts = (TranscriptIndex.open(self.folder)
                                     if self.has("transcripts.parquet") else None)
            return self._transcripts

    def channels(self) -> list[MorphologyChannel]:
        """The morphology stains (DAPI first), each a pyramid."""
        if self._channels is None:
            self._channels = _find_channels(self.folder)
        return self._channels


class Outlines:
    """Polygons (closed: last vertex = first) of the cells or nuclei, looked up by cell row."""

    def __init__(self, x, y, starts, row_order, row_first):
        self.x, self.y = x, y  # every polygon's vertices, one after the other (float32)
        self.starts = starts  # polygon p is vertices starts[p]:starts[p + 1]
        self.row_order = row_order  # the polygons sorted by their cell's row
        self.row_first = row_first  # cell row r's polygons: row_order[row_first[r]:row_first[r + 1]]

    @classmethod
    def read(cls, path: str, obs_names) -> Outlines:
        import pyarrow.compute as pc
        import pyarrow.parquet as pq

        # label_id (several polygons per cell) is only in some Xenium outputs
        has_label = "label_id" in pq.read_schema(path).names
        columns = ["cell_id", "vertex_x", "vertex_y"] + (["label_id"] if has_label else [])
        table = pq.read_table(path, columns=columns)
        ids = pc.dictionary_encode(table["cell_id"].combine_chunks())
        id_codes = ids.indices.to_numpy(zero_copy_only=False)
        labels = table["label_id"].to_numpy() if has_label else np.zeros(table.num_rows, np.int8)
        x = table["vertex_x"].to_numpy().astype(np.float32)
        y = table["vertex_y"].to_numpy().astype(np.float32)
        change = np.flatnonzero((id_codes[1:] != id_codes[:-1]) | (labels[1:] != labels[:-1])) + 1
        starts = np.concatenate([[0], change, [len(x)]]).astype(np.int64)
        names = pd.Index(ids.dictionary.to_pylist()).astype(str)
        row_of_name = pd.Index(np.asarray(obs_names).astype(str)).get_indexer(names)  # (-1: not found)
        rows = row_of_name[id_codes[starts[:-1]]]
        order = np.argsort(rows, kind="stable")
        sorted_rows = rows[order]
        n_obs = len(obs_names)
        row_first = np.searchsorted(sorted_rows, np.arange(n_obs + 1))
        return cls(x, y, starts, order, row_first)

    def lines(self, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The outlines of the cells `rows` as one line, each polygon followed by a NaN (a break)."""
        first, last = self.row_first[rows], self.row_first[rows + 1]
        polys = self.row_order[_ranges(first, last - first)]
        if not len(polys):
            return np.zeros(0, np.float32), np.zeros(0, np.float32)
        s, n = self.starts[polys], self.starts[polys + 1] - self.starts[polys]
        src = _ranges(s, n)
        out = len(src) + len(polys)
        dst = np.arange(len(src)) + np.repeat(np.arange(len(polys)), n)
        x, y = np.full(out, np.nan, np.float32), np.full(out, np.nan, np.float32)
        x[dst], y[dst] = self.x[src], self.y[src]
        return x, y


    def rasterize(self, rows: np.ndarray, x0: float, y0: float, px_per_um: float, width: int,
                  height: int) -> np.ndarray:
        """A (height, width) int32 label image of the cells `rows` - each one's polygons filled
        with its row + 1, 0 elsewhere - whose pixel (0, 0) starts at (x0, y0) microns, at
        `px_per_um` pixels per micron."""
        from PIL import Image, ImageDraw

        img = Image.new("I", (int(width), int(height)), 0)
        rows = np.asarray(rows, dtype=np.int64)
        first, last = self.row_first[rows], self.row_first[rows + 1]
        counts = last - first
        polys = self.row_order[_ranges(first, counts)]
        if len(polys):
            poly_rows = np.repeat(rows, counts)
            s, n = self.starts[polys], self.starts[polys + 1] - self.starts[polys]
            src = _ranges(s, n)
            xy = np.empty((len(src), 2), dtype=np.float32)
            xy[:, 0] = (self.x[src] - x0) * px_per_um
            xy[:, 1] = (self.y[src] - y0) * px_per_um
            ends = np.cumsum(n)
            draw = ImageDraw.Draw(img)
            flat = xy.ravel().tolist()
            begin = 0
            for end, row in zip(ends.tolist(), (poly_rows + 1).tolist()):
                if end - begin >= 3:
                    draw.polygon(flat[2 * begin:2 * end], fill=row)
                begin = end
        return np.asarray(img, dtype=np.int32)


def _ranges(starts: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """starts[0]..starts[0]+lengths[0]-1, starts[1].., ... as one index array."""
    lengths = np.asarray(lengths, dtype=np.int64)
    total = int(lengths.sum())
    if total == 0:
        return np.zeros(0, np.int64)
    ends = np.cumsum(lengths)
    keep = lengths > 0
    offsets = np.repeat(np.asarray(starts, dtype=np.int64)[keep] - (ends - lengths)[keep], lengths[keep])
    return np.arange(total) + offsets


class TranscriptIndex:
    """The run's gene-panel transcripts (qv >= MIN_QV): x, y, gene (and z, the depth in the
    section, where the file has it), sorted into a grid of tiles and memory-mapped from the
    cache folder, so a view's transcripts are found by reading only the tiles under it.
    Queries take an optional depth range `z_range` (lowest, highest; None for no limit)."""

    def __init__(self, folder: str, meta: dict):
        self.meta = meta
        self.genes: list[str] = meta["genes"]
        self.gene_code = {g: i for i, g in enumerate(self.genes)}
        d = _index_dir(folder)
        self.x = np.load(os.path.join(d, "x.npy"), mmap_mode="r")
        self.y = np.load(os.path.join(d, "y.npy"), mmap_mode="r")
        self.gene = np.load(os.path.join(d, "gene.npy"), mmap_mode="r")
        self.z = np.load(os.path.join(d, "z.npy"), mmap_mode="r") if meta.get("z") else None
        self.tile_start = np.load(os.path.join(d, "tile_start.npy"))
        self.x0, self.y0, self.size = meta["x0"], meta["y0"], meta["tile"]
        self.nx, self.ny = meta["nx"], meta["ny"]
        # Per gene (found once, when first asked for): where its transcripts are in the
        # arrays, and how many of them each tile holds (ny x nx).
        self._positions: dict[int, np.ndarray] = {}
        self._tile_counts: dict[int, np.ndarray] = {}
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self.x)

    @property
    def has_depth(self) -> bool:
        """Whether the transcripts have depths that differ (a 3-D position)."""
        z = self.meta.get("z")
        return bool(z) and z[1] > z[0]

    def depth_sample(self, n: int = 1_000_000) -> np.ndarray:
        """At most `n` of the transcripts' depths, spread evenly over them (for a histogram)."""
        if self.z is None or not len(self.z):
            return np.zeros(0, np.float32)
        return np.asarray(self.z[::max(1, len(self.z) // n)])

    def _in(self, x, y, box, rows, z_range) -> np.ndarray:
        """Mask of the transcripts (x, y; `rows` of the arrays, a slice or indices) in `box` and `z_range`."""
        x0, x1, y0, y1 = box
        keep = (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
        if z_range is not None and self.z is not None and (z_range[0] is not None or z_range[1] is not None):
            z = np.asarray(self.z[rows])
            if z_range[0] is not None:
                keep &= z >= z_range[0]
            if z_range[1] is not None:
                keep &= z <= z_range[1]
        return keep

    @classmethod
    def open(cls, folder: str) -> TranscriptIndex | None:
        meta = _read_index_meta(folder)
        if meta is None:
            cls.build_if_needed(folder)
            meta = _read_index_meta(folder)
        return cls(folder, meta) if meta is not None else None

    @staticmethod
    def build_if_needed(folder: str, report=None):
        if _read_index_meta(folder) is None:
            _build_index(folder, report or (lambda text: None))

    def _tile_range(self, box) -> tuple[int, int, int, int] | None:
        """(tx0, tx1, ty0, ty1): the tiles `box` touches, ends included; None if none."""
        x0, x1, y0, y1 = box
        if x1 < self.x0 or y1 < self.y0 or x0 > self.x0 + self.nx * self.size or y0 > self.y0 + self.ny * self.size:
            return None
        tx0 = int(np.clip((x0 - self.x0) // self.size, 0, self.nx - 1))
        tx1 = int(np.clip((x1 - self.x0) // self.size, 0, self.nx - 1))
        ty0 = int(np.clip((y0 - self.y0) // self.size, 0, self.ny - 1))
        ty1 = int(np.clip((y1 - self.y0) // self.size, 0, self.ny - 1))
        return tx0, tx1, ty0, ty1

    def _tile_slices(self, box) -> list[tuple[int, int]]:
        r = self._tile_range(box)
        if r is None:
            return []
        tx0, tx1, ty0, ty1 = r
        return [(int(self.tile_start[ty * self.nx + tx0]), int(self.tile_start[ty * self.nx + tx1 + 1]))
                for ty in range(ty0, ty1 + 1)]

    def positions(self, code: int) -> np.ndarray:
        """Where gene `code`'s transcripts are in the arrays (found once, then kept)."""
        with self._lock:
            pos = self._positions.get(code)
        if pos is None:
            pos = np.flatnonzero(np.asarray(self.gene) == code)
            tiles = np.searchsorted(self.tile_start, pos, side="right") - 1
            counts = np.bincount(tiles, minlength=self.nx * self.ny)[:self.nx * self.ny]
            with self._lock:
                self._positions[code] = pos
                self._tile_counts[code] = counts.reshape(self.ny, self.nx)
        return pos

    def count_upper(self, box, codes: np.ndarray | None = None) -> int:
        """At least as many as the transcripts in `box` - of the genes `codes` only, if given:
        all those in the tiles it touches."""
        if codes is None:
            return sum(b - a for a, b in self._tile_slices(box))
        r = self._tile_range(box)
        if r is None:
            return 0
        tx0, tx1, ty0, ty1 = r
        total = 0
        for code in codes:
            self.positions(int(code))
            total += int(self._tile_counts[int(code)][ty0:ty1 + 1, tx0:tx1 + 1].sum())
        return total

    def count(self, box, limit: int, z_range=None) -> int:
        """How many transcripts (of every gene; within `z_range`) are in `box`: exactly while
        that's near `limit` or under it, else the quick upper bound (already well over it)."""
        upper = self.count_upper(box)
        if upper > 4 * limit:
            return upper
        n = 0
        for a, b in self._tile_slices(box):
            if b > a:
                x, y = np.asarray(self.x[a:b]), np.asarray(self.y[a:b])
                n += int(np.count_nonzero(self._in(x, y, box, slice(a, b), z_range)))
        return n

    def query(self, box, codes: np.ndarray | None, z_range=None):
        """(x, y, gene code) of the transcripts in `box` (and `z_range`) - of the genes
        `codes` only, if given."""
        if codes is not None:  # each gene's own transcripts: no need to look at the others
            pos = np.sort(np.concatenate([self.positions(int(c)) for c in codes])) if len(codes) else np.zeros(0, int)
            x, y = np.asarray(self.x[pos]), np.asarray(self.y[pos])
            keep = self._in(x, y, box, pos, z_range)
            return x[keep], y[keep], np.asarray(self.gene[pos[keep]])
        xs, ys, gs = [], [], []
        for a, b in self._tile_slices(box):
            if b <= a:
                continue
            x, y = np.asarray(self.x[a:b]), np.asarray(self.y[a:b])
            keep = self._in(x, y, box, slice(a, b), z_range)
            xs.append(x[keep]), ys.append(y[keep]), gs.append(np.asarray(self.gene[a:b])[keep])
        if not xs:
            return np.zeros(0, np.float32), np.zeros(0, np.float32), np.zeros(0, np.int16)
        return np.concatenate(xs), np.concatenate(ys), np.concatenate(gs)


def may_have_depth(folder: str) -> bool:
    """Whether the run's transcripts have depths (z) that differ: from its index if built,
    else whether its transcripts.parquet has a z_location column at all."""
    if not os.path.exists(os.path.join(folder, "transcripts.parquet")):
        return False
    meta = _read_index_meta(folder)
    if meta is not None:
        z = meta.get("z")
        return bool(z) and z[1] > z[0]
    import pyarrow.parquet as pq
    try:
        return "z_location" in pq.read_schema(os.path.join(folder, "transcripts.parquet")).names
    except Exception:
        return False


def _index_dir(folder: str) -> str:
    parquet = os.path.join(folder, "transcripts.parquet")
    stamp = f"{os.path.abspath(folder)}|{os.path.getsize(parquet)}|{int(os.path.getmtime(parquet))}"
    return os.path.join(CACHE_DIR, "xenium", hashlib.md5(stamp.encode()).hexdigest())


def _read_index_meta(folder: str) -> dict | None:
    try:
        with open(os.path.join(_index_dir(folder), "meta.json")) as f:
            meta = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None
    return meta if meta.get("version") == _INDEX_VERSION else None


def _build_index(folder: str, report):
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(os.path.join(folder, "transcripts.parquet"))
    names = set(pf.schema_arrow.names)
    n_total = pf.metadata.num_rows
    report(f"Indexing the {n_total:,} transcripts (first time only)")
    has_z = "z_location" in names
    cols = ["feature_name", "x_location", "y_location"] + [c for c in ("z_location", "qv", "is_gene",
                                                                      "codeword_category") if c in names]
    gene_code: dict[str, int] = {}
    xs, ys, zs, gs = [], [], [], []
    for i in range(pf.num_row_groups):
        t = pf.read_row_group(i, columns=cols)
        keep = np.ones(t.num_rows, bool)
        if "qv" in names:
            keep &= t["qv"].to_numpy(zero_copy_only=False) >= MIN_QV
        if "is_gene" in names:
            keep &= t["is_gene"].to_numpy(zero_copy_only=False).astype(bool)
        elif "codeword_category" in names:
            cat = t["codeword_category"].to_numpy(zero_copy_only=False).astype(str)
            keep &= np.char.endswith(cat, "_gene")
        feat = pc.dictionary_encode(t["feature_name"].combine_chunks())
        local = np.array([gene_code.setdefault(str(n), len(gene_code)) for n in feat.dictionary.to_pylist()],
                         dtype=np.int32)
        codes = local[feat.indices.to_numpy(zero_copy_only=False)]
        xs.append(t["x_location"].to_numpy().astype(np.float32)[keep])
        ys.append(t["y_location"].to_numpy().astype(np.float32)[keep])
        if has_z:
            zs.append(t["z_location"].to_numpy().astype(np.float32)[keep])
        gs.append(codes[keep])
        if (i + 1) % 5 == 0:
            report(f"Indexing the transcripts (first time only): read {i + 1} of {pf.num_row_groups} parts")
    x, y, g = np.concatenate(xs), np.concatenate(ys), np.concatenate(gs)
    z = np.concatenate(zs) if has_z else None
    del xs, ys, zs, gs
    # Drop the codes no kept transcript has, so every gene listed is a panel gene.
    used = np.unique(g)
    remap = np.full(len(gene_code), -1, np.int32)
    remap[used] = np.arange(len(used))
    by_code = {c: n for n, c in gene_code.items()}
    genes = [by_code[int(c)] for c in used]
    g = remap[g].astype(np.int16 if len(genes) < 32_000 else np.int32)

    report(f"Sorting the {len(x):,} transcripts into tiles (first time only)")
    x0, y0 = float(x.min()) if len(x) else 0.0, float(y.min()) if len(y) else 0.0
    extent = max(float(x.max()) - x0 if len(x) else 1.0, float(y.max()) - y0 if len(y) else 1.0, 1.0)
    size = extent / _INDEX_TILES
    nx = int((float(x.max()) - x0) // size) + 1 if len(x) else 1
    ny = int((float(y.max()) - y0) // size) + 1 if len(y) else 1
    tile = (np.minimum(((y - y0) // size).astype(np.int64), ny - 1) * nx
            + np.minimum(((x - x0) // size).astype(np.int64), nx - 1))
    order = np.argsort(tile, kind="stable")
    tile_start = np.searchsorted(tile[order], np.arange(nx * ny + 1)).astype(np.int64)

    d = _index_dir(folder)
    os.makedirs(d, exist_ok=True)
    np.save(os.path.join(d, "x.npy"), x[order])
    np.save(os.path.join(d, "y.npy"), y[order])
    np.save(os.path.join(d, "gene.npy"), g[order])
    z_span = None
    if z is not None and len(z):
        np.save(os.path.join(d, "z.npy"), z[order])
        z_span = [float(z.min()), float(z.max())]
    np.save(os.path.join(d, "tile_start.npy"), tile_start)
    meta = {"version": _INDEX_VERSION, "genes": genes, "x0": x0, "y0": y0, "tile": size, "nx": nx, "ny": ny,
            "n": int(len(x)), "source": folder,
            "z": z_span}
    tmp = os.path.join(d, "meta.json.tmp")
    with open(tmp, "w") as f:
        json.dump(meta, f)
    os.replace(tmp, os.path.join(d, "meta.json"))  # last: the index counts as built only now


class MorphologyChannel:
    """One morphology stain: its name and the pyramid holding it."""

    def __init__(self, name: str, pyramid: ome_tiff.TiffPyramid):
        self.name = name
        self.pyramid = pyramid
        self._range: tuple[float, float] | None = None

    def display_range(self) -> tuple[float, float]:
        """Intensities mapped to black and to full brightness: the 1st and 99.7th percentiles of
        the tissue (pixels above zero) in the pyramid's smallest level of at least ~1000 px."""
        if self._range is None:
            p = self.pyramid
            k = p.level_for_side(1200)
            img = p.read_level(k).astype(np.float32)
            if img.ndim == 3:
                img = img.mean(axis=-1)
            vals = img[img > 0]
            if not len(vals):
                vals = img.ravel()
            lo, hi = np.percentile(vals, [1, 99.7]) if len(vals) else (0.0, 1.0)
            self._range = (float(lo), float(max(hi, lo + 1e-6)))
        return self._range


def _pretty(name: str) -> str:
    name = re.sub(r"^ch\d+_", "", name)
    return name.replace("_", " / ").upper()


def _ome_channel_names(description: str) -> list[str]:
    return re.findall(r'<Channel[^>]*\bName="([^"]*)"', description or "")


def _find_channels(folder: str) -> list[MorphologyChannel]:
    out: list[MorphologyChannel] = []
    focus_dir = os.path.join(folder, "morphology_focus")
    try:
        if os.path.isdir(focus_dir):  # Xenium Onboard Analysis 2+: one file per stain
            for fname in sorted(os.listdir(focus_dir)):
                if fname.lower().endswith((".ome.tif", ".ome.tiff")):
                    pyr = ome_tiff.open_pyramids(os.path.join(focus_dir, fname))
                    if pyr:
                        out.append(MorphologyChannel(_pretty(fname.split(".")[0]), pyr[0]))
        else:  # older runs: every stain in one file
            for fname in ("morphology_focus.ome.tif", "morphology_mip.ome.tif"):
                path = os.path.join(folder, fname)
                if os.path.exists(path):
                    pyrs = ome_tiff.open_pyramids(path)
                    names = _ome_channel_names(pyrs[0].description) if pyrs else []
                    for i, pyr in enumerate(pyrs):
                        out.append(MorphologyChannel(names[i].upper() if i < len(names) else f"CHANNEL {i}", pyr))
                    break
    except Exception as exc:  # the cells are still shown without an image
        print(f"Couldn't read the Xenium morphology image: {exc}")
    return out
