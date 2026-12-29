"""Loading data without the start page (for `spatial-visualizer export-html`): the same steps
the start page takes, with its default choices or the ones given, and no Leiden, cell typing,
principal components or cell-cycle scores.

Uses the start page's own readers (read_viewer_file, prepool, xenium, add_samples), so a file
opens here as it does there. The start page itself is interactive and keeps its own flow.
"""
from __future__ import annotations

import os

import numpy as np

from . import add_samples, clustering, hexbin, prepool, scale, xenium
from .cache import ColorCache
from .state import Dataset, coordinate_keys, guess_spatial_key, read_h5ad_matrix, read_viewer_file


def _print(text: str):
    print(f"  {text}", flush=True)


def _move_coordinates(adata, key: str | None):
    """Puts the positions in obsm[`key`] (or the guessed key) in obsm['spatial']."""
    keys = coordinate_keys(adata)
    key = key or guess_spatial_key(keys)
    if key is None:
        raise ValueError("No spatial coordinates found in obsm: the HTML export needs them.")
    if key not in adata.obsm:
        raise ValueError(f"adata.obsm has no '{key}'. It has: {', '.join(adata.obsm.keys()) or 'nothing'}.")
    if key != "spatial":
        adata.obsm["spatial"] = np.asarray(adata.obsm[key])[:, :2].astype(float)


def _read_one(path: str, coords: str | None, layer: str | None, sample_col: str | None,
              pool: bool, report) -> tuple[object, bool, int | None]:
    """(AnnData with obsm['spatial'], whether .X is raw counts, spots pooled or None)."""
    if xenium.is_xenium(path):
        report(f"Reading the Xenium output folder {path}")
        adata = xenium.read_xenium(xenium.xenium_dir(path), report)
        _move_coordinates(adata, coords)
        return adata, clustering.looks_like_raw_counts(adata), None
    n_spots = prepool.count_spots(path)
    if n_spots is not None and n_spots > prepool.PREPOOL_THRESHOLD:
        report(f"Reading everything but the expression of the {n_spots:,} spots in {path}")
        header = prepool.read_header(path)
        _move_coordinates(header.adata, coords)
        if layer is not None:
            header.layer = layer
            if header.whole:
                header.adata.X = read_h5ad_matrix(path, layer)
                header.raw = clustering.looks_like_raw_counts(header.adata)
            else:
                header.raw = prepool.matrix_looks_raw(path, layer)
        obs = header.adata.obs
        within = sample_col if sample_col in obs else None
        largest = int(obs[within].value_counts().max()) if within else header.adata.n_obs
        if pool and largest > prepool.PREPOOL_THRESHOLD:
            report(f"Pooling into about {prepool.PREPOOL_HEXAGONS:,} hexagons per sample")
            return prepool.pool(header, within, report=report), header.raw, n_spots
        if header.whole:
            return header.adata, header.raw, None
    report(f"Reading {path}")
    adata = read_viewer_file(path, layer)
    _move_coordinates(adata, coords)
    return adata, clustering.looks_like_raw_counts(adata), None


def load_dataset(paths: list[str], names: list[str] | None = None, coords: str | None = None,
                 layer: str | None = None, sample_col: str | None = None, hex_edge: float | None = None,
                 um_per_unit: float | None | str = "auto",
                 normalize: bool = False, pool: bool = True, report=_print) -> Dataset:
    """The Dataset the viewer would open, from one or more files (each a sample under its
    name when several are given). `sample_col`: the obs column separating samples (default:
    the one remembered for the file); `hex_edge`: the analysis hexagons' edge length in
    µm if the coordinates' scale is known (scale.py, or chosen for the file on the start
    page), else in coordinate units; `um_per_unit`: µm per coordinate unit, None for unknown, or
    "auto" (the default): what was chosen for the file on the start page, else what the file says;
    for samples of more than hexbin.BINNING_THRESHOLD spots (default: the
    start page's suggestion); `normalize`: normalize_total the hexagons (or cells), as the
    start page's checkbox."""
    paths = [xenium.xenium_dir(p) if xenium.is_xenium(p) else p for p in paths]
    for p in paths:
        if not os.path.exists(p):
            raise FileNotFoundError(p)
        if os.path.isdir(p) and not xenium.is_xenium(p):
            raise ValueError(f"{p} is a folder but not a Xenium output folder.")
    if len(paths) == 1:
        cache = ColorCache(paths[0])
        col = sample_col or cache.get_sample_column()
        adata, raw, pooled_from = _read_one(paths[0], coords, layer, col, pool, report)
        name = os.path.basename(paths[0].rstrip(os.sep))
    else:
        names = names or [os.path.splitext(os.path.basename(p.rstrip(os.sep)))[0] for p in paths]
        if len(set(names)) < len(names):
            raise ValueError("Two files have the same name: give each sample its own with --names.")
        loaded, raws, pooled_from = [], set(), None
        for i, (p, n) in enumerate(zip(paths, names), 1):
            report(f"File {i} of {len(paths)}: {n}")
            a, r, spots = _read_one(p, coords, layer, sample_col, pool, report)
            loaded.append((n, a)), raws.add(r)
            if spots is not None:
                pooled_from = (pooled_from or 0) + spots
        if len(raws) > 1:
            raise ValueError("Some files hold raw counts and others normalized values: they can't be put together.")
        raw = raws.pop()
        adata, col = add_samples.concat_files(loaded, sample_col, report)
        cache = ColorCache("\n".join(sorted(os.path.abspath(p) for p in paths)))
        name = f"{len(paths)} files"

    ds = Dataset(adata, name=name)
    ds.color_cache = cache
    ds.pooled_from = pooled_from
    if um_per_unit == "auto":
        saved, um = cache.get_scale(coords or "spatial")
        ds.um_per_unit = um if saved else scale.detect(adata, coords or "spatial")[0]
    else:
        ds.um_per_unit = um_per_unit
    report(f"Scale: {f'{ds.um_per_unit:.4g} µm per coordinate unit' if ds.um_per_unit else 'unknown (lengths in pts)'}")
    report(f"Inspecting the {len(adata.obs.columns)} obs columns")
    options = ds.field_options()
    if col is not None and (col not in options or ds.classify(col).kind != "categorical"):
        if sample_col is not None:
            raise ValueError(f"'{sample_col}' isn't a categorical obs column, so it can't separate samples.")
        col = None  # a remembered column the file no longer has
    ds.set_sample_column(col)
    largest = ds.largest_sample()
    spacing = ds.sample_lattice(largest).spacing
    if ds.largest_sample_size() > hexbin.BINNING_THRESHOLD:
        ds.analysis_width = (hexbin.width_factor(hex_edge, hexbin.edge_spacing(spacing, ds.um_per_unit)) if hex_edge
                             else hexbin.default_width_factor(ds.sample_extent(largest), spacing))
    ds.hex_filter = hexbin.HexFilter(normalize=raw and normalize)
    if raw:
        if ds.analysis_width is not None:
            ds.counts = ds.adata.X  # hexagons sum these, then normalize
        else:
            report("Normalizing the cells" + (" (normalize_total + log1p)" if normalize else " (log1p)"))
            ds.counts = clustering.normalize_keeping_counts(ds.adata, normalize)
            ds.normalized_spots = True
    report(f"Loaded {adata.n_obs:,} {'hexagons' if pooled_from else 'cells / spots'} x {adata.n_vars:,} genes "
           f"in {len(ds.sample_ids)} sample(s)")
    return ds
