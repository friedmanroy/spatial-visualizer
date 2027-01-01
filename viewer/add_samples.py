"""Adding the samples of another file to the loaded data (the Spatial tab's "Add samples").

The new file is read the way the loaded one was: pooled into hexagons as it's read if the
loaded file's spots were (prepool), and given the same normalization - normalized cell by
cell like the loaded cells, or kept as raw counts for hexagons to sum. The genes are the
union of both: a gene one side doesn't have is 0 in its cells.

Its samples are those of the loaded data's sample column, if it has that column, else the
whole file is one sample, named as given (by default after the file).

concat_files puts several files read on the load page together the same way, before
anything is computed on them: one sample per file, named as given. If the loaded data wasn't split into samples, it
becomes one sample named after its own file. The result is a new Dataset over both, with the
loaded one's settings; fields computed in the viewer (principal components, clusterings,
cell types) don't cover the new cells until they're computed again.
"""
from __future__ import annotations

import os

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import clustering, prepool
from .state import Dataset, read_viewer_file

#: the sample column made when the loaded data had none
SAMPLE_COLUMN = "sample"


def _no_report(text: str):
    pass


def read_like(path: str, loaded: Dataset, report=_no_report) -> ad.AnnData:
    """The file at `path`, read (and pooled into hexagons) as the loaded data was."""
    col = loaded.sample_col
    if loaded.pooled_from is not None:
        report("Reading everything but the expression")
        header = prepool.read_header(path)
        _check_coordinates(path, header.adata)
        _check_counts(loaded, header.raw)
        return prepool.pool(header, col if col in header.adata.obs else None, report=report)
    report("Reading the file")
    adata = read_viewer_file(path)
    _check_coordinates(path, adata)
    _check_counts(loaded, clustering.looks_like_raw_counts(adata))
    return adata


def default_sample_name(path: str) -> str:
    """A file's name without its extension; a Xenium folder's (or its experiment.xenium's) folder name."""
    path = os.path.normpath(os.path.expanduser(path.strip()))
    if os.path.basename(path).lower().endswith(".xenium"):
        path = os.path.dirname(path)
    base = os.path.basename(path)
    return base if os.path.isdir(path) else os.path.splitext(base)[0]


def combine(loaded: Dataset, new: ad.AnnData, path: str, report=_no_report,
            name: str | None = None) -> tuple[Dataset, list[str]]:
    """(a Dataset of the loaded data's cells followed by `new`'s, with the loaded one's
    settings; the names of the samples added). `name`: the new file's sample name, when
    the whole file is one sample (default: the file's name)."""
    stem = (name or "").strip() or default_sample_name(path)
    old = loaded.adata
    col = loaded.sample_col or _free_name(old.obs.columns, SAMPLE_COLUMN)

    # Which sample each new cell is in; names kept apart from the loaded samples'.
    taken = set(loaded.sample_ids) if loaded.sample_col else set()
    if loaded.sample_col and loaded.sample_col in new.obs:
        labels = new.obs[loaded.sample_col].astype("string").to_numpy(dtype=object, na_value=None)
    else:
        labels = np.full(new.n_obs, stem, dtype=object)
    old_labels = (old.obs[col].astype("string").to_numpy(dtype=object, na_value=None) if loaded.sample_col
                  else np.full(old.n_obs, os.path.splitext(loaded.name)[0], dtype=object))
    taken |= {str(v) for v in old_labels if v is not None}
    present = dict.fromkeys(v for v in labels if v is not None)
    if loaded.sample_col and isinstance(new.obs.get(loaded.sample_col, pd.Series([])).dtype, pd.CategoricalDtype):
        present = dict.fromkeys(str(c) for c in new.obs[loaded.sample_col].cat.categories if str(c) in present)
    renames = {}
    for name in present:  # in the new file's own order
        renames[name] = _free_name(taken, name if name not in taken else f"{name} ({stem})")
        taken.add(renames[name])
    labels = np.array([renames.get(v) if v is not None else None for v in labels], dtype=object)
    added = list(renames.values())

    genes = union_genes([old.var_names, new.var_names])
    n_extra = len(genes) - old.n_vars
    report(f"Lining up the new file's {new.n_vars:,} genes with the loaded {old.n_vars:,}"
           + (f" ({n_extra:,} genes new to the loaded samples)" if n_extra else ""))
    X_new = _lined_up(new, genes)
    counts_new = None
    if loaded.normalized_spots:  # normalized cell by cell, like the loaded cells
        report(f"Normalizing the {new.n_obs:,} new cells as the loaded ones were")
        tmp = ad.AnnData(X_new)
        counts_new = clustering.normalize_keeping_counts(tmp, loaded.hex_filter.normalize)
        X_new = tmp.X

    report("Putting the samples together")
    new_index = _unique_index(new.obs_names, old.obs_names, stem)
    obs_new = pd.DataFrame(index=new_index)
    for c in old.obs.columns:
        if c in new.obs.columns and c != col:
            obs_new[c] = new.obs[c].to_numpy()
    obs = pd.concat([old.obs, obs_new], axis=0)
    for c in old.obs.columns:  # categories stay categories, the loaded ones first
        if isinstance(old.obs[c].dtype, pd.CategoricalDtype):
            extra = pd.Index(obs_new[c].dropna().unique()) if c in obs_new else pd.Index([])
            categories = old.obs[c].cat.categories.append(extra.difference(old.obs[c].cat.categories))
            obs[c] = pd.Categorical(obs[c], categories=categories)
    old_names = (list(map(str, old.obs[col].cat.categories)) if loaded.sample_col
                 and isinstance(old.obs[col].dtype, pd.CategoricalDtype) else [])
    sample_names = list(dict.fromkeys(old_names + [str(v) for v in old_labels if v is not None] + added))
    obs[col] = pd.Categorical(np.concatenate([old_labels, labels]), categories=sample_names)

    def stack(a, b):
        return sp.vstack([sp.csr_matrix(a), sp.csr_matrix(b)], format="csr") if sp.issparse(a) or sp.issparse(b) \
            else np.vstack([a, b])

    dims = np.asarray(old.obsm["spatial"]).shape[1]
    xy_new = np.zeros((new.n_obs, dims))
    xy_new[:, :2] = np.asarray(new.obsm["spatial"])[:, :2]
    obsm = {"spatial": np.vstack([np.asarray(old.obsm["spatial"], dtype=float), xy_new])}
    if "spatial_original" in old.obsm:  # (the Align image tab's record of the unaligned positions)
        obsm["spatial_original"] = np.vstack([np.asarray(old.obsm["spatial_original"], dtype=float), xy_new])
    X = stack(_widened(old.X, n_extra), X_new.astype(old.X.dtype, copy=False))
    var = _union_var([old.var, new.var], genes) if n_extra else old.var.copy()
    runs = list(old.uns["xenium_runs"].values()) if isinstance(old.uns.get("xenium_runs"), dict) else []
    if not runs and (entry := _xenium_run_entry(old, old_labels, "")) is not None:
        runs = [entry]
    if (entry := _xenium_run_entry(new, labels, f"{stem}:" if not new_index.equals(pd.Index(new.obs_names.astype(str))) else "")) is not None:
        runs.append(entry)
    combined = ad.AnnData(X=X, obs=obs, var=var, uns=_with_xenium_runs(old.uns, runs), obsm=obsm)

    ds = Dataset(combined, name=loaded.name)
    for attr in ("color_cache", "normalized_spots", "hex_filter", "analysis_width", "gene_filter",
                 "pooled_from", "celltype_results", "hex_clusterings", "hex_cluster_filters", "um_per_unit"):
        setattr(ds, attr, getattr(loaded, attr))
    ds.signed_fields = set(loaded.signed_fields)
    ds.allowed_fields = None if loaded.allowed_fields is None else set(loaded.allowed_fields) | {col}
    if loaded.counts is old.X:  # raw counts for hexagons to sum: .X itself
        ds.counts = combined.X
    elif loaded.counts is not None:
        ds.counts = stack(_widened(loaded.counts, n_extra), counts_new)
    ds.set_sample_column(col)
    return ds, added


def concat_files(parts: list[tuple[str, ad.AnnData]], within: str | None = None,
                 report=_no_report) -> tuple[ad.AnnData, str]:
    """Several files' cells, one after the other (the load page's multi-file loading): (the
    AnnData; the obs column naming each cell's sample). `parts`: (sample name, AnnData) per
    file. Each file is one sample under its name - or, if it splits into several by the obs
    column `within`, those are "<name>: <value>". The genes are the union of every file's (0
    where a file doesn't have one); obs columns are the union too; obsm entries are kept if
    every file has them, with as many columns; uns is the first file's, with every file's
    uns['spatial'] (tissue images) merged in."""
    genes = union_genes([a.var_names for _, a in parts])
    col = _free_name(set().union(*(set(map(str, a.obs.columns)) for _, a in parts)), SAMPLE_COLUMN)

    labels, Xs, obs_frames, taken, runs = [], [], [], set(), []
    for i, (name, a) in enumerate(parts):
        report(f"Lining up the genes of {name} ({i + 1} of {len(parts)}): {a.n_vars:,} of {len(genes):,}")
        if within and within in a.obs and a.obs[within].nunique() > 1:
            values = a.obs[within].astype("string").to_numpy(dtype=object, na_value=None)
            labels.append(np.array([f"{name}: {v}" if v is not None else None for v in values], dtype=object))
        else:
            labels.append(np.full(a.n_obs, name, dtype=object))
        Xs.append(a.X if a.var_names.equals(genes) else _lined_up(a, genes))
        frame = a.obs.copy()
        frame.index = _unique_index(a.obs_names, pd.Index(list(taken)), name) if i else pd.Index(a.obs_names.astype(str))
        taken.update(frame.index)
        obs_frames.append(frame)
        renamed = not frame.index.equals(pd.Index(a.obs_names.astype(str)))
        if (entry := _xenium_run_entry(a, labels[-1], f"{name}:" if renamed else "")) is not None:
            runs.append(entry)

    report("Putting the files' samples together")
    obs = pd.concat(obs_frames, axis=0, join="outer")
    for c in obs.columns:
        sources = [f[c] for f in obs_frames if c in f.columns]
        if any(isinstance(s.dtype, pd.CategoricalDtype) for s in sources) or obs[c].dtype == object:
            categories = []
            for s in sources:
                cats = s.cat.categories if isinstance(s.dtype, pd.CategoricalDtype) else pd.Index(s.dropna().unique())
                categories += [str(v) for v in cats]
            values = obs[c].to_numpy(dtype=object)
            obs[c] = pd.Categorical([str(v) if not pd.isna(v) else None for v in values],
                                    categories=list(dict.fromkeys(categories)))
    names = list(dict.fromkeys(v for lab in labels for v in lab if v is not None))
    obs[col] = pd.Categorical(np.concatenate(labels), categories=names)

    if any(sp.issparse(X) for X in Xs):
        dtype = np.result_type(*(X.dtype for X in Xs))
        X = sp.vstack([sp.csr_matrix(X, dtype=dtype) for X in Xs], format="csr")
    else:
        X = np.vstack([np.asarray(X) for X in Xs])

    obsm = {}
    for key in parts[0][1].obsm.keys():
        try:
            arrays = [np.asarray(a.obsm[key]) for _, a in parts if key in a.obsm]
        except Exception:
            continue
        if (len(arrays) == len(parts) and all(arr.ndim == 2 for arr in arrays)
                and len({arr.shape[1] for arr in arrays}) == 1 and all(arr.dtype.kind in "biuf" for arr in arrays)):
            obsm[key] = np.vstack([arr.astype(float) for arr in arrays])

    uns = dict(parts[0][1].uns)
    images = {}
    for name, a in parts:
        lib = a.uns.get("spatial")
        if isinstance(lib, dict):
            for k, v in lib.items():
                images[k if k not in images else f"{name}/{k}"] = v
    if images:
        uns["spatial"] = images
    uns = _with_xenium_runs(uns, runs)
    var = _union_var([a.var for _, a in parts], genes)
    return ad.AnnData(X=X, obs=obs, var=var, uns=uns, obsm=obsm), col


def lined_up_matrix(X, var_names: pd.Index, genes: pd.Index):
    """`X` (cells x `var_names`) with the columns of `genes`, in their order (0 where it has none)."""
    if pd.Index(var_names).equals(genes):
        return X
    return _lined_up(ad.AnnData(X=X, var=pd.DataFrame(index=pd.Index(var_names).astype(str))), genes)


def union_genes(gene_lists) -> pd.Index:
    """Every gene of any of `gene_lists`, in order of first appearance."""
    out = pd.Index(gene_lists[0]).astype(str)
    for genes in gene_lists[1:]:
        genes = pd.Index(genes).astype(str)
        extra = genes[~genes.isin(out)]
        if len(extra):
            out = out.append(extra.unique())
    return out


def _lined_up(new: ad.AnnData, genes: pd.Index):
    """`new`'s .X with the columns of `genes`, in their order (0 where it doesn't have one)."""
    return lined_up_matrix(new.X, new.var_names, genes)


def lined_up_matrix(X, var_names, genes: pd.Index):
    """The matrix X (columns: `var_names`) with the columns of `genes`, in their order (0 where
    it doesn't have one)."""
    names = pd.Index(var_names).astype(str)
    if names.is_unique:
        where = names.get_indexer(genes)
    else:  # a gene listed twice: its first column
        first = {}
        for i, g in enumerate(names):
            first.setdefault(g, i)
        where = np.array([first.get(g, -1) for g in genes], dtype=np.int64)
    found = np.flatnonzero(where >= 0)
    pick = sp.csr_matrix((np.ones(len(found), dtype=np.float32), (where[found], found)),
                         shape=(len(names), len(genes)))
    return sp.csr_matrix(X @ pick) if sp.issparse(X) else np.asarray(X) @ pick.toarray()


def _widened(X, n_extra: int):
    """`X` with `n_extra` columns of zeros on the right (genes it didn't have)."""
    if not n_extra:
        return X
    if sp.issparse(X):
        return sp.hstack([X, sp.csr_matrix((X.shape[0], n_extra), dtype=X.dtype)], format="csr")
    X = np.asarray(X)
    return np.hstack([X, np.zeros((X.shape[0], n_extra), dtype=X.dtype)])


def _union_var(frames: list[pd.DataFrame], genes: pd.Index) -> pd.DataFrame:
    """var over `genes`, each gene's columns from the first frame having it. Columns some
    genes lack values of stay writable: False for yes/no columns, NaN for numbers, else text."""
    var = pd.DataFrame(index=genes)
    columns = list(dict.fromkeys(c for f in frames for c in f.columns))
    for c in columns:
        values = pd.Series([None] * len(genes), index=genes, dtype=object)
        filled = np.zeros(len(genes), dtype=bool)
        kinds = set()
        for f in frames:
            if c not in f.columns:
                continue
            series = f[c]
            series = series[~series.index.duplicated()]
            series.index = series.index.astype(str)
            kinds.add("b" if series.dtype == bool else "n" if pd.api.types.is_numeric_dtype(series.dtype) else "o")
            where = genes.get_indexer(series.index)
            ok = (where >= 0) & ~filled[np.maximum(where, 0)]
            values.iloc[where[ok]] = series.to_numpy(dtype=object)[ok]
            filled[where[ok]] = True
        if kinds == {"b"}:
            var[c] = values.fillna(False).astype(bool)
        elif kinds <= {"b", "n"}:
            var[c] = pd.to_numeric(values, errors="coerce")
        else:
            var[c] = pd.Categorical([str(v) if v is not None and not pd.isna(v) else None for v in values])
    return var


def _unique_index(names: pd.Index, taken: pd.Index, stem: str) -> pd.Index:
    names = pd.Index(names.astype(str))
    if names.has_duplicates or names.isin(taken).any():
        names = pd.Index([f"{stem}:{n}" for n in names])
    return names


def _xenium_run_entry(a: ad.AnnData, samples, prefix: str) -> dict | None:
    """uns['xenium_runs'] entry of a file read from a Xenium folder: its info, the samples made
    of its cells and what was put before its cell ids (None if it isn't a Xenium file)."""
    info = a.uns.get("xenium")
    if not isinstance(info, dict) or not info.get("path"):
        return None
    return {**info, "samples": [str(x) for x in dict.fromkeys(samples) if x is not None], "prefix": prefix}


def _with_xenium_runs(uns: dict, entries: list[dict]) -> dict:
    """`uns` with uns['xenium_runs'] ({"0": entry, ...}) - each Xenium run's own folder, for
    the samples it made (a merged dataset's uns['xenium'] is only the first file's)."""
    if entries:
        uns = dict(uns)
        uns["xenium_runs"] = {str(i): e for i, e in enumerate(entries)}
    return uns


def _free_name(taken, name: str) -> str:
    out, i = name, 2
    while out in taken:
        out, i = f"{name} {i}", i + 1
    return out


def _check_coordinates(path: str, adata):
    if "spatial" not in adata.obsm:
        raise ValueError(f"{os.path.basename(path)} has no spatial coordinates (adata.obsm['spatial']).")


def _check_counts(loaded: Dataset, raw: bool):
    """New samples must be what the loaded ones are: raw counts, or already normalized."""
    loaded_raw = loaded.counts is not None
    if raw != loaded_raw:
        have, want = ("raw counts", "already normalized values") if raw else ("normalized values", "raw counts")
        raise ValueError(f"This file holds {have}, but the loaded data holds {want}: they can't be "
                         "shown and analysed together.")
