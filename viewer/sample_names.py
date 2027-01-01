"""Renaming samples in the viewer (the Spatial tab's "Rename samples"): the sample column's
values, and everything kept under a sample's name - its drawn regions, its image alignment
and a tissue image loaded for it."""
from __future__ import annotations

from collections.abc import Mapping

from . import alignment


def rename(state, names: dict[str, str]) -> str | None:
    """Renames the samples of state.spatial ({current name: new name}); what's wrong with
    the names (nothing changed then), or None."""
    dataset = state.spatial
    records = alignment.records(dataset)  # before the split's column may change
    error = dataset.rename_samples(names)
    if error is not None:
        return error
    mapping = {old: new.strip() for old, new in names.items() if new.strip() != old}
    if not mapping:
        return None
    if records:
        alignment._set_records(dataset, {mapping.get(s, s): rec for s, rec in records.items()})
    images = dataset.adata.uns.get("spatial")
    if isinstance(images, Mapping):  # tissue images loaded for a sample (tissue_image)
        if any(k in mapping for k in images) and not any(mapping[k] in images for k in images if k in mapping):
            dataset.adata.uns["spatial"] = {mapping.get(k, k): v for k, v in images.items()}
    runs = dataset.adata.uns.get("xenium_runs")
    if isinstance(runs, Mapping):  # which Xenium run each sample's cells came from (xenium.run_for)
        dataset.adata.uns["xenium_runs"] = {
            k: {**v, "samples": [mapping.get(str(x), str(x)) for x in v.get("samples", [])]} if isinstance(v, Mapping) else v
            for k, v in runs.items()}
        dataset._xenium_runs = {}
    regions = state.regions
    if regions is not None and regions.dataset is dataset:
        for region in regions.items:
            region.sample = mapping.get(region.sample, region.sample)
        regions._changed()  # saves them under the new names (and column)
    return None
