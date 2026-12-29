"""The physical scale of the coordinates: how many microns one coordinate unit is.

Found in the file where it says so:
- a Xenium output folder (read by xenium.py): cell positions are in microns already;
- Visium-style uns['spatial'][library]['scalefactors']: `microns_per_pixel` (Visium HD),
  else the 55 µm spot diameter over `spot_diameter_fullres` (standard Visium spots);
- Open-ST / spacemake: uns['puck_variables']['coord_by_um'] (coordinate units per µm, from the
  puck's width), or uns['mesh_variables']['px_by_um'] in meshed output.
These hold for the file's own obsm['spatial'] only: any other coordinates key is left unknown.
Otherwise it's unknown (None) unless the user enters it on the load page.
"""
from __future__ import annotations

import numpy as np

UNKNOWN = "None (unknown)"
#: a standard Visium spot's diameter, in µm
VISIUM_SPOT_UM = 55.0


def _positive(value) -> float | None:
    try:
        v = float(np.asarray(value).ravel()[0])
    except (TypeError, ValueError, IndexError):
        return None
    return v if np.isfinite(v) and v > 0 else None


def detect(adata, spatial_key: str | None) -> tuple[float | None, str]:
    """(µm per coordinate unit or None, where it came from - for the load page)."""
    if spatial_key is None:
        return None, "no spatial coordinates"
    uns = adata.uns
    if spatial_key != "spatial":
        return None, f"not known for obsm['{spatial_key}']"
    if "xenium" in uns:
        return 1.0, "Xenium: cell positions are in µm"
    for key, field in (("puck_variables", "coord_by_um"), ("mesh_variables", "px_by_um")):
        per_um = _positive(uns.get(key, {}).get(field)) if isinstance(uns.get(key), dict) else None
        if per_um:
            return 1.0 / per_um, f"Open-ST / spacemake: uns['{key}']['{field}'] = {per_um:.4g} units per µm"
    libraries = uns.get("spatial")
    if isinstance(libraries, dict):
        for lib, info in libraries.items():
            factors = info.get("scalefactors") if isinstance(info, dict) else None
            if not isinstance(factors, dict):
                continue
            mpp = _positive(factors.get("microns_per_pixel"))
            if mpp:
                return mpp, f"Visium: microns_per_pixel of '{lib}'"
            spot = _positive(factors.get("spot_diameter_fullres"))
            if spot:
                return VISIUM_SPOT_UM / spot, f"Visium: {VISIUM_SPOT_UM:g} µm spots, {spot:.4g} pixels across in '{lib}'"
    return None, "not found in the file"


def length_label(um_per_unit: float | None) -> str:
    """The unit lengths are given in: µm if the scale is known, else coordinate units."""
    return "µm" if um_per_unit else "pts"


def to_display(length_units: float, um_per_unit: float | None) -> float:
    """A length in coordinate units, in the unit length_label names."""
    return length_units * (um_per_unit or 1.0)
