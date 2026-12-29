"""CellChatDB ligand-receptor pairs, downloaded on first use rather than shipped.

The first time the Cell-Cell view needs a species' pairs, its CellChatDB .rda (about
1.5 MB, GPL-3.0, from the CellChat repository) is downloaded, read with `rdata` (no R
needed), converted to cache/lr_cellchat_<species>.json, and the .rda deleted. Later
sessions read the JSON.
"""
from __future__ import annotations

import json
import os
import urllib.request

import pandas as pd

from .cache import CACHE_DIR, write_json_atomic

SOURCE_URL = "https://raw.githubusercontent.com/jinworks/CellChat/main/data/CellChatDB.{species}.rda"
SOURCE_NOTE = "CellChatDB v2 (jinworks/CellChat on GitHub, GPL-3.0)"
_TIMEOUT_S = 60


def json_path(species: str) -> str:
    return os.path.join(CACHE_DIR, f"lr_cellchat_{species.lower()}.json")


def is_downloaded(species: str) -> bool:
    return os.path.exists(json_path(species))


def load(species: str) -> list[dict]:
    """The species' pairs, or [] if not downloaded yet."""
    if not is_downloaded(species):
        return []
    with open(json_path(species)) as f:
        return json.load(f)["pairs"]


def download(species: str) -> list[dict]:
    """Downloads and converts the species' CellChatDB (see the module docstring), and
    returns its pairs. Raises on a network or format error, leaving nothing behind."""
    url = SOURCE_URL.format(species=species.lower())
    rda = json_path(species)[:-len(".json")] + ".rda"
    os.makedirs(CACHE_DIR, exist_ok=True)
    try:
        with urllib.request.urlopen(url, timeout=_TIMEOUT_S) as resp, open(rda, "wb") as out:
            out.write(resp.read())
        pairs = convert(rda)
    finally:
        if os.path.exists(rda):
            os.remove(rda)
    write_json_atomic(json_path(species), {"source": SOURCE_NOTE, "url": url, "pairs": pairs})
    return pairs


def _split_symbols(text) -> list[str]:
    return [s.strip() for s in str(text).split(",") if s.strip() and s.strip().lower() != "nan"]


def _blank(value) -> str | None:
    text = "" if value is None or (isinstance(value, float) and pd.isna(value)) else str(value).strip()
    return text or None


def convert(rda_path: str) -> list[dict]:
    """The pairs of a CellChatDB .rda: a list of `interaction` (one row per pair),
    `complex` (subunits of each multi-gene ligand / receptor), `cofactor` and `geneInfo`."""
    import rdata  # only needed here

    objects = rdata.read_rda(rda_path)
    db = next(iter(objects.values()))  # CellChatDB.mouse / CellChatDB.human
    interaction, complexes = db["interaction"], db["complex"]
    subunit_cols = [c for c in complexes.columns if str(c).startswith("subunit")]

    def genes(name: str, symbols) -> list[str]:
        """A ligand / receptor's genes: CellChat v2's own symbol list where it has one,
        else the complex's subunits, else the name itself (a single gene)."""
        listed = _split_symbols(symbols) if symbols is not None else []
        if listed:
            return listed
        if name in complexes.index:
            return [str(s) for s in complexes.loc[name, subunit_cols] if _blank(s)]
        return [name]

    has_symbols = "ligand.symbol" in interaction.columns and "receptor.symbol" in interaction.columns
    pairs = []
    for name, row in interaction.iterrows():
        ligand, receptor = str(row["ligand"]), str(row["receptor"])
        pairs.append({
            "name": str(row.get("interaction_name", name)),
            "pathway": str(row["pathway_name"]),
            "category": _blank(row.get("annotation")),
            "ligand": genes(ligand, row["ligand.symbol"] if has_symbols else None),
            "receptor": genes(receptor, row["receptor.symbol"] if has_symbols else None),
            "agonist": _blank(row.get("agonist")),
            "antagonist": _blank(row.get("antagonist")),
            "co_a_receptor": _blank(row.get("co_A_receptor")),
            "co_i_receptor": _blank(row.get("co_I_receptor")),
        })
    return pairs
