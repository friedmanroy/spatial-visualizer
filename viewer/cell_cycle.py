"""Cell-cycle scores, made on load as scVelo's tl.score_genes_cell_cycle does it but with
scanpy alone: scanpy's score_genes of the S-phase and G2/M marker genes (Tirosh et al.
2016, as listed in scVelo), with as many control genes as the shorter list has genes; the
phase is the higher-scoring of S and G2M, or G1 when both scores are below 0.

Adds the fields S_score, G2M_score and phase. For data pooled into hexagons on load, the
hexagons are scored (single spots are too sparse) and every spot gets its hexagon's scores.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import scanpy as sc

from . import clustering

S_SCORE, G2M_SCORE, PHASE = "S_score", "G2M_score", "phase"
PHASES = ["G1", "S", "G2M"]
PHASE_COLORS = ["#9e9e9e", "#1f77b4", "#d62728"]
#: fewest marker genes of each phase the data must have to be scored
MIN_GENES = 5

# From scVelo (scvelo/tools/score_genes_cell_cycle.py), matched case-insensitively so
# human (MCM5) and mouse (Mcm5) symbols both work.
# fmt: off
S_GENES = [
    "Mcm5", "Pcna", "Tyms", "Fen1", "Mcm2", "Mcm4", "Rrm1", "Ung", "Gins2",
    "Mcm6", "Cdca7", "Dtl", "Prim1", "Uhrf1", "Mlf1ip", "Hells", "Rfc2",
    "Rpa2", "Nasp", "Rad51ap1", "Gmnn", "Wdr76", "Slbp", "Ccne2", "Ubr7",
    "Pold3", "Msh2", "Atad2", "Rad51", "Rrm2", "Cdc45", "Cdc6", "Exo1", "Tipin",
    "Dscc1", "Blm", "Casp8ap2", "Usp1", "Clspn", "Pola1", "Chaf1b", "Brip1", "E2f8",
]
G2M_GENES = [
    "Hmgb2", "Cdk1", "Nusap1", "Ube2c", "Birc5", "Tpx2", "Top2a", "Ndc80",
    "Cks2", "Nuf2", "Cks1b", "Mki67", "Tmpo", "Cenpf", "Tacc3", "Fam64a",
    "Smc4", "Ccnb2", "Ckap2l", "Ckap2", "Aurkb", "Bub1", "Kif11", "Anp32e",
    "Tubb4b", "Gtse1", "Kif20b", "Hjurp", "Cdca3", "Hn1", "Cdc20", "Ttk",
    "Cdc25c", "Kif2c", "Rangap1", "Ncapd2", "Dlgap5", "Cdca2", "Cdca8",
    "Ect2", "Kif23", "Hmmr", "Aurka", "Psrc1", "Anln", "Lbr", "Ckap5",
    "Cenpe", "Ctcf", "Nek2", "G2e3", "Gas2l3", "Cbx5", "Cenpa",
]
# fmt: on
#: current names of genes renamed since the list was made, tried when the old one is missing
ALIASES = {"Mlf1ip": "Cenpu", "Fam64a": "Pimreg", "Hn1": "Jpt1"}


def _no_report(text: str):
    pass


def marker_genes(dataset, genes: list[str]) -> list[str]:
    """`genes` as spelled in the dataset, those it has."""
    out = []
    for g in genes:
        found = dataset.match_gene(g) or (dataset.match_gene(ALIASES[g]) if g in ALIASES else None)
        if found is not None and found not in out:
            out.append(found)
    return out


def has_scores(adata) -> bool:
    return S_SCORE in adata.obs.columns and G2M_SCORE in adata.obs.columns


def score_cell_cycle(dataset, report=_no_report) -> list[str]:
    """Adds S_score, G2M_score and phase (returning their names). Raises ValueError if the
    data has too few of the marker genes (e.g. a targeted panel without them)."""
    s_genes, g2m_genes = marker_genes(dataset, S_GENES), marker_genes(dataset, G2M_GENES)
    if min(len(s_genes), len(g2m_genes)) < MIN_GENES:
        raise ValueError(f"Too few cell-cycle marker genes ({len(s_genes)} S, {len(g2m_genes)} G2M; "
                         f"at least {MIN_GENES} of each are needed).")
    width = dataset.analysis_width
    binnings = None
    if width is not None:
        report(f"{clustering.hex_profile_verb(dataset)} within hexagonal bins")
        units, binnings = clustering.hex_profiles(dataset, width)
    else:
        units = dataset.expression()
    unit = units.uns.get("unit", "cells")
    report(f"Scoring {len(s_genes)} S and {len(g2m_genes)} G2M genes in {units.n_obs:,} {unit}")
    ctrl = min(len(s_genes), len(g2m_genes))
    scores = {}
    for name, genes in ((S_SCORE, s_genes), (G2M_SCORE, g2m_genes)):
        tmp = sc.tl.score_genes(units, genes, ctrl_size=ctrl, score_name=name, copy=True, random_state=0)
        values = tmp.obs[name].to_numpy(dtype=np.float32)
        if binnings is not None:
            values = clustering.bins_to_cells(values, binnings, dataset.adata.n_obs, fill=np.float32(np.nan))
        scores[name] = values
    s, g2m = scores[S_SCORE], scores[G2M_SCORE]
    phase = np.where(s >= g2m, "S", "G2M").astype(object)
    phase[np.maximum(s, g2m) < 0] = "G1"
    phase[~(np.isfinite(s) & np.isfinite(g2m))] = None
    adata = dataset.adata
    for col in (S_SCORE, G2M_SCORE, PHASE):
        dataset.remove_field(col)
    adata.obs[S_SCORE], adata.obs[G2M_SCORE] = s, g2m
    dataset.signed_fields.update((S_SCORE, G2M_SCORE))
    adata.obs[PHASE] = pd.Categorical(phase, categories=PHASES)
    adata.uns[f"{PHASE}_colors"] = PHASE_COLORS
    return [S_SCORE, G2M_SCORE, PHASE]
