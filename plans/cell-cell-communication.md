# Cell-Cell communication coloring — design sketch

A third option in the Gene & pathway & LR section's `expr_mode` toggle
(`viewer/color_controls.py`): **Gene / Pathway / Cell-Cell**. Each R/G/B channel can
hold a ligand–receptor (LR) pair or a CellChat signaling pathway. Each cell (or hexagon)
is colored by the interaction score of its spatial k-nearest-neighbor neighborhood.

## 1. Ligand–receptor database (implemented: `viewer/lr_db.py`)

- **Downloaded on demand, not shipped.** The first time Cell-Cell needs a species,
  `CellChatDB.<species>.rda` is downloaded from
  `https://raw.githubusercontent.com/jinworks/CellChat/main/data/` (about 1.3–1.5 MB,
  GPL-3.0). It is read with `rdata` (no R), converted to
  `cache/lr_cellchat_<species>.json`, and the .rda is deleted. Later sessions read the JSON.
- **Entry shape:** name, pathway, category (Secreted Signaling / ECM-Receptor /
  Cell-Cell Contact), `ligand` and `receptor` as subunit lists (taken from CellChat v2's
  `ligand.symbol` / `receptor.symbol`, falling back to the complex table), plus agonist,
  antagonist and co-receptors. Those modifiers are stored but not applied yet.
- **Species:** guessed from gene-name casing, with a Species selector to override it.
- **Gene matching:** `Dataset.match_gene`. A pair is offered only if every subunit is in
  the dataset; the controls say "N of M pairs have all their genes in this dataset".

## 2. New module `viewer/cellcomm.py`

Pure functions that take arrays and return arrays, with no Panel code (as in `pathways.py`).

```python
def load_lr_db(path) -> list[dict]
def available_pairs(dataset, db) -> list[dict]          # all subunits matched

def unit_expression(dataset, gene, idx, binning) -> np.ndarray
    # per cell: dataset.gene_values(gene)[idx]
    # per hexagon: dataset.bin_gene_values(gene, idx, binning)  (pooled counts, log1p)

def complex_level(dataset, genes, idx, binning) -> np.ndarray
    # geometric mean of the subunits; any subunit at 0 → 0. Each subunit is pooled first:
    # over the neighborhood (neighbors' side) or the cell + its own_k - 1 nearest (own side, default 1 = the cell alone), so
    # sparse data, where subunits are rarely detected in one cell, still scores

@dataclass(frozen=True)
class Neighborhood:
    kind: str = "knn"          # "knn" now; "radius" once the data has a physical scale
    k: int = 30                # used by "knn"
    radius_um: float | None = None   # used by "radius"
    include_self: bool = False # autocrine: the center counts as its own neighbor

def neighborhood_weights(coords, nbhd: Neighborhood, keep=None, um_per_unit=None) -> sp.csr_matrix
    # The one place neighborhoods are built: scores only ever see the returned W.
    # "knn": cKDTree.query(k) on coords (cell coords or binning.centers).
    # "radius": cKDTree.query_ball_point(radius_um / um_per_unit); not implemented yet,
    #   raises until a scale exists. Adding it later changes only this function and the UI.
    # Row-normalized (n, n). Units dropped by the hexagon filter (`keep` False) are
    # neither centers nor neighbors. include_self adds the diagonal before normalizing.

def pair_score(L, R, W, method, direction) -> np.ndarray
```

**Scores (`method`):**

| method | receiving (default) | notes |
|---|---|---|
| `geo_mean` | `sqrt(R_i · (W L)_i)` | the baseline |
| `mass_action` | `x/(K+x)`, x = `R_i · (W L)_i` | saturating, CellChat-like; K ≈ 0.5 on scaled values |
| `niche` | `sqrt((W L)_i · (W R)_i)` | symmetric, no direction |
| `local_bivariate` | `z(R)_i · (W z(L))_i` | signed (bipolar colors), "unusually co-located" |

`direction="sending"` swaps L and R. Scale each gene to its 99th percentile in the sample
before combining, so different pairs share one color scale.

**Neighborhoods are built per sample:** `dataset.sample_indices(sid)` gives each sample's
cells, and samples never neighbor each other. For hexagons, compute on the **analysis
binning** (`binning.base or binning`) and average up to coarser display levels, as
`_bin_pathway_values` already does for pathway scores.

**Neighbor count in both modes:** there is no physical scale in the data yet, so cells
and hexagons both use k nearest neighbors (k = 30 by default). k hexagons cover more
tissue than k cells, and the k tooltip says so. Once a µm-per-unit scale is
added to the dataset, `Neighborhood(kind="radius")` becomes available and can be the
default whenever the scale is known, giving both modes the same physical range.

**Cache:** `W` per (sample, binning id, Neighborhood, hex_filter), and scores per
(pair, method, direction, W key). This works like `Dataset._gene_set_cache`.

## 3. UI changes in `color_controls.py`

- `expr_mode.options = ["Gene", "Pathway", "Cell-Cell"]`.
- Per channel: a `cellcomm_select` (Select, grouped by CellChat pathway, with an entry
  "▸ <pathway> (all pairs)" at the top of each group), shown only in Cell-Cell mode.
- One shared row above the channels, visible only in Cell-Cell mode:
  - **Score** (Select: the methods above)
  - **Neighbors k** (IntInput, default 30). Later this becomes a "k neighbors / radius µm"
    switch, shown only when the dataset has a scale.
  - **Include the cell itself** (Checkbox, off by default: autocrine signaling)
  - **Direction** (RadioButtonGroup: Receiving / Sending, hidden for `niche`)
  - **Species** (Select: Mouse / Human, preset from the guess)
  - Each control gets a (?) `TooltipIcon` with its explanation, not hint text.
- `_expression()`: add a third branch. The scores are already one value per drawn
  unit, so it skips the `_bin_*` step. `bipolar[label] = (method == "local_bivariate")`.
- Histograms, range sliders, hover and has_counts work unchanged, since they only see
  `drawn` arrays. For has_counts, treat Cell-Cell like Pathway ("any counts").
- `refresh_for_dataset`: rebuild the pair list for the new dataset's genes.

## 4. Later / optional

- **HTML export:** let `html_export.py` include Cell-Cell channels, as it does pathways.
- **Significance:** one permutation null per pair (shuffle expression within the sample,
  about 100 times), then show the score as a z-score. This is cheap because `W` is fixed.
- **Category-aware k:** use a smaller default k for "Cell-Cell Contact" pairs (about 6,
  the direct neighbors) than for secreted ones.
- **Response coupling:** multiply the receiving score by a target gene-set score from
  `pathways.json` (for example TGFβ comm × "TGFβ signaling" score) to see where a signal
  is both received *and* answered.

- **Physical radius:** once the data carries a µm scale, add `kind="radius"` (see §2).
  Category-aware defaults could then be distances (contact ≈ one cell diameter,
  secreted ≈ 100–250 µm) instead of k values.

## Decisions

1. **Neighborhood:** k nearest neighbors for both cells and hexagons, since the data has
   no physical scale yet. All neighborhoods are built in one place
   (`neighborhood_weights`), so a µm radius can be added later without touching the scores.
2. **Autocrine:** the cell is excluded from its own neighborhood by default, with a checkbox to include it.
3. **Species:** guessed from gene-name casing, with a selector to override it.
