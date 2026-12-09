# Spatial Transcriptomics Visualizer

An interactive [Panel](https://panel.holoviz.org/) + [Bokeh](https://bokeh.org/) viewer for
spatial transcriptomics data - and for single-cell data, on its embeddings - built to work with
**any** AnnData `.h5ad` file rather than one specific dataset. Nothing about the obs schema is
hardcoded: after loading a file you choose which `obsm` entry holds the coordinates (if any),
which matrix the genes come from, and which obs column separates samples/fields-of-view, and
color everything either by an obs field or by gene expression / gene-set (pathway) scores.

## Features

- **Coordinates and gene matrix** - the load page asks which `obsm` entry holds each cell's
  x / y position (`spatial` if there is one, else a key named like `xy` / `centroid` /
  `coord`), or **None** for single-cell data; the chosen positions are used as
  `obsm['spatial']` everywhere. **Gene expression from** picks `adata.X` or any of the file's
  layers - for coloring, normalizing, clustering, cell typing and differential expression alike
  (raw counts in the chosen matrix are normalized as usual).
- **Xenium** - open a 10x Xenium output folder (type its path, or pick its `experiment.xenium`):
  its segmented cells, with their counts per gene, are analysed like any other cells (with
  Xenium's own graph clusters and UMAP if the run has them). The cells are drawn as their
  **segmented shapes**, filled with their colors, at every zoom level (or as dots, if
  unticked). Under **Display settings** the Spatial tab also shows the run's **morphology
  image** (any of its stains, with its own brightness and opacity; a coarse copy zoomed out, a
  sharper level read for the view as you zoom in), the **cell / nucleus outlines** once few
  enough cells are in view, and the **transcripts** - of the genes in the Gene view's channels
  in their colors, or all of them when no gene is colored - once few enough are in view (the
  cells are then hidden under them). The transcripts are indexed into the cache folder the
  first time the folder is opened.
- **Single cell tab** - the cells on any embedding in `obsm` (UMAP, PCA, t-SNE...), in 2-D or
  3-D: pick the embedding and which of its components go on each axis; in 3-D, drag to turn the
  cells - a small X / Y / Z graphic in the corner shows how they're turned, and clicking it turns
  them back to face the X-Y plane; **Turntable video** saves one full turn from the view shown
  (MP4 or GIF; left-right or top-bottom, at the seconds per turn chosen). **PCA**, **UMAP** and **t-SNE** buttons compute them (on the normalized expression's
  highly variable genes; UMAP and t-SNE from the PCA, the file's own `X_pca` if it has one), each
  with several components - PCA 50, UMAP and t-SNE 3 by default, so they can be shown in 2-D or
  3-D; **UMAP / t-SNE parameters** sets the number of components (t-SNE at most 3), the PCs used, UMAP's neighbors and `min_dist`, and
  t-SNE's perplexity. **Compute on** a lasso selection instead of all cells to re-embed just those
  cells (their own PCA and variable genes, saved as e.g. `X_umap_Selection_1`). The same Field /
  Gene & Pathway coloring as the Spatial tab, and **lasso selections** - in 2-D or 3-D, each
  outlined and named on whatever embedding is shown - compared with differential expression or
  saved as a `selections` field. **Save figure…** saves the view as in the Spatial tab. Single-cell data (no coordinates chosen) opens on this tab, with a UMAP
  computed if the file has none, and Leiden, cell typing and **Save .h5ad** here; spatial data
  gets it as an extra tab (except data pooled into hexagons on load).
- **Generic field coloring** - pick any obs column; categorical fields get one checkbox +
  clickable color swatch per category (click a swatch to open the color picker), continuous
  fields are automatically binned into 10 groups with equal numbers of cells (so long-tailed
  fields such as total counts still spread across the colors).
- **Cell shapes** - draw cells as hexagons, squares or circles. **Auto** (the default)
  detects per sample whether the spots sit on a hexagonal grid (e.g. Visium), a square grid
  (e.g. binned Visium HD / Stereo-seq) or neither (e.g. segmented cells, Slide-seq -> circles).
  Markers are sized (and rotated) from the spacing between neighboring cells so they tile the
  tissue, and a slider makes them smaller or bigger.
- **Fields-of-view / samples** - pick which obs column splits the data into samples, then
  browse between them with a dropdown or Prev/Next.
- **Several files at once** - on the landing page, Browse can pick several files (shift- or
  cmd-click), or "+ Add another file" adds rows; each file becomes a sample under the name typed
  next to it. Files are combined over the union of their genes (a gene a file lacks is 0 there),
  as are files added later with "Add samples…". "Rename…" on the Spatial tab renames samples.
- **Huge samples** - samples with more than a million cells are drawn as hexagonal bins
  (by default about 50,000 hexagons over the sample's bounding rectangle - adjustable as
  **Hexagon edge length**, in the coordinates' units, under **Display settings**): each bin shows
  a gene's expression from its cells' summed counts, log1p'd per bin (like the hexagons
  clustering uses; the cells' mean if the data wasn't normalized by the app), or their most
  common selected category. Pathway scores are computed on each hexagon's pooled profile when
  the load page pooled the spots into hexagons, else they're the mean of the cells' scores. Zoom in until at most
  200,000 cells are in view (adjustable) and the cells there are drawn individually (as circles
  by default), colored per cell by expression; clusters and cell types computed on the
  hexagons color each cell like its hexagon.
- **Hide cells with zero counts** - a checkbox under **Display settings** leaves out the cells
  (or hexagonal bins) with no counts of the genes shown in the Gene view - or, when coloring by
  a field or pathway, no counts at all. The header says how many are hidden.
- **Several windows at once** - **Open another window** (top right, and on the load page)
  starts a separate copy of the app on its own random port, in a new browser tab: e.g. to look
  at two files side by side. Each window runs in its own process, so a slow step in one never
  holds up another; each stops on its own once its tab is closed. A copy started this way has
  no console window, so its messages go to `cache/logs/`.
- **Top genes in view** - the header above the plot lists the 4 most expressed genes among
  the cells currently in view, updating as you pan and zoom.
- **Hover tooltips** - hovering a cell (or hex bin) shows its category in the current field
  (with the confidence for suggested cell types), or its values for the genes / pathways shown.
- **Hexagons for huge samples** - when a sample has more than a million spots, they're too
  sparse to analyse one by one, so the load page pools them into hexagons (edge length
  adjustable there): normalizing, clustering and cell typing all work on each hexagon's
  **summed raw counts**, and every spot gets its hexagon's result. Smaller data is analysed
  cell by cell.
- **Samples too big for memory** - when a file has a sample of more than 30 million spots,
  a step before the others offers (ticked by default) pooling each sample into about 2
  million hexagons as the file is read: `.X` is read in chunks of rows, each added into its
  hexagons, so the spots' expression is never all in memory. The hexagons then stand in for
  the spots everywhere: summed counts (their mean if `.X` isn't raw counts), the most common
  value of categorical obs columns, the mean of continuous ones, and `n_spots`. Seurat `.rds`
  and old-layout `.h5ad` files can't be read in pieces, so they're read whole first.
- **Normalization** - raw counts always get `log1p`; a checkbox on the load page (off by
  default) adds `normalize_total` first, per hexagon or per cell. With hexagons, single
  spots stay raw counts. If `.X` doesn't look like raw counts it's used as-is, and a hexagon
  holds its spots' mean.
- **Hexagon filter** - hexagons with too little data are left out of clustering, cell typing
  and differential expression, before normalizing, and drawn gray with their spots
  unlabeled: by default those with under 50% of their sample's median spots per hexagon (a
  tile's rim, fiducial marks) or under 15 total counts. A histogram of total counts shows what
  the minimum removes. Keep it low: low counts alone can be real tissue, such as white matter.
  The same panel sets how widely a gene must be detected to be picked as variable for PCA and
  Leiden on hexagons (by default in at least 2% of them).
- **Principal components** - opening the viewer adds the first 5 principal components of the
  expression as fields `PC1`-`PC5` (same genes as clustering, scaled), computed on the hexagons
  when the load page pooled spots into them (each spot gets its hexagon's value), else on the
  cells. In a Gene & Pathway channel (`PC1 (field)`...), positive and negative values get
  opposite colors.
- **Cell-cycle phase** - opening the viewer also adds `phase` (G1 / S / G2M), made like scVelo's `score_genes_cell_cycle` but with scanpy alone:
  `sc.tl.score_genes` of scVelo's S and G2/M marker genes (Tirosh et al. 2016, matched
  case-insensitively), the phase being the higher score, or G1 when both are below 0 (the scores
  themselves aren't kept as fields). Scored on the hexagons when spots were pooled into them, else
  on the cells; skipped when the file already has `phase`, `S_score` or `G2M_score` or has fewer than 5 markers of either phase (e.g. a gene panel without them).
- **Leiden clustering** - at load time or from the **Leiden clustering & cell types** panel,
  using scanpy's standard pipeline (HVGs, PCA, neighbors, `sc.tl.leiden`), on the hexagons
  when the load page pooled spots into them (every spot gets its hexagon's cluster), else on
  the cells.
- **Background genes** - mitochondrial (`MT-`), ribosomal-protein (`RPS`/`RPL`) and genes
  detected in almost every cell / hexagon can be left out of clustering, cell typing
  and the "most expressed genes" shown (mitochondrial genes are left out by default).
- **Cell-type suggestions** - optionally, each Leiden cluster (or, at load time without
  Leiden, each hexagon / cell on its own, by its best-scoring type) gets a suggested cell type from
  a marker database's genes - PanglaoDB (default), CellTypist (finer immune subtypes) or
  CancerSEA (cancer cell states: hypoxia, EMT, stemness...). Every cell (or, for a hexagon
  clustering, every hexagon) is scored over all genes with ULM (decoupler's PanglaoDB
  tutorial, the default), AUCell (decoupler) or a module score (scanpy `score_genes`), and
  each cluster gets the type that scores significantly higher in it than elsewhere
  (decoupler `rankby_group`). Alternatively, *top-gene overlap* tests each cluster's own top
  genes (scanpy Wilcoxon) for over-represented marker sets (decoupler ORA). Each cell's
  confidence is the percentile of its score for its type; a spot gets its hexagon's. The species (human or mouse) is preset from the gene names (and can be changed); pick the
  tissue to keep off-tissue types out; a table shows each cluster's suggestion, score and
  runners-up. A rough first guess to check against known markers - not a validated
  annotation. Each database is downloaded through decoupler/OmniPath the first time it's
  picked (needs internet) and then kept in `cache/`. Databases OmniPath doesn't serve -
  CellMarker 2.0's `Cell_marker_Human.xlsx` (curated markers kept), a TISCH2 dataset's
  marker-gene table, or any table with a cell-type and a gene column - can be imported from
  a downloaded file on the **Cell types** tab.
- **Your own marker sets** - a **Cell types** tab lists your own marker gene sets in an
  editable table: change a type's genes, switch types off, add cell types (one named like a
  database type replaces its markers), or view a set as a pathway score.
  It shows how many of each set's markers are measured in your data, and can re-run cell
  typing on an existing clustering right away. The suggestions table lists the markers
  behind each call. Your changes are saved in `cache/custom_markers.json` and used for every
  dataset; the Leiden panel picks the database only, your sets only, or both.
- **Gene & Pathway view** - RGB-channel overlay of up to three genes or gene-set (pathway)
  scores at once, with autocomplete gene search, a description + gene list for each pathway,
  and a small histogram of the score distribution under each channel.
- **Custom pathways** - a **Pathways** tab where you paste a comma- or line-separated gene
  list to add your own gene set. It's immediately available in the Gene & Pathway coloring,
  and saved to `cache/custom_pathways.json` so it's loaded automatically next time (the
  default `pathways.json` is left untouched).
- **Regions (lasso)** - in the **Regions & differential expression** panel, turn on **Draw
  regions** (or pick the lasso in the plot's toolbar) and drag around areas of the tissue. Each
  lasso makes a new region, or grows a chosen one; regions get their own color and an outline
  with their name, and can be renamed, recolored or deleted. Membership is tested against every
  cell of the sample, so it works the same over hexagonal bins or zoomed-in cells. **Gray out
  cells outside the regions** keeps any coloring only inside them, and **Save as field** adds
  them as a `regions` field to color by (`regions_2` if the
  file already has a `regions` column). Regions are saved with the file in `cache/` and come
  back the next time it's opened with the same sample/FOV column.
- **Differential expression between regions** - compare each region with the rest of its
  sample (the default), each region with all the other regions, or region A with region B,
  using scanpy's `rank_genes_groups` (Wilcoxon or t-test) on the log-normalized data, with
  background genes left out and at most 20,000 random cells per side. The results open in a
  pop-up with a tab per comparison: a volcano plot (click a gene to color the tissue by it), a
  searchable, sortable gene table (log2 FC, adjusted p-value, % of cells expressing on each
  side), buttons to color by the top up / down or checked genes, and a CSV download. Cells
  in one drawn region aren't independent replicates, so treat the p-values as a ranking.
- **Compare groups** - differential expression between categories of any categorical field:
  one or more categories (e.g. Leiden clusters 1 and 3) against other chosen categories or all
  other cells, with the same test and results pop-up as the regions. On the Spatial and Single
  cell tabs.
- **Save .h5ad** - the red button next to **Save figure…** saves the data with everything the
  viewer added as a new `.h5ad`, at the finest resolution it holds (the file's cells / spots,
  or the ~2 million hexagons per sample of a pooled huge file): `.X` as loaded (raw counts),
  every obs column including Leiden clusterings, suggested cell types and principal
  components, each pathway's score as `pathway_<name>` (scored as the plot shows it - per
  spot, or on its hexagon when spots are pooled), the drawn regions as a `regions` column,
  and the categories' colors in `uns`. Embeddings in `obsm` (the file's and those computed on
  the Single cell tab) are kept. Samples aligned on the **Align image** tab are saved in their
  aligned coordinates (see below).
- **Align image** - for files whose tissue image doesn't line up with the cells. Pick a sample
  and an image; the cells are drawn as hexagons colored by total counts (or spots per hexagon,
  or a gene) over the image, starting at its center, with an opacity slider to see through
  them. The image only turns in 90° steps or mirrors; the cells are moved instead - drag to
  move them, or to rotate and scale them around their center, or type the center, scale and
  angle. **Landmarks** are faster: click a spot on the cells, then the same spot on the image;
  1 pair shifts the cells onto it, 2 or more also scale and rotate them (least squares), with
  the average distance left shown, and from 3 pairs on a mirrored image is detected and a
  fix offered. **Find the alignment automatically** places the cells itself: their spots are
  pooled into hexagons of several sizes, and for each, three ways are tried over every turn,
  size and mirror image - sliding a picture of the cells (colored by total counts, spots, a gene
  or any numeric field) over the image for where the two look most alike, both high-passed
  (works for a capture tile cut from a larger section), matching SIFT features (OpenCV) with
  RANSAC, and laying the cells' outline over the tissue's (for whole sections). A fit by the
  pictures wins if they clearly match there, otherwise the outline's; a rectangular tile never
  gets an outline fit, and when nothing fits it says so. Check the result, fine-tune it, then
  apply. **Apply** rewrites the sample's `obsm['spatial']` in the stored image's frame,
  so the image lines up "As stored" here and in scanpy / squidpy; the original coordinates
  stay in `obsm['spatial_original']` and the transform in `uns['spatial_alignment']`, and it
  can be undone. Align before drawing regions: aligning a sample with drawn regions removes
  them (after a confirming click), since their outlines no longer match the cells.
- **Persistent choices** - custom category colors, which fields are enabled, the
  sample/FOV column, image alignments and the drawn regions are cached to
  `cache/` inside the app's folder (gitignored) and reloaded automatically the next time you open the same file.
- **Native file browser** - "Browse..." opens the OS's own file picker.
- **Loading overlay** - long steps (loading, clustering, cell typing...) gray out the page with a
  checklist of the step's stages and a live timer for each.
- **Error dialog** - any unexpected error shows a popup with the traceback instead of silently
  freezing the page.

## Getting started - the easy way (no Python needed)

For people who just want to use the app. No Python, no terminal, no admin rights.

1. Download the zip for your computer from the
   [Releases page](https://github.com/friedmanroy/spatial-visualizer/releases) (the newest
   release is at the top): `spatial-visualizer-vX.Y.Z-windows.zip` or `...-mac.zip`. Unzip
   it and put the folder wherever you like.
2. Inside it, double-click:
   - **Mac:** `Start Spatial Visualizer (Mac).command`
   - **Windows:** `Start Spatial Visualizer (Windows).bat`
3. A small text window opens and the app appears in your browser.
   - The **first launch** downloads everything it needs and can take a few minutes. Later
     launches are much faster.
   - Closing the browser tab stops the app (about half a minute later, so reloading the page
     doesn't). If another copy is already running, the new one opens on a different port. To
     work in several windows at once, use **Open another window** inside the app.

**First time on a Mac:** macOS may say the file "cannot be opened because it is from an
unidentified developer". Right-click (or Control-click) the file, choose **Open**, then click
**Open** again. On newer macOS versions you may instead need to go to
**System Settings -> Privacy & Security** and click **Open Anyway**. You only need to do this once.

If that doesn't work (or you'd rather skip it), open **Terminal**, type `source ` (with a
space after it), drag the `install_vis.bash` file from this folder into the Terminal window,
and press Enter. This one-time setup unblocks the launcher, and then double-clicking works.

**First time on Windows:** if a blue "Windows protected your PC" box appears, click
**More info -> Run anyway**. You only need to do this once.

<details>
<summary>What the launcher actually does</summary>

It runs [uv](https://docs.astral.sh/uv/), the tool that sets up and runs the app. Release zips
include it (in `uv/`); otherwise the launcher installs it into your user folder (once). uv then provides a
private copy of Python and the required packages. Nothing is installed system-wide, and any
Python you already have is left untouched.

The launcher always runs the version of the app **in this folder**; to update, get a newer zip.
The text window shows which version is running, and so does every error it prints - include
that line when reporting a problem.

Saved colors and field choices are kept in the `cache/` folder inside this folder. To keep
them when switching to a newer zip, copy `cache/` into the new folder.
To remove everything: delete this folder, run `uv cache clean`, then delete uv itself (see
the uv docs).
</details>

### Releasing a new version (maintainers)

The version is the `version` in `pyproject.toml`. Pushing a matching git tag makes the
[release workflow](.github/workflows/release.yml) build `spatial-visualizer-vX.Y.Z-windows.zip`
and `...-mac.zip` (the committed source, `uv.lock`, the launchers and a standalone uv) and
publish them on the [Releases page](https://github.com/friedmanroy/spatial-visualizer/releases):

1. Set `version = "X.Y.Z"` in `pyproject.toml`, then run `uv lock` (it only updates the app's
   own version in `uv.lock`).
2. Commit and push.
3. Tag and push the tag:
   ```bash
   git tag vX.Y.Z && git push origin vX.Y.Z
   ```

The workflow stops if the tag doesn't match `pyproject.toml`. Its progress is under the
repository's **Actions** tab, and the release appears a minute or two later.

## Getting started - for developers

Requires Python 3.12+.

```bash
git clone git@github.com:friedmanroy/spatial-visualizer.git
cd spatial-visualizer
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt     # or: pip install -e .
```

Dependencies are pinned in `pyproject.toml`. `requirements.txt` just installs this package
(in editable mode) from there. `uv.lock` pins every package they pull in as well; the
double-click launchers install exactly what it lists (`uv run --frozen`), so after changing
the dependencies run `uv lock` and commit the updated `uv.lock` with them.

## Usage

```bash
python st_visualizer.py     # or, after installing: spatial-visualizer
```

(Or double-click a `Start Spatial Visualizer` launcher, see above.) This opens a browser tab with a landing page. From there:

1. Enter (or browse to) the path of an `.h5ad` file - spatial (coordinates in any `obsm`
   entry) or single-cell - or of a Seurat object (v4 or v5) saved with `saveRDS` as `.rds`.
   R isn't needed to read it. The app uses the `Spatial` assay's raw counts if there are any
   (else the active assay's, else its normalized `data`), and `meta.data` becomes the obs
   columns. Coordinates come from the object's images (Visium, Slide-seq, Xenium / FOV), or
   else from x / y columns in `meta.data`. With several images, a new `image` column tells
   them apart, so you can pick it as the sample column. Matrices Seurat v5 keeps on disk
   (BPCells) can't be read from the `.rds` alone; convert them to a regular sparse matrix in R
   before saving.
2. Once loaded, go through the numbered steps: **Data** (the `obsm` key of the coordinates, or
   **None** for single-cell data; the matrix the genes come from, `adata.X` or a layer; and the
   obs column separating samples / fields of view, or **None** - remembered for next time),
   **Hexagons** (shown when a
   sample has more than a million spots: their edge length, and which low-data hexagons to
   leave out), **Normalize** (whether to `normalize_total` before the `log1p`; off by default),
   **Leiden clustering** and **Cell types** (both optional, on the hexagons or the cells).
3. Click **Open viewer**. The **Spatial** tab shows each cell as a hexagon, square or circle (auto-detected)
   (sized so they tile the tissue by default, adjustable with the **Cell size** slider) with per-sample
   navigation and the Field / Gene & Pathway coloring controls described above. Single-cell
   data opens on the **Single cell** tab instead.

Closing the last browser tab shuts the server down automatically (after about 3 s,
so a page reload doesn't).

## Data

- `viewer/data/pathways.json` - the gene-set definitions used by the Gene & Pathway view. Each entry
  has a `source`, a `description`, and a list of `genes` (edit or extend freely - the app reads
  this file at startup; your own gene sets can be added on the Pathways tab).
- The bundled Open-ST/RCTD `.h5ad` used during development is **not** included in this
  repository (too large for git) - point the app at your own `.h5ad` file instead.

## Project layout

```
st_visualizer.py         entry point (`python st_visualizer.py`)
pyproject.toml           package metadata + pinned dependencies (`spatial-visualizer` command)
uv.lock                  exact versions of every package, used by the launchers
Start Spatial Visualizer (Mac).command / (Windows).bat   double-click launchers
.github/workflows/release.yml   builds the release zips when a vX.Y.Z tag is pushed
viewer/
  cli.py                 starts the server (shared by the script and the installed command)
  app.py                 assembles the landing page and the tabbed main viewer
  landing.py              load page: file, coordinates, gene matrix, samples, hexagons, normalization, Leiden, cell types
  prepool.py              pooling samples over 30M spots into ~2M hexagons while the file is read
  h5ad_export.py          "Save .h5ad…": the data plus everything the viewer added
  spatial_page.py          "Spatial" tab
  alignment_page.py        "Align image" tab: move a sample's cells onto its tissue image
  alignment.py             the transforms behind it, and applying / undoing / restoring them
  auto_align.py            automatic alignment: template matching, SIFT + RANSAC, tissue outlines
  embedding_page.py        "Single cell" tab: embeddings in 2-D / 3-D, lasso selections and their DE
  embeddings.py            which obsm entries are embeddings; PCA / UMAP / t-SNE on demand
  regions.py               lasso-drawn regions: polygons -> cells, saved per dataset
  regions_panel.py         "Regions & differential expression" panel + region outlines on the plot
  de.py                    differential expression between regions (scanpy rank_genes_groups)
  de_dialog.py             pop-up with DE results: volcano plot, gene table, CSV download
  group_de.py              "Compare groups" panel: DE between categories of an obs field
  pathways_page.py         "Pathways" tab: add/remove custom gene sets
  color_controls.py        shared Field / Gene & Pathway coloring controls
  fields.py                 generic obs-column classification (categorical/binned/unusable)
  colors.py                 palette assignment, RGB blending
  histogram.py               gene/pathway score distribution histograms
  pathways.py                pathways.json + custom pathway loading, score_genes scoring
  cell_cycle.py              cell-cycle phase (scVelo's S / G2M genes, scanpy's score_genes) on load
  clustering.py              normalization check, PCA/neighbors, Leiden (per cell or per hex bin)
  hexbin.py                  hexagonal binning (huge samples, sub-cellular spots), hexagon filter
  hex_filter_controls.py     hexagon filter widgets
  gene_filter_controls.py    "leave out background genes" widgets
  celltyping.py              marker databases + decoupler cell-type suggestions for clusters
  celltype_controls.py       species / tissue widgets and the suggestions table
  markers_page.py            "Cell types" tab: your marker sets, database import
  busy_overlay.py            full-page "working..." overlay
  background.py              runs slow, non-essential work (tooltip genes, histogram overlays) after a recolor
  collapsible.py             the sidebar's collapsible sections (much cheaper to open than pn.Card)
  windows.py                 "Open another window": a separate copy of the app on a random port
  spatial_plot.py            spatial rendering (hexagon/square/circle glyphs sized from cell spacing)
  state.py                   AppState / Dataset - loaded AnnData(s) + caches; reading coordinates, embeddings, layers
  cache.py                   persists per-dataset color/field choices and regions to cache/
  file_picker.py              native OS file-picker integration
  error_dialog.py             global error popup
  version.py                  the app's version (from pyproject.toml), printed with errors
  data/pathways.json        example gene-set definitions (bundled with the package)
```
