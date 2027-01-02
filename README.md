# Spatial Transcriptomics Visualizer

An interactive viewer for spatial transcriptomics and single-cell data. It opens **any**
AnnData `.h5ad` file, Seurat `.rds` object or 10x Xenium output folder in your browser, and
lets you color cells by any metadata field, gene or pathway, cluster them, suggest cell types,
draw regions and compare them.

## Install and start

### Windows, macOS and Linux (no Python needed)

1. Download the zip for your computer from the
   [Releases page](https://github.com/friedmanroy/spatial-visualizer/releases) (newest at the
   top): `spatial-visualizer-vX.Y.Z-windows.zip`, `...-mac.zip` or `...-linux.zip`. Unzip it
   anywhere.
2. Double-click the launcher inside:
   - **Windows:** `Start Spatial Visualizer (Windows).bat`
   - **macOS:** `Start Spatial Visualizer (Mac).command`
   - **Linux:** `Start Spatial Visualizer (Linux).desktop` (or run
     `./"Start Spatial Visualizer (Linux).sh"` in a terminal)
3. The app opens in your browser. The **first start takes a few minutes** (it downloads what it
   needs); later starts are quick. Closing the browser tab stops the app.

Works on 64-bit Windows 10/11, on **Macs with Apple silicon (M1 or later) running macOS 15
or newer**, and on 64-bit (x86-64 or ARM) Linux from 2019 or later (glibc 2.28+). Intel Macs
and older macOS versions aren't supported: some of the packages the app needs aren't available
for them.

**The first time only**, the system may block the launcher:

- **macOS** - "cannot be opened because it is from an unidentified developer": right-click the
  file, choose **Open**, then **Open** again (or **System Settings -> Privacy & Security ->
  Open Anyway**). If that doesn't work, open **Terminal**, type `source ` (with a space), drag
  `install_vis.bash` from the folder into the window and press Enter.
- **Windows** - "Windows protected your PC": click **More info -> Run anyway**.
- **Linux** - if double-clicking opens the `.desktop` file as text or does nothing, right-click
  it and choose **Allow Launching** (or **Properties -> Permissions -> Allow executing**). If
  your file manager won't run it at all, start the `.sh` file from a terminal once: after that
  **Spatial Visualizer** is in your applications menu, and starts from there. For the
  **Browse...** buttons, install `zenity` (`sudo apt install zenity`, `sudo dnf install
  zenity`, ...) - without it you can still type or paste file paths.

**Updating:** **Help -> Check for updates...** in the app finds a newer release and, if you
agree, installs it in the same folder (your saved choices in `cache/` stay). Then restart the
app with the launcher.

### Linux, from the source

Or run the app from its source with [uv](https://docs.astral.sh/uv/):

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

```bash
git clone https://github.com/friedmanroy/spatial-visualizer.git
```

```bash
cd spatial-visualizer && uv run --frozen --managed-python --python 3.13 spatial-visualizer
```

(Instead of `git clone`, you can download **Source code (zip)** from the Releases page.) Use
the last command to start the app again later, and `git pull` to update it.

### From source, for developers

With [uv](https://docs.astral.sh/uv/) (installs exactly the versions in `uv.lock`, like the
launchers do):

```bash
git clone https://github.com/friedmanroy/spatial-visualizer.git
cd spatial-visualizer
uv run --frozen spatial-visualizer
```

Or with pip, using **Python 3.12, 3.13 or 3.14** (3.15 doesn't have all the packages yet):

```bash
python3.13 -m venv venv
source venv/bin/activate              # Windows: venv\Scripts\activate
pip install -r requirements.txt
python st_visualizer.py               # or: spatial-visualizer
```

## Using it

1. **Pick your data** on the start page: type or browse to an `.h5ad` file, a Seurat `.rds`
   file (v4 or v5; R isn't needed) or a Xenium output folder. Several files can be loaded
   together, each becoming a sample.
2. **Check the settings** - which `obsm` entry holds the coordinates (or **None** for
   single-cell data), which matrix the genes come from, and which column separates samples.
   The defaults are usually right; clustering and cell typing are optional.
3. Click **Open viewer**. Spatial data opens on the **Spatial** tab, single-cell data on the
   **Single cell** tab.

Your choices (colors, sample column, drawn regions, image alignments) are remembered per file
in the `cache/` folder next to the app. **Help -> Check for updates...** keeps them; if you
unzip a newer version yourself instead, copy `cache/` into the new folder.

## Features

**Viewing**
- Color by any metadata field (each category toggleable, with its own color; numeric fields on a
  smooth color scale with a choice of palette and range) or by up to three
  genes / pathway scores at once as red, green and blue.
- Cells drawn as hexagons, squares or circles, detected from the layout (Visium, Visium HD,
  Stereo-seq, segmented cells...), and sized to tile the tissue.
- Browse samples / fields of view; hover a cell to see its values; the most expressed genes in
  view are listed above the plot.
- **Single cell** tab: UMAP, PCA or t-SNE in 2-D or rotatable 3-D, computed on demand (also for
  a selection of cells), with turntable videos.
- **Xenium**: segmented cell shapes, the morphology image, cell / nucleus outlines and single
  transcripts as you zoom in.
- **Open another window** runs a second copy of the app, e.g. to compare two files.

**Analysis**
- Leiden clustering, principal components and cell-cycle phase, computed on load.
- Cell-type suggestions from marker databases (PanglaoDB, CellTypist, CancerSEA, or imported
  ones such as CellMarker 2.0) and your own marker sets on the **Cell types** tab - a first
  guess to check, not a validated annotation. Databases are downloaded the first time (needs
  internet).
- Your own gene sets on the **Pathways** tab, scored like the built-in ones.
- Lasso **regions** (Spatial tab) or **selections** (Single cell tab), and **differential
  expression** between regions or between categories of any field, with a volcano plot, gene
  table and CSV download.
- **Align image** tab: move a sample's cells onto its tissue image, by hand, with landmarks,
  or automatically.

**Interactive code** (**Analysis -> Interactive code...**)
- A notebook of Python cells on the data on screen, always called `adata`: read and change its
  `.obs`, `.var`, `.obsm`, `.uns` and `.layers` (the file's layers are read the first time the
  console opens). Shift+Enter runs a cell and moves to the next, Ctrl/Cmd+Enter runs it and stays;
  **Run all** runs every cell. Magics (`%timeit`...), `display()`, tables and matplotlib figures
  work as in Jupyter, and `!command` output shows in the cell. Output appears while the cell
  runs, progress bars included.
- What a cell changes shows right away: new `.obs` columns can be colored by, new embeddings in
  `.obsm` appear in the Single cell view, genes are redrawn from a changed `.X`.
- Each drawn region is a True/False column `adata.obs['reg_<name>']` (spaces become `_`, other
  special characters are dropped). `adata.obs['vis_cells']` and `adata.var['vis_genes']` mark the
  cells and genes the viewer shows: filtering never removes rows from `adata`.
- Changing the number of cells or genes, or the shape of `.X` or a layer, isn't kept: `adata` goes
  back to how it was before the cell.
- `%pip install <package>` (or `!pip install`, or the **Install** field) installs packages for the
  console into `cache/user-packages`, limited to the versions of the packages the app runs on, so
  an install can't break the app. App updates keep them.
- **Reset packages…** (click twice to confirm) or `%pip reset -y` removes every package installed
  from the console, to start over when they don't work together. Restart the app afterwards.
- The code runs with your user's full rights, like any script you run yourself.

**Plugins** (**Analysis -> Plugins...**)
- A plugin is Python code saved for reuse, with a small form in front of it. Saved plugins are
  listed in the Analysis menu; each opens a dialog with its inputs and **Run**. Output shows while
  it runs and what it adds to `adata` shows in the viewer, as with the Interactive code console.
- **Create plugin...** opens the editor: a name and description, a **preamble** that runs once on
  this computer (`%pip install ...`, `!git clone ...`), the **inputs** (fields, genes, embeddings,
  layers, numbers, text, yes/no, a choice, and cell groups: drawn regions and / or values of a
  field) and the **code**, which gets `adata` and one variable per input. **Test run** tries it
  without saving.
- Plugins are saved in `cache/plugins`, so app updates keep them. **Export...** saves one to a file
  to share; **Import...** shows a plugin file's code before saving it. Import only plugins from
  people you trust: a plugin runs with your user's full rights.
- Two examples to import, in `plugins/examples/`: **Casei** (condition-specific cell–cell
  interactions) and **Palantir** (pseudotime from root cells). Their preambles install the
  libraries (Casei brings torch) the first time they run.

**Large data**
- Samples over a million spots are pooled into hexagons for analysis and drawing; zoom in to
  see single cells. Samples over 30 million spots can be pooled while the file is read, so they
  never have to fit in memory.

**Saving**
- **Save figure...** (PNG, PDF or JPEG) and **Save .h5ad**, which writes the data with everything the
  viewer added: clusters, cell types, pathway scores, regions, embeddings and colors.
- **Export HTML...** saves the samples as one standalone `.html` file to share: coarse hexagons,
  colored by any gene and by the fields and pathways you choose, with pan, zoom and hover. It opens
  in any browser without the app or an internet connection. Choose the hexagons per sample
  (25,000 by default) or a file size limit. Clustering, cell typing, differential expression and
  changing the hexagons need the app and aren't in the file.

### Exporting HTML from the command line

The same file can be made without opening the viewer. It includes every field in the file and
every pathway:

```bash
uv run --frozen spatial-visualizer export-html data.h5ad -o data.html --hexagons 25000
```

Use `--max-size 50` instead of `--hexagons` to keep the file under 50 MB. Run with `--help` for the
other options: the sample column, coordinates, layer, normalization, a pathways file, and only some
fields, pathways or samples. From the downloaded zips, run it in a terminal inside the unzipped
folder, after starting the app once with the launcher, with `uv/mac-arm64/uv` (macOS),
`uv\windows\uv.exe` (Windows) or `uv/linux-x64/uv` (Linux) in place of `uv`.

<details>
<summary>More detail on hexagons, normalization and cell typing</summary>

- **Hexagons** - normalizing, clustering and cell typing work on each hexagon's summed raw
  counts, and every spot gets its hexagon's result. Hexagons with little data (by default under
  half their sample's median spots per hexagon, or under 15 counts) are left out and drawn
  gray. Keep that minimum low: low counts can be real tissue, such as white matter. Hexagon
  size and filters are set on the start page.
- **Normalization** - raw counts always get `log1p`; `normalize_total` before it is optional
  (off by default). Data that doesn't look like raw counts is used as is.
- **Background genes** - mitochondrial genes are left out of clustering and cell typing by
  default; ribosomal and near-ubiquitous genes can be too.
- **Cell typing** - each cell is scored for every type (ULM by default, or AUCell / module
  score) and each cluster gets the type scoring significantly higher in it (decoupler);
  alternatively, a cluster's top genes are tested for over-represented marker sets.
- **Seurat files** - the `Spatial` assay's raw counts are used if present; coordinates come
  from the object's images or x / y columns in `meta.data`. Matrices stored on disk with
  BPCells must be converted to a regular sparse matrix in R first.
- **Aligning images** - applying an alignment rewrites the sample's `obsm['spatial']` (the
  original stays in `obsm['spatial_original']`) and can be undone. Align before drawing
  regions: aligning removes them.

</details>

## Troubleshooting

- **Reporting a bug** - send `cache/session.log` from the app's folder. It records what you
  did, the app's messages and any errors in the current run (starting the app again moves
  the last run's log to `cache/session.previous.log`). It includes the paths of the files you
  opened.
- **The launcher window shows an error** - the first line printed is the app's version;
  include it when reporting a problem.
- **Browse... does nothing / shows a warning (Linux)** - install `zenity`, or type the path.
- **The file dialog doesn't appear (macOS / Windows)** - it may have opened behind the browser.
- **To remove the app** - delete its folder and run `uv cache clean`.

## For maintainers

<details>
<summary>Dependencies, releases and project layout</summary>

**Dependencies** are pinned in `pyproject.toml` (`requirements.txt` just installs the package
from there). `uv.lock` pins everything they pull in; the launchers install exactly that
(`uv run --frozen`), so after changing dependencies run `uv lock` and commit `uv.lock`.

**Served locally only** - the app is meant to run on the user's own computer: `cli.py` binds the
server to `localhost`, and it must stay that way. The interactive code console
([plans/interactive-code.md](plans/interactive-code.md)) runs whatever Python is typed into it
with the user's full rights, so serving the app on a network address would let anyone who can
reach it run code on that computer.

**Releasing** - pushing a tag that matches `version` in `pyproject.toml` makes the
[release workflow](.github/workflows/release.yml) build the Windows, macOS and Linux zips (source,
`uv.lock`, launcher and a standalone uv) and publish them on the Releases page:

1. Set `version = "X.Y.Z"` in `pyproject.toml` and run `uv lock`.
2. Commit and push.
3. `git tag vX.Y.Z && git push origin vX.Y.Z`

**Layout**

```
st_visualizer.py        entry point (python st_visualizer.py)
pyproject.toml          package metadata and pinned dependencies
uv.lock                 exact versions of every package, used by the launchers
Start Spatial Visualizer (Mac).command / (Windows).bat   double-click launchers
Start Spatial Visualizer (Linux).desktop / (Linux).sh     Linux launcher (the .desktop runs the .sh)
install_vis.bash        one-time macOS setup if the launcher is blocked
plugins/examples/       example plugins to import (Casei, Palantir)
viewer/
  cli.py                starts the server
  app.py                start page + tabbed viewer
  landing.py            start page: file, coordinates, samples, hexagons, clustering
  state.py              loaded data and caches
  spatial_page.py       Spatial tab          spatial_plot.py   drawing cells
  embedding_page.py     Single cell tab      embeddings.py     PCA / UMAP / t-SNE
  alignment_page.py     Align image tab      alignment.py, auto_align.py
  markers_page.py       Cell types tab       celltyping.py, celltype_controls.py
  pathways_page.py      Pathways tab         pathways.py, data/pathways.json
  regions*.py, de*.py, group_de.py   regions and differential expression
  clustering.py, hexbin.py, prepool.py, cell_cycle.py   analysis
  xenium*.py, seurat.py, ome_tiff.py, tissue_image.py   file formats and images
  h5ad_export.py, figure_*.py        saving
  code_console.py, console_engine.py, cell_keys.py   Interactive code console
  layers.py, user_packages.py         its layers and installed packages
  plugins.py, plugin_panel.py, plugin_editor.py   plugins: store, run dialog and manager, editor
  file_picker.py        native file dialogs (osascript / zenity / kdialog / Tk)
  cache.py              per-file choices saved to cache/
```

</details>
