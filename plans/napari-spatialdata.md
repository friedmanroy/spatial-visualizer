# Plan (on hold): the napari-spatialdata route

An alternative to [editor-layout.md](editor-layout.md), kept for later. Instead of building an
editor-style shell in Panel + Bokeh, move the viewer into **napari**, a desktop (Qt) image viewer.
napari already has most of that shell:
- layers panel
- tool buttons
- docked panels
- menus
- keyboard shortcuts
- themes

Its viewer would be the **napari-spatialdata** plugin (scverse), which already shows spatial
omics data stored as SpatialData.

**Status:** not started. This plan is a short **evaluation first**, then a decision. Nothing is
installed until that's agreed. The evaluation uses its own environment, separate from the app's.

## Why consider it

What napari gives without writing it:

| Wanted (editor-layout.md) | In napari / napari-spatialdata |
|---|---|
| Tool column | Each layer type has its own tool buttons (pan/zoom, select, add, draw polygon, rectangle, ellipse, freehand / lasso in recent versions, move) |
| Layers panel: visibility, rename, reorder, delete | Built in, for every layer |
| Right-hand collapsible panels | Dock widgets, which can be moved, tabbed and floated |
| Menu bar | Built in; plugins add items through npe2 menu contributions |
| Keyboard shortcuts and an editor for them | Built in (Preferences → Shortcuts) |
| Light / dark / custom themes | Built in, plus registering custom themes |
| Move sample | Each sample as its own layers, moved with the layer transform (translate / affine) |
| Text on the canvas | Layer text properties, or a shapes layer with text |
| Segmented cells | Labels layers (raster), fast even with many cells |
| H&E images, multiscale | A core strength (image layers, pyramids, OME-Zarr) |
| Coloring by obs columns and genes | napari-spatialdata's own widget |
| Native window, native file dialogs, all shortcuts | Yes, as a desktop app |

**Format:** SpatialData is also the scverse standard. Readers already exist (spatialdata-io) for
Visium, Visium HD, Xenium, MERSCOPE, CosMx and others.

## What it costs

- **A rewrite of all the UI.** About 30 UI modules (everything importing Panel or Bokeh, roughly
  12k lines) become Qt / magicgui widgets.
- **What carries over.** The about 28 non-UI modules (`state`, `hexbin`, `regions`, `de`,
  `celltyping`, `clustering`, `pathways`, `cellcomm`, `alignment`, `auto_align`,
  `figure_export`, readers, …) don't import Panel or Bokeh and could largely be kept.
- **Data model.** Files would be converted to SpatialData:
  - images, labels and shapes as elements, with the AnnData as a table that annotates them
  - hexagon pooling would produce its own table and shapes element per size
  - `Dataset` would wrap a SpatialData object, or sit next to one
- **Hexagons.** Shown as a points layer with the hexagon symbol (fast). As real polygons in a
  shapes layer they get slow above roughly tens of thousands. To be measured.
- **Zoom-dependent detail.** The coarse hexagons when zoomed out and finer levels / cells when
  zoomed in. napari doesn't do this for points. It would be a custom callback on camera changes.
  To be measured.
- **Installing.** Qt (PySide6 / PyQt) and vispy add size and a GPU/OpenGL dependency.
  - The launchers and `install_vis.bash` must cope with them.
  - Remote or HPC use goes through remote desktop rather than a browser.
- **The HTML export** no longer matches the live view. It could stay, built with Bokeh as now
  (Bokeh as a library, not the UI).
- **Being tied to napari's conventions.** Tool behavior, undo (partial: labels painting has it,
  shapes edits not in every version) and the layer model are napari's, not ours.
- **The tools we'd still write as napari widgets or layer callbacks:**
  - field-select
  - wand
  - ruler
  - export area
  - eraser for points/hexagons (napari's eraser is for labels)
  - Leiden / UMAP / DE / cell typing dialogs
  - our coloring logic: channel blending, pathways, cell–cell communication, hexagon filters

## Evaluation (about 1–2 days)

**Environment.**
- A separate environment, e.g. `uv venv .venv-napari`, with `napari[all]`, `napari-spatialdata`,
  `spatialdata` and `spatialdata-io`, pinned.
- Its own scripts under `spikes/napari/`, not part of the app.
- Only after the go-ahead to install.

**Datasets:**
1. A Visium file with many samples (spots, hexagons, H&E).
2. A Xenium file (single cells, cell outlines, morphology image, ~0.5–1M cells).
3. A single-cell-only .h5ad. With no positions, how does napari fit at all?

**Checks** (each answered with a number or a yes/no):

| # | Check | Pass if |
|---|---|---|
| 1 | Convert our AnnData (with `Dataset`'s sample handling) to SpatialData and open it | Opens with images, cells, obs coloring |
| 2 | Recolor 1M points by a gene | under 0.5 s |
| 3 | Pan/zoom 1M points + H&E | smooth (≥30 fps) on a typical laptop |
| 4 | 100k hexagons: points layer with hexagon symbol vs. shapes layer | points: smooth; note when shapes become unusable |
| 5 | Zoom-dependent hexagon level (camera callback swapping data) | no visible stutter |
| 6 | Lasso a region on the shapes layer, then select the cells inside it with `regions.cells_in_polygon` | works; outline round-trips |
| 7 | Move one sample's layers together (shared translate) | all its layers move together; we can read the offset back |
| 8 | Dock one existing widget rebuilt with magicgui (e.g. the hexagon filter) | it works and fits the look |
| 9 | Menu items and shortcuts from a plugin (npe2) | added and rebindable |
| 10 | Light/dark/custom theme | our docks follow the theme |
| 11 | Install with the double-click launchers on macOS and Windows | works on a clean machine, size acceptable |
| 12 | Save regions and annotations back to SpatialData / .h5ad | round-trips |

## Decision

| Result | Then |
|---|---|
| 1–7 and 11 pass | napari is a real option. Weigh it against how far editor-layout.md has got. A napari version could start as a **second front end** on the same non-UI modules, with the browser app kept until it catches up |
| 2–5 fail (speed with our data) | stay with editor-layout.md |
| 11 fails (installing) | stay with editor-layout.md, or keep napari as an optional "advanced viewer" for those who install it themselves |

## If we go ahead: rough phases

1. **Shared core.** Make the non-UI modules front-end-agnostic: no UI callbacks inside them; the
   `Dataset` API usable from both front ends.
2. **Reader and converter.** Our formats (h5ad, Seurat .rds, Xenium, OME-TIFF) into SpatialData
   plus our extra state (hexagon levels, fields, pathways).
3. **Viewer plugin.** Canvas layers per sample, coloring dock (Field / Gene / Pathway /
   Cell–cell communication), display dock.
4. **Regions** as shapes layers, kept in sync with `regions.Regions`. DE and cell-typing dialogs.
5. **Our tools** as napari widgets: field-select, wand, ruler, export area, point eraser.
6. **Exports:** image, HTML (Bokeh as a library), .h5ad / SpatialData zarr.
7. **Launchers and installer.**

## Open questions

- **Users.** Would they accept a desktop app with a heavier install in exchange for the editor
  shell?
- **Remote data.** Is viewing data on a remote / HPC machine through a browser needed? That
  favors staying web-based.
- **Format.** Switch the app's own saved format to SpatialData zarr, or keep .h5ad as the main
  format and convert on load?
