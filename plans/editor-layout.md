# Plan: an editor-style layout (Photoshop / Illustrator)

Replace the tabbed layout with one main canvas framed by editor-style bars:

- a **menu bar** across the top
- an **options bar** under it
- a **tool column** on the left
- **collapsible panels** on the right

The canvas has **two views of the same cells**, switched in the options bar:
- **Spatial:** tissue positions.
- **Single cell:** an embedding.

Everything works the same in both; only the coordinate system changes. The other tabs become
dialogs. The look comes from **preset themes**, picked in the settings and applied the next time a
window opens.

Stack: **stays Panel + Bokeh**. Small JavaScript pieces (Panel `JSComponent`, `CustomJS`) are
added only where Bokeh has no built-in tool.

"Cell" below means whatever the canvas draws: a hexagon, a segmented cell or a single-cell dot.

```
┌────────────────────────────────────────────────────────────────────────────┐
│ File  Gene sets  Preprocessing  Tools  Analysis  Window  Help              │  menu bar
├────────────────────────────────────────────────────────────────────────────┤
│ [Spatial|Single cell] ◀ [sample ▾] ▶ [All]  x0[ ] x1[ ] y0[ ] y1[ ] µm − + ⤢ │  options bar
├──┬──────────────────────────────────────────────────────┬──────────────────┤
│✋│                                                      │ ▾ Color by       │
│🔍│                                                      │ ▾ Regions        │
│➰│                    canvas (Bokeh)                    │ ▾ Samples        │
│⬠ │                                                      │ ▾ Display        │
│… │                                                      │ ▸ Hexagon filter │
├──┴──────────────────────────────────────────────────────┴──────────────────┤
│ status: tool hint · cursor position in µm · cells in view · busy note      │  status bar
└────────────────────────────────────────────────────────────────────────────┘
```

The status bar is new. It holds the one-line hints that sit above the plot today. As elsewhere
in the app, longer explanations still go in (?) tooltips.

## Decisions so far

- **Same stack.** Panel + Bokeh are kept. The non-UI modules (`state`, `hexbin`, `regions`,
  `de`, `celltyping`, `clustering`, `figure_export`, …) don't import Panel or Bokeh and are kept
  as they are. The work is in the UI modules.
- **Single cell is a view, not a dialog.** A **Spatial | Single cell** switch in the options bar
  changes the canvas's coordinate system.
  - Spatial is available only for data with spatial coordinates.
  - Coloring, panels, tools, dialogs, exports and DE work the same in both views.
  - **Regions belong to the view they were drawn in.** Today's embedding "selections" become
    Single cell regions.
- **The other tabs become dialogs.** Pathways and Cell types each open a dialog with their own
  inputs, buttons and results.
- **Align image** opens a modal dialog laid out like today's tab.
- **Long steps** (Leiden, UMAP, cell typing, …), even when started from a dialog, show the busy
  overlay over the **whole window**, as today.
- **Deleting a sample removes it from the data.**
  - It's gone from the session and from every export (.h5ad, HTML, figures).
  - A confirmation says plainly that this **can't be undone**.
- **The opened file is never overwritten.** Deleting a sample changes the session and every
  export, not the file on disk.
- **Move sample is Spatial-only.**
- **3-D tools.**
  - Rotate, pan, zoom, lasso, polygon, field-select and the export area work in 3-D.
  - The export area frames the projection as currently turned, and exports what the viewer sees.
  - Ruler, text and the eraser brush ask to switch to 2D first.
- **Moving a sample changes its coordinates in the .h5ad export.** It's handled like alignment:
  originals kept, the move recorded.
- **Themes are presets**, chosen in Settings and applied on the next window or reload: Light,
  Dark and a few standard ones. No live switching.

## Phase 0: settings and themes (first, so every new piece is themed from the start)

### Settings file
- `cache/settings.json`, through the helpers `cache.py` already has for it
  (`get_setting` / `set_setting`, also used for the file picker's last folders).
- Holds `theme`, then `shortcuts` (phase 6) and window preferences.
- Read once per session in `app.build()`. A broken or missing file means defaults, never a
  crash.

### Theme presets
New folder `viewer/themes/`, one set of files per theme:

| Theme | Base | Feel |
|---|---|---|
| Light | Panel `default` | close to today's look |
| Dark | Panel `dark` | dark grey UI, near-black canvas (like Photoshop's default) |
| Graphite | Panel `dark` | medium grey, lower contrast, Illustrator-like |
| High contrast | Panel `default` | black on white, thick borders, larger focus outlines, for projectors and accessibility |
| Solarized light (optional) | Panel `default` | warm cream background |

Each theme is defined by:
1. **`<name>.css`.** Only CSS custom properties (`--app-bg`, `--panel-bg`, `--text`,
   `--text-muted`, `--border`, `--accent`, `--canvas-bg`, `--hover-bg`, …), plus Panel's own
   `--design-*` / `--panel-*` variables. Custom properties are inherited through Panel's shadow
   DOM. That's why the themes use variables rather than plain style rules, which don't reach inside
   the widgets.
2. **Bokeh styling.** Canvas background, axis, grid, scale bar and label colors, as a
   `bokeh.themes.Theme` set on the session document plus a `spatial_plot.style_figure(fig, theme)`
   helper for figures built before the theme applies.
3. **Base Panel design.** `pn.config.theme = "default" | "dark"`, set in `app.build()` before
   anything is created.

**Applied on the next session.** `app.build()` reads the setting and applies it before building.
- **Settings → Theme** (under the File menu) saves the choice and says: *"Applies to windows
  opened from now on. Reload this window to apply it here; that returns to the start page."*
- A **Reload now** button sits next to it.
- Nothing is switched live, which avoids the cost and the half-themed states of re-styling a
  loaded page.

**Not affected by the theme:**
- **Data colors** (category palettes, gene colormaps). They stay the same, so a figure means the
  same thing in any theme.
- **Exports.** Saved figures (`figure_export`) and the HTML export always use a light, neutral
  style, so a dark theme never ends up in a paper by accident. A later option could export in the
  current theme.

**Audit.** About 45 hard-coded colors in 16 UI modules (`white`, `#f5f5f5`, `#666`, `#fff`, …
for example in `collapsible.py`, `de_dialog.py`, `error_dialog.py`, `color_controls.py`,
`regions_panel.py`) become variables. Without that they'd show light boxes in the dark theme.

**Later, not now:** a user CSS file (`cache/themes/*.css`) listed alongside the presets.

## Phase 1: the shell

**Done.** What was built differs from the design below in these ways:
- The frame is nested Panel rows and columns, not a CSS grid. It sized well enough in testing.
- `spatial_page.py` isn't split yet. It hands the frame its pieces (a `SimpleNamespace`), and
  the split into `canvas.py` moves to phase 1b, which rewrites the canvas for two views anyway.
- Preprocessing has no log1p or normalization items: both are chosen on the load page and change
  the data in place, so changing them means reloading. Hexagon size opens the Display panel.
- Leiden clustering and Cell typing open one dialog, since cell types are suggested for Leiden's
  clusters as they're found.
- Help → Keyboard shortcuts comes with phase 6. The theme button sits at the right of the menu bar.
- Pathways, Cell types, Align image and Single cell open as full pages with a way back, until
  phases 2 and 1b replace them.

**New module `viewer/shell.py`** builds the frame: a CSS grid of menu bar, options bar, tool
column, canvas, right panels and status bar. It's laid out with CSS grid rather than nested
`pn.Row` / `pn.Column` stretching, so the canvas takes what's left without Panel recomputing
sizes on every change.

**`spatial_page.py` is split** (today it's 1,400 lines building the sidebar, the canvas and the
header in one function):
- `canvas.py`: the figure, renderers, the zoom-in detail level, hover, background image and scale
  bar. It exposes what the tools need (`fig`, the sources, `view_box()`, `set_view(box)`, recolor
  hooks).
- The right-hand panels (below), each its own module.
- `app.build()` puts these into the shell instead of into `pn.Tabs`.

### Menu bar
A row of Panel `MenuButton`s. Each item opens a dialog or runs an action. The dialogs reuse the
overlay pattern of `DEDialog` / `HtmlExportDialog`.

| Menu | Items | Comes from |
|---|---|---|
| File | Open file… (new window, via `windows.open_new_window`), Add samples…, Save image…, Export HTML…, Export .h5ad…, Settings… (theme, shortcuts) | header buttons, `add_samples`, `windows` |
| Gene sets | Cell type genes…, Pathways…, Ligand–receptor pairs… | Cell types / Pathways tabs, `lr_db` |
| Preprocessing | log1p on/off, Normalization…, Hexagon size…, Gene filter…, Cell / hexagon filter… | `gene_filter_controls`, `hex_filter_controls`, the landing page's options |
| Tools | Compute embedding (PCA / UMAP / t-SNE)…, Leiden clustering…, Align image… (spatial only) | `embedding_page` parameters, `leiden_card`, `alignment_page` |
| Analysis | Cell typing…, Differential expression… | `celltype_controls`, `group_de`, `de_dialog` |
| Window | Show/hide each right-hand panel, Reset panel layout | new |
| Help | Keyboard shortcuts, About / version | `version` |

Preprocessing items that change the data (log1p, normalization, hexagon size) recompute through
`state.rebuild_viewer`. Their dialogs say beforehand that regions, colors and the view are kept,
and that recomputing may take a while.

### Options bar
- **View:** a **Spatial | Single cell** switch.
  - Spatial is greyed out, with a tooltip saying why, for data without spatial coordinates.
  - In Single cell, an **embedding picker** (any 2-D+ `obsm` entry) and **2D | 3D** sit next to it.
- **Sample:** ◀ dropdown ▶ plus an **All samples** button (moved from `sample_nav`).
- **View box:** x0/x1/y0/y1 inputs.
  - Spatial: in µm when `sample_um_per_unit` is known, otherwise in points.
  - Single cell: in embedding units.
  - The unit is shown next to them. They update on pan and zoom and set the view on Enter.
- **Zoom:** − / + / fit.
- **Tool options**, Photoshop-style: the selected tool's settings appear here (lasso mode, polygon
  shape, wand distance, brush size, …), so the left column stays icons only.
- **Theme:** shows the current theme and opens Settings → Theme. (Themes aren't switched here,
  since they only apply on the next window.)

### Right-hand panels
Built from `Collapsible`, so opening and closing stays cheap. Their open/closed state is kept in
settings.
1. **Color by:** Field / Gene / Pathway / Cell–cell communication, each with its own options
   (`color_controls`).
2. **Regions:** layer list (phase 3).
3. **Samples:** layer list (phase 3).
4. **Display:** cell size and shape, opacity, background (H&E) image and its opacity, µm per
   pixel (`display_card`, `background`, `scale`).
5. **Hexagon filter:** `hex_filter_controls`, kept as its own panel so it isn't buried in a menu.

The right column has its own scroll and a fixed width of about 320 px. Collapsing it entirely is a
later option.

## Phase 1b: one canvas, two views (Spatial, Single cell)

**Done, in steps that each left the app working:**
1. **Done:** for spatial files, Single cell is a view of the frame. A Spatial | Single cell switch
   sits in the options bar, with the embedding picker, 2D/3D, components, Pan/Lasso/Rotate and
   Reset next to it. Both views color through the one Color by panel; only the view shown
   recolors, the other catches up when switched to. The sample picker filters the cells in both.
   Compute embedding and Save turntable video are dialogs. Each view keeps its own Regions and
   Display panels. Unlike the design below, the two views are still two Bokeh figures swapped in
   the canvas area, not one figure with swapped coordinates (`coords.py`): the embedding view's
   3-D projection lives in its own figure, and swapping figures kept both working unchanged.
2. **Done:** lasso selections are Single cell regions, kept in `regions.Regions` (kind "embedding")
   with the embedding each was drawn on and how it was drawn (components, and the 3-D angle).
   The Regions panel lists the regions on the embedding shown; Analysis → Differential
   expression compares the regions of the view shown. The .h5ad export writes one column per
   view: `regions` (spatial, unchanged) and `regions_<embedding>` for each embedding with regions.
3. **Done:** single-cell files (no spatial coordinates) open in the frame too, with Spatial greyed
   out in the switch. The Single cell view then owns the Color by controls, Leiden and cell
   typing, and the .h5ad export; there's no Add/Rename samples, Export HTML or hexagon menu item.
4. **Done (not yet checked in the browser):** data pooled into hexagons gets the Single cell
   view as well.

In both views, everything that can be a tool is one: Rotate (3-D only), Pan, Zoom, Lasso,
Polygon, Field select, Export area and Eraser sit in the tool column, not in the options bar.

The Single cell tab (`embedding_page.py`, about 1,100 lines) has its own figure, coloring,
lasso, selections and DE. In this phase it **merges into the main canvas** as a second
coordinate system instead of becoming a dialog.

### Coordinate systems
New module `viewer/coords.py`: a `CoordinateSystem` with:
- `key`: `"spatial"` or the `obsm` key, e.g. `"X_umap"`
- the per-cell positions: aligned spatial coordinates, or the embedding's 2 components or 3-D
  projection
- units: µm / pts, or "UMAP 1 / UMAP 2"
- whether it has a scale bar, a background image and samples placed side by side
- `dims` (2 or 3)

**`canvas.py` draws whichever one is active.**
- Switching view swaps the positions in the existing sources.
- The colors don't need recomputing, since they're per cell and the same in both views.
- Each view keeps its own last view box, so switching back returns to where you were.

**What's drawn.** The same units in both views: cells, or the hexagons if the data was pooled into
hexagons when loaded. Today pooled data gets no Single cell tab; here it gets one, showing the
hexagons on their embedding.

**3-D.** The browser-side projection and turning (`_PROJECT_JS`, the orientation graphic,
`embeddings.rotation`) move from `embedding_page` into the canvas. In 3D a **Rotate** tool
appears in the tool column. Lasso and polygon select on the projection, as the lasso does now.

**Samples.**
- In Single cell, all samples share one embedding space.
- **All samples** shows them all.
- Picking one sample shows only its cells (others hidden), in the same embedding coordinates, so
  the axes don't jump.

**Data without spatial coordinates:** the app opens in Single cell; the Spatial switch is greyed
out. Embeddings missing on load are offered through Tools → Compute embedding.

### Regions per view
- `regions.Region` gets a `coords` key (`"spatial"`, `"X_umap"`, …).
- Saved regions without one are spatial, so the current cache files keep working.
- The Regions panel lists only the current view's regions.
- Region tools act on the current view.
- **Spatial regions** stay per sample, as now.
- **Single cell regions** cover all samples' cells inside the outline.
  - An outline is drawn in one embedding, so a region drawn on `X_umap` is listed only when
    `X_umap` is shown.
  - Its cells are still a fixed set and can be used for DE and coloring from either view.
- Today's embedding "selections" (lasso, "Save as field", DE between selections) become Single
  cell regions. They use the same Regions panel, DE dialog and .h5ad export as spatial regions.
  This replaces the separate selections code in `embedding_page`.
- .h5ad export: one obs column per view that has regions, e.g. `regions_spatial`, `regions_X_umap`.

### Tools in each view

| Tool | Spatial | Single cell |
|---|---|---|
| Pan, zoom, lasso, polygon, edit region, field-select, eraser, text, export area | yes | yes |
| Wand | neighbors in space | neighbors in the embedding (radius in embedding units) |
| Ruler | µm / pts | embedding units (a distance on a UMAP isn't meaningful; the status bar says so) |
| Rotate | — | 3D only |
| Move sample | yes | not offered |
| In 3-D | — | rotate, pan, zoom, lasso, polygon, field-select, export area (exports the current projection as shown); ruler, text and eraser brush ask to switch to 2D |
| Align image, background image, scale bar | yes | not offered |

## Phase 2: the tabs become dialogs

**Done, except for what waits on phase 1b.** Notes on what was built:
- `dialog.py` is a small custom component (`FloatingBox`): dragged by its title bar, resized from
  its corner, centered when first opened, kept where it was left for the session. A hidden one is
  on the landing page, since the browser only learns a custom component from the first page.
- Pathways, Cell type genes and Align image (modal) open as dialogs. They're still built when the
  viewer opens, so their listeners work as before, but go into their dialog on first opening:
  a table drawn while hidden gets its column widths wrong.
- Every dialog from phase 1 (add/rename samples, save image, gene filter, Leiden, DE, About)
  uses the same floating box and is non-modal.
- Compute embedding and Save turntable video stay on the Single cell page until phase 1b makes
  Single cell a view of the canvas.

**A reusable `viewer/dialog.py`.**
- A floating box inside the page: draggable by its title, resizable, with ✕.
- It's in-page, like `DEDialog`, not a new browser window, so it shares the session and data.
- **Non-modal by default:** the canvas behind it stays usable. This matters because coloring the
  canvas from a dialog is common (for example "color by top genes").
- Each dialog **builds its contents the first time it opens** and keeps them while open. That's
  how the Single cell tab already works.
- Remembers its size and position for the session.
- A long step started from a dialog shows the busy overlay over the **whole window**.

| Dialog | Opened from | Content | Modal? |
|---|---|---|---|
| Compute embedding | Tools → Compute embedding | `embedding_page`'s parameters card (PCA / UMAP / t-SNE settings). When done, switches to Single cell showing the new embedding | no |
| Save turntable video | File → Save turntable video (Single cell, 3D only) | `embedding_page`'s turntable card | no |
| Pathways | Gene sets → Pathways | `build_pathways_page` | no |
| Cell type genes / Cell typing | Gene sets → Cell type genes, Analysis → Cell typing | `build_markers_page` and `celltype_controls` | no |
| Leiden clustering | Tools → Leiden | `leiden_card` contents | no |
| Differential expression | Analysis → DE | `group_de` setup, then the existing `DEDialog` results | no |
| Align image | Tools → Align image | `build_alignment_page`, laid out as today (large, two plots) | **yes**: it changes coordinates, so the canvas is paused until it's closed |

**Work per page.**
- Each `build_*_page` takes a container size rather than assuming the whole window.
- Its top-level `pn.Row(sidebar, plot)` becomes a layout that fits the dialog.
- Listeners already registered on `state.*_listeners` keep working unchanged.

## Phase 3: layer panels (Regions, Samples)

**Done.** `layer_list.LayerList` drives the spatial and Single cell Regions panels and a new
Samples panel (`samples_panel.py`, shown when a file has more than one sample). Deleting a sample
builds a new `Dataset` without it (`samples_panel.remove_samples`); the row menu opens upward
when there's no room below it.

**One custom component, `viewer/layer_list.py`** (Panel `JSComponent`; SortableJS-style
dragging written by hand, no build step). Each row has:
- a drag handle
- a color swatch
- an eye icon (visibility)
- the name (double-click to rename)
- a menu (delete, merge…)

It syncs a list of `{id, name, color, visible}` with Python. Selecting several rows (Shift / Cmd)
is supported for merging and deleting.

**Regions:** rename, recolor, show/hide, delete, merge (union of polygons; `regions.Regions`
gets `merge(ids)`), reorder (drawing order). The rest of today's `regions_panel` (outline toggle,
grey-out outside) stays below the list.

**Samples:**
- rename (`Dataset.rename_samples`)
- add (`add_samples`)
- reorder (order in the dropdown and in All samples; `sample_grid` follows it)
- show/hide (in All samples)
- **delete**, which removes the sample's cells from the data:
  - **Confirmation first:** *"Delete sample X (N cells)? This removes it from the data and from
    every export. It can't be undone."*
  - It's **not on the undo stack**. Cell indices change, so the undo history is cleared, and the
    confirmation says so.
  - Removed: its rows in `adata`, the pooled hexagons and binnings, regions (both views), text,
    export box, alignment and background images, and its cached entries.
  - The embeddings stay for the remaining cells. Leiden and cell-typing results stay as they are
    for them; a note suggests re-running.
  - The loaded file on disk isn't overwritten: the app only writes when exporting. The deleted
    sample is absent from every export from then on.

## Phase 4: tool column, undo, and the simple tools

**Done.** Differences from the design below:
- The variants (lasso New / Add to / Subtract, polygon Freeform / Rectangle / Ellipse / N-gon,
  eraser Lasso / Brush) are chosen in a **tool bar under the options bar**, which shows the
  active tool's name and settings. It has a fixed height, so the canvas never shifts when tools
  change. There's no flyout.
- `history.History` keeps snapshots (about 50) rather than do/undo commands; `Regions` records a
  step on every change once its `.history` is set. Undo/redo also sit at the foot of the tool
  column and in the Edit menu.
- Field select refuses continuous fields (one value would match a single cell).
- Wand regions are saved as outlines, so after a reload they're rebuilt from the outline and can
  hold a few more cells than when drawn.

**Tool column.**
- The Bokeh toolbar is hidden (`toolbar_location=None`). Buttons in the column set
  `fig.toolbar.active_drag` / `active_tap` / `active_scroll`.
- Tools that share an icon (the lasso variants, the polygon variants) open a small flyout on
  long-press or right-click, as in Photoshop. The chosen variant is also set in the options bar.
- The cursor changes per tool.
- Each tool's hint shows in the status bar.

**Undo / redo, designed before the editing tools.**
- New module `viewer/history.py`: a per-session stack of commands, each with `do` and `undo`,
  limited to about 50 steps.
- Region changes, sample moves, erasing, text and the export box all go through it.
- Recoloring and view changes don't.
- Cmd/Ctrl+Z and Shift+Cmd/Ctrl+Z.

| Tool | How | Effort |
|---|---|---|
| Pan, Zoom (drag a box; scroll always zooms) | Bokeh `PanTool`, `BoxZoomTool`, `WheelZoomTool` | small |
| Lasso: new / add / subtract | `LassoSelectTool` with `mode` = replace / append / subtract, sent to `regions` as today | small |
| Edit region | existing `PolyEditTool` from `regions_panel` | done |
| Polygon: freeform | `PolySelectTool` | small |
| Polygon: rectangle / ellipse / regular n-gon | box drag (`BoxSelectTool`, or Pan events in `CustomJS`) turned into a polygon in Python | medium |
| Field-select | Tap gives the cell's value of the current field; others grey out (as the region grey-out does). Esc or clicking empty space clears it | small |
| Wand | Tap: cells with the same field value, connected through a spatial neighbor graph (radius from the lattice, set in the options bar), become a new region outlined by `simplify_outline` | medium |
| Ruler | Drag draws a line with its length in µm (or pts). Lines stay until cleared; Alt-click removes one | medium |

## Phase 5: tools that change things

**Done.** Differences from the table below:
- The export area is drawn by dragging a box (`BoxSelectTool`), not edited with `BoxEditTool`,
  which needed Shift+drag. In the Single cell view it's kept per embedding and 2D/3D.
- Text labels and export boxes are drawn in Save image and the HTML export; the HTML export crops
  to the export boxes when its crop option is on.
- Not yet checked in the browser: cropping and labels in Save image and the HTML export.

| Tool | How | Effort | Notes |
|---|---|---|---|
| Text | Click places a Bokeh `Label`; an inline input opens at that spot; drag to move; double-click to edit. Stored per sample, saved with the regions | medium | `figure_export` and `html_export` must draw the labels |
| Export area (layout) | A draggable, resizable box (`BoxEditTool`) per sample | medium | "Save image" and "Export HTML" crop to it when it's set, with an option for the whole view |
| Eraser | Two modes: **lasso-erase** (Lasso, then delete) and **brush** (drag in the browser with `CustomJS` Pan events, the brush size in the options bar; cells hit are hidden right away and sent to Python when the mouse is released) | medium–large | Erased cells become a `hidden` mask on `Dataset`, not removed from `adata`, so undo is cheap. Hexagons are re-pooled without them. The .h5ad export asks whether to leave them out |
| Move sample (Spatial) | Drag moves the whole sample in the browser (a per-sample offset applied by `CustomJS` while dragging, ~60 fps). On release the offset goes to Python and is saved as part of the sample's placement, like alignment | large | Regions, text, the background image, the export box and the All samples grid must follow the move; stored next to the alignment cache. **Written to the .h5ad:** `obsm['spatial']` holds the moved coordinates, the originals go to `obsm['spatial_original']` (as alignment already does), and the move is added to that sample's transform in `uns['spatial_alignment']` (`h5ad_export`, `alignment`) |

## Phase 6: keyboard shortcuts

**Done.** Differences from the design below:
- The editor is its own dialog, **File → Keyboard shortcuts…**, not a page inside Settings. It
  lists every action in two columns. Choosing a key another action has takes it from that
  action and says so; keys the browser keeps are refused. Only changes from the defaults are
  saved (`settings.json`, `"shortcuts"`).
- Extra defaults: R rotate (Single cell, 3-D), A edit outlines, = / - zoom in / out.
- Every key goes to Python (no browser-side tool switching); the delay isn't noticeable.
- **Shift / Alt while drawing.** With the lasso, polygon (all shapes) and wand, Shift adds to the
  region selected in the Regions list and Alt / Option takes away from it, whatever the
  New / Add / Subtract buttons say. The wand got Add to / Subtract buttons too.
- **Taking away is exact.** A region keeps its shapes and the shapes cut out of it, and each cut
  applies only to the shapes drawn before it, so a later Shift drawing can fill part of a cut
  back in. Regions with cuts are outlined by tracing the resulting shape. Older saved regions
  read as before.
- **Overlapping parts join.** When parts of a spatial region overlap (after a Shift drawing, a
  merge or an outline edit), they become one outline, traced on a fine grid; a gap they enclose
  becomes a hole in it.
- **Regions → ⋯ → Delete its cells** (one or several regions): erases the regions' cells and
  deletes the regions, as one undo step.

**`viewer/shortcuts.py`.**
- A small `JSComponent` listening for key presses.
- It ignores them while typing in an input.
- It sends the action name to Python, or switches the tool in the browser directly so there's no
  delay.

**Defaults, Photoshop-like:**

| Key | Action |
|---|---|
| H | pan |
| Z | zoom |
| L | lasso |
| P | polygon |
| F | field-select |
| W | wand |
| E | eraser |
| V | move sample |
| T | text |
| C | export area |
| I | ruler |
| Space (held) | temporary pan |
| [ / ] | brush size |
| ← / → | previous / next sample |
| Cmd/Ctrl+Z | undo |
| Shift+Cmd/Ctrl+Z | redo |
| Cmd/Ctrl+0 | fit to view |
| Esc | cancel or clear |

**File → Settings → Shortcuts.**
- A table of action and key, where you click a row and press the new key.
- It warns about conflicts.
- Saved in `settings.json`.

**Limit:** in a browser, keys the browser keeps for itself (Cmd+W, Cmd+T, Cmd+N, Cmd+Q, …) can't
be taken. The dialog refuses those. Phase 7 removes this limit.

## Phase 7 (optional): a native window

Wrap the local server in **pywebview**, opened by the launchers instead of the browser. This
gives:
- a native window with no browser tab
- native menus (the menu bar can mirror into the macOS menu bar)
- all keyboard shortcuts usable
- native file dialogs (replacing the tkinter workaround in `file_picker.py`)

"Open file" still starts a new process, as `windows.py` does today. This is optional and doesn't
change the rest of the plan.

## Files

| File | Change |
|---|---|
| `viewer/settings_dialog.py` | new: the Settings pop-up (theme for now) |
| `viewer/themes/*.css`, `viewer/themes/__init__.py` | new: theme presets (CSS variables, Bokeh theme, Panel base) |
| `viewer/shell.py` | new: grid frame, menu bar, options bar, status bar |
| `viewer/canvas.py` | new: the canvas, split out of `spatial_page.py`, drawing either view |
| `viewer/coords.py` | new: `CoordinateSystem` (spatial, or an embedding in 2-D / 3-D) |
| `viewer/embedding_page.py` | taken apart: 3-D projection into `canvas.py`, selections into regions, parameters and turntable into dialogs; then removed |
| `viewer/dialog.py` | new: floating, resizable, non-modal dialog |
| `viewer/layer_list.py` | new: layer list component |
| `viewer/history.py` | new: undo / redo |
| `viewer/tools/` | new: one module per tool, plus `palette.py` (the column) |
| `viewer/shortcuts.py` | new |
| `viewer/app.py` | builds the shell instead of `pn.Tabs`; applies the theme |
| `viewer/spatial_page.py` | split into `canvas.py` and the panel modules; then removed |
| `viewer/*_page.py` | sized for a dialog rather than the whole window |
| `viewer/regions.py`, `regions_panel.py` | `coords` key per region, merge, reorder, history; panel becomes the layer list |
| `viewer/state.py` | `hidden` cell mask, sample order and visibility, sample offsets, `delete_sample` |
| `viewer/h5ad_export.py` | moved coordinates and originals; one regions column per view |
| `viewer/figure_export.py`, `html_export.py` | text labels, export area, hidden cells, moved samples; always light-styled |
| 16 UI modules | hard-coded colors become theme variables |
| `pyproject.toml` | `viewer/themes/*.css` in package data |

## Order and checkpoints

Each phase ships on its own and leaves the app working:
1. **Phase 0.** Light looks like today. Dark is usable everywhere, including the dialogs and
   overlays.
2. **Phase 1.** Everything that was in the Spatial tab can be reached in the new frame.
3. **Phase 1b.** The Single cell view works for spatial and single-cell-only files. Embedding
   selections are regions.
4. **Phase 2.** No tabs left; every old tab's function is in a dialog or the Single cell view.
5. **Phase 3.** Regions and samples are managed only from the layer lists.
6. **Phase 4.** The Bokeh toolbar is gone; undo works for region edits.
7. **Phase 5.** Then phase 6 and, optionally, phase 7.

Testing stays short: per phase, a load of one Visium file, one Xenium file and one
single-cell-only .h5ad, the new pieces clicked through once, and an export.

## Open questions

- **Panel layout.** Allow dragging panels into another order, or detaching them? (Not planned;
  the Window menu only shows and hides them.)
