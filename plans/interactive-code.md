# Plan: an interactive code console (Analysis -> Interactive code)

A notebook-like Python console inside the viewer. The data on screen is always `adata`. Code
reads and changes its `.obs`, `.obsm`, `.var`, `.uns` and `.layers`, and what it adds shows up in
the viewer: a new `.obs` column can be colored by, a new embedding can be plotted. Packages can be
installed from the console for more advanced analysis.

The viewer's Python process already holds the real AnnData (`Dataset.adata`, `state.py`), so the
console runs in that process on that object. Nothing is copied and no separate kernel is needed.

## What the user sees

- **Analysis -> Interactive code…** opens a notebook of cells, as in Jupyter: each has its own
  editor (`pn.widgets.CodeEditor`), [n] label, run and delete buttons and output, and can be run
  again. Shift+Enter runs a cell and moves to the next (a new one after the last), Ctrl/Cmd+Enter
  runs it and stays (`cell_keys.py`: the editor has no key hook, so one window listener catches
  the keys and finds the cell by its CSS class). **Run all** runs every cell, stopping at an error;
  runs asked for while one is going wait their turn; **Stop** also drops those waiting.
- `!command` runs in the system shell with its output in the cell; `!pip ...` (and
  `!python -m pip`, `!uv pip`) installs as `%pip` does.
- Variables persist from cell to cell, as in a notebook.
- Output: printed text and errors, DataFrames as HTML tables, matplotlib figures as images
  (Agg backend; `plt.show()` and figures left open after a cell are captured and closed).
- Output is live: the engine keeps the running cell's output behind a lock (`Engine.live()`),
  and the panel reads it every 250 ms while the cell runs, updating the text being printed in
  place and adding new figures and tables. `\r` redraws (tqdm progress bars) show only their
  latest state; a cell that prints a lot keeps the first 100,000 characters.
- A list of the names the console provides, kept up to date while the panel is open: `adata`,
  the `reg_…` columns of the drawn regions, `vis_cells`, `vis_genes`, and the loaded layers.
- A (?) tooltip next to the title (house style: explanations go in tooltips, not extra lines)
  that says:
  - whether `adata.X` holds raw counts or the app's log-normalized values (`Dataset.counts`,
    `Dataset.normalized_spots`), and where the raw counts are when the app normalized them;
  - when the load page pooled spots into hexagons (`Dataset.pooled_from`): each row of `adata`
    is a hexagon, not a spot;
  - that `vis_cells` / `vis_genes` mark what the viewer shows, and that filtering never removes
    rows from `adata`;
  - that changing the shape of `.X`, `.var` or `.layers` (or the number of cells) is refused.

## Engine

- IPython's `InteractiveShell`, running inside the app's process, transforms each cell (magics
  such as `%timeit`, `%%time`; `%pip` routed to the installer below) and formats values and
  `display()` output (HTML, PNG, text). The engine runs the code itself, so output is captured per
  cell and the last line's value is shown. Pinned dependency: `ipython`. One cell runs at a time
  in the whole app (IPython's `display()` finds the shell through a global).
- Each cell runs in a worker thread. Meanwhile the dialog is modal: its backdrop keeps the canvas
  (and so the plot callbacks reading `adata`) out of use, while Stop stays clickable.
- **Stop** button: best effort, by raising `KeyboardInterrupt` in the worker thread
  (`PyThreadState_SetAsyncExc`). Code stuck inside C (e.g. a long numpy call) stops when it
  returns to Python.
- Each cell's code is written to the session log (`session_log.py`), so an analysis can be
  repeated.

## Before each run: what the console provides

- **Region columns.** One boolean `.obs` column per drawn region, named `reg_` + the region's
  name with whitespace replaced by `_` and other special characters removed (`Region 1` ->
  `reg_Region_1`, `Tumor core` -> `reg_Tumor_core`). A cell is in a region by the same rule used
  when saving an .h5ad: the region's own cell list (`Region.cells`, the cells whose positions lie
  inside its outlines). Cells of other samples are `False`. Embedding regions get columns the
  same way. If two names become the same column, the later one gets `_2`, `_3`…, and an existing
  `.obs` column of the file is never overwritten (as `regions.field_name` does). The columns are
  rebuilt before every cell, so changing one in code doesn't change the region; to keep an edited
  one, copy it to a new name.
- **`adata.obs['vis_cells']`**: boolean, `True` for the cells the viewer currently shows (not
  erased, not left out by Preprocessing -> Cell filter; `Dataset.visible_cells`).
- **`adata.var['vis_genes']`**: boolean, `True` for the genes not left out by Preprocessing ->
  Gene filter (`GeneFilter.excluded`) and not background genes (mitochondrial, ribosomal, broadly
  detected, as chosen; `Dataset.background_mask()`).
- The obs column splitting the samples can't be deleted or changed: it's put back, with a note.
- When the app normalized `.X` itself, the raw counts are provided as `raw_counts`.
- These provided columns are recreated each run and are not offered as new fields for coloring.
  They're removed from `adata` when the console closes and never saved into an exported .h5ad.

## Layers

The viewer reads only `X`, `obs`, `var`, `uns` and small `obsm` entries (`read_viewer_h5ad`).
When the console first opens, it also reads the file's `.layers` (only those; `raw`, `obsp`,
`varm` stay unread), with a progress step on the busy overlay.

- Several input files: each file's layers are read and stacked in the samples' order. A layer
  missing from some file is skipped, with a note.
- Pooled hexagons (`pooled_from`): layers are pooled into the same hexagons as `.X` (summed,
  as `prepool` pools the counts).
- `.rds` and Xenium inputs have no layers.
- Layers count toward memory: the tooltip states how much they added.
- Where each row came from is recorded on loading (`layers.LayerSource` per file, on
  `Dataset.layer_sources`; for pooled files each spot's hexagon, as int32). After samples are
  added or deleted in the viewer that record is gone, and the layers aren't read (the tooltip says
  so).

## After each run: syncing changes back

The console takes a cheap snapshot before each cell (references to the parts and columns, no data
copies) and compares after. `.X`, layers and obsm entries are compared by a fingerprint (identity,
shape, stored entries, and the sum and sum of squares of the values: one pass over the data), so
in-place changes such as `sc.pp.log1p(adata)` are noticed too.

| Change | What happens |
|---|---|
| New `.obs` column | `Dataset.add_field`, then `refresh_field_options` on the Spatial and Single cell pages |
| Changed `.obs` column (values or dtype) | same as new, so its classification and colors update |
| Deleted `.obs` column | `Dataset.remove_field`; a page colored by it falls back to the default field |
| New / changed `.obsm` entry (2-D, at most `_OBSM_MAX_COLS` columns) | offered as an embedding on the Single cell page |
| New `.layers` entry (same shape as `.X`) | kept; offered where a layer can be chosen |
| Changed `.X` values, same shape | `Dataset.expression_changed()` forgets what was worked out from `.X`; genes recolored |
| Changed layer values | kept |
| New / changed `.var` column, same genes | kept; `vis_genes` recreated next run |
| Changed `.uns` | kept; `*_colors` entries of categorical fields re-read (as scanpy, only for categorical columns) |
| `obsm['spatial']` changed or deleted | put back, with a note (the viewer draws the cells there) |
| **Shape of `.X`, `.var` or `.layers` changed, or a different number of cells** (e.g. `adata = adata[mask]`, new genes) | **refused**: an error in the cell's output, and `adata` goes back to its form before the cell |

Going back after a refused change: the console rebinds `adata` to the object it held before the
cell, and restores its `.X`, `.var`, `.obs`, `.obsm` and `.layers` references from the snapshot
when the code replaced them in place (`adata.X = …`, `adata._inplace_subset_var(…)`). The snapshot
keeps references, not copies, so a refused change costs no memory; a cell that changed values in
place *and* then changed shapes can't be fully undone, and the error says so.

Reassigning `adata` to a new AnnData of the same shape is treated like changing it in place: the
new object's parts replace the old one's.

## Installing packages

- `%pip install <pkg>` / `%pip uninstall <pkg>` / `%pip list` in a cell, and an **Install** field
  in the panel (it runs `%pip install ...` as a cell), use the uv binary the release ships
  (`uv/<platform>/uv`, else `uv` on PATH) (`user_packages.py`):
  `uv pip install --target cache/user-packages --python <the app's Python> --constraints <pins> <pkg>`.
- `cache/user-packages` is put at the end of `sys.path` when the console starts and after each
  install, so new imports work at once and the app's own packages always come first.
- The constraints file pins every package the app has to its installed version (written from
  `importlib.metadata` before each install), so an install can't change a package the app runs
  on. A package that needs other versions fails to install with uv's message instead of breaking
  the app. Asking for a package the app already has says so and uses the app's version.
- Packages live under `cache/`, which updates keep, so **Help -> Check for updates** doesn't
  remove them.
- Upgrading a package that's already imported needs an app restart; the console says so.
- **Reset:** `%pip reset` lists the console's packages and asks for `%pip reset -y`, which
  deletes `cache/user-packages`; the **Reset packages…** button runs it after a second click.
  Files that can't be deleted now (in use on Windows) leave a `cache/user-packages.reset` marker
  and are deleted at the next start, before the folder goes on `sys.path`. A restart is asked for
  only when modules were imported from that folder.

## Security

Code typed into the console runs with the user's full rights. That's fine because the app is
served only on `localhost` (`cli.py` binds to `localhost`) and is meant to stay local. The
console must not ship in any version served on a network address. Noted in the README.

## Phases

1. Console panel, IPython engine, output capture, region / `vis_cells` / `vis_genes` columns,
   `.obs` sync, shape check with fallback, tooltip. (Done.)
2. Full sync table (obsm, X values, var, uns). (Done.)
3. Layers loading. (Done.)
4. Package installs. (Done.)
