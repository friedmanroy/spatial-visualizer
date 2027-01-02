# Plan: plugins (Analysis -> Plugins)

A plugin is Python code saved for reuse across sessions, with a small form in front of it. It
has three parts:

- **Preamble:** code that runs once, such as installing packages or cloning a repository.
- **Inputs:** the form, e.g. which field, which cells, how many epochs.
- **Code:** runs on `adata` with the inputs' values.

Plugins run in the Interactive code console's engine (`console_engine.py`), so they get
everything console cells get:

- live output and Stop
- syncing back to the viewer: new `.obs` columns can be colored by, new embeddings plotted
- shape protection
- the `reg_` region columns and the `vis_cells` / `vis_genes` masks
- the protected package installer

Plugins are saved in the cache and can be exported and imported one at a time.

Two plugins the user asked for are the test cases: **Casei** and **Palantir** (at the end).

## What the user sees

**Menus.** The plugin entries go in the **Analysis** menu:

```
Analysis
  Cell typing…
  Differential expression…
  ─────────
  Interactive code…
  ─────────
  Plugins…            -> the plugin manager
  Casei               -> that plugin's run dialog (one entry per saved plugin)
  Palantir
```

Panel's `MenuButton` (used for the menu bar, `shell.py:487`) has no nested submenus. So the
request's "Analysis → Plugins… → <list>" becomes:
- **Plugins…:** opens a manager dialog with the plugin list and **Create plugin…**,
  **Import…**, and per plugin **Run**, **Edit**, **Export**, **Delete**.
- **Plugin entries:** each saved plugin is also listed directly under it, for one-click runs.

The menu's items are rebuilt whenever a plugin is saved, imported or deleted. A real nested
submenu would mean replacing the menu button with a custom component; that's left for later.

**Run dialog** (one per plugin, built from its inputs):
- the plugin's name, with its description in a (?) tooltip
- one control per input
- **Run** and **Stop**, and a status line
- the output area: text, errors and figures appear while the code runs, as in the console
- **Run preamble again**, for when a clone or install needs redoing

**Editor** (Create plugin… / Edit):
- **Name** and **Description**
- **Preamble:** a code editor, same widget as a console cell, with `%pip`, `!git` and other
  `!commands` working
- **Inputs:** a list of rows, each with a label, a variable name, a type, type options (below)
  and a default. Rows have **+ Input**, ✕ and up/down buttons.
- **Code:** a code editor
- **Test run:** runs the preamble if needed, then the code, with the form as it would look,
  without saving
- **Save** and **Cancel**

## Plugin file

One JSON file per plugin: `cache/plugins/<id>.json`. The id is made from the name (letters,
digits, `_`) and gets `_2`, `_3` … if taken. The file holds:

```json
{
  "format": 1,
  "name": "Casei",
  "description": "Condition-specific cell–cell interactions (nitzanlab/Casei)",
  "preamble": "%pip install https://github.com/nitzanlab/Casei/archive/refs/heads/main.zip",
  "inputs": [
    {"name": "conditions", "label": "Conditions", "type": "cell_groups", "options": {"min": 2}},
    {"name": "sample_key", "label": "Sample field", "type": "obs_field",
     "options": {"kind": "categorical"}},
    {"name": "n_neighbors", "label": "Neighbors", "type": "int", "default": 5,
     "options": {"min": 1}}
  ],
  "code": "..."
}
```

- `format` lets later versions read older files.
- Each plugin also gets a working folder, `cache/plugins/<id>/`, for clones, downloads and
  models. Its code sees the folder as `plugin_dir`.
- Preamble state goes in `cache/plugins/<id>/.preamble-done`, which holds the hash of the
  preamble that last ran successfully.
- `cache/` is kept by app updates, so plugins and their folders survive
  **Check for updates**.

## Input types

| Type | Control in the run dialog | Value the code gets |
|---|---|---|
| `obs_field` | a field picker; option `kind`: any / categorical / numeric | the column name (`str`) |
| `obs_fields` | several fields | `list[str]` |
| `gene` / `genes` | the gene autocomplete the Color-by panel uses | `str` / `list[str]` |
| `obsm_key` | a picker of `.obsm` keys | `str` |
| `layer` | a picker of layers (plus "`.X`") | `str` or `None` for `.X` |
| `int`, `float` | a number box; options `min`, `max`, `step` | `int` / `float` (`1e-3` can be typed) |
| `text` | a text box | `str` |
| `bool` | a checkbox | `bool` |
| `choice` | a dropdown; option `choices` | `str` |
| `cell_group` | one cell group (below) | a boolean mask over `adata`'s cells (numpy) |
| `cell_groups` | a list of named cell groups (below); options `min`, `max` | `dict[name, mask]`, in the order shown |

**Cell groups** (new; both test cases need them). A cell group is defined by:
- **Regions:** any of the drawn regions (spatial or embedding), combined as a union.
- **Field values:** one categorical `.obs` field and any of its values, combined as a union.
- **Both:** filling in both means the intersection, e.g. region `Tumor` ∧
  `cell_type ∈ {T cell}`.

Region membership uses the same rule as the `reg_` columns and .h5ad export (`Region.cells`).

In the `cell_groups` control, each row has a **name** (default: made from what was picked, e.g.
`Tumor ∧ T cell`), a region picker, a field picker and a value picker, plus ✕. **+ Group** adds
a row.

Before the code runs, the runner checks the groups:
- **Empty group:** refused, with a message naming it.
- **Repeated names:** refused, with a message.
- **`min` / `max`:** refused outside them, e.g. Casei needs at least 2 conditions.

Whether groups may overlap is the plugin's business; Casei refuses overlaps (below).

**Defaults** are stored per input in the plugin file. The values last used are remembered per
plugin (`cache/plugins/<id>/.last-inputs.json`), and the dialog opens with them when they fit
the data shown. A field or gene the data doesn't have falls back to the default.

## Preamble

- **When it runs:** once per computer. Before a run, if the preamble's hash differs from
  `.preamble-done`, the preamble runs first, in the run dialog's output, then the code.
- **When it runs again:**
  - when it's edited (the hash changes)
  - after **Reset packages** in the console, which clears every plugin's `.preamble-done`
    since the installs are gone
  - after **Run preamble again**
- **Where it runs:** in the plugin's own namespace. Its `!commands` run in `plugin_dir`, so
  `!git clone https://… repo` lands in `cache/plugins/<id>/repo`.
- **If it fails:** nothing is marked done, the code doesn't run, and the error shows.
- **Imports** belong at the top of the code, not the preamble, because the preamble doesn't run
  every session. The editor's (?) tooltip says so.

## Running

- **Namespace:** each plugin runs in its own namespace, kept for the session and separate from
  the console's and from other plugins'. It holds `adata`, `plugin_dir`, the helpers below, and
  one variable per input, named as in the editor.
- **Engine:** each plugin gets its own `Engine` (its own namespace and IPython shell), made at its
  first run. One stdout/stderr capture serves every engine and sends text to the engine running
  now. `_RUN_LOCK` keeps one run at a time across the console and every plugin. `Engine.cwd` is
  the folder `!commands` run in: the plugin's folder. Python's own working directory isn't
  changed, so code that writes files should use `plugin_dir`.
- **Blocking:** while a plugin runs, the rest of the app is blocked (modal), as with a console
  cell. Stop works, and the output streams.
- **Changes:** changes are synced and described in the status line exactly as for a console cell
  (`Changes`, `shell._code_changes`). Shape changes are refused and undone.
- **Log:** each run is written to the session log: the plugin name and the input values, not the
  code.

**Helpers** (in each plugin's namespace), for the usual "run a library on a copy, keep a few
results" pattern:
- `put_obs(name, values)`: `values` is a pandas Series indexed by cell names, usually from a
  subset or a copy. It's written to `adata.obs[name]` lined up by cell name. Cells not in it get
  NaN, or False for a boolean column.
- `put_obsm(key, array, cells)`: writes an embedding for the given cell names. Other cells get
  NaN rows.
- `column_name(text)`: the same cleaning as the `reg_` columns (spaces → `_`, special characters
  removed).

Both helpers refuse to overwrite the sample column and `obsm['spatial']`, the same columns the
console protects.

**Visible cells.** The test cases run on the visible cells only (`vis_cells`: not erased, not
removed by the cell filter). Their outputs are NaN or False elsewhere. That's each plugin's
choice, made in its code.

## Export and import

- **Export:** saves the plugin file as `<name>.svplugin.json`, wherever the user chooses. It
  holds the preamble, inputs and code, but not `plugin_dir` or the remembered values.
- **Import:**
  - reads the file and checks it: `format` known, fields present, input types known
  - shows the whole preamble and code in read-only editors before saving, with a note that
    the plugin will run with the user's full rights
  - **Import** saves it; **Cancel** doesn't
  - if a plugin with the same name already exists, asks whether to replace it or keep both
    (the new one as `<name> 2`)
- **Editing:** imported plugins can be edited like any other.

## Security

Plugins run with the user's full rights, like console code and any script the user runs. An
imported plugin is as powerful as a script from whoever sent it. The import preview is the
safeguard, along with the app being served only on localhost (README, "Served locally only").
Nothing runs on import; the preamble runs at the first **Run**.

## Test case 1: Casei

[nitzanlab/Casei](https://github.com/nitzanlab/Casei): condition-specific cell–cell
interactions, from edges in per-sample spatial kNN graphs.

**Preamble:**
```
%pip install "torch<2.16" https://github.com/nitzanlab/Casei/archive/refs/heads/main.zip
```
torch is kept below 2.16: 2.16 stopped exporting `torch.jit.script`, which torch-geometric 2.8 still
calls on import (found when the plugin was first run).
Installing from GitHub's zip rather than `git+https://…` means git isn't needed, which matters
on Windows. It brings in torch and torch-geometric. Those have installed through the console's
protected installer before.

**Inputs:**

| Variable | Label | Type | Default |
|---|---|---|---|
| `conditions` | Conditions | `cell_groups`, min 2 | — |
| `sample_key` | Sample field | `obs_field`, categorical | the viewer's sample column if there is one |
| `n_neighbors` | Neighbors | `int` ≥ 1 | 5 |
| `hidden_channels` | Hidden channels | `int` ≥ 1 | 64 |
| `epochs` | Epochs | `int` ≥ 1 | 100 |
| `lr` | Learning rate | `float` > 0 | 1e-3 |
| `keep_fraction` | Edge keep fraction | `float`, 0–1 | 0.05 |
| `n_programs` | Interaction programs | `int` ≥ 0 | 1 |
| `program_genes` | Genes per program | `int` ≥ 1 | 20 |

The last two only apply with exactly two conditions; their tooltips say so.

**Code, step by step:**
1. **Cells:** visible cells that are in at least one condition. A cell in two conditions stops
   the run, with a message naming the two conditions and how many cells overlap. Cells in no
   condition are left out of the run.
2. **Subset:** a copy of those cells gets:
   - `condition`: the condition's name
   - `casei_sample`: `<sample>__<condition>`. These are the sample × condition pseudo-samples,
     so each graph holds one condition, even when conditions are regions inside one sample.
3. **Casei:**
   - `casei.set_random_seed(42)`
   - `preprocess_adata(sub, n_neighbors=…, condition_key="condition", sample_id_key="casei_sample", spatial_key="spatial")`
   - `train_edge_predictor(…, hidden_channels=…, epochs=…, lr=…)`, with its epoch output
     streaming into the dialog
   - `store_edge_confidence_matrix(adata_f, edge_results, keep_fraction=…)`
4. **Condition columns:** for each condition, `casei_<column_name(name)>` is True for cells that
   are an endpoint of at least one kept edge of that condition. It's False for every other cell,
   including cells not in the run. Written with `put_obs`.
5. **Interaction programs** (only with exactly two conditions, first vs second as listed; with
   any other number, a note says they were skipped):
   - `contrast_gene_interactions(model, adata_f, label_encoder, cond1=<first>, cond2=<second>)`
     → `delta`
   - `decompose_differential_matrix(delta)` → programs
   - For each of the first `n_programs`, take its `program_genes` genes with the largest
     loadings and run `sc.tl.score_genes(adata, genes, score_name="casei_prog_<k>")`, where k
     starts at 1.
   - Scores are computed on all cells, not just the run's cells, so the program can be seen
     across the tissue.

**Left to check when building it** (from Casei's source, not the README):
- exactly what `decompose_differential_matrix` returns
- whether "largest loadings" should be by absolute value or per sign; an SVD-style program has
  an arbitrary sign
- whether `preprocess_adata` drops cells or genes, so the columns are matched back by cell name

## Test case 2: Palantir

Pseudotime from a root cell, computed in diffusion space.

**Preamble:** `%pip install palantir`. If Palantir's pins clash with the app's numpy or pandas,
the installer refuses with uv's message. That's the first thing to check in phase 5.

**Inputs:**

| Variable | Label | Type | Default |
|---|---|---|---|
| `root` | Root cells | `cell_group` | — |
| `n_waypoints` | Waypoints | `int` ≥ 10 | 1200 (Palantir's default) |

**Code, step by step:**
1. **Copy:** a copy of the visible cells. If `X_pca` is missing, compute PCA on it
   (`sc.pp.pca`).
2. **Diffusion space:** `palantir.utils.run_diffusion_maps(copy)`, then
   `palantir.utils.determine_multiscale_space(copy)`. This multiscaled space is the one Palantir
   itself uses.
3. **Root cell:** among the visible root cells, the one nearest to their center of mass in that
   space. An empty root group (e.g. all of it filtered out) stops the run with a message.
4. **Palantir:** `palantir.core.run_palantir(copy, root_cell, num_waypoints=n_waypoints)`.
5. **Write back:**
   - `put_obs("palantir_pseudotime", …)`
   - `put_obsm("X_diffusion", <multiscaled components>, cells)`, which also becomes an embedding
     in the Single cell view
   - a printed line naming the root cell

Palantir's other results (entropy, fate probabilities, its own obsm keys) stay on the copy and
aren't kept.

## Phases

1. **Store and runner** (done):
   - the plugin file format, with loading and saving in `cache/plugins/`
   - the Analysis menu entries and the manager dialog (list, Run, Delete)
   - run dialogs built from the simple input types
   - preamble tracking
   - running in the engine with live output and change syncing
   - the helpers
   - Tested with a small plugin file written by hand.
2. **Editor** (done): Create / Edit, the inputs list, Test run, Save. A new plugin's test runs use
   a draft folder (`cache/plugins/_draft`), which moves to the plugin's folder when it's saved,
   so a preamble that already ran doesn't run again. Casei and Palantir are written in phase 5,
   since both need the cell-group inputs of phase 4.
3. **Export and import** (done), with the read-only preview. Both use the app's own file dialogs
   (`file_picker`). The preview is its own dialog, with Replace it / Keep both when a plugin of
   that name is saved.
4. **Cell groups** (done): the `cell_group` and `cell_groups` inputs, with their checks. Cell-group inputs have no default; the groups last picked are remembered by region name, field and values.
5. **Test cases** (written, not run): Casei and Palantir are in `plugins/examples/` as plugin
   files to import, written from the libraries' source:
   - Casei's `preprocess_adata` log-normalizes its input unless `uns['log1p']` is set, so the
     plugin hands it `raw_counts` when the app normalized `.X`.
   - Kept edges per condition are recomputed from `train_edge_predictor`'s results with Casei's
     own rule (top `keep_fraction` per condition by confidence, at least one).
   - Programs: `decompose_differential_matrix` gives eigenvectors of the positive and negative
     parts of delta. The plugin pools both, ranks by |eigenvalue|, scores each program's genes
     with the largest |loading|, and prints which condition each is stronger in.
   - Palantir needs `obsm['X_pca']`: computed on the copy when missing (after normalizing raw
     counts).
   The user chose to run them on their own data, so nothing was installed here.
6. **README** (done): a Plugins section under Features, and the new modules in the maintainers' layout.

## Calls this plan makes (can be changed)

- **Menus:** Plugins… opens a manager, and saved plugins are also listed flat in the Analysis
  menu, instead of a nested submenu.
- **Overlaps in Casei:** a cell in two conditions stops the run, rather than one condition
  winning.
- **Genes per program:** an input, default 20, because `score_genes` needs a gene list and
  programs are gene loadings.
- **Visible cells only:** both test cases run only on visible cells.
- **Preamble working folder:** the preamble runs in `plugin_dir`.
