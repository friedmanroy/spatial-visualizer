"""The editor-style frame around the canvas (plans/editor-layout.md, phase 1): a menu bar,
an options bar, the tool column left of the canvas, collapsible panels on the right, and a
status bar.

The menus open floating dialogs (dialog.Dialog) for what used to sit in the sidebar and for the
old Pathways, Cell types and Align image tabs (phase 2).

Two views share the canvas area (phase 1b): Spatial, and Single cell - the cells on an embedding
(embedding_page), built the first time it's shown. Both color through the one Color by panel; only
the view shown recolors, and the other catches up when it's switched to. Each has its own Regions
and Display panels and its own controls in the options bar; the sample picker filters both.

Data without spatial coordinates has only the Single cell view (Spatial is greyed out in the
switch); it then owns the Color by controls, Leiden and the .h5ad export.
"""
from __future__ import annotations

import contextlib
import html
from types import SimpleNamespace

import panel as pn

from . import cache, themes, windows
from .code_console import CodeConsole
from . import plugins as plugin_store
from .plugin_editor import PluginEditor
from .plugin_panel import ImportPreview, PluginManager, PluginRunner
from .collapsible import Collapsible
from .dialog import Dialog
from . import session_log
from .update_dialog import UpdateDialog
from .shortcuts import Keys, ShortcutsEditor, pretty
from .tools import ToolColumn, held
from .state import ALL_SAMPLES
from .version import APP_NAME_AND_VERSION, print_exception

#: the right-hand column's width (px)
PANEL_WIDTH = 340
#: how much one press of the zoom buttons zooms
ZOOM_STEP = 1.5
#: the view box follows the view once it has stopped moving for this long (ms)
VIEW_BOX_DEBOUNCE_MS = 150

_BAR_STYLES = {"background": themes.var("surface"), "border-bottom": f"1px solid {themes.var('border')}",
               "align-items": "center"}
_STATUS_STYLES = {"background": themes.var("surface"), "border-top": f"1px solid {themes.var('border')}",
                  "font-size": "12px", "color": themes.var("text-muted"), "overflow": "hidden",
                  "white-space": "nowrap", "align-items": "center"}
_MENU_CSS = """
:host .bk-btn { border: none; background: transparent; font-size: 13px; padding: 4px 10px; }
:host .bk-btn:hover { background: var(--sv-surface-hover); }
.bk-Menu { width: 340px; background: var(--sv-dialog-bg); color: var(--sv-text);
           border: 1px solid var(--sv-border); }
.bk-Menu .bk-item { color: var(--sv-text); }
.bk-Menu .bk-item:hover { background: var(--sv-surface-hover); }
.bk-Menu .bk-divider { border-color: var(--sv-border); }
"""
_CHECK = "✓  "
#: greys out the switch's Spatial button, for data without spatial coordinates
_NO_SPATIAL_CSS = ":host .bk-btn-group > .bk-btn:first-child { opacity: 0.4; pointer-events: none; }"
SPATIAL, SINGLE_CELL = "Spatial", "Single cell"


def _label(text: str, margin=(10, 4, 0, 8)) -> pn.pane.HTML:
    return pn.pane.HTML(f"<span style='font-size:12px;color:var(--sv-text-muted)'>{text}</span>", margin=margin)


# The view boxes are narrow: no spinner arrows (typing a value is what they're for).
_VIEW_BOX_CSS = ":host .bk-spin-btn { display: none !important; } :host .bk-input { padding: 0 4px; }"

class _SampleNav:
    """The sample picker for data without a spatial view (the spatial view has its own):
    ◀ / ▶ step through the samples; "All samples" shows every cell."""

    def __init__(self, dataset):
        self.n_samples = len(dataset.sample_ids)
        self.ids = list(dataset.sample_ids)
        options = ([ALL_SAMPLES] if self.n_samples > 1 else []) + self.ids
        self.sample_select = pn.widgets.Select(name="", options=options, value=options[0] if options else None)
        self.prev_btn = pn.widgets.Button(name="◀", width=36, description="Previous sample")
        self.next_btn = pn.widgets.Button(name="▶", width=36, description="Next sample")
        self.sample_position = pn.pane.HTML("", margin=(10, 4, 0, 4),
                                            styles={"font-size": "12px", "color": themes.var("text-muted"),
                                                    "white-space": "nowrap"})
        self.show_all_btn = pn.widgets.Button(name="All samples", button_type="light",
                                              description="Shows every sample's cells together")
        self.prev_btn.on_click(lambda e: self._step(-1))
        self.next_btn.on_click(lambda e: self._step(1))
        self.show_all_btn.on_click(lambda e: setattr(self.sample_select, "value", ALL_SAMPLES))
        self.sample_select.param.watch(self._show_position, "value")
        self._show_position()

    def _step(self, by: int):
        value = self.sample_select.value
        i = self.ids.index(value) + by if value in self.ids else (0 if by > 0 else len(self.ids) - 1)
        self.sample_select.value = self.ids[i % len(self.ids)]

    def _show_position(self, *_):
        value = self.sample_select.value
        self.sample_position.object = (f"{self.ids.index(value) + 1} of {self.n_samples}"
                                       if value in self.ids else "")
        self.show_all_btn.visible = value != ALL_SAMPLES and self.n_samples > 1


class _Frame:
    """Builds the frame and connects its menus and bars to the views' pieces."""

    def __init__(self, parts, state, single_cell, tools: dict):
        # `parts`: the spatial view's pieces, or None for data without spatial coordinates.
        self.parts, self.state = parts, state
        self.has_spatial = parts is not None
        self._main_view = SPATIAL if self.has_spatial else SINGLE_CELL  # (whose panels are remembered)
        self.message = pn.pane.HTML("", margin=(0, 10), align="center")
        self.view = SPATIAL if self.has_spatial else SINGLE_CELL
        # The Single cell view: its builder (None: not offered), and its parts once built.
        self._build_sc, self.sc = single_cell, None
        self._sc_placed = False
        self._spatial_stale = False
        self._color_listeners = []
        # The tool column: each view's tools, and the one last picked in each.
        self.toolcol = ToolColumn(self._on_tool, self._undo, self._redo)
        self.keys = Keys(self._on_key)
        self.toolcol.key_for = lambda tool_id: next(
            (pretty(c) for c, a in self.keys.keymap.items() if a == f"tool:{tool_id}"), "")
        if self.has_spatial:
            self._hook_keys(parts.canvas_tools)
        self._last_tool = {}
        self.tool_options = pn.Row(margin=0, styles={"flex-wrap": "nowrap"})
        self.tool_name = pn.pane.HTML("", margin=(0, 6, 0, 10), styles={"white-space": "nowrap", "font-size": "13px"})
        self.tool_hint = pn.pane.HTML("", margin=(0, 10), align="center", styles={"white-space": "nowrap"})
        state.history.listeners.append(self._on_history)
        if self.has_spatial:
            self.samples = parts
            self._wire_colors()
            color_by = parts.color_by
        else:
            # No spatial view: the Single cell view is built now, with its own Color by controls.
            self.samples = _SampleNav(state.spatial)
            self.sc = self._build_sc(SimpleNamespace(controls=None, color_listeners=self._color_listeners,
                                                     sample_cells=self._sample_cells, message=self._say))
            self._hook_sc_tools()
            color_by = self.sc.controls.layout
        # What the views share but one of them provides.
        main = parts if self.has_spatial else self.sc

        # -- right-hand panels (the Window menu shows and hides them). Color by is shared; the
        # others are each view's own, under the same names.
        # (No minimum height in the frame: it kept a collapsed panel tall; the column scrolls instead.)
        color_by.min_height = None
        self.color_panel = Collapsible(color_by, title="Color by", collapsed=False)
        self.panels = {SPATIAL: {}, SINGLE_CELL: {}}
        if self.has_spatial:
            parts.display_card.set_title("Display")
            self.panels[SPATIAL] = {
                "Regions": parts.regions_card,
                **({"Samples": Collapsible(*parts.samples_panel.card_items, title="Samples", collapsed=True)}
                   if parts.n_samples > 1 else {}),
                "Display": parts.display_card}
            if parts.depth_card is not None:  # Xenium transcripts with depths (z)
                self.panels[SPATIAL]["Transcript depth"] = parts.depth_card
            if parts.hexes:
                self.panels[SPATIAL]["Hexagon filter"] = Collapsible(parts.hex_filter, title="Hexagon filter",
                                                                      collapsed=True)
        else:
            self._make_sc_panels()
        self.shown = {name: True for name in ["Color by", *self.panels[self.view]]}
        self._restore_panels()
        self.view_panels = {SPATIAL: pn.Column(*self.panels[SPATIAL].values(), sizing_mode="stretch_width",
                                               margin=0, visible=self.has_spatial),
                            SINGLE_CELL: pn.Column(sizing_mode="stretch_width", margin=0,
                                                   visible=not self.has_spatial)}
        panel_column = pn.Column(self.color_panel, *self.view_panels.values(), width=PANEL_WIDTH,
                                 sizing_mode="stretch_height", scroll=True, margin=0,
                                 styles={"border-left": f"1px solid {themes.var('border')}",
                                         "background": themes.var("app-bg")})

        # -- dialogs
        about = pn.pane.HTML(f"<p>{html.escape(APP_NAME_AND_VERSION)}</p>", sizing_mode="stretch_width")
        main.group_de_card.collapsed = False
        self.sc_save = pn.Column(sizing_mode="stretch_width", margin=0, visible=not self.has_spatial)
        # Comparing regions: the regions of the view shown (each view has its own).
        self.region_de_slot = pn.Column(main.region_de, sizing_mode="stretch_width", margin=0)
        self.dialogs = {}
        if self.has_spatial:
            self.dialogs["add"] = Dialog("Add samples", parts.add_panel)
            self.dialogs["rename"] = Dialog("Rename samples", parts.rename_panel)
        self.dialogs.update({
            "save image": Dialog("Save image", *([parts.save_controls] if self.has_spatial else []), self.sc_save),
            "gene filter": Dialog("Gene filter", state.gene_filter.layout, width=520,
                                  on_open=lambda: state.gene_filter.set_dataset(state.spatial)),
            "cell filter": Dialog("Cell filter", state.cell_filter.layout, width=520,
                                  on_open=state.cell_filter.show),
            "hvg": Dialog("Highly variable genes", width=620, build=state.hvg.build, on_open=state.hvg.show),
            # Cell types are suggested for Leiden's clusters, as they're found: one dialog for both.
            "leiden": Dialog("Leiden clustering & cell types", *main.leiden_items, *main.typing_items, width=520),
            "de": Dialog("Differential expression", self.region_de_slot, main.group_de_card, width=520),
            "about": Dialog("About", about, width=380),
        })
        self.console = CodeConsole(state, self._code_changes, lambda modal: setattr(self.dialogs["code"].box, "modal", modal))
        self.dialogs["code"] = Dialog("Interactive code", self.console.layout, width=780, height=640,
                                      on_open=self.console.shown)
        self.plugin_runner = PluginRunner(
            state, self._code_changes, lambda modal: setattr(self.dialogs["plugin"].box, "modal", modal),
            lambda title: setattr(self.dialogs["plugin"].box, "title", title))
        self.dialogs["plugin"] = Dialog("Plugin", self.plugin_runner.layout, width=680, height=620)
        self.plugin_manager = PluginManager(self._open_plugin, self._edit_plugin, self._preview_import,
                                            self._refresh_analysis_menu, busy=state.busy)
        self.dialogs["plugins"] = Dialog("Plugins", self.plugin_manager.layout, width=620,
                                         on_open=self.plugin_manager.refresh)
        self.plugin_editor = PluginEditor(self._open_plugin, self._plugin_saved,
                                          lambda: self.dialogs["plugin editor"].hide())
        self.dialogs["plugin editor"] = Dialog("Create plugin", self.plugin_editor.layout, width=900, height=760)
        self.plugin_import = ImportPreview(self._plugin_imported, lambda: self.dialogs["plugin import"].hide())
        self.dialogs["plugin import"] = Dialog("Import plugin", self.plugin_import.layout, width=820, height=700)
        self.updates = UpdateDialog(state)
        self.dialogs["updates"] = self.updates.dialog
        if single_cell is not None:
            self.dialogs["compute"] = Dialog("Compute embedding", width=420)
            self.dialogs["turntable"] = Dialog("Save turntable video", width=380)
        # The old tabs. Align image changes the coordinates everything is drawn in, so the
        # canvas waits behind it until it's closed.
        sizes = {"Pathways": dict(width=620, height=640), "Cell types": dict(width=1040, height=720),
                 "Align image": dict(width=1280, height=820, modal=True)}
        for name, content in tools.items():
            title = "Cell type genes" if name == "Cell types" else name
            # Put in the dialog when it first opens: drawn while hidden, its tables come out squeezed.
            self.dialogs[name] = Dialog(title, build=lambda content=content: content, **sizes[name])
        if self.has_spatial:
            parts.hooks["close"] = lambda name: self.dialogs[name].hide()
            parts.hooks["message"] = self._say
            parts.hooks["open"] = lambda name: self._open_dialog(name)
            self.dialogs["delete samples"] = parts.samples_panel.confirm

        # -- the canvas: each view's plot, one shown at a time
        # The tool column: Bokeh's own toolbar, along the canvas's left edge for now (phase 4
        # replaces it with the app's tools).
        self.canvases = {SPATIAL: pn.Column(sizing_mode="stretch_both", margin=0, visible=self.has_spatial),
                         SINGLE_CELL: pn.Column(sizing_mode="stretch_both", margin=0, visible=not self.has_spatial)}
        if self.has_spatial:
            self.canvases[SPATIAL][:] = [parts.bokeh_pane]
            parts.plot_header.margin = (0, 10)
        self.editor = pn.Row(self.toolcol.layout, *self.canvases.values(), panel_column, sizing_mode="stretch_both",
                             margin=0)
        self.options = self._options_bar()
        # The tool's options, in a bar of their own (as Illustrator's): one fixed line, so picking
        # a tool or what it shows never moves the canvas.
        self.tool_bar = pn.Row(self.tool_name, self.tool_options, height=36, sizing_mode="stretch_width", margin=0,
                               styles={**_BAR_STYLES, "flex-wrap": "nowrap", "overflow-x": "auto",
                                       "overflow-y": "hidden"})
        self.sc_header = pn.Column(sizing_mode="stretch_width", margin=0, align="center", visible=not self.has_spatial)
        status = pn.Row(self.tool_hint, *([parts.plot_header] if self.has_spatial else []), self.sc_header,
                        self.message,
                        *([parts.save_figure_status] if self.has_spatial else []),
                        *([main.save_h5ad_status] if main.save_h5ad_status is not None else []),
                        height=28, sizing_mode="stretch_width", margin=0, styles=_STATUS_STYLES)
        keys = self.keys
        self._pan_return = None  # the tool to go back to when the temporary-pan key is let go
        editor = ShortcutsEditor(keys)
        self.dialogs["shortcuts"] = Dialog("Keyboard shortcuts", editor.layout, width=760)
        self.dialogs["shortcuts"].box.param.watch(lambda e: e.new or editor.closed(), "open")
        self.layout = pn.Column(
            self._menu_bar(), self.options, self.tool_bar, self.editor, status, keys, *(d.layout for d in self.dialogs.values()),
            sizing_mode="stretch_both", margin=0,
        )
        session_log.watch_widgets(self.layout, "control")
        if not self.has_spatial:
            self._ensure_single_cell()
            self.sc.set_active(True)
        self._show_tools()
        self._on_history()

    # ---------------------------------------------------------------- views
    def _wire_colors(self):
        """One Color by panel for both views: each change recolors the view shown."""
        parts = self.parts

        def on_color_change():
            if self.view == SPATIAL:
                parts.recolor()
            else:
                self._spatial_stale = True
            for listener in self._color_listeners:
                listener()

        parts.controls.on_change = on_color_change

    def _sample_cells(self):
        sample = self.samples.sample_select.value
        return None if sample == ALL_SAMPLES else self.state.spatial.sample_indices(sample)

    def _hook_sc_tools(self):
        """Lets the Single cell view pick a tool (Rotate, on switching to 3-D) while it's shown."""
        def select(tool_id):
            if self.view == SINGLE_CELL:
                self.toolcol.select(tool_id)

        def refresh():
            if self.view == SINGLE_CELL:
                self.toolcol.refresh_blocked()

        self.sc.tool_hooks.update(select=select, refresh=refresh)
        self._hook_keys(self.sc.canvas_tools)

    def _hook_keys(self, canvas):
        """Shift / Alt (held while drawing) reach the view's tools."""
        canvas.modifiers = lambda: (self.keys.shift, self.keys.alt)
        if canvas.on_modifiers not in self.keys.mod_listeners:
            self.keys.mod_listeners.append(canvas.on_modifiers)

    def _make_sc_panels(self):
        sc = self.sc
        sc.selections_card.set_title("Regions")
        self.panels[SINGLE_CELL] = {"Regions": sc.selections_card,
                                    "Display": Collapsible(*sc.display_items, title="Display", collapsed=True)}

    def _ensure_single_cell(self):
        """Builds the Single cell view the first time it's needed, and puts it in the frame."""
        if self._sc_placed:
            return self.sc
        if self.sc is None:
            parts = self.parts
            shared = SimpleNamespace(controls=parts.controls, color_listeners=self._color_listeners,
                                     sample_cells=self._sample_cells, message=self._say)
            self.sc = self._build_sc(shared)
            self._hook_sc_tools()
            self._make_sc_panels()
        sc = self.sc
        self._sc_placed = True
        sc.embed_select.param.update(name="", width=170, sizing_mode="fixed", margin=(4, 2))
        sc.dims.param.update(sizing_mode="fixed", width=86, margin=(4, 6))
        for w in sc.comps:
            w.param.update(name="", width=52, sizing_mode="fixed", margin=(4, 1))
        sc.reset_btn.param.update(name="Reset view", sizing_mode="fixed", width=90, margin=(4, 4))
        with pn.io.hold():
            self.sc_options[:] = [_label("Embedding"), sc.embed_select, sc.dims, *sc.comps, sc.reset_btn]
            self.canvases[SINGLE_CELL][:] = [sc.bokeh_pane]
            self.view_panels[SINGLE_CELL][:] = list(self.panels[SINGLE_CELL].values())
            self.sc_header[:] = [sc.header]
            self.sc_save[:] = [sc.save_controls, sc.save_status]
            self.dialogs["compute"].body[:] = sc.compute_items
            self.dialogs["turntable"].body[:] = sc.turntable_items
            self._apply_shown()
        return sc

    def set_view(self, view: str):
        if view != self.view:
            session_log.action(f"view: {view}")
            pn.state.execute(lambda: session_log.watch_widgets(self.layout, "control"))
        if view == self.view or (view == SPATIAL and not self.has_spatial):
            if self.view_switch is not None and self.view_switch.value != self.view:
                self.view_switch.value = self.view  # (Spatial, greyed out, can't be picked)
            return
        parts = self.parts
        sc = self._ensure_single_cell() if view == SINGLE_CELL else self.sc
        self.view = view
        spatial = view == SPATIAL
        with pn.io.hold():
            if self.view_switch is not None and self.view_switch.value != view:
                self.view_switch.value = view
            for name, box in self.canvases.items():
                box.visible = name == view
            for name, box in self.view_panels.items():
                box.visible = name == view
            self.spatial_options.visible = spatial
            self.sc_options.visible = not spatial
            parts.plot_header.visible = spatial
            self.sc_header.visible = not spatial
            parts.save_controls.visible = spatial
            self.sc_save.visible = not spatial
            sc.set_active(not spatial)
            self.region_de_slot[:] = [parts.region_de if spatial else sc.region_de]
            if spatial and self._spatial_stale:
                self._spatial_stale = False
                parts.recolor()
            self._show_tools()
        self._refresh_window_menu()

    # ---------------------------------------------------------------- tools
    def _view_tools(self):
        view = self.parts if self.view == SPATIAL else self.sc
        return None if view is None else view.canvas_tools, None if view is None else view.tool_state

    def _show_tools(self):
        """Puts the tools of the view shown in the tool column."""
        canvas, _ = self._view_tools()
        if canvas is None:
            return
        self.toolcol.set_tools(canvas.tools(), self._last_tool.get(self.view, "pan"))

    def _on_tool(self, tool, why):
        if why:
            self._say(why)
            return
        _, tool_state = self._view_tools()
        if tool_state is not None:
            tool_state["active"] = tool.id if tool is not None else None
        if tool is not None:
            self._last_tool[self.view] = tool.id
            session_log.action(f"tool: {tool.label}")
        self.message.object = ""
        self.tool_options[:] = list(tool.options) if tool is not None else []
        session_log.watch_widgets(self.tool_options, "tool option")
        self.tool_name.object = f"<b>{html.escape(tool.label)}</b>" if tool is not None else ""
        self.tool_hint.object = (f"<span style='font-size:12px'><b>{html.escape(tool.label)}</b>: "
                                 f"{html.escape(tool.hint)}</span>" if tool is not None else "")

    def _on_key(self, action: str, phase: str):
        """A keyboard shortcut (shortcuts.ACTIONS)."""
        canvas, _ = self._view_tools()
        if action == "temp_pan":
            if phase == "down" and self.toolcol.active not in (None, "pan") and "pan" in self.toolcol.tools:
                self._pan_return = self.toolcol.active
                self.toolcol.select("pan")
            elif phase == "up" and self._pan_return is not None:
                back, self._pan_return = self._pan_return, None
                if self.toolcol.active == "pan":
                    self.toolcol.select(back)
            return
        if phase != "down":
            return
        if action.startswith("tool:"):
            tool = action.split(":", 1)[1]
            if tool in self.toolcol.tools:
                self.toolcol.select(tool)
            else:
                self._say(f"There's no {tool} tool in the {self.view} view.")
        elif action in ("brush_smaller", "brush_bigger"):
            brush = getattr(canvas, "brush_size", None)
            if brush is not None:
                step = brush.step or 2
                brush.value = int(min(brush.end, max(brush.start, brush.value + (step if action == "brush_bigger"
                                                                                 else -step))))
                self._say(f"Eraser brush: {brush.value} px.")
        elif action in ("prev_sample", "next_sample"):
            button = self.samples.prev_btn if action == "prev_sample" else self.samples.next_btn
            button.clicks += 1
        elif action == "undo":
            self._undo()
        elif action == "redo":
            self._redo()
        elif action == "reset_view":
            if self.view == SPATIAL and self.has_spatial:
                self.parts.fit_view(self.parts.sample_select.value)
                if getattr(self, "_show_view_box", None) is not None:
                    self._show_view_box()
            elif self.sc is not None:
                self.sc.reset_btn.clicks += 1
        elif action in ("zoom_in", "zoom_out"):
            if self.view == SPATIAL and self.has_spatial:
                self._zoom(1 / ZOOM_STEP if action == "zoom_in" else ZOOM_STEP)
        elif action == "escape" and canvas is not None:
            canvas.escape()

    def _say(self, text: str):
        session_log.action(f"message: {text}")
        self.message.object = f"<span style='font-size:12px'>{html.escape(text)}</span>"

    def _undo(self):
        with pn.io.hold():
            label = self.state.history.undo()
        self._say(f"Undid: {label}." if label else "Nothing to undo.")

    def _redo(self):
        with pn.io.hold():
            label = self.state.history.redo()
        self._say(f"Redid: {label}." if label else "Nothing to redo.")

    def _on_history(self):
        h = self.state.history
        self.toolcol.set_history(h.next_undo(), h.next_redo())

    # ---------------------------------------------------------------- menus
    def _menus(self) -> dict[str, list]:
        """Each menu's items (None: a separator); only what applies to the loaded data."""
        d, sc, sp = self.dialogs, self._build_sc is not None, self.has_spatial
        return {
            "File": ["Open file… (new window)", *(["Add samples…", "Rename samples…"] if sp else []), None,
                     "Save image…", *(["Save turntable video… (3D)"] if sc else []),
                     *(["Export HTML…"] if sp else []), "Export .h5ad…", None, "Settings…",
                     "Keyboard shortcuts…"],
            "Edit": ["Undo", "Redo"],
            "Gene sets": [*(["Cell type genes…"] if "Cell types" in d else []),
                          *(["Pathways…"] if "Pathways" in d else []), "Ligand–receptor pairs…"],
            "Preprocessing": [*(["Hexagon size…"] if sp else []), "Gene filter…", "Cell filter…",
                              "Highly variable genes…",
                              *(["Cell / hexagon filter…"] if sp and self.parts.hexes else [])],
            "Tools": [*(["Compute embedding (PCA / UMAP / t-SNE)…"] if sc else []),
                      "Leiden clustering…", *(["Align image…"] if "Align image" in d else [])],
            "Analysis": self._analysis_items(),
            "Window": self._window_items(),
            "Help": ["Check for updates…", None, "About"],
        }

    def _analysis_items(self) -> list:
        """The Analysis menu, the saved plugins at its end (self._plugin_items: label -> plugin)."""
        items = ["Cell typing…", "Differential expression…", None, "Interactive code…", None, "Plugins…"]
        self._plugin_items = {}
        plugins, _ = plugin_store.list_plugins()
        for plugin in plugins:
            label = plugin.name
            while label in items or label in self._plugin_items:
                label += " (plugin)"
            self._plugin_items[label] = plugin
        return items + list(self._plugin_items)

    def _refresh_analysis_menu(self):
        self.menu_buttons["Analysis"].items = [(i, i) if i else None for i in self._analysis_items()]

    def _edit_plugin(self, plugin):
        """Opens the editor on `plugin` (as saved now), or on a new one (None)."""
        if plugin is not None:
            try:
                plugin = plugin_store.load(plugin.id)
            except (OSError, plugin_store.PluginError) as exc:
                self._say(f"Couldn't open the plugin {plugin.name}: {exc}")
                return
        self.plugin_editor.edit(plugin)
        self.dialogs["plugin editor"].box.title = "Create plugin" if plugin is None else f"Edit plugin: {plugin.name}"
        self.dialogs["plugin editor"].show()

    def _preview_import(self, plugin, path):
        self.plugin_import.open(plugin, path)
        self.dialogs["plugin import"].show()

    def _plugin_imported(self, plugin):
        self._refresh_analysis_menu()
        if self.dialogs["plugins"].is_open:
            self.plugin_manager.refresh()
        self._say(f"Imported the plugin {plugin.name}: it's in the Analysis menu.")

    def _plugin_saved(self, plugin):
        self._refresh_analysis_menu()
        self.dialogs["plugin editor"].box.title = f"Edit plugin: {plugin.name}"
        if self.dialogs["plugins"].is_open:
            self.plugin_manager.refresh()

    def _open_plugin(self, plugin):
        self.plugin_runner.open(plugin)
        self.dialogs["plugin"].show()

    def _window_items(self) -> list:
        names = ["Color by", *self.panels[self.view]]
        return [f"{_CHECK if self.shown.get(name, True) else ''}{name}" for name in names] + \
            [None, "Reset panel layout"]

    def _menu_bar(self) -> pn.Row:
        self.menu_buttons = {}
        for name, items in self._menus().items():
            button = pn.widgets.MenuButton(name=name, items=[(i, i) if i else None for i in items],
                                           margin=(2, 0), stylesheets=[_MENU_CSS])
            button.on_click(self._on_menu)
            self.menu_buttons[name] = button
        theme_btn = pn.widgets.Button(name=f"Theme: {themes.current().label}", button_type="light", width=130,
                                      margin=(2, 8), stylesheets=[_MENU_CSS],
                                      description="Opens Settings, where the theme is chosen")
        theme_btn.on_click(lambda e: self.state.settings_dialog.show())
        return pn.Row(*self.menu_buttons.values(), pn.Spacer(sizing_mode="stretch_width"), theme_btn,
                      height=34, sizing_mode="stretch_width", margin=0, styles=_BAR_STYLES)

    def _open_dialog(self, name: str):
        if name == "add":
            self.parts.open_add()
        self.dialogs[name].show()

    async def _on_menu(self, event):
        item, parts = event.new, self.parts
        session_log.action(f"menu: {item}")
        self.message.object = ""
        plugin = getattr(self, "_plugin_items", {}).get(item)
        if plugin is not None:
            try:
                self._open_plugin(plugin_store.load(plugin.id))  # (as saved now)
            except (OSError, plugin_store.PluginError) as exc:
                self._say(f"Couldn't open the plugin {plugin.name}: {exc}")
                self._refresh_analysis_menu()
            return
        if item == "Undo":
            self._undo()
        elif item == "Redo":
            self._redo()
        elif item == "Open file… (new window)":
            try:
                windows.open_new_window()
                self.message.object = "Opening another window - it starts in a new browser tab."
            except Exception as exc:
                print_exception()
                self.message.object = f"<b>Couldn't open another window:</b> {html.escape(str(exc))}"
        elif item == "Add samples…":
            parts.open_add()
            self.dialogs["add"].show()
        elif item == "Rename samples…":
            parts.open_rename()
            self.dialogs["rename"].show()
        elif item == "Save image…":
            self.dialogs["save image"].show()
        elif item == "Save turntable video… (3D)":
            self.set_view(SINGLE_CELL)
            self.dialogs["turntable"].show()
            if not self.sc.is3d():
                self.message.object = "A turntable video turns the cells in 3-D: switch the Single cell view to 3D."
        elif item == "Export HTML…":
            parts.export_html_button.clicks += 1
        elif item == "Export .h5ad…":
            (parts if self.has_spatial else self.sc).save_h5ad_button.clicks += 1
        elif item == "Settings…":
            self.state.settings_dialog.show()
        elif item == "Keyboard shortcuts…":
            self.dialogs["shortcuts"].show()
        elif item == "Cell type genes…":
            self.dialogs["Cell types"].show()
        elif item == "Pathways…":
            self.dialogs["Pathways"].show()
        elif item == "Ligand–receptor pairs…":
            (parts if self.has_spatial else self.sc).controls.kind.value = "LR"
            self.open_panel("Color by")
        elif item == "Hexagon size…":
            self.set_view(SPATIAL)
            self.open_panel("Display")
        elif item == "Gene filter…":
            self.dialogs["gene filter"].show()
        elif item == "Cell filter…":
            self.dialogs["cell filter"].show()
        elif item == "Highly variable genes…":
            self.dialogs["hvg"].show()
        elif item == "Cell / hexagon filter…":
            self.set_view(SPATIAL)
            self.open_panel("Hexagon filter")
        elif item == "Compute embedding (PCA / UMAP / t-SNE)…":
            # The new embedding is shown as it's made.
            self.set_view(SINGLE_CELL)
            self.dialogs["compute"].show()
        elif item in ("Leiden clustering…", "Cell typing…"):
            self.dialogs["leiden"].show()
            await (parts if self.has_spatial else self.sc).prepare_typing()
        elif item == "Align image…":
            self.set_view(SPATIAL)
            self.dialogs["Align image"].show()
        elif item == "Differential expression…":
            self.dialogs["de"].show()
        elif item == "Interactive code…":
            self.dialogs["code"].show()
        elif item == "Plugins…":
            self.dialogs["plugins"].show()
        elif item == "Reset panel layout":
            with pn.io.hold():
                self.shown = {name: True for name in self.shown}
                self.color_panel.collapsed = False
                for panels in self.panels.values():
                    for panel in panels.values():
                        panel.collapsed = True
                self._apply_shown()
            self._refresh_window_menu()
        elif item.removeprefix(_CHECK) in ("Color by", *self.panels[self.view]):
            name = item.removeprefix(_CHECK)
            self.shown[name] = not self.shown.get(name, True)
            self._apply_shown()
            self._refresh_window_menu()
        elif item == "About":
            self.dialogs["about"].show()
        elif item == "Check for updates…":
            await self.updates.check()

    def _code_changes(self, changes):
        """Brings the viewer up to date with what a cell of the interactive code console changed
        (console_engine.Changes): obs columns offered for coloring (or dropped), embeddings
        offered in the Single cell view, genes redrawn from a changed .X."""
        ds = self.state.spatial
        for col in changes.obs_removed:
            ds.remove_field(col)
        for col in changes.fields:
            ds.add_field(col)
        if changes.x_changed:
            ds.expression_changed()
        controls = []
        for owner in (self.parts, self.sc):
            c = getattr(owner, "controls", None) if owner is not None else None
            if c is not None and all(c is not other for other in controls):
                controls.append(c)
        with pn.io.hold():
            for col in [*changes.fields, *changes.obs_removed]:
                for c in controls:
                    c.refresh_field_options(col)
                for listener in self.state.field_listeners:
                    listener(ds, col)
            if self.sc is not None and (changes.obsm_added or changes.obsm_changed or changes.obsm_removed):
                self.sc.select_embedding()
            if changes.x_changed:
                for c in controls:
                    c.refresh_gene_suggestions()
                    c._fire()  # recolor: genes' values are read afresh

    def _refresh_window_menu(self):
        self.menu_buttons["Window"].items = [(i, i) if i else None for i in self._window_items()]
        self._save_panels()

    def _apply_shown(self):
        """Shows the panels the Window menu has on (each view's panel of that name alike)."""
        self.color_panel.shown = self.shown.get("Color by", True)
        for panels in self.panels.values():
            for name, panel in panels.items():
                panel.shown = self.shown.setdefault(name, True)

    def _restore_panels(self):
        """Shows and opens the panels as they were last left (in any window)."""
        saved = cache.get_setting("panels") or {}
        for name, panel in [("Color by", self.color_panel), *self.panels[self.view].items()]:
            if isinstance(saved.get(name), dict):
                self.shown[name] = bool(saved[name].get("shown", True))
                panel.collapsed = not saved[name].get("open", not panel.collapsed)
            panel.param.watch(lambda event: self._save_panels(), "collapsed")
        self._apply_shown()

    def _save_panels(self):
        saved = cache.get_setting("panels") or {}
        saved.update({name: {"shown": self.shown.get(name, True), "open": not panel.collapsed}
                      for name, panel in [("Color by", self.color_panel), *self.panels[self._main_view].items()]})
        cache.set_setting("panels", saved)

    def open_panel(self, name: str):
        """Shows the panel of the view shown, opened."""
        panel = self.color_panel if name == "Color by" else self.panels[self.view].get(name)
        if panel is None:
            return
        with pn.io.hold():
            self.shown[name] = True
            self._apply_shown()
            panel.collapsed = False
        self._refresh_window_menu()

    # ---------------------------------------------------------- options bar
    def _options_bar(self) -> pn.Row:
        parts, samples = self.parts, self.samples
        for w in (samples.prev_btn, samples.next_btn):
            w.margin = (4, 2)
        samples.sample_select.param.update(name="", width=115, sizing_mode="fixed", margin=(4, 2))
        samples.show_all_btn.param.update(sizing_mode="fixed", width=92, margin=(4, 8, 4, 4))
        self.box = [pn.widgets.FloatInput(name="", value=None, placeholder=label, width=66, margin=(4, 1),
                                          description=tip, stylesheets=[_VIEW_BOX_CSS])
                    for label, tip in (("x0", "The view's left edge"), ("x1", "The view's right edge"),
                                       ("y0", "The view's top edge"), ("y1", "The view's bottom edge"))]
        self.unit = _label("")
        zoom = [pn.widgets.Button(name=label, width=width, margin=(4, 1), description=tip)
                for label, width, tip in (("−", 28, "Zoom out"), ("+", 28, "Zoom in"),
                                          ("Reset view", 84, "Fit the sample (or all samples) in the view"))]
        zoom[0].on_click(held(lambda e: self._zoom(ZOOM_STEP)))
        zoom[1].on_click(held(lambda e: self._zoom(1 / ZOOM_STEP)))
        if self.has_spatial:
            def reset(event):
                parts.fit_view(parts.sample_select.value)
                self._show_view_box()
            zoom[2].on_click(held(reset))
            self._connect_view_box()
        self.view_switch = None
        switch = []
        if self._build_sc is not None:
            self.view_switch = pn.widgets.RadioButtonGroup(
                options=[SPATIAL, SINGLE_CELL], value=self.view, button_type="primary", button_style="outline",
                width=160, margin=(4, 8, 4, 6),
                description=("The cells where they are in the tissue, or on an embedding (UMAP, PCA, t-SNE)"
                             if self.has_spatial else "This file has no spatial coordinates: only its embeddings "
                                                      "(UMAP, PCA, t-SNE) can be shown"),
                stylesheets=[] if self.has_spatial else [_NO_SPATIAL_CSS])
            self.view_switch.param.watch(lambda e: self.set_view(e.new), "value")
            switch = [self.view_switch]
        samples.sample_select.param.watch(lambda e: self.sc is not None and self.view == SINGLE_CELL
                                          and self.sc.show_sample(), "value")
        sample = ([_label("Sample"), samples.prev_btn, samples.sample_select, samples.next_btn,
                   samples.sample_position, samples.show_all_btn]
                  if samples.n_samples > 1 else [])
        self.spatial_options = pn.Row(_label("View"), *self.box, self.unit, pn.Spacer(width=4), *zoom,
                                      pn.Spacer(width=4), margin=0,
                                      visible=self.has_spatial)
        self.sc_options = pn.Row(margin=0, visible=not self.has_spatial)
        return pn.Row(*switch, *sample, self.sc_options, pn.Spacer(sizing_mode="stretch_width"),
                      self.spatial_options, min_height=42, sizing_mode="stretch_width", margin=0,
                      # On a narrow window the bar takes a second line rather than cutting anything off.
                      styles={**_BAR_STYLES, "flex-wrap": "wrap", "row-gap": "0px"})

    def _scale(self) -> float:
        """Display units (µm where the scale is known, else the file's points) per point."""
        return self.parts.dataset.sample_um_per_unit(self.parts.sample_select.value) or 1.0

    def _connect_view_box(self):
        parts, fig = self.parts, self.parts.fig
        sync = {"quiet": False, "timer": None}

        def show_unit(*_):
            um = parts.dataset.sample_um_per_unit(parts.sample_select.value)
            self.unit.object = _label("µm" if um else "pts").object

        def show_box():
            sync["timer"] = None
            box = parts.view_box()
            if box is None:
                return
            scale = self._scale()
            sync["quiet"] = True
            try:
                with pn.io.hold():
                    for widget, v in zip(self.box, box):
                        v *= scale
                        widget.value = round(v) if abs(v) >= 100 else round(v, 2)
            finally:
                sync["quiet"] = False

        # Range changes made here (zoom buttons, Reset view, a sample fit in view) don't reach
        # on_range: these call it.
        self._show_view_box = show_box
        parts.hooks["fitted"] = show_box

        def on_range(attr, old, new):
            doc = fig.document or pn.state.curdoc
            if doc is None:
                return
            if sync["timer"] is not None:
                with contextlib.suppress(ValueError):
                    doc.remove_timeout_callback(sync["timer"])
            sync["timer"] = doc.add_timeout_callback(show_box, VIEW_BOX_DEBOUNCE_MS)

        def on_entered(event):
            if sync["quiet"]:
                return
            values = [w.value for w in self.box]
            if any(v is None for v in values):
                return
            scale = self._scale()
            x0, x1 = sorted(values[:2])
            y0, y1 = sorted(values[2:])
            if x1 - x0 <= 0 or y1 - y0 <= 0:
                return
            # Grown to the canvas's shape, so the cells aren't stretched: the box is kept in view.
            w, h = (x1 - x0) / scale, (y1 - y0) / scale
            cx, cy = (x0 + x1) / 2 / scale, (y0 + y1) / 2 / scale
            if fig.inner_width and fig.inner_height:
                aspect = fig.inner_width / fig.inner_height
                w, h = max(w, h * aspect), max(h, w / aspect)
            fig.x_range.update(start=cx - w / 2, end=cx + w / 2)
            # The y axis points down: its range runs from the bottom up.
            fig.y_range.update(start=cy + h / 2, end=cy - h / 2)
            show_box()

        for rng in (fig.x_range, fig.y_range):
            rng.on_change("start", on_range)
            rng.on_change("end", on_range)
        for widget in self.box:
            widget.param.watch(on_entered, "value")
        parts.sample_select.param.watch(show_unit, "value")
        show_unit()

    def _zoom(self, factor: float):
        """Zooms around the view's middle: factor > 1 shows more."""
        fig = self.parts.fig
        for rng in (fig.x_range, fig.y_range):
            if rng.start is None or rng.end is None:
                continue
            mid = (rng.start + rng.end) / 2
            rng.update(start=mid + (rng.start - mid) * factor, end=mid + (rng.end - mid) * factor)
        if getattr(self, "_show_view_box", None) is not None:
            self._show_view_box()


def build_shell(parts, state, single_cell, tools: dict) -> pn.Column:
    """The frame around the spatial view's pieces (spatial_page.build_spatial_page; None for data
    without spatial coordinates, which then has only the Single cell view).
    `single_cell`: (shared) -> the Single cell view's parts (embedding_page.build_embedding_page),
    called the first time it's shown; None where it isn't offered.
    `tools`: the old tabs that open as dialogs ("Pathways", "Cell types", "Align image")."""
    return _Frame(parts, state, single_cell, tools).layout
