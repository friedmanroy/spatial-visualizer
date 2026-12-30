"""A layers-style list (plans/editor-layout.md, phase 3): the Regions and Samples panels.

Each row has a drag handle (drag to reorder), a color swatch (Regions), an eye (show / hide),
the name (double-click to rename), a short note (e.g. the cell count) and a ⋯ menu of
actions. Clicking a row selects it; Shift / Cmd / Ctrl-click selects several (for merging
or deleting them together).

Python hears about every change through `on_action(action, ids, value)`:
"select" (ids), "rename" (id, new name), "color" (id, #rrggbb), "visible" (id, bool),
"reorder" (all ids in their new order), and each menu action (the selected ids, or the
row's own id).
"""
from __future__ import annotations

import param
import panel as pn

_ESM = r"""
export function render({ model, el }) {
  const root = document.createElement('div');
  root.className = 'll';
  el.appendChild(root);
  let dragId = null;
  let menuOpen = null;

  function send(action, ids, value) { model.send_msg({action, ids, value}); }
  function closeMenu() { if (menuOpen) { menuOpen.remove(); menuOpen = null; } }
  document.addEventListener('click', (e) => { if (menuOpen && !menuOpen.contains(e.target)) closeMenu(); });

  function draw() {
    root.innerHTML = '';
    const items = model.items || [];
    const sel = new Set(model.selected || []);
    if (!items.length) {
      const empty = document.createElement('div');
      empty.className = 'll-empty';
      empty.textContent = model.empty_text;
      root.appendChild(empty);
      return;
    }
    items.forEach((it, index) => {
      const row = document.createElement('div');
      row.className = 'll-row' + (sel.has(it.id) ? ' sel' : '') + (it.visible === false ? ' off' : '')
                      + (it.current ? ' cur' : '');
      row.draggable = model.reorderable;
      row.dataset.id = it.id;

      if (model.reorderable) {
        const grip = document.createElement('span');
        grip.className = 'll-grip'; grip.textContent = '⋮⋮'; grip.title = 'Drag to reorder';
        row.appendChild(grip);
      }
      if (model.show_eye) {
        const eye = document.createElement('button');
        eye.className = 'll-eye'; eye.title = it.visible === false ? 'Show' : 'Hide';
        eye.innerHTML = it.visible === false
          ? '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M3 3l18 18"/><path d="M10.6 6.1A9.8 9.8 0 0 1 12 6c6 0 9.5 6 9.5 6a17 17 0 0 1-3.2 3.9M6.4 7.6C3.9 9.3 2.5 12 2.5 12s3.5 6 9.5 6a9 9 0 0 0 4-.9"/></svg>'
          : '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M2.5 12S6 6 12 6s9.5 6 9.5 6-3.5 6-9.5 6S2.5 12 2.5 12z"/><circle cx="12" cy="12" r="2.8"/></svg>';
        eye.onclick = (e) => { e.stopPropagation(); send('visible', [it.id], it.visible === false); };
        row.appendChild(eye);
      }
      if (it.color) {
        const sw = document.createElement('input');
        sw.type = 'color'; sw.className = 'll-swatch'; sw.value = it.color; sw.title = 'Color';
        sw.onclick = (e) => e.stopPropagation();
        sw.onchange = () => send('color', [it.id], sw.value);
        row.appendChild(sw);
      }
      const name = document.createElement('span');
      name.className = 'll-name'; name.textContent = it.name; name.title = 'Double-click to rename';
      name.ondblclick = (e) => {
        e.stopPropagation();
        if (!model.renamable) return;
        const input = document.createElement('input');
        input.className = 'll-input'; input.value = it.name;
        name.replaceWith(input); input.focus(); input.select();
        let done = false;
        const finish = (ok) => {
          if (done) return; done = true;
          if (ok && input.value.trim() && input.value.trim() !== it.name) send('rename', [it.id], input.value.trim());
          else draw();
        };
        input.onkeydown = (ev) => { if (ev.key === 'Enter') finish(true); if (ev.key === 'Escape') finish(false); ev.stopPropagation(); };
        input.onblur = () => finish(true);
        input.onclick = (ev) => ev.stopPropagation();
      };
      row.appendChild(name);
      if (it.note) {
        const note = document.createElement('span');
        note.className = 'll-note'; note.textContent = it.note;
        row.appendChild(note);
      }
      if ((model.actions || []).length) {
        const more = document.createElement('button');
        more.className = 'll-more'; more.textContent = '⋯'; more.title = 'More';
        more.onclick = (e) => {
          e.stopPropagation(); closeMenu();
          const ids = sel.has(it.id) && sel.size > 1 ? [...sel] : [it.id];
          const menu = document.createElement('div');
          menu.className = 'll-menu';
          model.actions.forEach((a) => {
            if (a.startsWith('?') && ids.length < 2) return;  // needs several rows selected
            const label = a.replace(/^\?/, '');
            const b = document.createElement('div');
            b.className = 'll-item' + (/delete/i.test(label) ? ' danger' : '');
            b.textContent = label + (ids.length > 1 && !a.startsWith('?') && model.multi_actions.includes(a) ? ` (${ids.length})` : '');
            b.onclick = (ev) => { ev.stopPropagation(); closeMenu(); send(label, ids, null); };
            menu.appendChild(b);
          });
          const r = more.getBoundingClientRect(), host = root.getBoundingClientRect();
          menu.style.right = '4px';
          root.appendChild(menu); menuOpen = menu;
          // Below the button, or above it when there's no room below.
          const h = menu.getBoundingClientRect().height;
          menu.style.top = (r.bottom + h + 4 > window.innerHeight ? r.top - host.top - h - 2
                                                                   : r.bottom - host.top + 2) + 'px';
        };
        row.appendChild(more);
      }
      row.onclick = (e) => {
        let next;
        if (e.shiftKey && model.selected.length) {
          const ids = items.map(i => i.id);
          const a = ids.indexOf(model.selected[model.selected.length - 1]), b = index;
          next = ids.slice(Math.min(a, b), Math.max(a, b) + 1);
        } else if (e.metaKey || e.ctrlKey) {
          next = sel.has(it.id) ? [...sel].filter(i => i !== it.id) : [...sel, it.id];
        } else {
          next = [it.id];
        }
        model.selected = next;
        send('select', next, null);
      };
      row.ondragstart = (e) => { dragId = it.id; row.classList.add('drag'); e.dataTransfer.effectAllowed = 'move'; };
      row.ondragend = () => { dragId = null; row.classList.remove('drag'); };
      row.ondragover = (e) => { if (dragId !== null) { e.preventDefault(); row.classList.add('over'); } };
      row.ondragleave = () => row.classList.remove('over');
      row.ondrop = (e) => {
        e.preventDefault(); row.classList.remove('over');
        if (dragId === null || dragId === it.id) return;
        const ids = items.map(i => i.id).filter(i => i !== dragId);
        const at = ids.indexOf(it.id);
        const r = row.getBoundingClientRect();
        ids.splice(e.clientY > r.top + r.height / 2 ? at + 1 : at, 0, dragId);
        send('reorder', ids, null);
      };
      root.appendChild(row);
    });
  }
  model.on(['items', 'selected', 'actions'], draw);
  draw();
}
"""

_CSS = """
.ll { position: relative; font-size: 13px; color: var(--sv-text); user-select: none; }
.ll-empty { color: var(--sv-text-muted); font-size: 12px; padding: 4px 6px; }
.ll-row { display: flex; align-items: center; gap: 6px; padding: 3px 4px; border-radius: 5px;
          border: 1px solid transparent; cursor: default; min-height: 28px; }
.ll-row:hover { background: var(--sv-surface-hover); }
.ll-row.sel { background: var(--sv-surface-hover); border-color: var(--sv-border); }
.ll-row.cur .ll-name { font-weight: 600; }
.ll-row.off .ll-name, .ll-row.off .ll-note { opacity: 0.45; }
.ll-row.over { border-top: 2px solid #4c78a8; }
.ll-row.drag { opacity: 0.4; }
.ll-grip { color: var(--sv-text-faint); cursor: grab; font-size: 11px; letter-spacing: -2px; padding: 0 2px; }
.ll-eye, .ll-more { background: none; border: none; color: var(--sv-text-muted); cursor: pointer; padding: 0;
                    width: 22px; height: 22px; display: flex; align-items: center; justify-content: center;
                    border-radius: 4px; flex: none; }
.ll-eye svg { width: 17px; height: 17px; }
.ll-eye:hover, .ll-more:hover { background: var(--sv-surface); color: var(--sv-text); }
.ll-swatch { width: 18px; height: 18px; padding: 0; border: 1px solid var(--sv-swatch-border);
             border-radius: 4px; background: none; cursor: pointer; flex: none; }
.ll-swatch::-webkit-color-swatch-wrapper { padding: 0; }
.ll-swatch::-webkit-color-swatch { border: none; border-radius: 3px; }
.ll-name { flex: 1; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.ll-input { flex: 1; font-size: 13px; padding: 1px 4px; border: 1px solid var(--sv-border); border-radius: 4px;
            background: var(--sv-app-bg); color: var(--sv-text); min-width: 0; }
.ll-note { color: var(--sv-text-muted); font-size: 11px; white-space: nowrap; }
.ll-more { font-size: 16px; line-height: 1; }
.ll-menu { position: absolute; z-index: 20; min-width: 170px; background: var(--sv-dialog-bg);
           border: 1px solid var(--sv-border); border-radius: 6px; box-shadow: 0 4px 14px var(--sv-shadow);
           padding: 4px 0; }
.ll-item { padding: 5px 12px; cursor: pointer; white-space: nowrap; }
.ll-item:hover { background: var(--sv-surface-hover); }
.ll-item.danger { color: var(--sv-danger); }
"""


class LayerList(pn.custom.JSComponent):
    """See the module docstring. `items`: [{"id", "name", "color"?, "visible"?, "note"?, "current"?}].
    `actions`: the ⋯ menu's items; one starting with "?" is offered only with several rows
    selected (written without it in on_action). `multi_actions`: those that apply to all the
    selected rows (their count is shown)."""

    items = param.List(default=[])
    selected = param.List(default=[])
    actions = param.List(default=[])
    multi_actions = param.List(default=[])
    empty_text = param.String(default="Nothing here yet.")
    reorderable = param.Boolean(default=True)
    renamable = param.Boolean(default=True)
    show_eye = param.Boolean(default=True)

    _esm = _ESM
    _stylesheets = [_CSS]

    def __init__(self, on_action=None, **params):
        params.setdefault("sizing_mode", "stretch_width")
        super().__init__(**params)
        self.on_action = on_action

    def _handle_msg(self, msg):
        if self.on_action is None or not isinstance(msg, dict):
            return
        # Held: actions redraw the plot's Bokeh models, which a message handler may not do
        # directly (the document isn't locked then).
        with pn.io.hold():
            self.on_action(msg.get("action"), list(msg.get("ids") or []), msg.get("value"))


def preload() -> LayerList:
    """A hidden instance for the first page, so the browser knows the component before a
    viewer page needs it (as dialog.preload)."""
    return LayerList(visible=False, sizing_mode="fixed", width=0, height=0)
