"""Keyboard shortcuts (editor layout, phase 6), and the Shift / Alt keys the region tools read.

One `Keys` component per window listens to the keyboard in the browser. It ignores keys typed
into a text box, turns a key press into a combination such as "mod+z" ("mod" is Cmd on a Mac
and Ctrl elsewhere) and sends the action mapped to it. It also reports whether Shift and Alt
(Option) are held, so a lasso or wand stroke made with Shift adds to the selected region and
with Alt takes away from it. File → Settings → Keyboard shortcuts changes the keys; they're
kept in settings.json.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Callable

import panel as pn
import param

from . import cache, session_log
from .tools import held


@dataclass(frozen=True)
class Action:
    id: str
    label: str
    default: str  # a key combination, or "" for none


ACTIONS: list[Action] = [
    Action("tool:pan", "Pan tool", "h"),
    Action("tool:zoom", "Zoom tool", "z"),
    Action("tool:rotate", "Rotate tool (Single cell, 3-D)", "r"),
    Action("tool:lasso", "Lasso tool", "l"),
    Action("tool:polygon", "Polygon tool", "p"),
    Action("tool:edit", "Edit outlines tool", "a"),
    # Action("tool:field", "Field select tool", "f"),  (the tool is left out for now)
    Action("tool:wand", "Wand tool", "w"),
    Action("tool:ruler", "Ruler tool", "i"),
    Action("tool:text", "Text tool", "t"),
    Action("tool:shapes", "Shapes tool", "s"),
    Action("tool:export", "Export area tool", "c"),
    Action("tool:eraser", "Eraser tool", "e"),
    # Action("tool:move", "Move sample tool", "v"),  (the tool is left out for now)
    Action("temp_pan", "Pan while held", "space"),
    Action("brush_smaller", "Smaller eraser brush", "["),
    Action("brush_bigger", "Bigger eraser brush", "]"),
    Action("prev_sample", "Previous sample", "left"),
    Action("next_sample", "Next sample", "right"),
    Action("undo", "Undo", "mod+z"),
    Action("redo", "Redo", "mod+shift+z"),
    Action("reset_view", "Reset view", "mod+0"),
    Action("zoom_in", "Zoom in", "="),
    Action("zoom_out", "Zoom out", "-"),
    Action("escape", "Cancel / clear (label selection)", "esc"),
]
BY_ID = {a.id: a for a in ACTIONS}

#: combinations the browser keeps for itself (tabs, windows, quitting): they can't be taken
RESERVED = {"mod+w", "mod+t", "mod+n", "mod+q", "mod+shift+t", "mod+shift+n", "mod+shift+w", "mod+h",
            "mod+m", "mod+tab", "mod+shift+tab", "mod+l", "mod+r", "mod+shift+r", "f5", "f11", "f12",
            "mod+alt+i", "mod+shift+i", "mod+shift+j", "mod+alt+j"}
#: keys that already mean something on their own (typing, Bokeh's own Backspace / Enter)
REFUSED = {"tab", "enter", "backspace", "delete", "shift", "alt", "mod", "ctrl"}

_SETTING = "shortcuts"


def keymap() -> dict[str, str]:
    """action id -> key combination ("" for none): the defaults with the user's changes."""
    saved = cache.get_setting(_SETTING) or {}
    return {a.id: str(saved.get(a.id, a.default)) for a in ACTIONS}


def save_keymap(keys: dict[str, str]):
    changed = {aid: combo for aid, combo in keys.items() if aid in BY_ID and combo != BY_ID[aid].default}
    cache.set_setting(_SETTING, changed)


def pretty(combo: str) -> str:
    """How a combination is written for people: "mod+shift+z" -> "⇧⌘Z" on a Mac, "Ctrl+Shift+Z"."""
    if not combo:
        return "—"
    mac = sys.platform == "darwin"
    names = {"left": "←", "right": "→", "up": "↑", "down": "↓", "space": "Space", "esc": "Esc"}
    *mods, key = combo.split("+")
    key = names.get(key, key.upper() if len(key) == 1 else key.capitalize())
    if mac:
        symbols = {"ctrl": "⌃", "alt": "⌥", "shift": "⇧", "mod": "⌘"}
        return "".join(symbols[m] for m in ("ctrl", "alt", "shift", "mod") if m in mods) + key
    words = {"mod": "Ctrl", "ctrl": "Ctrl", "alt": "Alt", "shift": "Shift"}
    return "+".join([words[m] for m in ("mod", "alt", "shift") if m in mods] + [key])


def check(combo: str, action_id: str, keys: dict[str, str]) -> tuple[bool, str]:
    """Whether `combo` can be given to `action_id`: (ok, a message saying why not, or what
    other action loses it)."""
    if combo in RESERVED:
        return False, f"{pretty(combo)} is kept by the browser and can't be used."
    if combo in REFUSED or combo.split("+")[-1] in REFUSED:
        return False, f"{pretty(combo)} can't be used: it means something already."
    taken = [BY_ID[a].label for a, c in keys.items() if c == combo and a != action_id]
    if taken:
        return True, f"{pretty(combo)} was {taken[0]}'s: that now has no key."
    return True, ""


_ESM = r"""
const CODES = {BracketLeft: '[', BracketRight: ']', ArrowLeft: 'left', ArrowRight: 'right', ArrowUp: 'up',
  ArrowDown: 'down', Space: 'space', Escape: 'esc', Backspace: 'backspace', Delete: 'delete', Enter: 'enter',
  NumpadEnter: 'enter', Tab: 'tab', Minus: '-', Equal: '=', NumpadAdd: '=', NumpadSubtract: '-', Comma: ',',
  Period: '.', Slash: '/', Semicolon: ';', Quote: "'", Backquote: '`', Backslash: '\\'};
const MOD_KEYS = ['Shift', 'Alt', 'Control', 'Meta', 'CapsLock'];

function keyName(e) {
  const c = e.code || '';
  if (CODES[c]) return CODES[c];
  if (/^Key[A-Z]$/.test(c)) return c.slice(3).toLowerCase();
  if (/^(Digit|Numpad)[0-9]$/.test(c)) return c.slice(-1);
  if (/^F[0-9]+$/.test(c)) return c.toLowerCase();
  return (e.key || c).toLowerCase();
}

function combo(e) {
  const mac = /Mac|iPhone|iPad/.test(navigator.platform || navigator.userAgent);
  const parts = [];
  if (mac ? e.metaKey : e.ctrlKey) parts.push('mod');
  if (mac && e.ctrlKey) parts.push('ctrl');
  if (e.altKey) parts.push('alt');
  if (e.shiftKey) parts.push('shift');
  parts.push(keyName(e));
  return parts.join('+');
}

function typing(e) {
  const path = e.composedPath ? e.composedPath() : [e.target];
  return path.some((n) => n && n.tagName && (/^(INPUT|TEXTAREA|SELECT)$/.test(n.tagName) || n.isContentEditable));
}

export function render({ model }) {
  let mods = {shift: false, alt: false};
  const sendMods = (shift, alt) => {
    if (shift === mods.shift && alt === mods.alt) return;
    mods = {shift, alt};
    model.send_msg({mods});
  };
  let held = null;  // the key of an action that lasts while held (temporary pan)
  const down = (e) => {
    sendMods(e.shiftKey, e.altKey);
    if (MOD_KEYS.includes(e.key)) return;
    if (model.capturing) {
      e.preventDefault();
      e.stopPropagation();
      model.send_msg({captured: combo(e)});
      return;
    }
    if (typing(e)) return;
    const action = model.keymap[combo(e)];
    if (!action) return;
    e.preventDefault();
    if (e.repeat && !['brush_smaller', 'brush_bigger', 'zoom_in', 'zoom_out', 'undo', 'redo'].includes(action)) return;
    if (action === 'temp_pan') held = keyName(e);
    model.send_msg({action, phase: 'down'});
  };
  const up = (e) => {
    sendMods(e.shiftKey, e.altKey);
    if (held !== null && keyName(e) === held) {
      held = null;
      model.send_msg({action: 'temp_pan', phase: 'up'});
    }
  };
  // The state at the start of a stroke wins: Shift / Alt held as the drag (or click) began.
  const pointer = (e) => sendMods(e.shiftKey, e.altKey);
  const blur = () => {
    sendMods(false, false);
    if (held !== null) { held = null; model.send_msg({action: 'temp_pan', phase: 'up'}); }
  };
  window.addEventListener('keydown', down, true);
  window.addEventListener('keyup', up, true);
  window.addEventListener('pointerdown', pointer, true);
  window.addEventListener('blur', blur);
  model.on('remove', () => {
    window.removeEventListener('keydown', down, true);
    window.removeEventListener('keyup', up, true);
    window.removeEventListener('pointerdown', pointer, true);
    window.removeEventListener('blur', blur);
  });
}
"""


class Keys(pn.custom.JSComponent):
    """Listens to the keyboard; draws nothing. `on_action(action_id, phase)` ("down", or "up"
    when a held action's key is let go), `on_capture(combo)` while `capturing` (the shortcut
    editor waits for a key). `shift` / `alt`: whether those are held (as of the last key or
    click)."""

    keymap = param.Dict(default={})  # combination -> action id
    capturing = param.Boolean(default=False)

    _esm = _ESM

    def __init__(self, on_action: Callable[[str, str], None] | None = None, **params):
        super().__init__(width=0, height=0, margin=0, **params)
        self._on_action = on_action
        self.on_capture: Callable[[str], None] | None = None
        #: called with (shift, alt) when either is pressed or let go
        self.mod_listeners: list[Callable[[bool, bool], None]] = []
        self.shift = self.alt = False
        self.load()

    def load(self):
        """Takes the keys saved in settings.json."""
        self.keymap = {c: a for a, c in keymap().items() if c}

    def _handle_msg(self, msg):
        if not isinstance(msg, dict):
            return
        if "mods" in msg:
            self.shift, self.alt = bool(msg["mods"].get("shift")), bool(msg["mods"].get("alt"))
            for listener in self.mod_listeners:
                held(listener)(self.shift, self.alt)
        elif "captured" in msg:
            if self.on_capture is not None:
                held(self.on_capture)(str(msg["captured"]))
        elif "action" in msg and self._on_action is not None:
            action, phase = str(msg["action"]), str(msg.get("phase", "down"))
            if phase == "down":
                session_log.action(f"key: {action}")
            held(self._on_action)(action, phase)


def preload() -> pn.viewable.Viewable:
    """An idle Keys for the page's first render (see dialog.preload)."""
    return Keys()


class ShortcutsEditor:
    """File → Settings → Keyboard shortcuts: one row per action; click its key, then press
    the new one."""

    def __init__(self, keys: Keys):
        self.keys = keys
        self.waiting: str | None = None  # the action whose new key is being waited for
        self.current = keymap()
        self.note = pn.pane.HTML("", margin=(4, 8), styles={"font-size": "12px"})
        self.buttons: dict[str, pn.widgets.Button] = {}
        rows = []
        for a in ACTIONS:
            b = pn.widgets.Button(name=pretty(self.current[a.id]), width=110, margin=(1, 4), button_type="light",
                                  description="Click, then press the new key (Esc: none)")
            b.on_click(lambda e, aid=a.id: self._wait(aid))
            self.buttons[a.id] = b
            rows.append(pn.Row(pn.pane.HTML(a.label, width=230, margin=(6, 8), styles={"font-size": "13px"}), b,
                               margin=0))
        half = (len(rows) + 1) // 2
        self.defaults = pn.widgets.Button(name="Restore the defaults", button_type="light", width=170)
        self.defaults.on_click(lambda e: self._restore())
        self.layout = pn.Column(
            pn.pane.HTML("<span style='font-size:12px'>Keys typed into a text box are left alone. Hold "
                         "<b>Shift</b> while drawing with the lasso, polygon or wand to add to the selected "
                         "region, <b>Alt / Option</b> to take away from it.</span>", margin=(4, 8)),
            # Two columns, so every shortcut shows without scrolling.
            pn.Row(pn.Column(*rows[:half], margin=0), pn.Column(*rows[half:], margin=(0, 0, 0, 16)), margin=0),
            self.note, self.defaults, margin=0)
        keys.on_capture = self._captured

    def _wait(self, action_id: str):
        self._stop()
        self.waiting = action_id
        self.buttons[action_id].name = "Press a key…"
        self.note.object = f"Press the new key for <b>{BY_ID[action_id].label}</b> (Esc: none)."
        self.keys.capturing = True

    def _stop(self):
        if self.waiting is not None:
            self.buttons[self.waiting].name = pretty(self.current[self.waiting])
        self.waiting = None
        self.keys.capturing = False

    def _captured(self, combo: str):
        aid = self.waiting
        if aid is None:
            self.keys.capturing = False
            return
        if combo == "esc" and aid != "escape":
            combo = ""
        if combo:
            ok, why = check(combo, aid, self.current)
            if not ok:
                self.note.object = why
                return  # still waiting for a usable key
            for other, c in self.current.items():
                if c == combo and other != aid:
                    self.current[other] = ""
                    self.buttons[other].name = pretty("")
        else:
            why = f"<b>{BY_ID[aid].label}</b> now has no key."
        self.current[aid] = combo
        self._stop()
        self.note.object = why or f"<b>{BY_ID[aid].label}</b>: {pretty(combo)}."
        self._apply()

    def _restore(self):
        self._stop()
        self.current = {a.id: a.default for a in ACTIONS}
        for aid, b in self.buttons.items():
            b.name = pretty(self.current[aid])
        self.note.object = "The default keys are back."
        self._apply()

    def _apply(self):
        save_keymap(self.current)
        self.keys.load()
        session_log.action(f"shortcuts: {self.current}")

    def closed(self):
        self._stop()
