"""A text path input paired with a native OS file-picker dialog, so a file can either
be typed by path or found by browsing - used by the landing page and
the Cell types tab's import. The dialog pops up as its own window, which only works because
the app runs locally (`python st_visualizer.py`) with a real display, not in a
headless/remote environment.

The dialog opens in the folder of the path already typed in, or else the folder a file
was last picked from (remembered across sessions in cache/settings.json), instead of
wherever the app happened to be started.

The dialog is run in a separate process (awaited from a worker thread) rather than
in-process: a blocking dialog on the server's event-loop thread freezes the whole page
until it closes, and on macOS an in-process Tk window often opens hidden behind the
browser, so the page appears frozen for good.
"""
from __future__ import annotations

import asyncio
import contextlib
import os
import shutil
import subprocess
import sys

import panel as pn

from . import cache
from .version import print_exception

#: what the data file pickers offer: AnnData, a Seurat object saved with saveRDS, or a
#: Xenium output folder's experiment.xenium (standing for the folder)
DATA_FILE_PATTERN = "*.h5ad *.rds *.xenium"

# Windows, and Linux without zenity / kdialog: plain Tk dialog, in its own process so it owns its main thread.
_TK_SCRIPT = r"""
import sys
import tkinter as tk
from tkinter import filedialog

pattern, label, initial_dir = sys.argv[1], sys.argv[2], sys.argv[3]
root = tk.Tk()
root.withdraw()
root.attributes("-topmost", True)
root.update()
path = filedialog.askopenfilename(
    title="Select a file",
    initialdir=initial_dir or None,
    filetypes=[(f"{label} files", pattern), ("All files", "*.*")],
)
root.destroy()
sys.stdout.write(path or "")
"""

# Several files at once, one path per line (otherwise like _TK_SCRIPT).
_TK_MULTI_SCRIPT = r"""
import sys
import tkinter as tk
from tkinter import filedialog

pattern, label, initial_dir = sys.argv[1], sys.argv[2], sys.argv[3]
root = tk.Tk()
root.withdraw()
root.attributes("-topmost", True)
root.update()
paths = filedialog.askopenfilenames(
    title="Select one or more files",
    initialdir=initial_dir or None,
    filetypes=[(f"{label} files", pattern), ("All files", "*.*")],
)
root.destroy()
sys.stdout.write("\n".join(paths or ()))
"""

# Save dialog fallback for non-macOS, like _TK_SCRIPT.
_TK_SAVE_SCRIPT = r"""
import sys
import tkinter as tk
from tkinter import filedialog

extension, label, initial_name, initial_dir = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
root = tk.Tk()
root.withdraw()
root.attributes("-topmost", True)
root.update()
path = filedialog.asksaveasfilename(
    title="Save figure as",
    initialdir=initial_dir or None,
    initialfile=initial_name,
    defaultextension=extension,
    filetypes=[(f"{label} files", f"*{extension}"), ("All files", "*.*")],
)
root.destroy()
sys.stdout.write(path or "")
"""

# `activate` brings osascript itself to the front so the dialog isn't hidden behind the browser.
# The start folder comes in as an argument (not pasted into the script), so no quoting issues.
_OSASCRIPT = 'activate\nPOSIX path of (choose file with prompt "Select a file")'
_OSASCRIPT_IN_DIR = """on run argv
activate
POSIX path of (choose file with prompt "Select a file" default location (POSIX file (item 1 of argv)))
end run"""

# Several files at once (shift / cmd-click), one POSIX path per line; argv: the start folder, if any.
_OSASCRIPT_MULTI = """on run argv
activate
if (count of argv) > 0 then
set picked to choose file with prompt "Select one or more files" default location (POSIX file (item 1 of argv)) with multiple selections allowed
else
set picked to choose file with prompt "Select one or more files" with multiple selections allowed
end if
set out to ""
repeat with f in picked
set out to out & (POSIX path of f) & linefeed
end repeat
return out
end run"""


_OSASCRIPT_SAVE = """on run argv
activate
POSIX path of (choose file name with prompt "Save figure as" default name (item 1 of argv))
end run"""
_OSASCRIPT_SAVE_IN_DIR = """on run argv
activate
POSIX path of (choose file name with prompt "Save figure as" default name (item 1 of argv) default location (POSIX file (item 2 of argv)))
end run"""


def _start_directory(current_value: str) -> str | None:
    """The folder of the path already typed in (if it exists), else the last-used folder."""
    if current_value:
        folder = os.path.dirname(os.path.abspath(os.path.expanduser(current_value)))
        if os.path.isdir(folder):
            return folder
    return cache.get_last_directory()


class DialogUnavailable(RuntimeError):
    """No file dialog could be shown (e.g. on Linux: no zenity / kdialog, and Tk can't open
    a window). The message says why and that the path can be typed in instead."""


#: Linux file dialogs tried before Tk: zenity (GNOME and most others) and kdialog (KDE). They
#: are the desktop's own dialogs and need nothing from Python, unlike Tk, which a uv- or
#: system Python may lack (no python3-tk) or can't connect to the display with.
def _linux_open_commands(file_pattern: str, label: str, start_dir: str | None, multiple: bool) -> list[list[str]]:
    zenity = ["zenity", "--file-selection", "--title=" + ("Select one or more files" if multiple else "Select a file"),
              f"--file-filter={label} files | {file_pattern}", "--file-filter=All files | *"]
    if multiple:
        zenity += ["--multiple", "--separator=\n"]
    if start_dir:
        zenity.append("--filename=" + os.path.join(start_dir, ""))
    kdialog = ["kdialog", "--getopenfilename", start_dir or os.path.expanduser("~"),
               f"{file_pattern}|{label} files"]
    if multiple:
        kdialog += ["--multiple", "--separate-output"]
    return [zenity, kdialog]


def _linux_save_commands(default_name: str, start_dir: str | None) -> list[list[str]]:
    target = os.path.join(start_dir or os.path.expanduser("~"), default_name)
    return [["zenity", "--file-selection", "--save", "--title=Save figure as", "--filename=" + target],
            ["kdialog", "--getsavefilename", target]]


def _run_dialogs(commands: list[list[str]]) -> str | None:
    """Runs the first dialog command that works; returns its output ("" if cancelled).
    Raises DialogUnavailable if none could be shown."""
    problems = []
    for cmd in commands:
        if os.path.basename(cmd[0]) in ("zenity", "kdialog") and shutil.which(cmd[0]) is None:
            continue
        try:
            result = subprocess.run(cmd, capture_output=True, text=True)
        except OSError as exc:
            problems.append(f"{os.path.basename(cmd[0])}: {exc}")
            continue
        if result.returncode == 0:
            return result.stdout
        name = os.path.basename(cmd[0])
        # Cancelling: osascript fails with error -128; zenity and kdialog exit with 1.
        if (name == "osascript" and "-128" in result.stderr) or (name in ("zenity", "kdialog")
                                                                  and result.returncode == 1):
            return ""
        problems.append(f"{name}: {result.stderr.strip().splitlines()[-1] if result.stderr.strip() else 'failed'}")
    if sys.platform.startswith("linux"):
        hint = ("To get the Browse button working, install zenity "
                "('sudo apt install zenity', 'sudo dnf install zenity', ...).")
    else:
        hint = ""
    detail = "; ".join(problems) or "no file dialog program found"
    raise DialogUnavailable(f"The file dialog couldn't be opened ({detail}). Type or paste the "
                            f"path into the text box instead. {hint}".strip())


def _pick_file_blocking(file_pattern: str, start_dir: str | None) -> str | None:
    paths = _pick_files_blocking(file_pattern, start_dir, multiple=False)
    return paths[0] if paths else None


def _pick_files_blocking(file_pattern: str, start_dir: str | None, multiple: bool = True) -> list[str]:
    if sys.platform == "darwin":
        if multiple:
            cmd = ["osascript", "-e", _OSASCRIPT_MULTI] + ([start_dir] if start_dir else [])
        else:
            cmd = ["osascript", "-e", _OSASCRIPT_IN_DIR, start_dir] if start_dir else ["osascript", "-e", _OSASCRIPT]
        commands = [cmd]
    else:
        # Tk takes several patterns space-separated: "*.h5ad *.rds" -> "H5AD / RDS files".
        label = " / ".join(p.lstrip("*.").upper() for p in file_pattern.split()) or "Data"
        commands = [[sys.executable, "-c", _TK_MULTI_SCRIPT if multiple else _TK_SCRIPT, file_pattern, label,
                     start_dir or ""]]
        if sys.platform.startswith("linux"):
            commands = _linux_open_commands(file_pattern, label, start_dir, multiple) + commands
    output = _run_dialogs(commands)
    return [line.strip() for line in (output or "").splitlines() if line.strip()]


def _notify_unavailable(exc: DialogUnavailable):
    """Shows why the dialog didn't open, in the page, instead of the Browse button seeming
    to do nothing."""
    print(str(exc), file=sys.stderr)
    try:
        pn.state.notifications.warning(str(exc), duration=0)
    except Exception:  # no page to show it on - it's on the console above
        pass


async def ask_open_paths(file_pattern: str, current_value: str = "", busy=None) -> list[str]:
    """Asks for one or more files with the OS's open dialog (several by shift / cmd-clicking),
    starting in the folder of `current_value` or the last-used one; [] if cancelled."""
    start_dir = _start_directory(current_value)
    async with (busy.show(
        "Waiting for you to choose files...",
        "The file dialog is a separate window - if you don't see it, it may be behind the browser. "
        "Shift- or cmd-click to pick several files.",
    ) if busy is not None else contextlib.nullcontext()):
        try:
            paths = await asyncio.to_thread(_pick_files_blocking, file_pattern, start_dir)
        except DialogUnavailable as exc:
            _notify_unavailable(exc)
            return []
    if paths:
        remember_folder_of(paths[0])
    return paths


def _save_path_blocking(default_name: str, start_dir: str | None) -> str | None:
    if sys.platform == "darwin":
        script = _OSASCRIPT_SAVE_IN_DIR if start_dir else _OSASCRIPT_SAVE
        commands = [["osascript", "-e", script, default_name] + ([start_dir] if start_dir else [])]
    else:
        extension = os.path.splitext(default_name)[1]
        commands = [[sys.executable, "-c", _TK_SAVE_SCRIPT, extension, extension.lstrip(".").upper(),
                     default_name, start_dir or ""]]
        if sys.platform.startswith("linux"):
            commands = _linux_save_commands(default_name, start_dir) + commands
    return (_run_dialogs(commands) or "").strip() or None


async def ask_save_path(default_name: str, busy=None) -> str | None:
    """Asks where to save a file with the OS's own save dialog (in its own process, like
    the file picker), starting in the folder last saved to; None if cancelled."""
    start_dir = cache.get_setting("last_save_directory")
    if start_dir and not os.path.isdir(start_dir):
        start_dir = None
    async with (busy.show(
        "Waiting for you to choose where to save...",
        "The save dialog is a separate window - if you don't see it, it may be behind the browser.",
    ) if busy is not None else contextlib.nullcontext()):
        try:
            path = await asyncio.to_thread(_save_path_blocking, default_name, start_dir)
        except DialogUnavailable as exc:
            _notify_unavailable(exc)
            return None
    if path:
        try:
            cache.set_setting("last_save_directory", os.path.dirname(os.path.abspath(path)))
        except OSError:
            print_exception()
    return path


def remember_folder_of(path: str):
    """Makes the next file dialog (this session or a later one) start in `path`'s folder.
    Also called after a typed-in path loads successfully."""
    try:
        cache.set_last_directory(os.path.dirname(os.path.abspath(os.path.expanduser(path))))
    except OSError:  # remembering the folder is a convenience - never fail because of it
        print_exception()


def build_path_picker(
    label: str, placeholder: str = "/path/to/data.h5ad", file_pattern: str = "*.h5ad", busy=None,
) -> tuple[pn.widgets.TextInput, pn.widgets.Button, pn.viewable.Viewable]:
    """Returns (text input, browse button, both side by side). Callers short on width
    can ignore the combined row and lay out the input and button themselves. With a
    BusyOverlay `busy`, the page is grayed out while the dialog is open."""
    path_input = pn.widgets.TextInput(name=label, placeholder=placeholder)
    # align="end" puts the button at the bottom of the row, level with the text box
    # rather than with the text box's title above it.
    browse_btn = pn.widgets.Button(name="Browse...", width=110, align="end")

    async def on_browse(event):
        browse_btn.disabled = True  # avoid stacking several dialogs
        try:
            start_dir = _start_directory(path_input.value.strip())
            async with (busy.show(
                "Waiting for you to choose a file...",
                "The file dialog is a separate window - if you don't see it, it may be behind the browser.",
            ) if busy is not None else contextlib.nullcontext()):
                path = await asyncio.to_thread(_pick_file_blocking, file_pattern, start_dir)
        except DialogUnavailable as exc:
            _notify_unavailable(exc)
            return
        except Exception:
            print_exception()
            return
        finally:
            browse_btn.disabled = False
        if path:
            path_input.value = path
            remember_folder_of(path)

    browse_btn.on_click(on_browse)

    return path_input, browse_btn, pn.Row(path_input, browse_btn)
