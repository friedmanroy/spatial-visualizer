"""Packages installed from the interactive code console (plans/interactive-code.md, phase 4).

They go into a folder of their own under the app's cache folder (USER_DIR), never into the app's
environment, so an update of the app (which keeps cache/) doesn't remove them and they can't
change a package the app runs on: every install is limited to the versions of the packages the
app has (a constraints file written from what's installed), so one that needs other versions
fails to install with uv's message instead of breaking the app. USER_DIR is put at the end of
sys.path, after the app's own packages.

The installer is uv: the copy a release zip brings (uv/<platform>/uv), else one on the PATH.
"""
from __future__ import annotations

import importlib
import importlib.metadata
import os
import platform
import re
import shutil
import subprocess
import sys

from . import cache

#: where the console's packages are installed
USER_DIR = os.path.join(cache.CACHE_DIR, "user-packages")
#: the app's packages and their versions, which installs may not change
CONSTRAINTS_PATH = os.path.join(cache.CACHE_DIR, "user-packages-constraints.txt")
#: left when a reset couldn't delete every file (some in use): the folder is emptied at next start
RESET_MARKER = os.path.join(cache.CACHE_DIR, "user-packages.reset")
#: the app itself (not on PyPI: never a constraint)
_APP_DIST = "spatial-visualizer"


_finished_reset = False  # (checked once per start: later engines don't delete mid-session)


def activate():
    """Makes the console's packages importable (after the app's own); first finishes a reset
    that couldn't delete every file last time."""
    global _finished_reset
    if not _finished_reset and os.path.exists(RESET_MARKER):
        shutil.rmtree(USER_DIR, ignore_errors=True)
        if not os.path.exists(USER_DIR):
            try:
                os.remove(RESET_MARKER)
            except OSError:
                pass
    _finished_reset = True
    if os.path.isdir(USER_DIR) and USER_DIR not in sys.path:
        sys.path.append(USER_DIR)
    importlib.invalidate_caches()


def find_uv() -> str | None:
    """The uv a release zip brings, else one on the PATH (or where its installer puts it)."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    machine = platform.machine().lower()
    arm = machine in ("arm64", "aarch64")
    if sys.platform == "win32":
        bundled = os.path.join(root, "uv", "windows", "uv.exe")
    elif sys.platform == "darwin":
        bundled = os.path.join(root, "uv", "mac-arm64" if arm else "mac-x64", "uv")
    else:
        bundled = os.path.join(root, "uv", "linux-arm64" if arm else "linux-x64", "uv")
    if os.path.isfile(bundled):
        return bundled
    found = shutil.which("uv")
    if found:
        return found
    exe = "uv.exe" if sys.platform == "win32" else "uv"
    for folder in (os.path.join(os.path.expanduser("~"), ".local", "bin"),
                   os.path.join(os.path.expanduser("~"), ".cargo", "bin")):
        if os.path.isfile(os.path.join(folder, exe)):
            return os.path.join(folder, exe)
    return None


def _norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _in_user_dir(dist) -> bool:
    try:
        return os.path.abspath(str(dist.locate_file(""))).startswith(os.path.abspath(USER_DIR))
    except Exception:
        return False


def app_packages() -> dict[str, str]:
    """{normalized name: version} of the packages the app runs on (not the console's own)."""
    out = {}
    for dist in importlib.metadata.distributions():
        name = dist.metadata.get("Name")
        if name and _norm(name) != _APP_DIST and not _in_user_dir(dist):
            out.setdefault(_norm(name), dist.version)
    return out


def write_constraints() -> str:
    """Writes the app's packages, each pinned to its version, as a constraints file."""
    os.makedirs(os.path.dirname(CONSTRAINTS_PATH), exist_ok=True)
    lines = [f"{name}=={version}" for name, version in sorted(app_packages().items())]
    with open(CONSTRAINTS_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return CONSTRAINTS_PATH


def _requested_name(spec: str) -> str | None:
    """The package name at the start of a requirement ("scvi-tools>=1.0" -> "scvi-tools")."""
    m = re.match(r"\s*([A-Za-z0-9][A-Za-z0-9._-]*)", spec)
    return m.group(1) if m and not spec.startswith("-") and "/" not in spec and "://" not in spec else None


def _user_top_levels() -> dict[str, set[str]]:
    """{normalized package name: its top-level modules} of the console's packages."""
    out = {}
    if not os.path.isdir(USER_DIR):
        return out
    for dist in importlib.metadata.distributions(path=[USER_DIR]):
        name = dist.metadata.get("Name")
        if not name:
            continue
        top = set()
        text = dist.read_text("top_level.txt")
        if text:
            top.update(t.strip() for t in text.splitlines() if t.strip())
        else:
            for f in dist.files or ():
                first = str(f).replace("\\", "/").split("/")[0]
                if not first.endswith((".dist-info", ".data")) and first != "..":
                    top.add(first[:-3] if first.endswith(".py") else first)
        out[_norm(name)] = top
    return out


#: a shell command that is pip ("pip install x", "pip3 ...", "python -m pip ...", "uv pip ...")
_PIP_COMMAND = re.compile(r"^\s*(?:(?:python3?|py)(?:\.exe)?\s+-m\s+)?(?:pip3?|uv\s+pip)(?:\.exe)?(?:\s+(.*))?$",
                          re.DOTALL)


def pip_args(command: str) -> list[str] | None:
    """The arguments of a shell command that runs pip (see _PIP_COMMAND), else None."""
    import shlex
    m = _PIP_COMMAND.match(command)
    return None if m is None else shlex.split(m.group(1) or "", posix=os.name != "nt")


def _stream(cmd, out, shell: bool = False, cwd: str | None = None) -> int:
    """Runs `cmd` (a list; with `shell`, a command line for the system shell), passing each line
    it writes to `out`; its exit code. Stopped (KeyboardInterrupt in this thread): the process is
    ended too."""
    env = {**os.environ, "NO_COLOR": "1", "UV_NO_PROGRESS": "1"}
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env,
                            encoding="utf-8", errors="replace", shell=shell, cwd=cwd)
    try:
        for line in proc.stdout:
            out(line.rstrip("\n"))
        return proc.wait()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def shell_command(command: str, out=print, cwd: str | None = None) -> int:
    """`!command` in the console: pip commands install with uv as %pip does; anything else runs in
    the system shell (in `cwd`: a plugin's folder), its output shown in the cell. Its exit code."""
    args = pip_args(command)
    if args is not None:
        return 0 if pip(args, out) else 1
    return _stream(command, out, shell=True, cwd=cwd)


def shell_output(command: str, cwd: str | None = None) -> list[str]:
    """`x = !command` / `!!command`: the lines the command writes (pip commands as in shell_command)."""
    lines = []
    shell_command(command, lines.append, cwd=cwd)
    return lines


def installed() -> list[str]:
    """"name version" of each package installed from the console."""
    if not os.path.isdir(USER_DIR):
        return []
    return sorted(f"{d.metadata.get('Name')} {d.version}" for d in importlib.metadata.distributions(path=[USER_DIR])
                  if d.metadata.get("Name"))


def _loaded_from_user_dir() -> list[str]:
    """Top-level modules already imported from USER_DIR (not the app's own copies of the same
    package, which stay in use and need no restart)."""
    root = os.path.realpath(USER_DIR) + os.sep
    found = set()
    for name, mod in list(sys.modules.items()):
        path = getattr(mod, "__file__", None)
        if path and os.path.realpath(path).startswith(root):
            found.add(name.partition(".")[0])
    return sorted(found)


def reset(out=print) -> bool:
    """Removes every package installed from the console (the whole USER_DIR). Files in use (e.g.
    a loaded library on Windows) that can't be deleted now are deleted at the next start."""
    names = installed()
    if not os.path.exists(USER_DIR):
        out("No packages installed from the console: nothing to reset.")
        return True
    imported = _loaded_from_user_dir()
    failed = []
    shutil.rmtree(USER_DIR, onexc=lambda func, path, exc: failed.append(path))
    importlib.invalidate_caches()
    from . import plugins
    plugins.forget_preambles()  # (their installs are gone: each plugin's preamble runs again)
    out(f"Removed {len(names)} package(s) installed from the console" + (f": {', '.join(names)}." if names else "."))
    if failed:
        with open(RESET_MARKER, "w", encoding="utf-8") as f:
            f.write("empty cache/user-packages at next start\n")
        out(f"{len(failed)} file(s) are in use and are removed when the app next starts.")
    if imported or failed:
        out("Restart the app to finish" + (f" (already imported: {', '.join(imported)})." if imported else "."))
    return True


USAGE = ("Usage: %pip install <package> [<package> ...] | %pip uninstall <package> ... | %pip list | "
         "%pip reset -y (removes every package installed from the console). "
         "Packages go into the app's cache folder (cache/user-packages), limited to the versions of "
         "the packages the app runs on.")


def pip(args: list[str], out=print) -> bool:
    """`%pip <args>` in the console: install, uninstall, list or reset the console's packages.
    Prints what uv says through `out`; whether it worked."""
    if args and args[0] == "reset":
        if "-y" in args[1:] or "--yes" in args[1:]:
            return reset(out)
        names = installed()
        if not names:
            out("No packages installed from the console: nothing to reset.")
            return True
        out(f"This removes every package installed from the console: {', '.join(names)}. "
            "To go ahead, run: %pip reset -y")
        return True
    if not args or args[0] not in ("install", "uninstall", "list"):
        out(USAGE)
        return False
    uv = find_uv()
    if uv is None:
        out("Can't install: uv (the tool the app installs with) wasn't found. Start the app with its "
            "launcher, or install uv from https://docs.astral.sh/uv/.")
        return False
    command, rest = args[0], args[1:]
    if command == "list":
        if not os.path.isdir(USER_DIR):
            out("No packages installed from the console yet.")
            return True
        lines = []
        code = _stream([uv, "pip", "list", "--target", USER_DIR], lines.append)
        for line in lines or ["No packages installed from the console yet."]:
            out(line)
        return code == 0
    if command == "uninstall":
        rest = [a for a in rest if a not in ("-y", "--yes")]
        if not rest:
            out(USAGE)
            return False
        ok = _stream([uv, "pip", "uninstall", "--target", USER_DIR, *rest], out) == 0
        importlib.invalidate_caches()
        if ok:
            out("Modules already imported stay loaded until the app is restarted.")
        return ok
    # install: leave out what the app already has (it's used as it is, at the app's version)
    have = app_packages()
    wanted = []
    for spec in rest:
        name = _requested_name(spec)
        if name is not None and _norm(name) in have and not spec.startswith("-"):
            out(f"{name} {have[_norm(name)]} is already part of the app: that version is used.")
            continue
        wanted.append(spec)
    if not any(not w.startswith("-") for w in wanted):
        return True
    before = _user_top_levels()
    cmd = [uv, "pip", "install", "--target", USER_DIR, "--python", sys.executable,
           "--constraints", write_constraints(), *wanted]
    ok = _stream(cmd, out) == 0
    if not ok:
        out("Not installed (uv's message above says why). A package that needs other versions of the "
            "packages the app runs on can't be installed next to the app; one with no ready-made build "
            "for this computer needs a compiler.")
        return False
    activate()
    after = _user_top_levels()
    loaded = set(_loaded_from_user_dir())
    stale = sorted({m for name, mods in after.items() if name in before for m in mods if m in loaded})
    if stale:
        out(f"Already imported: {', '.join(stale)}. Restart the app to use the newly installed version.")
    return True
