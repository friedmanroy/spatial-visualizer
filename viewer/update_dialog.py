"""The Help → Check for updates… dialog (the work itself is in updater.py)."""
from __future__ import annotations

import asyncio
import html
import shutil

import panel as pn

from . import session_log, updater
from .dialog import Dialog
from .version import print_exception


class UpdateDialog:
    """`dialog` goes in the page; `check()` opens it and looks for a new version."""

    def __init__(self, state):
        self.state = state
        self.release: updater.Release | None = None
        self.installed: str | None = None  # the version installed by this run of the app
        self.message = pn.pane.HTML("", sizing_mode="stretch_width", margin=(4, 8))
        self.update_btn = pn.widgets.Button(name="Update", button_type="primary", width=110, visible=False)
        self.later_btn = pn.widgets.Button(name="Not now", button_type="light", width=110, visible=False)
        self.update_btn.on_click(self._on_update)
        self.later_btn.on_click(lambda e: self.dialog.hide())
        self.dialog = Dialog("Check for updates", self.message,
                             pn.Row(self.update_btn, self.later_btn, margin=(4, 4)), width=440)

    def _say(self, text: str, offer: bool = False):
        self.message.object = text
        self.update_btn.visible = self.later_btn.visible = offer

    async def check(self):
        self.release = None
        self.dialog.show()
        if self.installed is not None:
            self._say(f"Version {html.escape(self.installed)} is installed: close this browser tab and "
                      "start the app again with its launcher to finish updating.")
            return
        self._say("Looking for a new version…")
        current = updater.current_version()
        try:
            release = await asyncio.to_thread(updater.latest_release)
        except updater.UpdateError as exc:
            self._say(html.escape(str(exc)))
            return
        except Exception as exc:
            print_exception()
            self._say(f"Couldn't check for a new version ({html.escape(str(exc))}).")
            return
        session_log.action(f"update check: have v{current}, latest {release.tag}")
        if not updater.is_newer(release.version, current):
            self._say(f"You have the latest version (v{html.escape(current)}).")
            return
        link = f"<a href='{html.escape(release.url)}' target='_blank'>what's new</a>"
        reason = updater.why_not_updatable()
        if reason is not None:
            self._say(f"Version {html.escape(release.tag)} is out ({link}); you have v{html.escape(current)}."
                      f"<br><br>{reason}")
            return
        self.release = release
        self._say(f"<b>Version {html.escape(release.tag)} is out</b> ({link}); you have v{html.escape(current)}."
                  "<br><br>Update now? It downloads the new version and replaces the app's files in "
                  f"<code>{html.escape(str(updater.APP_DIR))}</code>. Your saved choices "
                  "(<code>cache/</code>) and your data are kept, and the replaced files are kept in "
                  "<code>.update-backup/</code>. The app then needs a restart.", offer=True)

    async def _on_update(self, event):
        release = self.release
        if release is None:
            return
        busy = self.state.busy
        download_dir = updater.APP_DIR / ".update-download"
        try:
            async with busy.show(f"Updating to {release.tag}...", release.zip_name):
                busy.step("Downloading")
                zip_path = await asyncio.to_thread(updater.download, release, download_dir, busy.relabel)
                backup = await asyncio.to_thread(updater.install, zip_path, release.version,
                                                 report=busy.step)
        except updater.UpdateError as exc:
            self._say(f"<b>The update didn't happen.</b> {html.escape(str(exc))}")
            return
        except Exception as exc:
            print_exception()
            self._say(f"<b>The update didn't happen.</b> {html.escape(str(exc))}")
            return
        finally:
            shutil.rmtree(download_dir, ignore_errors=True)
        session_log.action(f"updated to {release.tag}; old files in {backup}")
        self.release = None
        self.installed = release.tag
        self._say(f"<b>Updated to {html.escape(release.tag)}.</b> To finish, close this browser tab "
                  "(the app stops after about 30 s) and start the app again with its launcher. The "
                  "first start may take a few minutes if the new version needs new packages."
                  f"<br><br>The old files are in <code>{html.escape(str(backup))}</code>.")
