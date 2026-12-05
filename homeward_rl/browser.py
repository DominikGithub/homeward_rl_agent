"""One Chromium page running Homeward, driven frame by frame through the JS bridge."""
from __future__ import annotations

import os
import re
from pathlib import Path

from playwright.sync_api import sync_playwright

JS_DIR = Path(__file__).parent / "js"
REPO = Path(__file__).resolve().parent.parent
DEFAULT_GAME = REPO.parent / "homeward" / "dist" / "homeward.html"
# the game's tuning numbers (recipes, costs, modules). The page does not expose them, so the
# bridge loads them from the game's source. Keep the source and the played build in step.
GAME_CONFIG = Path(os.environ.get("HOMEWARD_SRC", REPO.parent / "homeward" / "src")) / "config.js"

# Software WebGL: the game refuses to start without WebGL, but headless training never draws,
# so the slow software renderer costs nothing. A watched (headed) browser uses the real GPU.
HEADLESS_ARGS = ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist", "--mute-audio"]
HEADED_ARGS = ["--ignore-gpu-blocklist", "--mute-audio"]


def config_script() -> str:
    """src/config.js as a plain script that sets window.HWCFG"""
    if not GAME_CONFIG.exists():
        raise FileNotFoundError(f"{GAME_CONFIG} not found (set HOMEWARD_SRC to the game's src/ folder)")
    src = GAME_CONFIG.read_text()
    names = re.findall(r"^export const (\w+)", src, flags=re.M)
    body = re.sub(r"^export const ", "const ", src, flags=re.M)
    return "(() => {\n" + body + f"\nwindow.HWCFG = {{ {', '.join(names)} }};\n}})();"


def game_url(url: str | None) -> str:
    """URL of the game: an explicit http(s)/file URL, a local path, or the sibling repo's build."""
    url = url or os.environ.get("HOMEWARD_URL")
    if url and url.startswith(("http://", "https://", "file://")):
        return url
    path = Path(url) if url else DEFAULT_GAME
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Build the game first: cd ../homeward && npm install && npm run build")
    return path.resolve().as_uri()


class GameBrowser:
    def __init__(self, url: str | None = None, headless: bool = True, width: int = 1280, height: int = 720,
                 zoom: float = 600.0, render: bool | None = None):
        """render: draw the game (default: only when the window is visible)."""
        self.headless = headless
        render = (not headless) if render is None else render
        self._pw = sync_playwright().start()
        self._browser = self._pw.chromium.launch(headless=headless, args=HEADLESS_ARGS if headless else HEADED_ARGS)
        self.page = self._browser.new_page(viewport={"width": width, "height": height})
        self._errors: list[str] = []
        self.page.on("pageerror", lambda e: self._errors.append(str(e)))
        self.page.add_init_script(path=str(JS_DIR / "init.js"))
        self.page.goto(game_url(url), timeout=120_000)
        self.page.wait_for_function("() => window.game && window.HW", timeout=120_000)
        if not self.page.evaluate("() => !!window.game.renderer"):
            raise RuntimeError("The game could not start WebGL in this browser")
        self.page.add_script_tag(content=(JS_DIR / "bridge.js").read_text())
        self.page.add_script_tag(content=config_script())
        self.page.add_script_tag(content=(JS_DIR / "economy.js").read_text())
        self.page.evaluate("(o) => RL.setup(o)", {"fast": not render, "zoom": zoom})

    def reset(self, **opts) -> dict:
        return self.page.evaluate("(o) => RL.reset(o)", opts)

    def step(self, action: dict, frames: int, target: str) -> dict:
        return self.page.evaluate("([a, n, t]) => RL.step(a, n, t)", [action, frames, target])

    def call(self, fn: str, *args):
        """call RL.<fn>(*args) in the page"""
        return self.page.evaluate(f"(a) => RL.{fn}(...a)", list(args))

    def errors(self) -> list[str]:
        e, self._errors = self._errors, []
        return e

    def close(self):
        try:
            self._browser.close()
        finally:
            self._pw.stop()
