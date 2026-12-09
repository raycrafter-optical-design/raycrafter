"""Connect RayCrafter to Claude: the exact lines to paste, and whether they are already in place.

Qt-free. ``server_launch`` works out the command that starts ``raycrafter-mcp`` for *this* install
(a ``uv tool install``, pip, or ``uvx`` with nothing installed). ``claude_desktop_status`` and
``claude_code_status`` read the two clients' config files to see whether they hold a working
``raycrafter`` entry, so the page can say whether each is connected, or points at a path that no longer exists
(the install moved). ``build_page`` writes the instructions page, with the
user's own paths in it, that the Help entry opens in the web browser.

The config files are only read, never written: the user pastes the lines in themselves.
"""

from __future__ import annotations

import enum
import html
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from raycrafter.updates import InstallKind, detect_install

SERVER_NAME = "raycrafter"
SERVER_SCRIPT = "raycrafter-mcp"
PAGE_NAME = "raycrafter_connect_to_claude.html"


@dataclass(frozen=True)
class ServerLaunch:
    """How a client starts the MCP server: ``command`` and its ``args``."""

    command: str
    args: tuple[str, ...] = ()

    def as_list(self) -> list[str]:
        return [self.command, *self.args]


class State(enum.Enum):
    """What a client's config says about RayCrafter."""

    CONNECTED = "connected"  # an entry whose command exists
    BROKEN = "broken"  # an entry whose command is gone: the install has moved
    NOT_CONNECTED = "not connected"  # no entry, no config file, or no such client


@dataclass(frozen=True)
class Status:
    state: State
    detail: str = ""  # for BROKEN: the command that no longer exists


def server_launch(kind: InstallKind | None = None) -> ServerLaunch | None:
    """The command that starts the MCP server of this install; None if there is none to give.

    An installed copy has a ``raycrafter-mcp`` next to its Python (``Scripts`` on Windows, ``bin``
    elsewhere), which is preferred over one found on the PATH because it is this copy's. With
    ``uvx`` nothing is installed, so the client has to run ``uvx`` itself.
    """
    kind = detect_install() if kind is None else kind
    if kind is InstallKind.UVX:
        uvx = shutil.which("uvx")
        if uvx is None:
            return None
        return ServerLaunch(uvx, ("--from", "raycrafter", SERVER_SCRIPT))
    names = (SERVER_SCRIPT + ".exe", SERVER_SCRIPT) if os.name == "nt" else (SERVER_SCRIPT,)
    folder = Path(sys.executable).parent
    for name in names:
        beside_python = folder / name
        if beside_python.is_file():
            return ServerLaunch(str(beside_python))
    on_path = shutil.which(SERVER_SCRIPT)
    return ServerLaunch(on_path) if on_path else None


def claude_desktop_config_path(platform: str | None = None) -> Path:
    """Where Claude desktop keeps ``claude_desktop_config.json``."""
    platform = sys.platform if platform is None else platform
    if platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    elif platform == "win32":
        base = Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming")
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return base / "Claude" / "claude_desktop_config.json"


def claude_code_config_path() -> Path:
    """Where Claude Code keeps ``.claude.json``, which holds the servers added with ``claude mcp add``."""
    folder = os.environ.get("CLAUDE_CONFIG_DIR")
    if folder:
        return Path(folder) / ".claude.json"
    return Path.home() / ".claude.json"


def desktop_snippet(launch: ServerLaunch) -> str:
    """The block to add to ``claude_desktop_config.json``."""
    entry: dict = {"command": launch.command}
    if launch.args:
        entry["args"] = list(launch.args)
    return json.dumps({"mcpServers": {SERVER_NAME: entry}}, indent=2)


def code_command(launch: ServerLaunch, platform: str | None = None) -> str:
    """The line to type in a terminal to add RayCrafter to Claude Code, quoted for that shell."""
    windows = (sys.platform if platform is None else platform) == "win32"
    if windows:
        parts = [subprocess.list2cmdline([part]) for part in launch.as_list()]
    else:
        parts = [shlex.quote(part) for part in launch.as_list()]
    return f"claude mcp add {SERVER_NAME} -- {' '.join(parts)}"


def _read_json(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _command_exists(command: str) -> bool:
    return Path(command).is_file() or shutil.which(command) is not None


def _entry_status(servers: object) -> Status | None:
    """The status of the ``raycrafter`` entry in an ``mcpServers`` table; None if it has none."""
    if not isinstance(servers, dict):
        return None
    entry = servers.get(SERVER_NAME)
    if not isinstance(entry, dict):
        return None
    command = entry.get("command")
    if not isinstance(command, str) or not command:
        return Status(State.BROKEN, "no command")
    if _command_exists(command):
        return Status(State.CONNECTED)
    return Status(State.BROKEN, command)


def claude_desktop_status(path: Path | None = None) -> Status:
    """Does Claude desktop's config hold a ``raycrafter`` entry that points at something real?"""
    config = _read_json(path or claude_desktop_config_path())
    status = _entry_status(config.get("mcpServers")) if config else None
    return status or Status(State.NOT_CONNECTED)


def claude_code_status(path: Path | None = None) -> Status:
    """The same for Claude Code, looking at the user-wide servers and each project's own."""
    config = _read_json(path or claude_code_config_path())
    if not config:
        return Status(State.NOT_CONNECTED)
    found = [_entry_status(config.get("mcpServers"))]
    projects = config.get("projects")
    if isinstance(projects, dict):
        found += [
            _entry_status(project.get("mcpServers"))
            for project in projects.values()
            if isinstance(project, dict)
        ]
    entries = [status for status in found if status is not None]
    for status in entries:
        if status.state is State.CONNECTED:
            return status
    return entries[0] if entries else Status(State.NOT_CONNECTED)


# ----------------------------------------------------------------------------- the page

_STYLE = """
body{font:16px/1.5 system-ui,sans-serif;max-width:46rem;margin:2rem auto;padding:0 1rem;color:#222}
h1{margin-bottom:.2rem} .tabs{display:flex;gap:.6rem;margin:1.2rem 0}
.tabs button{font:inherit;padding:.6rem 1rem;border:2px solid #2b6cb0;background:#fff;color:#2b6cb0;
border-radius:.4rem;cursor:pointer} .tabs button.on{background:#2b6cb0;color:#fff}
section{display:none} section.on{display:block}
pre{background:#f3f3f3;padding:.8rem;border-radius:.4rem;overflow-x:auto;white-space:pre-wrap;
word-break:break-all;margin:.4rem 0} .copy{font:inherit;padding:.2rem .7rem;cursor:pointer}
.ok{color:#1a7f37} .bad{color:#b42318} code{background:#f3f3f3;padding:0 .2rem}
li{margin:.5rem 0}
"""

_SCRIPT = """
function show(id){for(const e of document.querySelectorAll('section,.tabs button'))
e.classList.toggle('on',e.dataset.id===id)}
function copyText(button){const text=button.parentElement.previousElementSibling.textContent;
const done=()=>{button.textContent='Copied';setTimeout(()=>button.textContent='Copy',1500)};
if(navigator.clipboard){navigator.clipboard.writeText(text).then(done,()=>fallback(text,done))}
else{fallback(text,done)}}
function fallback(text,done){const t=document.createElement('textarea');t.value=text;
document.body.appendChild(t);t.select();document.execCommand('copy');t.remove();done()}
show(document.body.dataset.start)
"""


def _block(text: str) -> str:
    return (
        f"<pre>{html.escape(text)}</pre>"
        '<p><button class="copy" onclick="copyText(this)">Copy</button></p>'
    )


def _status_line(client: str, status: Status) -> str:
    if status.state is State.CONNECTED:
        return f'<p class="ok">&#10003; {client} already has RayCrafter and the path works.</p>'
    if status.state is State.BROKEN:
        return (
            f'<p class="bad">{client} has a RayCrafter entry, but it points at '
            f"<code>{html.escape(status.detail)}</code>, which is not there now (did the install "
            "move?). Replace that entry with the lines below.</p>"
        )
    return f"<p>{client} does not have RayCrafter yet.</p>"


def build_page(
    launch: ServerLaunch | None,
    desktop: Status,
    code: Status,
    desktop_path: Path,
    version: str,
) -> str:
    """The instructions page: one tab for Claude desktop, one for Claude Code, each with the
    lines to copy for this install."""
    if launch is None:
        body = (
            "<p class='bad'>RayCrafter could not find its MCP server (<code>raycrafter-mcp</code>)"
            " for this install. Reinstall with <code>uv tool install raycrafter</code> and open "
            "this page again.</p>"
        )
        return _wrap(body, "desktop", version)
    desktop_html = (
        "<section data-id='desktop'><h2>Claude desktop</h2>"
        + _status_line("Claude desktop", desktop)
        + "<ol>"
        "<li>In Claude desktop open <b>Settings &rarr; Developer &rarr; Edit Config</b>. "
        f"This shows the file <code>{html.escape(str(desktop_path))}</code>; open it in a text "
        "editor.</li>"
        "<li>Copy these lines:" + _block(desktop_snippet(launch)) + "</li>"
        "<li>Paste them into the file. If the file already has an <code>mcpServers</code> "
        'block, do not paste a second one: add just the <code>"raycrafter"</code> part inside '
        "the existing block, with a comma after the entry before it. If it has a "
        "<code>raycrafter</code> entry already, replace it.</li>"
        "<li>Save the file, then quit Claude desktop completely and open it again.</li>"
        "<li>Ask Claude: <i>&ldquo;Build a 2:1 beam reducer from 1 inch achromats.&rdquo;</i> "
        "with RayCrafter open.</li></ol></section>"
    )
    code_html = (
        "<section data-id='code'><h2>Claude Code</h2>" + _status_line("Claude Code", code) + "<ol>"
        "<li>Open a terminal (on Windows, PowerShell or Command Prompt).</li>"
        "<li>Copy this line:" + _block(code_command(launch)) + "</li>"
        "<li>Paste it into the terminal and press Enter. "
        "If a <code>raycrafter</code> entry is already there, first run "
        f"<code>claude mcp remove {SERVER_NAME}</code>.</li>"
        "<li>Start Claude Code (or restart it) and ask for something with RayCrafter open.</li>"
        "</ol></section>"
    )
    tabs = (
        '<div class="tabs">'
        '<button data-id="desktop" onclick="show(\'desktop\')">Connect to Claude desktop</button>'
        '<button data-id="code" onclick="show(\'code\')">Connect to Claude Code</button></div>'
    )
    start = (
        "code"
        if desktop.state is State.CONNECTED and code.state is not State.CONNECTED
        else "desktop"
    )
    return _wrap(tabs + desktop_html + code_html, start, version)


def _wrap(body: str, start: str, version: str) -> str:
    return (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
        "<title>Connect RayCrafter to Claude</title>"
        f"<style>{_STYLE}</style></head><body data-start='{start}'>"
        "<h1>Connect RayCrafter to Claude</h1>"
        f"<p>Made for this install (RayCrafter {html.escape(version)}). If you move or reinstall "
        "RayCrafter the lines change: open <b>Help &rarr; Connect to Claude</b> again.</p>"
        f"{body}<script>{_SCRIPT}</script></body></html>"
    )


def write_page(folder: Path | None = None) -> Path:
    """Write the page for this install to a temporary file and return its path."""
    import raycrafter

    page = build_page(
        server_launch(),
        claude_desktop_status(),
        claude_code_status(),
        claude_desktop_config_path(),
        raycrafter.__version__,
    )
    path = Path(folder or tempfile.gettempdir()) / PAGE_NAME
    path.write_text(page, encoding="utf-8")
    return path
