"""Connect RayCrafter to OpenAI's Codex: the counterpart of ``claude_connect`` (#512).

Qt-free. The Codex CLI, its IDE extension and the Codex in the ChatGPT desktop app share one TOML
file, ``config.toml``. ``codex_status`` says whether it holds a working ``raycrafter`` entry,
``connect_codex`` (``raycrafter connect-codex``) adds or corrects that entry, and ``build_page``
writes the instructions page that Help > Connect to Codex opens.

The file is the user's own, often with comments, so it is not rewritten from parsed data (which
would need a TOML writer and would lose them). ``connect_codex`` edits the text, then parses the
result and refuses to write it unless only the ``raycrafter`` entry's ``command`` and ``args``
changed.
"""

from __future__ import annotations

import copy
import html
import json
import os
import shutil
import tempfile
import tomllib
from pathlib import Path

from raycrafter.claude_connect import (
    SERVER_NAME,
    ConnectResult,
    Outcome,
    ServerLaunch,
    State,
    Status,
    code_block,
    connect_command,
    entry_status,
    page_document,
    server_launch,
    shell_line,
    status_line,
    wanted_entry,
)

CONNECT_COMMAND = "connect-codex"
PAGE_NAME = "raycrafter_connect_to_codex.html"
TABLE = ("mcp_servers", SERVER_NAME)


def codex_config_path() -> Path:
    """Codex's ``config.toml``: in ``$CODEX_HOME``, else in ``~/.codex``, on every platform."""
    folder = os.environ.get("CODEX_HOME")
    return (Path(folder) if folder else Path.home() / ".codex") / "config.toml"


def codex_status(path: Path | None = None) -> Status:
    """Does Codex's config hold a ``raycrafter`` entry that points at something real?"""
    try:
        text = (path or codex_config_path()).read_text(encoding="utf-8-sig")
        config = tomllib.loads(text)
    except (OSError, ValueError):
        return Status(State.NOT_CONNECTED)
    return entry_status(config.get("mcp_servers")) or Status(State.NOT_CONNECTED)


def _toml_value(value: str | list[str]) -> str:
    """A string, or a list of strings, written as TOML."""
    if isinstance(value, list):
        return "[" + ", ".join(_toml_value(item) for item in value) + "]"
    # JSON's string escapes are all valid in a TOML basic string. JSON leaves DEL as it is,
    # which TOML does not allow.
    return json.dumps(value, ensure_ascii=False).replace("\x7f", "\\u007f")


def codex_snippet(launch: ServerLaunch) -> str:
    """The block to add to ``config.toml``."""
    lines = [f"[mcp_servers.{SERVER_NAME}]"]
    lines += [f"{key} = {_toml_value(value)}" for key, value in wanted_entry(launch).items()]
    return "\n".join(lines) + "\n"


def codex_command(launch: ServerLaunch, platform: str | None = None) -> str:
    """The line that adds RayCrafter with the Codex CLI, quoted for that shell."""
    return f"codex mcp add {SERVER_NAME} -- {shell_line(launch, platform)}"


# ------------------------------------------------------------------------------- the edit


def _statements(text: str) -> list[str]:
    """Split valid TOML into its statements (headers, ``key = value``, comments, blank lines).

    Each keeps its line ending, so that joining them gives ``text`` back. A value that runs over
    several lines (an array, a multi-line string) is one statement: its first lines do not parse
    on their own. Lines end at ``\\n`` only, as in TOML.
    """
    statements: list[str] = []
    pending = ""
    pieces = text.split("\n")
    for line in [piece + "\n" for piece in pieces[:-1]] + [pieces[-1]]:
        pending += line
        try:
            tomllib.loads(pending)
        except ValueError:
            continue
        statements.append(pending)
        pending = ""
    return statements + [pending]


def _header_path(statement: str) -> tuple[str, ...] | None:
    """The table a header line such as ``[a."b"]`` opens; None if it is not a header."""
    if not statement.lstrip().startswith("["):
        return None
    table: object = tomllib.loads(statement)
    path = []
    while isinstance(table, dict) and table:
        key, table = next(iter(table.items()))
        path.append(key)
    return tuple(path)


def _with_value(statement: str, key: str, value: str | list[str], newline: str) -> str:
    """``statement`` (a ``key = ...``) with a new value, keeping its indent and trailing comment."""
    indent = statement[: len(statement) - len(statement.lstrip())]
    parsed = tomllib.loads(statement)
    comment = ""
    # A trailing comment starts at the first "#" before which the statement already says the same.
    for position, character in enumerate(statement):
        if character != "#":
            continue
        try:
            same = tomllib.loads(statement[:position]) == parsed
        except ValueError:
            continue
        if same:
            comment = "  " + statement[position:].rstrip("\r\n")
            break
    return f"{indent}{key} = {_toml_value(value)}{comment}{newline}"


def _edited(text: str, wanted: dict, newline: str) -> str:
    """``text`` with the ``raycrafter`` table's ``command`` and ``args`` as ``wanted``.

    Without a ``[mcp_servers.raycrafter]`` header the table is added at the end. ``text`` must be
    valid TOML; the result may not be (the caller checks it).
    """
    statements = _statements(text)
    headers = [_header_path(statement) for statement in statements]
    if TABLE not in headers:
        block = "".join(f"{key} = {_toml_value(value)}{newline}" for key, value in wanted.items())
        gap = ""
        if text:
            gap = newline if text.endswith("\n") else newline * 2
        return f"{text}{gap}[mcp_servers.{SERVER_NAME}]{newline}{block}"

    start = headers.index(TABLE) + 1
    end = next((i for i in range(start, len(statements)) if headers[i] is not None), None)
    body = statements[start:end]

    def position_of(key: str) -> int | None:
        for i, statement in enumerate(body):
            if statement.strip() and not statement.lstrip().startswith("#"):
                if list(tomllib.loads(statement)) == [key]:
                    return i
        return None

    command_at = position_of("command")
    if command_at is None:
        body.insert(0, f"command = {_toml_value(wanted['command'])}{newline}")
        command_at = 0
    else:
        body[command_at] = _with_value(body[command_at], "command", wanted["command"], newline)

    args_at = position_of("args")
    if "args" not in wanted:
        if args_at is not None:
            del body[args_at]
    elif args_at is None:
        if not body[command_at].endswith("\n"):
            body[command_at] += newline
        body.insert(command_at + 1, f"args = {_toml_value(wanted['args'])}{newline}")
    else:
        body[args_at] = _with_value(body[args_at], "args", wanted["args"], newline)

    head = "".join(statements[:start])
    if not head.endswith("\n"):
        head += newline
    return head + "".join(body) + ("".join(statements[end:]) if end is not None else "")


def _refused(reason: str) -> ConnectResult:
    return ConnectResult(Outcome.REFUSED, reason)


def _by_hand(path: Path, problem: str) -> ConnectResult:
    return _refused(
        f"{path} {problem}, so it was left alone. Edit it by hand "
        "(Help > Connect to Codex shows the lines)."
    )


def _write(path: Path, content: bytes) -> None:
    """Back ``path`` up once, then replace it in one step, keeping its permissions.

    A symlinked config stays a symlink: the file it points to is replaced.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    target = path.resolve()
    existing = target.is_file()
    backup = path.with_name(path.name + ".bak")
    if existing and not backup.exists():
        shutil.copy2(target, backup)
    # mkstemp's file is private to the user, as a config that may hold keys should be.
    handle, name = tempfile.mkstemp(dir=target.parent, prefix=target.name, suffix=".tmp")
    temporary = Path(name)
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(content)
        if existing:
            shutil.copymode(target, temporary)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def connect_codex(launch: ServerLaunch | None = None, path: Path | None = None) -> ConnectResult:
    """Make Codex's config hold the ``raycrafter`` server of this install.

    Adds the ``[mcp_servers.raycrafter]`` table (creating the file if need be), or rewrites only
    the ``command`` and ``args`` of one that points elsewhere, and leaves a current one alone.
    The rest of the file, comments included, is not changed. A file that is not valid TOML, or
    whose entry is written in a way this edit cannot handle (an inline table, dotted keys), is
    not touched. The first change to an existing file keeps a copy beside it, ``config.toml.bak``.
    """
    launch = server_launch() if launch is None else launch
    path = codex_config_path() if path is None else path
    if launch is None:
        return _refused(
            "RayCrafter could not find its MCP server (raycrafter-mcp) for this install. "
            "Reinstall with: uv tool install raycrafter"
        )
    try:
        # Bytes, so that the file's newlines and any byte order mark come through unchanged.
        content = path.read_bytes() if path.is_file() else b""
        mark = "\ufeff" if content.startswith("\ufeff".encode()) else ""
        text = content.decode("utf-8-sig")
        config = tomllib.loads(text)
    except OSError as error:
        return _refused(f"Could not read {path}: {error}")
    except ValueError as error:
        return _by_hand(path, f"is not valid TOML ({error})")

    wanted = wanted_entry(launch)
    servers = config.get("mcp_servers", {})
    entry = servers.get(SERVER_NAME) if isinstance(servers, dict) else None
    if not isinstance(servers, dict) or not (entry is None or isinstance(entry, dict)):
        return _by_hand(path, "holds mcp_servers in an unexpected form")
    if entry is not None:
        if "url" in entry:
            return _by_hand(path, "has a raycrafter server reached by URL")
        current = (entry.get("command"), entry.get("args", []))
        if current == (launch.command, list(launch.args)):
            return ConnectResult(
                Outcome.UNCHANGED, f"{path} already has RayCrafter. Nothing to do."
            )

    # What the edited file must parse as: the same, but for this entry's command and args.
    expected = copy.deepcopy(config)
    expected_entry = expected.setdefault("mcp_servers", {}).setdefault(SERVER_NAME, {})
    expected_entry.pop("args", None)
    expected_entry.update(wanted)

    newline = "\r\n" if "\r\n" in text else "\n"
    edited = _edited(text, wanted, newline)
    try:
        as_wanted = tomllib.loads(edited) == expected
    except ValueError:
        as_wanted = False
    if not as_wanted:
        return _by_hand(path, "is written in a way RayCrafter cannot safely edit")

    try:
        _write(path, (mark + edited).encode("utf-8"))
    except (OSError, UnicodeError) as error:
        return _refused(f"Could not write {path}: {error}")
    outcome = Outcome.ADDED if entry is None else Outcome.UPDATED
    verb = "Added RayCrafter to" if outcome is Outcome.ADDED else "Updated RayCrafter in"
    return ConnectResult(outcome, f"{verb} {path}. Quit Codex and start it again.")


def main() -> int:
    """``raycrafter connect-codex``: run the edit and print what happened."""
    result = connect_codex()
    print(result.message)
    return 1 if result.outcome is Outcome.REFUSED else 0


# ------------------------------------------------------------------------------- the page


def build_page(launch: ServerLaunch | None, status: Status, config_path: Path, version: str) -> str:
    """The instructions page for Codex, with the lines to copy for this install."""
    if launch is None:
        body = (
            "<p class='bad'>RayCrafter could not find its MCP server (<code>raycrafter-mcp</code>)"
            " for this install. Reinstall with <code>uv tool install raycrafter</code> and open "
            "this page again.</p>"
        )
        return page_document(body, "", version, "Codex")
    file_name = f"<code>{html.escape(str(config_path))}</code>"
    body = (
        status_line("Codex", status)
        + "<p>The Codex CLI, its IDE extension and the ChatGPT desktop app share one settings "
        "file, so this connects all three.</p><ol>"
        "<li>Open a terminal (on Windows you can use either PowerShell or Command Prompt).</li>"
        "<li>Copy this line:" + code_block(connect_command(subcommand=CONNECT_COMMAND)) + "</li>"
        "<li>Paste it into the terminal and press Enter. It adds RayCrafter to "
        f"{file_name}, or corrects the entry if it is out of date, and leaves everything else "
        "in that file alone.</li>"
        "<li>Quit Codex and start it again.</li>"
        "<li>Ask Codex: <i>&ldquo;Build a 2:1 beam reducer from 1 inch achromats.&rdquo;</i> "
        "with RayCrafter open.</li></ol>"
        "<details><summary>Use the Codex CLI instead</summary>"
        "<p>If you have the <code>codex</code> command, this line does the same. It replaces a "
        "<code>raycrafter</code> entry that is already there, with any other settings in it.</p>"
        + code_block(codex_command(launch))
        + "</details>"
        "<details><summary>Edit the file by hand instead</summary>"
        f"<p>Open {file_name} in a text editor (create it if it is not there) and add these "
        "lines at the end. If it has a <code>[mcp_servers.raycrafter]</code> entry already, "
        "replace its <code>command</code> and <code>args</code> lines instead.</p>"
        + code_block(codex_snippet(launch))
        + "<p>Save the file, then quit Codex and start it again.</p></details>"
    )
    return page_document(body, "", version, "Codex")


def write_page(folder: Path | None = None) -> Path:
    """Write the page for this install to a temporary file and return its path."""
    import raycrafter

    page = build_page(server_launch(), codex_status(), codex_config_path(), raycrafter.__version__)
    path = Path(folder or tempfile.gettempdir()) / PAGE_NAME
    path.write_text(page, encoding="utf-8")
    return path
