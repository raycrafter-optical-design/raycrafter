"""Help > Connect to Codex: its config file, the edit of it and the page (#512)."""

import os
import stat
import sys
import tomllib
from pathlib import Path

import pytest

from raycrafter import codex_connect as cx
from raycrafter.claude_connect import Outcome, ServerLaunch, State, connect_command
from raycrafter.updates import InstallKind

LAUNCH = ServerLaunch("/opt/x/raycrafter-mcp")
UVX = ServerLaunch("/bin/uvx", ("--from", "raycrafter", "raycrafter-mcp"))
TABLE = '[mcp_servers.raycrafter]\ncommand = "/opt/x/raycrafter-mcp"\n'


def entry_of(path: Path) -> dict:
    return tomllib.loads(path.read_text(encoding="utf-8-sig"))["mcp_servers"]["raycrafter"]


def test_config_path_follows_codex_home(monkeypatch, tmp_path):
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    assert cx.codex_config_path() == tmp_path / "config.toml"
    monkeypatch.delenv("CODEX_HOME")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    assert cx.codex_config_path() == tmp_path / ".codex" / "config.toml"


def test_status_connected_broken_absent_and_unreadable(tmp_path):
    config = tmp_path / "config.toml"
    assert cx.codex_status(config).state is State.NOT_CONNECTED
    server = tmp_path / "raycrafter-mcp"
    server.write_text("")
    config.write_text(cx.codex_snippet(ServerLaunch(str(server))), encoding="utf-8")
    assert cx.codex_status(config).state is State.CONNECTED
    server.unlink()  # the install moved
    status = cx.codex_status(config)
    assert status.state is State.BROKEN and status.detail == str(server)
    config.write_text("[not toml")
    assert cx.codex_status(config).state is State.NOT_CONNECTED
    assert cx.codex_status(tmp_path).state is State.NOT_CONNECTED  # a folder cannot be read


def test_snippet_parses_back_with_awkward_strings():
    launch = ServerLaunch(r"C:\Users\Zoë\new tools\raycrafter-mcp.exe", ('a "b"', "\t\x7f", "é"))
    entry = tomllib.loads(cx.codex_snippet(launch))["mcp_servers"]["raycrafter"]
    assert entry == {"command": launch.command, "args": list(launch.args)}


def test_cli_command_quotes_for_the_shell():
    launch = ServerLaunch("/home/my user/raycrafter-mcp")
    assert cx.codex_command(launch, "linux") == (
        "codex mcp add raycrafter -- '/home/my user/raycrafter-mcp'"
    )


def test_connect_creates_a_missing_file_or_fills_an_empty_one(tmp_path):
    path = tmp_path / ".codex" / "config.toml"
    assert cx.connect_codex(LAUNCH, path).outcome is Outcome.ADDED
    assert path.read_text() == TABLE
    path.write_text("")
    assert cx.connect_codex(LAUNCH, path).outcome is Outcome.ADDED
    assert path.read_text() == TABLE


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
@pytest.mark.parametrize("ending", ["", "\n"])
def test_connect_appends_and_leaves_every_other_byte(tmp_path, newline, ending):
    original = '# mine\nmodel = "x"  # why\n\n[mcp_servers.other]\ncommand = "npx"' + ending
    original = original.replace("\n", newline).encode()
    path = tmp_path / "config.toml"
    path.write_bytes(original)
    assert cx.connect_codex(LAUNCH, path).outcome is Outcome.ADDED
    written = path.read_bytes()
    assert written.startswith(original) and entry_of(path) == {"command": LAUNCH.command}
    assert written.count(b"\r\n") == (written.count(b"\n") if newline == "\r\n" else 0)
    assert (tmp_path / "config.toml.bak").read_bytes() == original


def test_connect_corrects_a_stale_entry_keeping_comments_and_other_keys(tmp_path):
    before = (
        "# top\n"
        '[mcp_servers."raycrafter"] # quoted name\n'
        "startup_timeout_sec = 30\n"
        '  command = "/old/#1"  # moved?\n'
        "\n"
        "[mcp_servers.raycrafter.env]\n"
        'command = "not this one"  # keep\n'
        "[profiles.p]\n"
        'args = ["nor this"]\n'
    )
    path = tmp_path / "config.toml"
    path.write_text(before)
    assert cx.connect_codex(LAUNCH, path).outcome is Outcome.UPDATED
    assert path.read_text() == before.replace('"/old/#1"', '"/opt/x/raycrafter-mcp"')


def test_connect_replaces_args_over_several_lines(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text(
        "[mcp_servers.raycrafter]\n"
        'command = "/old"\n'
        'args = [\n  "--a",  # one\n  "]",\n] # end\n'
        "enabled = true\n"
    )
    assert cx.connect_codex(UVX, path).outcome is Outcome.UPDATED
    assert entry_of(path) == {"command": UVX.command, "args": list(UVX.args), "enabled": True}
    assert "] # end" not in path.read_text() and "  # end\n" in path.read_text()
    # And back to an install with no arguments: the line goes.
    assert cx.connect_codex(LAUNCH, path).outcome is Outcome.UPDATED
    assert entry_of(path) == {"command": LAUNCH.command, "enabled": True}


@pytest.mark.parametrize(
    "text",
    [
        "[mcp_servers.raycrafter]",  # no newline, no keys
        '[mcp_servers.raycrafter]\ncommand = "/old"',
        '[mcp_servers.raycrafter.env]\nK = "v"\n',  # only a sub-table so far
    ],
)
def test_connect_completes_a_partial_entry(tmp_path, text):
    path = tmp_path / "config.toml"
    path.write_text(text)
    assert cx.connect_codex(UVX, path).outcome in (Outcome.ADDED, Outcome.UPDATED)
    assert entry_of(path)["command"] == UVX.command and entry_of(path)["args"] == list(UVX.args)


def test_connect_leaves_a_current_entry_alone(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text(TABLE + "args = []\n")
    assert cx.connect_codex(LAUNCH, path).outcome is Outcome.UNCHANGED
    assert path.read_text() == TABLE + "args = []\n"
    assert not (tmp_path / "config.toml.bak").exists()


@pytest.mark.parametrize(
    "text",
    [
        "[not toml",
        'mcp_servers = { other = { command = "x" } }\n',
        '[mcp_servers]\nraycrafter = { command = "/old" }\n',
        '[mcp_servers]\nraycrafter.command = "/old"\n',
        '[mcp_servers.raycrafter]\nurl = "http://localhost/mcp"\n',
        'mcp_servers = "?"\n',
    ],
)
def test_connect_refuses_what_it_cannot_edit(tmp_path, text):
    path = tmp_path / "config.toml"
    path.write_text(text)
    result = cx.connect_codex(LAUNCH, path)
    assert result.outcome is Outcome.REFUSED and "by hand" in result.message
    assert path.read_text() == text and list(tmp_path.iterdir()) == [path]


def test_connect_backs_up_once(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text("a = 1\n")
    cx.connect_codex(LAUNCH, path)
    cx.connect_codex(UVX, path)
    assert (tmp_path / "config.toml.bak").read_text() == "a = 1\n"
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permissions and symlinks")
def test_connect_keeps_a_symlink_and_the_permissions(tmp_path):
    real = tmp_path / "dotfiles.toml"
    real.write_text("a = 1\n")
    os.chmod(real, 0o640)
    link = tmp_path / "config.toml"
    link.symlink_to(real)
    assert cx.connect_codex(LAUNCH, link).outcome is Outcome.ADDED
    assert link.is_symlink() and entry_of(real) == {"command": LAUNCH.command}
    assert stat.S_IMODE(real.stat().st_mode) == 0o640


def test_connect_refuses_without_a_server_to_point_at(tmp_path, monkeypatch):
    monkeypatch.setattr(cx, "server_launch", lambda: None)
    result = cx.connect_codex(None, tmp_path / "config.toml")
    assert result.outcome is Outcome.REFUSED and not (tmp_path / "config.toml").exists()


def test_terminal_command_edits_the_file_in_codex_home(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    monkeypatch.setattr(cx, "server_launch", lambda: LAUNCH)
    assert cx.main() == 0
    assert "Added RayCrafter" in capsys.readouterr().out
    assert entry_of(tmp_path / "config.toml") == {"command": LAUNCH.command}
    assert connect_command(InstallKind.UV_TOOL, "connect-codex") == "raycrafter connect-codex"


def test_page_has_the_status_and_all_three_ways(tmp_path):
    broken = cx.Status(State.BROKEN, "/old/raycrafter-mcp")
    page = cx.build_page(LAUNCH, broken, tmp_path / "config.toml", "1")
    assert "Connect RayCrafter to Codex" in page and "/old/raycrafter-mcp" in page
    assert "Help &rarr; Connect to Codex" in page
    assert connect_command(subcommand="connect-codex") in page
    assert "codex mcp add raycrafter -- /opt/x/raycrafter-mcp" in page
    assert "[mcp_servers.raycrafter]" in page and str(tmp_path / "config.toml") in page
    assert "Claude" not in page
    assert "could not find" in cx.build_page(None, broken, tmp_path, "1")


def test_write_page_has_its_own_file_name(tmp_path, monkeypatch):
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "home"))
    assert cx.write_page(tmp_path).name == "raycrafter_connect_to_codex.html"
