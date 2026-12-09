"""Help > Connect to Claude: the lines for this install, and reading the clients' config files."""

import json

from raycrafter import claude_connect as cc
from raycrafter.updates import InstallKind


def test_desktop_snippet_escapes_windows_paths():
    launch = cc.ServerLaunch(r"C:\Users\me\.local\bin\raycrafter-mcp.exe")
    entry = json.loads(cc.desktop_snippet(launch))["mcpServers"]["raycrafter"]
    assert entry == {"command": launch.command}


def test_code_command_quotes_for_the_shell():
    launch = cc.ServerLaunch("/home/my user/bin/raycrafter-mcp")
    assert cc.code_command(launch, "linux") == (
        "claude mcp add raycrafter -- '/home/my user/bin/raycrafter-mcp'"
    )
    windows = cc.code_command(cc.ServerLaunch(r"C:\My Tools\raycrafter-mcp.exe"), "win32")
    assert windows == 'claude mcp add raycrafter -- "C:\\My Tools\\raycrafter-mcp.exe"'


def test_uvx_install_runs_uvx(monkeypatch):
    monkeypatch.setattr(cc.shutil, "which", lambda name: "/bin/uvx" if name == "uvx" else None)
    launch = cc.server_launch(InstallKind.UVX)
    assert launch == cc.ServerLaunch("/bin/uvx", ("--from", "raycrafter", "raycrafter-mcp"))


def test_desktop_status_connected_broken_and_absent(tmp_path):
    config = tmp_path / "claude_desktop_config.json"
    assert cc.claude_desktop_status(config).state is cc.State.NOT_CONNECTED
    server = tmp_path / "raycrafter-mcp"
    server.write_text("")
    config.write_text(json.dumps({"mcpServers": {"raycrafter": {"command": str(server)}}}))
    assert cc.claude_desktop_status(config).state is cc.State.CONNECTED
    server.unlink()  # the install moved
    status = cc.claude_desktop_status(config)
    assert status.state is cc.State.BROKEN and status.detail == str(server)
    config.write_text("{ not json")
    assert cc.claude_desktop_status(config).state is cc.State.NOT_CONNECTED


def test_code_status_reads_user_and_project_entries(tmp_path):
    server = tmp_path / "raycrafter-mcp"
    server.write_text("")
    config = tmp_path / ".claude.json"
    config.write_text(
        json.dumps({"projects": {"/p": {"mcpServers": {"raycrafter": {"command": str(server)}}}}})
    )
    assert cc.claude_code_status(config).state is cc.State.CONNECTED


def test_page_has_the_lines_and_names_a_broken_path(tmp_path):
    launch = cc.ServerLaunch("/opt/x/raycrafter-mcp")
    broken = cc.Status(cc.State.BROKEN, "/old/raycrafter-mcp")
    page = cc.build_page(
        launch, broken, cc.Status(cc.State.NOT_CONNECTED), tmp_path / "c.json", "1"
    )
    assert "claude mcp add raycrafter -- /opt/x/raycrafter-mcp" in page
    assert "&quot;command&quot;: &quot;/opt/x/raycrafter-mcp&quot;" in page
    assert "/old/raycrafter-mcp" in page
    assert "could not find" in cc.build_page(None, broken, broken, tmp_path, "1")
