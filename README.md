# RayCrafter

[![Python Version](https://img.shields.io/pypi/pyversions/raycrafter.svg)](https://pypi.org/project/raycrafter)
[![PyPI Version](https://img.shields.io/pypi/v/raycrafter.svg)](https://pypi.org/project/raycrafter)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/raycrafter-optical-design/raycrafter/blob/main/LICENSE)
[![Build Status](https://img.shields.io/github/actions/workflow/status/raycrafter-optical-design/raycrafter/test_and_deploy.yml?branch=main&label=CI)](https://github.com/raycrafter-optical-design/raycrafter/actions/workflows/test_and_deploy.yml)
[![Code style: Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit)](https://github.com/pre-commit/pre-commit)
[![codecov](https://codecov.io/gh/raycrafter-optical-design/raycrafter/branch/main/graph/badge.svg)](https://codecov.io/gh/raycrafter-optical-design/raycrafter)

RayCrafter is an early proof of principle for a lens-level optical design tool. You place
off-the-shelf lenses on an optical axis, drag them around, and see the spot diagram,
through-focus curve, MTF, ray fan, field curvature and distortion update as you go. The ray
tracing is done by [Optiland](https://github.com/optiland/optiland).

- **Lenses:** the spherical lenses, achromats, air-spaced doublets, triplets, matched pairs
  and aspheres of Thorlabs and Edmund Optics, plus ideal (paraxial) lenses. Not every lens is
  [offered](https://github.com/raycrafter-optical-design/raycrafter/issues/144). Some Thorlabs
  scan lenses are offered as black boxes, traced from a surrogate fitted to the vendor's data
  (they are not exported to ZMX or STEP).
  You can also design a glass singlet of your own from its focal length and diameter (plano,
  biconvex, best form or meniscus; spherical or with an aspheric front face): Custom > Add custom lens.
- **Layout:** type the gaps between lenses and lock them; group lenses into assemblies (such
  as Plossl pairs) and save them as your own parts (Custom > Add saved assembly).
- **Beams:** any number, each with its own width, angle, vergence, offset and wavelength; or
  object points (a finite object), each with its own height, NA and wavelength.
- **Analysis:** every analysis can be worked out at an evaluation plane placed anywhere in the
  system, not only at the image. Tolerancing gives sensitivities, a holder specification and
  Monte Carlo runs.
- **3D view:** the 3D button shows the lenses and rays in 3D, in place of two of the plots; drag to rotate it.
- **Files:** save designs as RayCrafter project files, import and export Zemax `.zmx` files, insert lenses designed in Zemax or Optiland,
  and open the Web report (Analyse menu) with a 3D view in your browser, which updates as you
  change the design and can be saved as one file to send to others. The ZMX import handles
  fold mirrors, galvo scans and ray aiming.
- **Scripting:** drive it from Python, or let an AI agent do so (see below).

[Documentation](https://raycrafter.org/)

**Status:** pre-alpha. Expect anything to change, including the API.
RayCrafter is compared with Zemax design by design, and the results are published at
[raycrafter.org/evaluation](https://raycrafter.org/evaluation/).


## Install and run

**On Windows (or anywhere), the easiest way is [uv](https://docs.astral.sh/uv/).** It fetches
the right Python itself, keeps RayCrafter apart from anything else on the computer and needs no
administrator rights. Open PowerShell (Start menu, type "PowerShell") and paste:

```
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Close PowerShell and open it again, then:

```
uv tool install raycrafter
raycrafter
```

From then on, only `raycrafter` is needed. On Windows, Help > "Create desktop and Start menu shortcuts"
adds an icon to the desktop and the Start menu, which opens RayCrafter without a terminal window. On macOS or Linux, install uv with
`curl -LsSf https://astral.sh/uv/install.sh | sh` and carry on as above.

RayCrafter checks PyPI for a newer release at start-up (at most once a day), and says so in the
status bar with a link to the release notes and an "Update and restart" button. It contacts
nothing else. Help > "Check for updates at start-up" switches the check off. To update by hand,
close RayCrafter and run `uv tool upgrade raycrafter`.

If you prefer pip: `pip install raycrafter`, then `raycrafter`; update with
`pip install --upgrade raycrafter`. Or run it without installing: `uvx raycrafter`.

To run the current development version from the `main` branch on GitHub, use uv directly
(no clone or install step needed):

```
uvx --from git+https://github.com/raycrafter-optical-design/raycrafter@main raycrafter
```

The MCP server from `main` can be run the same way (see below):

```
uvx --from git+https://github.com/raycrafter-optical-design/raycrafter@main raycrafter-mcp
```

`main` may contain changes not yet in the PyPI release, so behaviour may differ from
`pip install raycrafter`.


## Export to CAD (STEP)

File > Export > Export STEP writes the lenses (a solid for each glass element) and, if wanted,
the rays (as thin rods), in mm with z along the optical axis. It needs an optional CAD library
(about 60 MB to download, 225 MB once installed, so it is not part of the default install).
File > Export > Export STEP offers to install it and restart RayCrafter. By hand, with uv:
`uv tool install --force "raycrafter[cad]"`; with pip: `pip install "raycrafter[cad]"`.

Edge flats and chamfers are not modelled, and paraxial lenses, black boxes,
apertures and the detector are not exported. From a script, use
`bench.save_step("my_design.step", ray_rings=2)`.


## Use it from Python

```python
from raycrafter import Bench

bench = Bench(empty=True)  # or Bench.connect() to drive the open window
bench.add_lens("AC254-100-A")
bench.add_lens("AC254-050-A", front_z_mm=150)
bench.autofocus()
print(bench.summary())
bench.plot("spot_diagram").savefig("spot.png")
```

Every method is documented, with examples, in `raycrafter/api.py`.


## Use it from an AI agent

RayCrafter includes an [MCP](https://modelcontextprotocol.io) server, so an AI agent such as
Claude can search for lenses, build and edit a design, and read back the optics.

If a RayCrafter window is open, the agent controls that window: you watch its changes happen,
and you can also move lenses yourself and ask the agent about the result. (The window listens
only on your own computer, and writes a private file in `~/.raycrafter` so the server can find
it. Start with `raycrafter --no-agent-link` to turn this off.) If no window is open, the server
works on a design of its own, with no picture. Every result says which one it came from.

**1. Install RayCrafter.** The server comes with it: the `raycrafter-mcp` command is installed
beside `raycrafter` (see "Install and run"). Or install nothing and let uv fetch it on demand; see
the `uvx` setting below.

**2. Tell your MCP client where it is.** For the Claude desktop app, run this once in a terminal
(`uvx raycrafter connect-claude-desktop` if you use uvx, `python -m raycrafter
connect-claude-desktop` if you installed with pip). It adds RayCrafter to the app's config file,
or corrects an out-of-date entry, and leaves the rest of the file alone; then quit and reopen the
app:

```
raycrafter connect-claude-desktop
```

To edit the file yourself instead: in the Claude desktop app, open Settings, then
Developer, then Edit Config. This opens the file `claude_desktop_config.json`, which is at
`~/Library/Application Support/Claude/` on macOS and `%APPDATA%\Claude\` on Windows. Add
RayCrafter under `mcpServers`, then quit and reopen the app:

```json
{
  "mcpServers": {
    "raycrafter": {
      "command": "/full/path/to/raycrafter-mcp"
    }
  }
}
```

The path must be written out in full: the app does not expand `~`, and it may not see the same
`PATH` as your terminal. Find the path with `which raycrafter-mcp` (macOS, Linux) or
`where raycrafter-mcp` (Windows).

If you use uv and installed nothing, run RayCrafter through `uvx` instead (find its path with
`which uvx`):

```json
{
  "mcpServers": {
    "raycrafter": {
      "command": "/full/path/to/uvx",
      "args": ["--from", "raycrafter", "raycrafter-mcp"]
    }
  }
}
```

For OpenAI's Codex, run this once instead (with `uvx` or `python -m` as above). The Codex CLI,
its IDE extension and the ChatGPT desktop app share one file, `~/.codex/config.toml` (or
`$CODEX_HOME/config.toml`); the command adds RayCrafter to it, or corrects an out-of-date entry,
and leaves the rest of the file, comments included, alone. Then start Codex again. Help >
Connect to Codex gives the lines made for your install, including those to paste by hand:

```
raycrafter connect-codex
```

Other MCP clients (for example Claude Code: `claude mcp add raycrafter -- raycrafter-mcp`) take
the same command.


## An agent-generated project

The code in this repository is written by AI coding agents, working with the project's
developers. Due to time constraints, the project is only possible because of agentic
coding.

We nonetheless aim for well-designed, readable code that people who use little or no AI can
understand and contribute to. The rules the agents follow are in [CLAUDE.md](CLAUDE.md), and
significant decisions, with their reasons, are recorded in the topic files of
[agent_docs/](agent_docs/README.md). How agents use those notes, and how to run several agents
at once, is explained in [AGENT_WORKFLOW.md](AGENT_WORKFLOW.md).
