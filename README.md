# RayCrafter

[![Python Version](https://img.shields.io/pypi/pyversions/raycrafter.svg)](https://pypi.org/project/raycrafter)
[![PyPI Version](https://img.shields.io/pypi/v/raycrafter.svg)](https://pypi.org/project/raycrafter)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/raycrafter-optical-design/raycrafter/blob/main/LICENSE)
[![Build Status](https://img.shields.io/github/actions/workflow/status/raycrafter-optical-design/raycrafter/test_and_deploy.yml?branch=main&label=CI)](https://github.com/raycrafter-optical-design/raycrafter/actions/workflows/test_and_deploy.yml)
[![Code style: Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit)](https://github.com/pre-commit/pre-commit)
[![codecov](https://codecov.io/gh/raycrafter-optical-design/raycrafter/branch/main/graph/badge.svg)](https://codecov.io/gh/raycrafter-optical-design/raycrafter)

RayCrafter is a lens-level optical design tool.
You place off-the-shelf lenses, or ones designed in other software, on an optical axis, drag them around, and see the spot diagram,
through-focus curve, MTF, ray fan, field curvature and distortion update as you go.
All ray tracing is done by [Optiland](https://github.com/optiland/optiland).

- **Lenses:** the spherical lenses, achromats, air-spaced doublets, triplets, matched pairs
  and aspheres of Thorlabs and Edmund Optics, plus ideal (paraxial) lenses. Some Thorlabs
  lenses are offered as "white boxes", traced from a surrogate fitted to the vendor's Zemax black box.
- Simple **custom lenses** can be created in RayCrafter based on a specified focal length and diameter (plano,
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

[Documentation at raycrafter.org](https://raycrafter.org/)

**Status:** pre-alpha. Expect anything to change, including the API.
RayCrafter is compared with Zemax design by design, and the results are published at
[raycrafter.org/evaluation](https://raycrafter.org/evaluation/).


## Install and run
RayCrafter is best [installed with uv](https://raycrafter.org/install.html) and has a built-in updater.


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


## How it was made

RayCrafter started as an optics teaching project which got out of control.
It is entirely written by Claude but adheres to good coding practices and has been [is continuously validated against Zemax OpticStudio](https://raycrafter.org/evaluation/) as part of the development process.
Agents were instructed to produce readable code and the rules with which they work are included with the code.
Significant decisions, with their reasons, are recorded in the topic files of
[agent_docs/](agent_docs/README.md). How agents use those notes, and how to run several agents
at once, is explained in [AGENT_WORKFLOW.md](AGENT_WORKFLOW.md).
