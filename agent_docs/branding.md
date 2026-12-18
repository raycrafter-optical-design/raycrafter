# branding: splash, icons, colours, fonts

Where the look lives. For restyling, read this, then only the files it names; no need to read
the rest of `agent_docs/`. House style and Rob's choices: `visual_design_templates.md`.
Not a code topic: the modules here are owned by gui.md and report3d.md.

## What to change where
| Thing | Source | Notes |
|---|---|---|
| Splash screen | `raycrafter/gui/splash.py` (`draw_splash`, sizes at the top) | the picture below, clear; a strip under it holds the loading step (left) and version (right) |
| Splash picture | `raycrafter/gui/assets/splash_art.png` | Rob's artwork, 1440 px wide (twice the splash's width); the strip takes its colour from the bottom edge |
| App icon (window, macOS Dock, About box, Windows shortcut) | `raycrafter/gui/assets/app_icon.png`, cut to a rounded tile by `make_app_icon` in `raycrafter/gui/app_icon.py` | Rob's logo, 512 px; all four uses. `g.windows_shortcuts` turns it into the `.ico` |
| About box | `raycrafter/gui/about_dialog.py` | icon, text, links |
| Tool and context-bar icons | `raycrafter/gui/tool_icons.py` | unframed ink drawings on the tool palette and footer focus lock, round medallions in the context bar; colours in raycrafter/palette.py |
| Unsaved design prompt | `raycrafter/gui/tool_icons.py` (`unsaved_design_icon`) | paper and pencil in `file_actions._ask_to_save` |
| Telescope prototypes | `raycrafter/gui/telescope_sketch.py`, `telescope_dialogs.py` | Refractor, SCT and Hubble drawings and readouts |
| Glass hatching | `gui/lens_shapes.py`, `gui/side_view.py` | Alternate ±45° per piece, 5–13 px pitch from absolute GDD on the settled central ray, reused from `GlassReadout.refresh` |
| Newtonian preview | `raycrafter/gui/newtonian_preview.py` | Section drawing and live values in the instrument dialog |
| Light-guide diagram | `raycrafter/gui/fibre_sketch.py` | Hatched fibre, cone in wavelength colours and serif caption |
| Tissue phantom diagram | `raycrafter/gui/phantom_sketch.py` | Section drawing in toolbar inks, layers from the optical design |
| Small drawn icons | `raycrafter/gui/field_editor.py` (`colour_wheel_icon`, `colour_swatch`) | |
| HTML report page icon | `raycrafter/report/assets/favicon.png` | the same logo at 64 px: change it with the app icon |
| Spin box chevrons | `raycrafter/gui/style.py` | `write_arrow_image` draws tapered, curved ink strokes with a dim variant at a limit. Drop-down chevrons stay straight. |
| Small drawn icons | `raycrafter/gui/field_editor.py` (`colour_wheel_icon`, `colour_swatch`) | |
| HTML report page icon | `raycrafter/report/assets/favicon.png` | the same logo at 64 px: change it with the app icon |
| Spin box chevrons | `raycrafter/gui/style.py` | `write_arrow_image` draws tapered, curved ink strokes with a dim variant at a limit. Drop-down chevrons stay straight. |
| Export SVG dialog pictures | `raycrafter/gui/assets/svg_thumbnails/` | `scripts/make_svg_thumbnails.py` draws 320 px examples for a 160 px frame. Keep captions outside the artwork. |
| Colours (window and report) | `raycrafter/palette.py` | names only in widgets, never literals |
| Qt style sheet, fonts | `raycrafter/gui/style.py` (`STYLE_SHEET`, `SERIF_FAMILIES`) | |
| Report colours and style | `raycrafter/report/theme.py`, `raycrafter/report/assets/report.css` | |
| Lesson pages style | `raycrafter/lessons/assets/lesson.css` | loaded after the report's |

## Traps
- The splash has its own copy of the serif font list (`_serif_family`): change it with
  `SERIF_FAMILIES`. `g.splash` must not import pyqtgraph, numpy or `g.style`: it covers
  that slow import.
- A few colours are literals outside the palette: `viewer3d.js` (background, as `palette.PAPER`),
  `theme.py`, `lesson.css`.
- A palette change shows in the thumbnails only after their script is re-run.
- A new image file: check it is in the built package (`[tool.setuptools.package-data]` in
  `pyproject.toml`). The app icon is the one icon that is an image file.
- No `.icns` or app bundle: macOS gets the icon from the running program only, so `g.app.main`
  sets it as soon as the `QApplication` exists. `g.app_icon` must not import pyqtgraph, Optiland
  or `g.style`, or the Dock shows Python's plain icon while they load.
- Windows shortcuts keep the old `.ico` until made again from the Help menu.

## Outside this repo
The docs website (raycrafter.org) is the `RayCrafter-docs` repo, with its own `theme/` and
screenshots.
## Check
`uv run python scripts/preview_splash.py` shows the splash.
Tests: `uv run pytest tests/test_integration/gui/test_splash.py
tests/test_integration/gui/test_windows_shortcuts.py tests/test_unit/test_shortcuts.py`.
Environment and workflow: `CLAUDE.md`.
