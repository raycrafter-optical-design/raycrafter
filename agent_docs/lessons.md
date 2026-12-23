# lessons: guided lessons, their format and pages

## Scope
`raycrafter.lessons.*` (each lesson a sub-package: `lesson.md` + `steps.py`),
`scripts/make_lesson_pages.py` `scripts/make_rayman_pictures.py`. Window end: `g.lesson_actions` `g.lesson_bar`
`g.window_switching` (gui.md). Tests: unit `test_lessons` (checks every lesson)
`test_lesson_player`; gui `test_lessons`.

## Map
- `raycrafter.lessons.__init__`: how a lesson is written (read it first).
- `raycrafter.lessons.lesson`: `Step` (build with `Bench`, plots, overlays, `Check`s), `Check`
  (a computed number and its exact text), `Lesson`/`LessonStep`, `available_lessons`,
  `load_lesson` (`##` headings = steps), `step_design`/`step_designs` (named designs, #81; each step is built once per run and
  copied, so the window reuses what the server's thread built, #131),
  `check_lesson`.
- `raycrafter.lessons.rayman`: RayMan diagrams (#94), `![..](rayman:NAME.json)`: the scene and
  a still picture (.png) of the same name; `diagram_html`, `diagram_problem`. Page script
  `raycrafter/lessons/assets/rayman.js` opens RayMan over the page (workbook-mode messages), then
  shows the drawing in place of the still (RayMan's embed script in a sandboxed data-address frame).
- `raycrafter.lessons.pictures`: `picture_html` (one step or several compared on shared
  scales), `step_diagram_html`, `diagram_ranges`; its own kinds `spots`, `ray_fans` (a grid,
  steps by field angle) and `image_plane`, besides `figures.PLOT_KINDS` (`PICTURE_KINDS`).
- `raycrafter.lessons.pages`: `render_text` (Markdown with tables;
  `![..](step:1,2/KIND)`; pictures in one paragraph stand side by side),
  `lesson_page_html` (read-only page), `lesson_player_html`, `lessons_index_html`.
  Style `assets/lesson.css`.
- `raycrafter.lessons.session`: `LessonSession`: `show_step` (sets the user's bench, named
  designs, project path, saved marker and undo history aside; the steps become named designs),
  `end` (puts them back; not if an agent has just opened another design, `bring_back_design`).
- `raycrafter.lessons.server`: `LessonServer` on 127.0.0.1 with a token (and `Origin` check):
  lesson list, player page, progress, long-poll "listen" (`page_is_open`), POST step/N (load),
  open/N (load unless already there), show-app/N, end; `LessonCallbacks` to the window.
- `raycrafter.lessons.progress`: `~/.raycrafter/lessons.json` (`PROGRESS_FILE_VARIABLE`).
- Player script `raycrafter/lessons/assets/player.js`.
- The lessons, in their order: `raycrafter.lessons.camera_lenses` (#98; its first step is drawn in
  RayMan), `raycrafter.lessons.real_lenses` (#99), `raycrafter.lessons.telescopes` (#101),
  `raycrafter.lessons.scan_relay` (#100), `raycrafter.lessons.microscope` (#102). None uses
  markers (#95), named planes (#96) or rays coloured by position (#97). A Koehler lesson (#103)
  was dropped; last version in commit 7d82b9c.
- `scripts/make_lesson_pages.py`: writes the pages into the docs repository's `lessons/`.

## How to add a lesson
1. A folder in `raycrafter/lessons/` with `__init__.py`, `lesson.md` (header between `---`
   lines: `title`, `summary`, `order`; intro; one `##` heading per step) and `steps.py` (`STEPS`).
2. Each number the text quotes gets a `Check`; pictures use `step:N/KIND`. Each step's ray
   diagram is added by the page.
3. `uv run pytest tests/test_unit/test_lessons.py` builds every step and checks the numbers.
4. A RayMan diagram: save the scene from RayMan into the lesson's folder and run
   `scripts/make_rayman_pictures.py` (Chrome and internet) for its still. A step to be worked
   out first: `Step(diagram=False, plots=())` with a `build` that leaves the bench empty.
5. Look at the pages (`scripts/make_lesson_pages.py DOCS_FOLDER`): tests do not see layout.

## Rules and pitfalls
- Steps build with the public `Bench` API only, so lessons stay readable without AI.
- A `Check`'s text must appear verbatim in its step's text; the value is rounded to as many
  decimals as the text shows.
- Lessons are package data: `pyproject.toml` ships `*/lesson.md`, `*/*.json`, `*/*.png`.
- Never load RayMan's scripts into a lesson page (it holds the token): only in their own frames. A frame filled by srcdoc
  would not do: it is told the page's address, token and all, as its base address.
- Inside the iframe, RayMan's keys work only once it has focus.
- A `Check`'s measure shares its step's bench with the others: leave it as it was found.
- A step's ray diagram already shows its overlays: do not add the same picture in the text.
- A footprint on one element (`Bench.back_aperture_footprint`): use `rim_x`/`rim_y` for widths,
  as the rays stop short of the rim.
- Compare pictures with `step:1,2/KIND`: two separate pictures each pick their own scale.
- Do not name a CSS class `grid`: the report's style sheet, which the pages include, has one.
- Opening or reloading a page must not reload a step already on the bench (the student's
  edits): "open", not "step". After "End lesson", "show-app" only raises the window.
- The student's work must not be lost: the window ends the lesson before File actions that
  replace the design, asks about a step's bench saved to a file and changed since, and
  ignores page requests while a dialog is open (`g.lesson_actions`).

## Log
In `log/lessons.md`: read it only before changing or reversing a decision; add new entries there.
