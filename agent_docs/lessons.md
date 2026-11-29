# lessons: guided lessons, their format and pages

## Scope
`raycrafter.lessons.*` (each lesson a sub-package: `lesson.md` + `steps.py`),
`scripts/make_lesson_pages.py`. Window end: `g.lesson_actions` (gui.md). Tests: unit
`test_lessons` (checks every lesson) `test_lesson_player`; gui `test_lessons`.

## Map
- `raycrafter.lessons.__init__`: how a lesson is written (read it first).
- `raycrafter.lessons.lesson`: `Step` (build with `Bench`, plots, overlays, `Check`s), `Check`
  (a computed number and its exact text), `Lesson`/`LessonStep`, `available_lessons`,
  `load_lesson` (`##` headings = steps), `step_design`/`step_designs` (named designs, #81),
  `check_lesson`.
- `raycrafter.lessons.pages`: `render_text` (Markdown; `![..](step:N/KIND)` drawn from the
  step designs), `lesson_page_html` (read-only page), `lessons_index_html`.
- `raycrafter.lessons.session`: `LessonSession`: `show_step` (sets the user's bench, named
  designs, project path, saved marker and undo history aside; the steps become named designs),
  `end` (puts them back).
- `raycrafter.lessons.server`: `LessonServer` on 127.0.0.1 with a token (and `Origin` check):
  lesson list, player page, progress, POST step/N and end; callbacks to the window.
- `raycrafter.lessons.progress`: `~/.raycrafter/lessons.json` (`PROGRESS_FILE_VARIABLE`).
- `lesson_player_html` in `raycrafter.lessons.pages`, script `raycrafter/lessons/assets/player.js`.
- `raycrafter.lessons.camera_lenses`: the example lesson (#98, without RayMan #94).
- `scripts/make_lesson_pages.py`: writes the pages into the docs repository's `lessons/`.

## How to add a lesson
1. A folder in `raycrafter/lessons/` with `__init__.py`, `lesson.md` (header between `---`
   lines: `title`, `summary`; intro; one `##` heading per step) and `steps.py` (`STEPS`).
2. Each number the text quotes gets a `Check`; pictures use `step:N/KIND`.
3. `uv run pytest tests/test_unit/test_lessons.py` builds every step and checks the numbers.

## Rules and pitfalls
- Steps build with the public `Bench` API only, so lessons stay readable without AI.
- A `Check`'s text must appear verbatim in its step's text; the value is rounded to as many
  decimals as the text shows.
- Lessons are package data: `pyproject.toml` ships `*/lesson.md`.

## Log
### 261129 Lessons are Markdown and Python in the package, checked by tests (#93)
D: a folder per lesson: `lesson.md` (Markdown, new dependency `markdown`) and `steps.py` (build
with `Bench`). `Check` pairs a computed value with its exact text. Pictures are drawn from the
steps' designs. The online copy is written into the RayCrafter-docs site by a script and pushed
by hand. All Rob's choices.
W: people can write and review lessons without AI; the tests stop a lesson silently drifting from
what it says. Plain HTML or text inside Python rejected as harder to write.

### 261129 The lesson player drives the window from a local page (#92)
D: Help > Guided examples serves the lessons on 127.0.0.1 with a token; the page posts step
changes, which the window applies on its thread. The user's bench, named designs, project path,
saved marker and undo history are set aside for the lesson and restored at its end or on quit;
the steps become named designs. Progress in `~/.raycrafter/lessons.json`.
W: as in the issue (hosted page rejected there). Setting aside everything, not only the bench,
stops Save writing a lesson over the user's file and undo stepping into their design.
