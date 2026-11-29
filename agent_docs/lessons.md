# lessons: guided lessons, their format and pages

## Scope
`raycrafter.lessons.*` (each lesson a sub-package: `lesson.md` + `steps.py`),
`scripts/make_lesson_pages.py`. Tests: unit `test_lessons` (checks every lesson).

## Map
- `raycrafter.lessons.__init__`: how a lesson is written (read it first).
- `raycrafter.lessons.lesson`: `Step` (build with `Bench`, plots, overlays, `Check`s), `Check`
  (a computed number and its exact text), `Lesson`/`LessonStep`, `available_lessons`,
  `load_lesson` (`##` headings = steps), `step_design`/`step_designs` (named designs, #81),
  `check_lesson`.
- `raycrafter.lessons.pages`: `render_text` (Markdown; `![..](step:N/KIND)` drawn from the
  step designs), `lesson_page_html` (read-only page), `lessons_index_html`.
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
