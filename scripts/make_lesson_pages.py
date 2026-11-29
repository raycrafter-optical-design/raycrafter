"""Write the read-only web pages of every lesson, for the documentation site (#93).

The pages are built from the lessons in ``raycrafter/lessons`` (text, and designs built by
their steps), so they match this version of RayCrafter. They are written to the ``lessons``
folder of the documentation site's repository, ready to commit and push there:

    uv run python scripts/make_lesson_pages.py [DOCS_FOLDER]

DOCS_FOLDER defaults to ``../RayCrafter-docs``, beside this repository. The script refuses to
write a lesson whose numbers no longer match its text (``check_lesson``).
"""

from __future__ import annotations

import sys
from pathlib import Path

from raycrafter.lessons.lesson import available_lessons, check_lesson, load_lesson
from raycrafter.lessons.pages import lesson_page_html, lessons_index_html

DEFAULT_DOCS_FOLDER = Path(__file__).resolve().parents[2] / "RayCrafter-docs"


def main() -> None:
    docs_folder = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DOCS_FOLDER
    if not docs_folder.is_dir():
        sys.exit(f"There is no folder {docs_folder}")
    target = docs_folder / "lessons"
    target.mkdir(exist_ok=True)
    names = available_lessons()
    for name in names:
        lesson = load_lesson(name)
        problems = check_lesson(lesson)
        if problems:
            sys.exit(f"Lesson {name!r} needs fixing first:\n  " + "\n  ".join(problems))
        (target / f"{name}.html").write_text(lesson_page_html(lesson), encoding="utf-8")
        print(f"Wrote {target / f'{name}.html'}")
    (target / "index.html").write_text(lessons_index_html(names), encoding="utf-8")
    print(f"Wrote {target / 'index.html'}")


if __name__ == "__main__":
    main()
