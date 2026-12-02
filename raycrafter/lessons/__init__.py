"""Guided lessons: optics taught by building a system step by step (#93).

Each lesson is a folder here holding two files, written to be read and reviewed by people:

- ``lesson.md``: the text, in Markdown (tables allowed). It starts with a few ``key: value``
  lines between two ``---`` lines (the ``title``, a one-line ``summary`` and ``order``, its
  place in the list of lessons), then an introduction. Each ``## `` heading starts a step, and its text says what to look at and
  why. Each step is shown with its design's ray diagram. Another picture of a step's design
  is written as an image whose address is ``step:N/KIND``, e.g.
  ``![Where the beams land](step:2/image_plane)``; ``step:1,2/KIND`` compares steps on the same
  scales. The kinds are listed in ``raycrafter.lessons.pictures``. Pictures in one
  paragraph stand side by side. A diagram on which the student draws rays by hand, in
  RayMan, is ``![caption](rayman:NAME.json)`` (``raycrafter.lessons.rayman``).
- ``steps.py``: one ``Step`` for each heading (``raycrafter.lessons.lesson``). A step builds
  its design with the Python API (``Bench``), names the plots and teaching overlays to show,
  and lists ``Check``s: numbers the text quotes, computed from the design, so that a test
  fails if the text and the optics ever disagree.

``raycrafter.lessons.lesson`` loads and checks lessons, ``raycrafter.lessons.pictures``
draws their pictures and ``raycrafter.lessons.pages`` turns them into web pages. None of it
uses Qt.
"""
