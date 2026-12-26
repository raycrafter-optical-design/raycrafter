# lessons log

Decisions behind `lessons.md` (format: README "Maintaining these docs").

### 261129 Lessons are Markdown and Python in the package, checked by tests (#93)
D: a folder per lesson: `lesson.md` (Markdown, new dependency `markdown`) and `steps.py` (build
with `Bench`). `Check` pairs a computed value with its exact text. Pictures are drawn from the
steps' designs. The online copy is written into the RayCrafter-docs site by a script and pushed
by hand. All Rob's choices.
W: people can write and review lessons without AI; the tests stop a lesson silently drifting from
what it says. Plain HTML or text inside Python rejected as harder to write.

### 261129 The lesson player drives the window from a local page (#92)
D: Teaching > Optics tutorials serves the lessons on 127.0.0.1 with a token; the page posts step
changes, which the window applies on its thread. The user's bench, named designs, project path,
saved marker and undo history are set aside for the lesson and restored at its end or on quit;
the steps become named designs. Progress in `~/.raycrafter/lessons.json`.
W: as in the issue (hosted page rejected there). Setting aside everything, not only the bench,
stops Save writing a lesson over the user's file and undo stepping into their design.

### 261129 Switch buttons link the page and the window (#92)
D: "Switch to RayCrafter" on the page raises the window; "Switch to lesson" in the window's
lesson bar brings forward the program the page was in (noted when the page asks for something;
macOS and Windows), or opens the address again if no page is listening. Rob chose buttons.
W: on a laptop both are not in view. A browser inside the app or a lesson in the bottom panels
left to a later issue. Opening the address each time would pile up tabs.

### 261226 On Windows, "Switch to RayCrafter" takes the front by sharing the browser's input (#113)
D: `bring_to_front` does on Windows what Qt's own `AlwaysActivateWindow` does (private, so not in PyQt): ask the
window in front whether it answers, `AttachThreadInput` to it, `SetForegroundWindow`, detach. If RayCrafter
is not in front afterwards, its taskbar button flashes. Rob chose this (option 1 of the research on #113).
W: Windows obeys only the program that has the user's click, here the browser, so `activateWindow` left
RayCrafter behind it. A browser that hangs is not joined, as it would hang RayCrafter too. The right browser
tab, and Linux, are left as they were.
