# Visual design templates

How RayCrafter's window should look, so that new controls and windows match the rest. Read
this before you change the GUI or build a new element, panel or window. These are Rob's
choices; ask him before departing from them, and add any new rule here once he agrees.

The code is the reference: where a rule names a constant or function, use it rather than
copying its value.


## The overall look

- Warm paper and sepia ink, a slightly vintage instrument. It must not look like a plain Qt
  application or like other optical software.
- Every colour has a name in `raycrafter/palette.py`, shared with the HTML report. A new
  colour goes there, never as a literal in a widget. The Qt style sheet
  (`raycrafter/gui/style.py`) fills its `$name`s from the palette.
- Icons are drawn in code (`raycrafter/gui/tool_icons.py`). The one image file
  is the app icon, the RayCrafter logo (`gui/assets/app_icon.png`).
- Tools are unframed ink drawings on a flat background, with sparse hatching and coloured
  rays. Only Focus carries a letter (S or W). A round button in the context bar
  is `MEDALLION_BUTTON_SIZE_PX` (32 px) across.
- Fonts: the context bar and the tool palette are lettered in serif (`SERIF_FAMILIES`);
  everything else, such as the field editor, is in the system's sans serif. The two differ on
  purpose for now. Leave it alone until Rob decides.
- The window must fit a small laptop screen, about 1150 px wide. Nothing may force it wider,
  and the focus lock sits at the left of the footer.


## Main workspace

- Keep one faint grid from the context controls through the optical bench. Anchor it to
  optical zero, including outside the axes, with major lines at round z and y values (1, 2 or
  5 times a power of ten) so that they match the axis ticks; cells need not be square. A single logical pixel of warm charcoal ends the grid above Analysis.
- Keep analysis plots unboxed on paper, with fine rules between columns, at the tool
  palette and above the footer. Check laptop and desktop sizes on macOS, Windows and Linux.

- The field editor shows a compact scrollable table (five visible rows) whose values
  edit in place. Below it, the offsets and the ray settings (profile, colour, ray count, stop
  and stop) in one column, beside a square end view of the source (one scale for x
  and y, a frame with ticks); dragging it moves the source. No drill-down. The context bar
  retains quick sliders.
- Analysis modes and joined plot choices use a warm ink selection and cream text.
  Use the shared checkbox indicator with a fine square and tapered tick.
- The toolbar floats over the window's left edge: it reaches 10 px up into the context bar
  and stops 6 px above the bottom, over the footer, which runs under it. Its right-hand corners
  are rounded, with a faint shadow along that side. Focus and the lock start the footer to its
  right.
- The chosen tool: a tan tile inset from the toolbar's sides, and a short bright blue marker
  (`TOOL_MARKER`, 4 px showing) at the window's edge beside it. The tool under the pointer gets a fainter tile, no marker.

## Analysis and lists

- Use a compact serif plot selector with a right-aligned blue numerical readout where available.
  Keep all panes aligned. Share the heading with the controls and move them into a popup when
  narrow. Only offer a menu where plots can be switched. Reuse the SVG export illustrations.
  Footer labels use muted ink, values use bold warm charcoal and fine brass rules divide the readings.
  Use `style.section_label` for section headings, including catalogue and bench viewer titles.
- Group rows carry their counts separately from the label. Catalogue sliders share the width
  freed by removing the sign buttons. Keep the sign constraint for same-focal-length replacement.
- Glass hatching is faint and alternates by 90° across adjacent pieces. Its density tracks
  the magnitude of the piece’s GDD at the selected field wavelength.
- Cut metal (cage cubes) is brass with faint horizontal wavy lines, not hatching (Rob, 261220).

## The context bar

The strip across the top whose controls follow the tool or the selection. Build every page
from `raycrafter/gui/bar_controls.py`, never from plain Qt widgets:

| Building block | What it gives |
|---|---|
| `page_row(widget)` | The page's row: groups `GROUP_GAP_PX` (12 px) apart, no margins. |
| `group(label, control, ...)` | A label and the controls it names, held together: the label `LABEL_GAP_PX` (3 px) from its control, controls `CONTROL_GAP_PX` (6 px) apart. A string becomes a label. |
| `number_box(width, limits, decimals, suffix)` | A spin box `BOX_HEIGHT_PX` (22 px) high, text right-aligned, applied once typing is done. |
| `drop_down(width)` | A `CurrentFirstComboBox` of the same height, its text right-aligned. |

The rules behind them:

- **Slim and even.** Every number box, drop-down and word button ("Remove", "Rename…") is
  `BOX_HEIGHT_PX` high. The old 28 px boxes looked heavy.
- **Set off from the grid** (Rob, 261222, #488). The bar lies on the bench's grid, so its labels are in
  full ink (`TEXT`, not bold) and its boxes and buttons have a darker edge (`BAR_EDGE`). The one under the
  pointer has a blue edge (`ACCENT`). Greyed-out ones keep the pale edge (`BORDER`).
- **Text on the right.** Numbers and drop-down choices are right-aligned, in every box on
  every page, except the Fields drop-down, which is left-aligned so that its first letter is
  under the side view's y axis (Rob, 261221). A test (`tests/test_integration/gui/test_window.py`)
  checks every box on every page.
- **A label belongs to the control on its right.** It sits plainly closer to its own box
  than to the control before it: that is what the label gap and the group gap are for. Write
  labels as "width =", "⌀ =", "angle =".
- **Show or hide whole groups**, never a label and its box separately, so the spacing stays
  even when a shape or mode changes which boxes are shown.
- **Neighbouring controls never touch.** The group gap keeps them apart.
- **Spin box arrows are curved ink chevrons**, without a divider, inside the rounded border (the style sheet's `subcontrol-origin:
  padding`), so the corners never clip them. Corners are 6 px round.
- **Wide enough for the values.** Size a box for the longest value it will usually show
  with its unit, e.g. a mirror's size box (82 px) holds "100.0 mm".
- Buttons with words are pills (style sheet). Context-bar buttons with a drawing are medallions.
- Widths add up: before adding to a page, check it at 1150 px (the width tests above).


## Room for text

- Linux draws the serif wider than macOS (DejaVu Serif, where macOS has Baskerville). A box or
  drop-down of fixed width needs about a fifth more than its longest value takes on a Mac, so
  give number boxes room for thousands.
- The window must fit 1150 px. Tests check its `minimumSizeHint` against `WIDEST_MINIMUM_PX`
  (`tests/test_integration/gui/helpers.py`), which is 60 px less on macOS, for Linux's text.


## Plot legends

- A legend has a tight border: make it with `style.add_legend`, never `addLegend` (a test
  checks this).


## Lists and tables (the bench viewer as the model)

- The table fills its window. No explanation text above it: put that in a tooltip, e.g. on a
  column header.
- Faint vertical rules between columns (`palette.TABLE_RULE`) and faint alternating rows
  (`palette.ROW_ALTERNATE`). Both must stay subtle.
- Rows are grouped in sections under bold headings: Elements, Fields, Other. "Other" holds
  whatever is neither an element nor a field (for now, the image plane). Each section after
  the first opens under a heavier rule (2 px, `palette.BORDER`), with a third of a row's
  height of extra room above its heading (`BenchRowDelegate`).
- Deleting is a small red cross (`tool_icons.delete_icon`) at the bottom right, not a large
  "Delete" button, so the table keeps the room.
- An element's name is edited in place by double-clicking it. A blank name shows the usual
  one, greyed, as a hint.


## Drop-downs everywhere

- Every drop-down is a `CurrentFirstComboBox`, whose entries never change order
  (CLAUDE.md, "GUI conventions"). In the context bar make it with `drop_down`.
- A drop-down never offers "none" or "air" to remove something. Removing is done by
  selecting the thing and pressing Delete.


## Names

- What the user names (elements, assemblies) is shown in place of the usual name everywhere,
  with the usual name after it where there is room: "Scan lens · ACT508-200-A" in the hover
  tag, "Scan lens (ACT508-200-A)" in the report.
- For now, naming is done from the right-click menu ("Name…", "Name assembly…") and the
  bench viewer. Naming in the context bar is deferred until the context bar's layout has been
  planned.
