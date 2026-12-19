# optomech: cage cubes the light passes through (#450)

## Scope
`raycrafter.optomech` (packaged parts, `raycrafter/optomech/data/*.json.gz`),
`scripts/make_optomech.py` (makes them from vendor STEP files), `scripts/optomech_check.py`.
Tests: unit `test_optomech`.

## Map
- `raycrafter.optomech`: `load_part` -> `OptomechPart` (body `Shape`: mesh + cuts; `clip`, a
  made-up holder; `holder_normal`; `channels`); `part_numbers`; `Channel` (entry and exit face,
  `holder` `EMPTY` / `OPTIC`, `turned`, `runs` of `OpeningRun`: radii at angles about the
  light's axis, depth from the entry face); `FACES`, `transverse_axes` (angle 0 and 90 degrees
  across a path; the same axes go on past a turn, unfolded). No Qt, no OCP.
- `scripts/make_optomech.py`: `PARTS` (part number, STEP file, cage, `holder` "frame" or
  "clip", the optic's size), `bore_centre`, `holder_normal`, `made_up_clip`, `mesh`,
  `ChannelCaster` (rays cast outwards from the path's axis at each depth; a folded path is
  measured unfolded), `drawn_cut`. Needs the CAD extra; slow (minutes a part).
- `scripts/optomech_check.py`: `draw_check`, a picture of a part's cuts and channels.

## Rules and pitfalls
- RayCrafter never reads STEP at run time and does not ship the vendor files: the script keeps
  only what the window and the optics need.
- A part's axes are its file's, moved so that the origin is where its bores' axes cross.
- The vendor files leave out faces (threads), so they are not solids. A ray that meets a face
  from inside the metal (`IntCurveSurface_Out`) has crossed a missing face: that radius is taken
  from the nearest depth (`_fill_unknown`). Cuts are not cut from the faces: they are the metal
  neither seen from outside along the plane's axes nor inside the straight channels
  (`drawn_cut`), so the drawing shows exactly the openings that clip the light.
- The optic's face lies on the holder's seat, through the centre; `holder_normal` points out of
  the seat, towards the optic. Light is turned only from the holder's side: from the other it
  would meet the optic's back.
- Only channels a beam of `SMALLEST_USEFUL_RADIUS_MM` gets through are kept: those are the
  orientations offered (Rob, 261219).

## Log
In `log/optomech.md`.
