# return_pass: light sent back through the same lenses (#588)

## Scope
`c.return_pass` `c.return_pass_edits` `c.return_pass_errors`. (The guard that calls them, `c.model_guards`, is bench.md's;
`ct.return_pass_tools` and `raycrafter.return_pass_methods` are scripting.md's; `g.return_pass_actions` `g.return_pass_marks` are gui.md's.)
Tests: unit `test_return_pass` (each case on purpose) `test_return_pass_random_edits` (the property
test) `test_return_pass_optics` (Zemax, and the signs) `test_return_pass_files`
`test_return_pass_tolerances` `test_return_mirror_tilt` (as an error) `test_return_mirror_set_tilt` (as a setting) `test_return_pass_window` (what the window asks the core); gui
`test_return_pass_gui` `test_return_pass_random_window` (random use of the window); benches and the random
editor in `tests/return_pass_benches.py`; the independent trace in space, and of a ZMX's text, in `tests/tilted_mirror_in_space.py`.

## Map
- The rule: `OS.return_passes`, a list of at most one `ReturnPass` (`mirror_id`, `element_count`): the
  mirror at incidence 0 and how many elements in front of it are met again (the *run*).
- The return elements are ordinary elements of `OS.elements`, just behind the mirror, so tracing,
  drawing, analyses and export need no code for them. Never edit one: `renew` makes them again.
- `c.return_pass`: `ReturnPassLayout` (indices: `first`, `mirror`, `last`; `twin`,
  `first_pass_index`, `first_pass_gap`), `layout(state)`, `return_of`, `mirrored` (the rule for one
  element), `element_problem` / `mirror_problem` (what is refused), `renew`, `difference` (how
  a bench breaks the rule: tests, files), `send_light_back`, `release`, `settle_media`, the
  project file's two functions, and two numbers `c.gap_optimisation` needs.
- `c.return_pass_edits`: `edit` runs one OM method on such a design; `_HANDLERS` says how for each.
- `c.return_pass_errors`: a build's errors for the way back, from those of the parts.
- Asked before anything changes: `send_back_problem` (why a mirror cannot do it, the same words
  `send_light_back` raises), `how_far_back`, `moves_with`; `return_pass_edits.preview_placement`,
  `first_pass_front_z`, `drag_refusal` (on a copy: `edit` works on the elements themselves).

The rule (z along the light, mirror at zm): met again with its front at `2 zm - back_z`; a lens is
turned round (`flipped`; not an ideal one or a window, for which files keep no way round), a plate's tilts negated, a fold's `turn_deg` + 180,
`offset_mm` and the corners of its own outline (`outline_mm`) negated (x and y are the same directions in space on both passes). A gap on the way
back has the medium and lock of the first pass's. The gap behind the last return element: own
width and lock, medium of the gap in front of the run.

## A beam splitter cube in the way (#592)
`turn_deg` + 180, `turns` and `turns_back` change places. A cube whose two ways differ *parts* the light (`state.parts_light`): the light
coming back goes elsewhere, so
- it is always the first element of the run (`how_far_back` stops at it, `ends_at_a_cube`);
- one put or changed in the way of the light coming back becomes the start of the run (`_first_met_again`);
- nothing met twice may go in front of it;
- what is behind keeps its distance from the cube's side, not from A (`_shift_behind`, `last_element_moves_by`, `shift_behind_mm`).
A cube that does the same on both passes is an ordinary part of the run.

## The mirror's own tilt
`PlacedMirror.tilt_deg` (0 to 5, towards `turn_deg`; `incidence_deg` stays 0): the light leaves by twice the
tilt, the axis goes straight back, so the return elements stay the mirror images they are. A setting of the
mirror, not of the rule: it survives `release` and comes in from a ZMX. A fold at the same angle is another
thing: it takes the axis along. Traced by `mirror_optiland.give_tilted_mirror`, exact at any tilt (checked in
space to 1e-12 mm); a build error is composed with it in `perturbation.misalign`. The outline is clipped on
the face itself. Rays are recorded on the mirror image of the face: `scene.rays_in_space` puts them on the leg
behind the mirror, where they are on the real face. The straight side view draws the real face, so there a
ray bends up to 2 r sin(tilt) from it along z (r from the axis; 0.07 mm at 1 mm and 2 deg).
Such a mirror is not inert: code that leaves flat mirrors out of a trace must ask `is_plain_fold`; code that
takes the bench as the same all round asks `plate_tilt.has_tilted_mirror`. A picture is refused where the light is moved, or cut at the
rims, on one side (`image_simulation._one_sided_loss`); the Seidel terms leave the tilt out and say so. Paraxial values take it as straight
(`as_centred`). The image simulation refuses it when the light moves aside, as for a tilted plate.

## How an edit runs
`c.model_guards` hands every edit of a design with a return pass to `return_pass_edits.edit`; any
other design never comes here (a test checks). `edit` copies the bench, runs, and puts it back if anything raises.
- **In front** (`_Edit.in_front`): the return elements are lifted out, what is behind is set 1e6 mm away,
  behind an aperture that holds the mirror's medium apart from it (`divider_id`; else water at the mirror meets a black box there),
  the ordinary edit runs on the light's first way, then `put_back_together` checks, renews and places.
  So the edit rules (drag, gaps, locks, swaps) never see a lens beside itself.
- **As it stands** (`_Edit.as_it_stands`): the edit sees all the bench, and is refused if the
  return pass was disturbed.
- **What is behind** keeps its distance from where the passes part: the element in front of the run
  (A), seen on the way back. It moves by `2 ΔzM - ΔA`. This is the user's file of evaluation#5: a detector
  arm on a fixed part of the bench. With no A, or a locked gap behind the return pass, or A gone:
  it keeps its gap to the last return element.
- **Refusals** are `ReturnPassRefusal` (ValueError). A drag does not refuse: it stops at the ends of
  the run, at the mirror, or where the way back has no more room.

## Every way the state can change
Methods are OM's; the tools, `Bench` and the window call these. F = on the first pass, S = as it stands.
"Element" may be a return element: it then means the part itself, as seen on the way back.

| Change | With a return pass |
|---|---|
| `move_element` (drag) | F, z mirrored; stops at the walls; S for what is behind |
| `move_to` (exact, key planes) | as a drag, but refused if it cannot be exact |
| `set_gap`, `set_gap_locked` | F, of the gap it is on the first pass; S from the last return element on |
| `set_source_gap`, `set_source_z`, `set_source_gap_locked` | S: the whole design moves, or only the SP |
| `flip_lens`, `set_window`, `set_cube` (side and ways as seen on the pass it is asked on), `set_lens_coating`, `set_lens_rotation`, `set_paraxial_lens`, `set_aperture_diameter`, `set_aperture_rectangle`, `set_obstruction` | F: the part, so both passes |
| `set_polarisation_plate` | F; the axis is the same number on both passes (x and y are the same directions) |
| `set_plate_tilt`, `set_mirror` (`turn_deg`, `offset_mm`) | F, sign as seen on the pass it is asked on |
| `set_mirror` on the return mirror | its size, `tilt_deg` (0 to 5) and `turn_deg` are free; incidence, curvature: refused, "delete the return mirror first" |
| `set_mirror_scan`, `set_lens_aberrations`, `set_objective` | F; refused for the mirror and in the run |
| `replace_lens` (swap a part), `replace_plossl_pair`, `make_plossl` | F; a lens put on a return element is turned as seen there |
| `insert_lens`, `insert_element(s)` (user parts, insert from file), `insert_scanner`, `insert_instrument`, `add_instrument` | F by where the front is: in the run = met twice; in front of it = once; on the way back = the same place in space on the first pass, the way round given; S behind. Refused if it would land behind the mirror or cannot be met twice |
| `add_*`, `append_element` | S: behind everything |
| `delete_element` | F: a part of the run goes from both passes, its last one ends the rule; the mirror takes the way back with it, and what was behind returns to its distance from the mirror |
| `make_assembly`, `split_assembly`, `flip_assembly` | F within the run (return indices mapped); across the mirror or the end of the run refused. Return elements are in no assembly: they follow |
| `rename_assembly`, `set_label`, `set_element_tolerances` | the part's; nothing moves |
| `set_tolerances`, `evaluate_errors` | compensator gaps mapped to the first pass |
| instruments: `set_instrument_inputs`, `detach_instrument`, `remove_instrument` | F in front of the run, S behind; never in it, nor its mirror |
| cage cubes | in front or behind only |
| scanners | in front or behind only; the scan's fields follow as ever |
| `set_gap_medium` | F: both passes; `gap behind the last return element` = the gap in front of the run |
| `set_tissue_phantom`, `clear_tissue_phantom` | S, then renewed: with no element in front of the run the source's medium is also the one the light comes back into |
| `optimise_gap` | reads only; its trials use the return-aware `set_gap`; a gap on the way back is reported as the first pass's; `apply_gap_optimisation` S with the rule kept |
| `find_better_lenses`, `apply_lens_swap` | refused: the light meets the lens twice (`lens_swap_request.swap_problem`) |
| `optimise_gaps`, `apply_optimised_gaps` | as `optimise_gap`: gaps on the way back become the first pass's, each once |
| `set_stop`, `set_stop_fill_fraction`, `fit_beams_to_lens` | the stop is on the first pass; a return element is refused as the stop; fitting beams to one fits them to the part |
| `set_back_aperture` | the one mark a return element has of its own |
| `put_back_on_focus`, `put_source_on_focus` | each plane or element through the rows above |
| `autofocus`, `set_image_z`, Lock focus, image surface, `set_detector` | IP only: behind the last element as ever (autofocus moves no cover glass here: `sample_gap_index` is None) |
| EP (`set_evaluation_plane`, `couple_evaluation_plane`, ...) | free, also on the way back; behind the run it moves with what is there, on the way back it keeps its place in space. A trace to an EP within the way back drops the rule in its copy (`c.evaluation_plane`) |
| fields, wavelengths, profile, light guide, colours, emitter, fields fill the stop | no element: unchanged |
| undo, redo | the whole OS, rule included; one step per edit |
| named designs, `keep_bench_in_design` | whole OS copies; compared by the mirror's index |
| `new_design`, examples, `load_zmx`, `reimport_original_zmx` | no return pass (ZMX has no word for it) |
| `load_project`, `state_from_dict` | the rule is read; a file whose elements break it opens with ordinary elements and a note |
| `send_light_back`, `release_return_pass` | make and end the rule |

**An instrument's own return pass** (#605, `owner(state)`): the instrument makes its elements and both passes, and only
its inputs change them. The guards in `c.model_guards` treat such a bench as one with no rule (`_has_free_return_pass`):
the instrument's guard refuses the rest, and `match_ways` gives a name or a coating to both passes. Detach leaves single
elements with an ordinary return pass. A second return pass is refused either way round.

A new OM method that can change elements must be guarded and added to `_HANDLERS` and here
(`test_every_guarded_method_knows_what_to_do_with_a_return_pass`).

## What may be met twice
Glass lenses, cylinders, windows and tilted plates, wave plates and polarisers, beam splitter cubes, ideal lenses, black boxes, flat folds, apertures,
obstructions, the stop (the way back has an ordinary aperture of its size), sealed parts (`c.sealed_parts`, bench.md: a bought
beam expander, a custom ETL), all of one or none: `first_index` inside one is refused and not offered.
Refused, with the reason: a scanner, a curved mirror, another mirror at incidence 0, a datasheet objective or a
lens with given aberrations (one way only), cage cubes, other live instruments, a curved or scanning return
mirror, a second return pass.

## Rules and pitfalls
- Code that changes `OS.elements` by itself, not through OM, must call `renew` after, or work on a copy
  with `return_passes = []`.
- Indices shift by the run's length behind the mirror: hold ids, not indices, across an edit.
- `move_element`, `move_to` and `flip_assembly` return the new order of the whole bench.
- Files: key `return_passes`, written only when there is one, so older RayCrafters open every other
  design and refuse this one as made by a later version.
- ZMX: ordinary surfaces, right rays, the rule left out with a note (`c.zmx_left_out`). Zemax would say
  it with pickups: not written.
- STEP (`c.step_export`): a part met twice is written once.
- 3D view, report scene and folded view (`c.scene`, `c.folded_drawing`): return elements are skipped, as
  they stand where the part is, but still counted as mirrors on the path.

## Tolerances
One set of errors per part (#588 step 3). `perturbed` works out the way back's from the part's
(`way_back`); an error given to a return element raises. Met from behind: decentres and the turn about
the axis the same, tilts negated, a wedge negated and on the face met first
(`Misalignment.wedge_is_in_front`). Thickness and gap errors move the mirror and so the way back
(`shift_behind_mm`). The gap behind the last return element has its own error. The return elements'
own tolerances are zero in a set. A gap of the way back is never a compensator of its own.
Check: 0.1 mm of decentre with the mirror at the focus moves the image < 0.02 um; on the first pass
alone 100 um.
The mirror that sends the light back has a tilt (x and y, as a lens's):
`ToleranceSet.return_mirror_tilt_deg`, 10', of the included kind `tilt_deg`; `set_element_tolerances` of the
mirror takes `tilt_deg` alone, to the same value. Written to a file only with a return pass or when not
the default. In a build it is a `MirrorMisalignment` (tolerancing.md, #613): `mirror_optiland.displace_mirror` reflects
at the tilted face, then mirrors through the plane square to the axis, so the light turns by twice the tilt
and what is behind stays put; it adds to the mirror's own `tilt_deg`. Checked against the same surfaces traced folded in space, and 2 t f with the
mirror at a focus.

## Window
`g.return_pass_actions`: `ReturnPassActions` (`MW.return_pass`): Edit menu (always enabled, a refusal
in a message box: macOS menu bars show no tooltips) and the mirror's right-click menu (greyed, the reason as tooltip).
The window has no command that releases a return pass (the operator, log 2026-12-25): undo, or delete the
mirror. So a refusal's remedy says `DELETE_MIRROR_FIRST`, true for scripts too.
`g.folded_tags`: in the folded view, the hatched back of every mirror, and tags "image" and "return mirror"
(tests: gui `test_folded_tags`).
`SendBackDialog` offers only what `how_far_back` allows, with a sketch (`ReturnPassSketch`: windows, wave plates
and polarisers flat; the light leaves a parting cube by `way_out_deg`, up or down for +y and -y, else marked "away from
you" / "towards you"). `g.return_pass_marks`:
the wash and caption of the way back in SV.
- A return element is dashed or paler; selecting it selects the part (`SV.set_selected_element`) and
  both glow; pointing at either darkens both. Its menu, flip, delete, copy, gap menu: the part's.
  Only the back aperture mark is its own.
- The return mirror's angle box (`mirror_settings._show_angle`) is its `tilt_deg`: 0 to 5, steps of 0.1.
- While placing (`side_view_placement`), the ghost is also drawn on the way back, tagged "met twice".

## Not done
- Changing how far back the light goes: undo, or delete the mirror and put in a new one (not
  `release_return_pass` and send again: the released lenses stay, so the light would meet them too).
- Two return passes, curved or scanning return mirrors.

## Log
`log/return_pass.md`
