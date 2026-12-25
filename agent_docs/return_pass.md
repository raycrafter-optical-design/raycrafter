# return_pass: light sent back through the same lenses (#588)

## Scope
`c.return_pass` `c.return_pass_edits`. (The guard that calls them, `c.model_guards`, is bench.md's;
`ct.return_pass_tools` and `raycrafter.return_pass_methods` are scripting.md's.)
Tests: unit `test_return_pass` (each case on purpose) `test_return_pass_random_edits` (the property
test) `test_return_pass_optics` (Zemax, and the signs) `test_return_pass_files`; benches and the random
editor in `tests/return_pass_benches.py`.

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

The rule (z along the light, mirror at zm): met again with its front at `2 zm - back_z`; a lens is
turned round (`flipped`; not an ideal one), a plate's tilts negated, a fold's `turn_deg` + 180 and
`offset_mm` negated (x and y are the same directions in space on both passes). A gap on the way
back has the medium and lock of the first pass's. The gap behind the last return element: own
width and lock, medium of the gap in front of the run.

## How an edit runs
`c.model_guards` hands every edit of a design with a return pass to `return_pass_edits.edit`; any
other design never comes here (a test checks). `edit` copies the bench, runs, and puts it back if anything raises.
- **In front** (`_Edit.in_front`): the return elements are lifted out, what is behind is set 1e6 mm away,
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
| `flip_lens`, `set_window`, `set_lens_coating`, `set_lens_rotation`, `set_paraxial_lens`, `set_aperture_diameter`, `set_aperture_rectangle`, `set_obstruction` | F: the part, so both passes |
| `set_plate_tilt`, `set_mirror` (`turn_deg`, `offset_mm`) | F, sign as seen on the pass it is asked on |
| `set_mirror` on the return mirror | its size is free; incidence, curvature: refused, "release first" |
| `set_mirror_scan`, `set_lens_aberrations`, `set_objective` | F; refused for the mirror and in the run |
| `replace_lens` (swap a part), `replace_plossl_pair`, `make_plossl` | F; a lens put on a return element is turned as seen there |
| `insert_lens`, `insert_element(s)` (user parts, insert from file), `insert_scanner`, `insert_instrument`, `add_instrument` | F by where the front is: in the run = met twice; in front of it = once; on the way back = the same place in space on the first pass, the way round given; S behind. Refused if it would land behind the mirror or cannot be met twice |
| `add_*`, `append_element` | S: behind everything |
| `delete_element` | F: a part of the run goes from both passes, its last one ends the rule; the mirror takes the way back with it, and what was behind returns to its distance from the mirror |
| `make_assembly`, `split_assembly`, `flip_assembly` | F within the run (return indices mapped); across the mirror or the end of the run refused. Return elements are in no assembly: they follow |
| `rename_assembly`, `set_label`, `set_element_tolerances` | the part's; nothing moves |
| `set_tolerances` | compensator gaps mapped to the first pass |
| instruments: `set_instrument_inputs`, `detach_instrument`, `remove_instrument` | F in front of the run, S behind; never in it, nor its mirror |
| cage cubes | in front or behind only |
| scanners | in front or behind only; the scan's fields follow as ever |
| `set_gap_medium` | F: both passes; `gap behind the last return element` = the gap in front of the run |
| `set_tissue_phantom`, `clear_tissue_phantom` | S, then renewed: with no element in front of the run the source's medium is also the one the light comes back into |
| `optimise_gap` | reads only; its trials use the return-aware `set_gap`; a gap on the way back is reported as the first pass's; `apply_gap_optimisation` S with the rule kept |
| `set_stop`, `set_stop_fill_fraction`, `fit_beams_to_lens` | the stop is on the first pass; a return element is refused as the stop; fitting beams to one fits them to the part |
| `set_back_aperture` | the one mark a return element has of its own |
| `put_back_on_focus`, `put_source_on_focus` | each plane or element through the rows above |
| `autofocus`, `set_image_z`, Lock focus, image surface, `set_detector` | IP only: behind the last element as ever |
| EP (`set_evaluation_plane`, `couple_evaluation_plane`, ...) | free, also on the way back; behind the run it moves with what is there, on the way back it keeps its place in space. A trace to an EP within the way back drops the rule in its copy (`c.evaluation_plane`) |
| fields, wavelengths, profile, light guide, colours, emitter, fields fill the stop | no element: unchanged |
| undo, redo | the whole OS, rule included; one step per edit |
| named designs, `keep_bench_in_design` | whole OS copies; compared by the mirror's index |
| `new_design`, examples, `load_zmx`, `reimport_original_zmx` | no return pass (ZMX has no word for it) |
| `load_project`, `state_from_dict` | the rule is read; a file whose elements break it opens with ordinary elements and a note |
| `send_light_back`, `release_return_pass` | make and end the rule |

A new OM method that can change elements must be guarded and added to `_HANDLERS` and here
(`test_every_guarded_method_knows_what_to_do_with_a_return_pass`).

## What may be met twice
Glass lenses, cylinders, windows and tilted plates, ideal lenses, black boxes, flat folds, apertures,
obstructions, the stop (the way back has an ordinary aperture of its size).
Refused, with the reason: a scanner, a curved mirror, another mirror at incidence 0, a datasheet objective or a
lens with given aberrations (one way only), cage cubes, live instruments, a curved or scanning return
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
- Tolerancing refuses such a design (`c.tolerancing`): a lens met twice has one error, not two.

## Not done
- Window (#588 step 2): return elements are drawn and picked as ordinary ones.
- Tolerancing both passes with one error (step 3). For a lens, both passes: decentre the same in x and y,
  tilts of opposite sign (`mirrored` does it for plates).
- Two return passes, curved or scanning return mirrors, polarisation (a PBS is only a fold or a window).

## Log
`log/return_pass.md`
