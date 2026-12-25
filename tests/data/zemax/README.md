# Files saved by Zemax

RayCrafter exports opened in Ansys Zemax OpticStudio 2024 R1.03 on 2026-12-01 and saved again,
unchanged. Never edit them. The automatic semi-diameter Zemax stored for the image surface (the
last `DIAM`) is the largest ray height it calculated there.

| File | Design |
|---|---|
| `achromat.zmx` | AC254-100-A (it has SF5), a 5 mm beam at 632.8 nm, in focus |
| `keplerian_telescope.zmx` | the "Keplerian telescope" example (BK7, SF2, an ideal eye) |
| `scan_relay.zmx` | the "4f scan system" example, the stop at the scanner |

`excitation_chamber.zmx` is not a RayCrafter export: it is a Zemax file from the `evaluation`
repo (`designs/from_zemax/paraxial_excitation_chamber`), an ideal lens and a 30 mm block of model
glass (n 1.56) up to the image, a light-sheet chamber. The numbers of Zemax's analysis of it
are in `test_zmx_media.py`.

`twinkle_scan_lens.zmx` is not a RayCrafter export either: the TWINKLE scan lens from the
`evaluation` repo (`designs/from_zemax/twinkle_scan_lens/just_scanlens.ZMX`), a galvo in
collimated light on a 45 degree fold, 18 configurations from -8 to 8 degrees. Zemax's numbers
for it (from that design's `Zemax_reference_output`) are in `test_zmx_galvo.py`.

`twinkle_excitation.zmx` is the TWINKLE excitation path from the `evaluation` repo
(`designs/from_zemax/twinkle_excitation/excitation_twinkle.ZMX`, UTF-16): a 2 mm aperture, a galvo
(22 configurations, -10 to 10 degrees), a stop on a fold, a dichroic tilted by SCBD and an ideal
objective. Zemax's numbers for it (that design's `Zemax_reference_output/as_authored`) are in
`test_zmx_twinkle_excitation.py`.

Not a file: the three afocal grid distortion values in `test_zemax_values.py` were read from
the text of Zemax's Grid Distortion for the same system with "Afocal Image Space" ticked.

`US05917663-2_patent_lens.zmx` is a patent lens from the `lens_vault` (UTF-16, as saved; nine
elements, F/2.9, a stop in air, image heights to 21 mm), with Zemax's real ray aiming on. It is
not a Zemax output: the reference for it is Optiland's own real ray aiming on the file, in
`test_zmx_import.py` (#204).

`US08964096-2_patent_lens.zmx` is another one from the `lens_vault` (UTF-16, as saved; six elements,
F/1.5, a stop in air, fields 0, 16 and 23 degrees), with Zemax's ray aiming off and vignetting factors
(VDY, VCX, VCY). Not a Zemax output: the reference is Optiland's own read of the file, with its
paraxial aiming (what Zemax does with aiming off), in `test_zmx_import.py` (#204).

`twinkle_collection.zmx` is the TWINKLE collection optics from the `evaluation` repo
(`designs/from_zemax/twinkle_collection/collection_optics.ZMX`, UTF-16, as saved): a fold mirror,
two achromats, a dichroic, an 11 mm filter, an aspheric condenser and a 2.5 mm detector, fields to
12 degrees. Which rays Zemax stops and where its ray fans end (that design's
`Zemax_reference_output/own_fields`) are in `test_ray_fan_zemax_window.py` (#258).

`olympus_20x_water_us6501603_gauss_stop.zmx` is a 20x water-immersion objective (US 6,501,603; nine
lenses, object in water 2.05 mm away, a floating 10.43 mm stop in the rear group's air gap, real ray
aiming), written for `2p_tissue_phantom`. Its marginal ray has NA 0.941 (a real ray reaching the
stop's edge: Optiland's iterative aiming and a bisection on the launch angle agree); it tests the
object NA read in `test_zmx_import_object.py` (#311).

`thorlabs_MPD129-G01.zmx` and `thorlabs_MPD269-G01.zmx` are Thorlabs' own Zemax files of two 90
degree off-axis parabolic mirrors (public downloads from thorlabs.com), as in the `evaluation`
repo (`designs/from_zemax/thorlabs_oap_MPD129-G01/MPD129-G01-Zemax-ZMX.zmx` and the MPD269-G01
one, UTF-16, as saved): the parent paraboloid decentred by `SCBD`, its aperture by `OBDC`, then a
-90 degree coordinate break. Zemax's 1-degree RMS spot radii (evaluation#196, same rays: 144.804
and 287.605 um) are in `test_zmx_off_axis_mirror.py` (#376).

`floating_stop_diam5_clap12p7.zmx` and `floating_stop_diam12p7_clap5.zmx` are the two probes of the
same names in the `evaluation` repo (`designs/from_zemax/`; #557): RayCrafter's Save ZMX of an
LB1676-A whose curved front is the stop ("float by stop size", real ray aiming, object points 0 and
5 mm high 150 mm in front), its stop then edited by hand to DIAM 5 under CLAP 12.7, and DIAM 12.7 over
CLAP 5. Not Zemax outputs: Zemax's numbers for them (OpticStudio 24.1.3, each design's
`Zemax_reference_output/own_fields`; Zemax fills the semi-diameter) are in `test_zmx_import_object.py`.

`US02158507-1_object_300mm_real_aiming.zmx` and `US02158507-1_object_300mm_aiming_off.zmx` are the
`system.zmx` Zemax wrote for US02158507-1 with its object at 300 mm, real ray aiming and aiming off
(`evaluation`, `designs/from_zemax/US02158507-1/Zemax_reference_output/finite_object`, run of
2026-12-24). The rim rays on the stop and at the image that Zemax traced are in
`test_zmx_front_stop_aiming.py` (#572).

`front_stop_curved_object_na.zmx` is the evaluation probe of the same name (`designs/from_zemax/`): a
singlet whose curved front is the stop, an object-space NA of 0.3, the object 40 mm away, real ray
aiming. It was written by a script there, not by Zemax. Zemax's numbers for it (that design's
`Zemax_reference_output/own_fields`, run of 2026-12-25) are in `test_zmx_front_stop_aiming.py` (#572).

`double_pass_relay_1300nm.zmx` is a user's double-pass relay at 1.3 um from the `evaluation` repo
(`designs/from_zemax/double_pass_relay_1300nm/back prop start.zmx`, evaluation#5, as saved): a
mirror sends the light back through two achromats, in two configurations. In
`double_pass_relay_1300nm_rays.csv` is where Zemax's 331 rays of each meet the image (mm): five
columns of that design's `Zemax_reference_output/own_fields_configurations/rays_at_image.csv`,
unrounded. Both are read in `test_return_pass_optics.py` (#588).
