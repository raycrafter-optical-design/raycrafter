# Changelog

Each release also has a release message on
[GitHub](https://github.com/raycrafter-optical-design/raycrafter/releases).


## Unreleased

**New**

- **Beam splitter cubes**: choose *Add beam splitter cube* from the Mirror button's menu (the corner or a right-click), and give the size, the glass, the side the light leaves by, and whether the diagonal turns the light going in and the light coming back. Put one in front of a relay and a flat mirror and send the light back: it goes straight through to the mirror and leaves by the cube's side, where further lenses and the detector stand, clear of the beam going in. *Fold*, the 3D view and STEP files show it as it stands. A warning names lenses of its two arms that would stand in one another. The diagonal shares the light as you say: half and half, another split, or polarising (Tp and Rs, or the maker's extinction ratios). Its tolerances are those of the gap behind it, and a cube that turns the light cannot be saved as ZMX yet. RayCrafter 0.1.8 cannot open a design with a cube. Scripts and agents: `add_beam_splitter_cube`, `set_beam_splitter_cube` ([#592](https://github.com/raycrafter-optical-design/raycrafter/issues/592)).
- **Polarisation along the central ray**: say how the light starts (unpolarised as before, linear at an angle, or circular), add half-wave and quarter-wave plates and linear polarisers with their axis (in the menu at the corner of the Window button), and press *Polarisation* in the footer to see the state of the light behind each part and how much of it leaves each way at a cube, for each wavelength. With a polarising cube, a quarter-wave plate and a mirror, turn the plate and watch the light move between the detector's side and the way back to the source. The share is counted in the light delivered, beside the glass and coating losses; spots, wavefront and MTF see only the parts' glass. Wave plates are taken as zero-order (retardance as design wavelength / wavelength). The phase that a mirror, cube or polariser adds between two directions of polarisation is rarely known: where it matters, a share is shown with the range it can be in, e.g. "24.9% (21.7 to 28.2%)", and a warning. Scripts and agents: `set_source_polarisation`, `add_polarisation_plate`, `set_polarisation_plate`, `get_polarisation` (`Bench.polarisation`). RayCrafter 0.1.8 cannot open a design with one of these ([#592](https://github.com/raycrafter-optical-design/raycrafter/issues/592)).
- **Set several gaps at once**, from scripts and for agents (no window yet): say what the design is to do (expand a beam, relay an image, focus to a spot or collimate a source), which gaps may change and, if you like, the magnification and the longest total length. RayCrafter finds the gaps with the smallest spot, or the best collimated light, over all the fields. It loses no light at a rim that got through before, puts no focus inside glass and is never worse than what you had. Where a target cannot be met you get the design nearest to it (the best light among those about as near), and it says how near. It also says when different starting points end at different designs. The gaps are not set if the design has changed since the search began. `Bench.optimise_gaps`; for agents `start_gap_search` and `apply_optimised_gaps` ([#593](https://github.com/raycrafter-optical-design/raycrafter/issues/593)).
- **The bench from above (x/z)** is now shown for every design: with fold mirrors, scanners, obstructions, cage cubes and tilted plates too. A galvo pair shows one axis' scan in each view. *Fold* works there for a bench that folds to the side ([#576](https://github.com/raycrafter-optical-design/raycrafter/issues/576)).
- **A warning when light falls outside a lens's stated clear aperture** ([#145](https://github.com/raycrafter-optical-design/raycrafter/issues/145)). Thorlabs guarantees a lens over about 90 % of its diameter, but light passes through all of the glass, as in its lens files, and RayCrafter traces it. Where 1 % or more of a field's light is outside and reaches the image, the status bar, the vignetting plot's notes, the report and the summary for scripts and agents name the lens and the share, as a mount may block that light. No result changes.
- **Edmund lenses are drawn, labelled, spaced and exported to CAD at their outside diameter**, not the smaller clear one, once placed anew; so are Thorlabs' molded aspheres and mounted cylinders. Light stops where it did. **0.1.7 cannot open a design with such a lens newly placed**; it can with other Thorlabs lenses. 0.1.8 can open both. ZMX files hold the outside size as a fixed mechanical semi-diameter, which stops no light ([#145](https://github.com/raycrafter-optical-design/raycrafter/issues/145)).
- **`search_lenses(min_diameter_mm=)`** goes by the outside diameter, so 25.4 finds Edmund's Ø1" lenses too; each result gives both sizes ([#145](https://github.com/raycrafter-optical-design/raycrafter/issues/145)).

**Results that change**

- **The MTF far from focus**, or with large aberrations, is now the diffraction MTF where it fell back to the geometric one, unless the wavefront is too steep for that too: on 22 test fields the curves are within 0.004 of the exact ones, where they were up to 0.05 out. Nearer focus the values were right, but the drawn curve joined too few of them and could be 0.25 out in between (0.5 with a large central obstruction, 0.9 across the line focus of a cylindrical lens, 0.1 where the curve of a narrow slit ends); points are now added where the curve needs them, so the default frequencies of `mtf` / `get_mtf` may be unevenly spaced ([#440](https://github.com/raycrafter-optical-design/raycrafter/issues/440)).

**Fixes**

- **Optimising a gap with a tilted plate on the bench** traced the plate too thick (at 45°, by 41 %), so the gap found was a little off ([#593](https://github.com/raycrafter-optical-design/raycrafter/issues/593)).
- **In x/z** the beam diameter that a filled stop sets was shown as 0 mm, and the line of an image curved in y only was thin, though the image is flat there.
- **`get_mtf` and `get_polychromatic_mtf`** gave agents their frequencies to 0.01 cycles/mm, too coarse for a large spot, and 0 for lower ones; now to 0.0001. The 25 and 11 points they give by default are now those that follow the curve best (evenly picked, straight lines between them were up to 0.09 and 0.27 off) ([#440](https://github.com/raycrafter-optical-design/raycrafter/issues/440)).


## [0.1.8](https://github.com/raycrafter-optical-design/raycrafter/releases/tag/v0.1.8) (2026-12-26)

**New**

- **Send the light back through the same lenses**: right-click a flat mirror at angle 0°, or use *Edit > Send the light back*, and choose how many of the parts in front of it the light meets again. The way back is drawn behind the mirror, shaded, and stays the mirror image of the way there: change a part on either side and both follow. Deleting the mirror takes the way back with it. The tolerance analysis gives a lens met twice one set of errors, so a relay lens off centre is judged as it is on the bench, and includes a tilt of the mirror itself (±10′ unless you change it). Tilt that mirror by up to 5° with its *angle* box, or `set_mirror(tilt_deg=...)`, to part the light coming back from the light going in: it leaves by twice the tilt while the lenses stay where they are, in every analysis, view and file, Zemax's included. Scripts and agents: `send_light_back`, `release_return_pass` ([#588](https://github.com/raycrafter-optical-design/raycrafter/issues/588)).
- **The datasheet objective** has its own button (O), under the paraxial lens, and a wide drawer with all its settings beside a diagram that redraws as you type. Select an objective on the bench to change it there ([#587](https://github.com/raycrafter-optical-design/raycrafter/issues/587)).
- **Thorlabs' discontinued Ø2" achromats** (AC508-200 to -500, A, B and C coatings) are in the catalogue, marked *Discontinued* (also in `search_lenses`); ZMX import names them, and lenses still sold are offered first. AC508-400-B and -C are listed at 397.0 and 402.7 mm, as on Thorlabs' drawings.
- **Black-box lenses work at wider angles**: the SL50-2P2 to 16.5° (was 13.8°), so the corners of a ±10° square scan are traced, the Cousa to 8.5° (7°), TL200-2P2 to 5° (3.8°), LSM04-BB to 16° (12.7°) and LSM54-850 to 21° (17.4°). The SL50-2P2 also takes beams to 12 mm wide (10 mm), and the TL200-2P2 to 32 mm (26 mm) ([#575](https://github.com/raycrafter-optical-design/raycrafter/issues/575)).
- **Rectangular apertures and windows** ([#23](https://github.com/raycrafter-optical-design/raycrafter/issues/23)): choose the shape in the bar, or give `width_mm` and `height_mm` in a script. A rectangular aperture cannot be the aperture stop.
- **A geometric MTF** ([#551](https://github.com/raycrafter-optical-design/raycrafter/issues/551)), from where the rays land: choose *Geometric* in the MTF panel. It is shown by itself where the aberrations are too large for the diffraction MTF.
- **Collimating aspheres come with their laser diode's window**, locked to them as one assembly; 345 lenses had the window fused into the glass. 24 more Edmund aspheres (68105-68156) are offered ([#144](https://github.com/raycrafter-optical-design/raycrafter/issues/144)).
- **Eleven glasses** whose data list a wavelength twice or out of order made every analysis of a lens fail: Ohara L-BAL35P and L-LAH85, Hikari NICF-A, -U, -V and NIFS-A, -S, -U, -V, LZOS CTK8 and OF1. They can be used now.
- **Optiland JSON files** with a rectangular aperture can be inserted; only round ones were read before ([#479](https://github.com/raycrafter-optical-design/raycrafter/issues/479)).

**Results that change**

- **The MTF, PSF and Strehl ratio** of an aberrated beam with a small or nearby exit pupil are more accurate: a test design's MTF moved by 0.008, to within 0.0004 of the exact one ([#580](https://github.com/raycrafter-optical-design/raycrafter/issues/580)).
- **Far from focus** the diffraction MTF's frequencies follow the exit pupil's distance to the image: an f/50 test was 0.037 out, now 0.0005 ([#558](https://github.com/raycrafter-optical-design/raycrafter/issues/558)).
- **An object behind a coverslip or window** could have a wrong PSF, Strehl ratio, encircled energy and, out of focus, MTF, as the exit pupil then lies close to the image: a Strehl ratio of 0.26 read 0.01 a millimetre from focus. The MTF of a slow beam (about 1 mm wide on an f = 100 mm lens) was up to 0.1 off out of focus ([#558](https://github.com/raycrafter-optical-design/raycrafter/issues/558)).
- **Where a straight edge cuts the beam**, as behind a rectangular aperture, the Strehl ratio was too low (0.27 for 0.31 against field angle and in tolerancing, in a test out of focus), the PSF 1 % too narrow and the light through 2 % too high ([#591](https://github.com/raycrafter-optical-design/raycrafter/issues/591)).
- **The MTF of a cut pupil** is more accurate. It now ends at the rim that cuts it (0.004 on a test design, [#579](https://github.com/raycrafter-optical-design/raycrafter/issues/579)). A straight edge was up to 0.0045 out, now 0.0005; other pupils move by less than 0.001 from this.
- **On a curved image** the MTF, PSF, Airy radius and encircled energy are worked out on the surface's tangent plane ([#570](https://github.com/raycrafter-optical-design/raycrafter/issues/570), [#574](https://github.com/raycrafter-optical-design/raycrafter/issues/574)). Two test lenses' tangential MTFs were up to 0.01 from Zemax's, now 0.004 at most.
- **The encircled-energy limit** is a perfect lens's own curve, vignetting included ([#577](https://github.com/raycrafter-optical-design/raycrafter/issues/577)). Off axis it is lower, by 0.03 at 17° and 0.10 at 30° on a test lens; the other curves move by up to 0.004.
- **Strehl ratio against field**, and in the tolerance analysis, is more accurate: a test telescope's went from 0.204 to 0.208 ([#571](https://github.com/raycrafter-optical-design/raycrafter/issues/571)). Where a rim cuts the beam it was up to 0.008 off, now 0.0003: an Olympus objective's went from 0.389 to 0.381 ([evaluation #275](https://github.com/raycrafter-optical-design/evaluation/issues/275)). With spider vanes it was up to 0.03 off, now about 0.0006 (in the tolerance analysis, 0.004). Where the aberrations are too large to work it out, it is given as "≈ 0 (< 0.01)" if the rays show that ([#551](https://github.com/raycrafter-optical-design/raycrafter/issues/551)).
- **Spots** of a cut beam give the same Airy radius as the PSF; they were up to 7 % apart ([#546](https://github.com/raycrafter-optical-design/raycrafter/issues/546)). An RMS spot where a rim cuts only a sliver of the beam was up to 0.36 % low ([#568](https://github.com/raycrafter-optical-design/raycrafter/issues/568)).
- **Seidel coefficients** are right for a converging or diverging beam that starts in front of the first lens (S1 was 2.5 times too large in one case, [#539](https://github.com/raycrafter-optical-design/raycrafter/issues/539)), and follow the stop fill fraction (4.7 times in another, [#573](https://github.com/raycrafter-optical-design/raycrafter/issues/573)).
- **Image simulation and star pictures** no longer clip the corners of scanned and similar designs: a test chessboard's corner was 0.03 as bright as its centre, now 0.98; Zemax gives 0.99 ([#582](https://github.com/raycrafter-optical-design/raycrafter/issues/582)).
- **Where a rectangle cuts the beam**, the f-number is that of the circle of equal area, not of the height alone, and image simulation and the star pictures blur to a rectangle, not a circle ([#23](https://github.com/raycrafter-optical-design/raycrafter/issues/23)).
- **A tolerance analysis of a new design comes out worse than in 0.1.7** ([#259](https://github.com/raycrafter-optical-design/raycrafter/issues/259)), because the default is now how most people hold catalogue lenses, in Thorlabs' SM lens tubes: ±0.15 mm decentre, ±10′ tilt and ±0.10 mm gap. It was a machined bore, ±0.05 mm, ±3′ and ±0.05 mm; for that, choose *Custom machined bores and holders*. A design saved by 0.1.7 keeps its numbers, and so shows that second mount: choose *Thorlabs parts* if your lenses are in tubes.
- **Tolerances** now follow each vendor's figures by kind of lens ([#162](https://github.com/raycrafter-optical-design/raycrafter/issues/162), [#259](https://github.com/raycrafter-optical-design/raycrafter/issues/259)). Edmund achromats have ±2 % on focal length, not ±1 %. Edmund's 1′ centring is how far the light is turned, so its lenses' glass has a wedge of about 1.5′ to 1.9′, not 3′. Saved designs with Edmund lenses give other results. Thorlabs' Ø2-3 mm plano-convex lenses get ±0.03 mm on thickness and 5′ centring.
- **93 Edmund aspheres** have their coatings' range and reflectance: each surface now loses 1.5 %, where they were traced uncoated ([#162](https://github.com/raycrafter-optical-design/raycrafter/issues/162)).
- **Tolerances** for a design with a tilted plate, an off-axis mirror or an off-centre obstruction give x and y limits of their own ([#23](https://github.com/raycrafter-optical-design/raycrafter/issues/23)).
- **The first scanner on a bench** makes the beams Gaussian, as a laser is; designs already saved keep theirs.
- **Image simulation** is refused where a tilted plate in converging light moves the image to one side: it showed the middle of the picture as a ring.

**ZMX files**

- **Import ZMX**, real ray aiming onto a curved front stop: with an entrance pupil, f-number or object-space NA, each field now fills the surface itself ([#572](https://github.com/raycrafter-optical-design/raycrafter/issues/572)). Rim rays were up to 0.4 mm off on an NA 0.3 test lens.
- **Import ZMX** fills a "float by stop size" stop to the file's semi-diameter, as Zemax does, not to its clear aperture or the lens rim ([#557](https://github.com/raycrafter-optical-design/raycrafter/issues/557)). Import such files again.
- **Save ZMX on Windows** wrote a blank line after every line, and left a second stop in some files ([#584](https://github.com/raycrafter-optical-design/raycrafter/issues/584)). Export such files again.
- **Import ZMX**: a surface whose material Zemax picks up from a surface in air was read as glass of index 1.5, with no note, or the file was refused ([#585](https://github.com/raycrafter-optical-design/raycrafter/issues/585)). Import such files again.
- **Import ZMX**: a configuration other than the saved one now updates picked-up curvatures, conics, glasses and semi-diameters too ([#585](https://github.com/raycrafter-optical-design/raycrafter/issues/585)). A lens passed twice could be bent the wrong way on the way back. Import such files again.
- **Import ZMX** keeps an aperture in front of where the beams start, which clips their rays as in Zemax ([#552](https://github.com/raycrafter-optical-design/raycrafter/issues/552)).
- **A source plane on a face where the medium ends**, such as a cage cube's, comes back in that medium, not air: a 2° beam in water imaged at 3.46 mm, not 4.62 mm ([#549](https://github.com/raycrafter-optical-design/raycrafter/issues/549), [#552](https://github.com/raycrafter-optical-design/raycrafter/issues/552)). Export or import again.
- **A design saved as ZMX comes back as it was** in more cases: a source in water or glass, filled stops, object points and apertures in front of the source plane ([#545](https://github.com/raycrafter-optical-design/raycrafter/issues/545), [#547](https://github.com/raycrafter-optical-design/raycrafter/issues/547), [#548](https://github.com/raycrafter-optical-design/raycrafter/issues/548), [#550](https://github.com/raycrafter-optical-design/raycrafter/issues/550), [#553](https://github.com/raycrafter-optical-design/raycrafter/issues/553), [#554](https://github.com/raycrafter-optical-design/raycrafter/issues/554), [#555](https://github.com/raycrafter-optical-design/raycrafter/issues/555), [#556](https://github.com/raycrafter-optical-design/raycrafter/issues/556), [#561](https://github.com/raycrafter-optical-design/raycrafter/issues/561)). Rays were up to 2.9 mm off. Export and import such files again.
- **A scanned Gaussian beam** came back from a ZMX file 1.5 times too wide. Import such files again.
- **ZMX files with several configurations** (a zoom lens's positions, say): choose which one to import; scripts and agents pass `configuration` to `load_zmx` ([#524](https://github.com/raycrafter-optical-design/raycrafter/issues/524)).
- **Rectangular apertures** are kept in ZMX files both ways; a rectangle in air was read as the circle inside it ([#23](https://github.com/raycrafter-optical-design/raycrafter/issues/23)). Save ZMX wrote an off-axis object point's x as y when one was on the bench.
- **Import ZMX** refuses a file whose lengths are in inches, cm or metres, which was read as mm with no note, and says so where it does not follow a file's paraxial working f-number or telecentric object space.
- **Import ZMX**: water or another medium that ends at a flat face of its own ended only at the next lens, with no note; a curved face of this kind was ignored and is now refused. A Gaussian beam wider than the stop was narrowed to it. Import such files again.

**Window and agents**

- **Zoom into the bench** with a pinch, or Cmd/Ctrl and scroll; scroll or drag empty space to pan; *Fit* or Cmd/Ctrl+0 shows it all. Gap labels stay in view, and Tab moves to the next gap box ([#303](https://github.com/raycrafter-optical-design/raycrafter/issues/303)).
- **The tool palette and its drawers** have a new look, floating over the window's left edge. An element being placed casts a soft shadow on the bench until it is put down.
- **Black-box lenses** show which way round they go, with a small ray trace under the name. The TL200-2P2 tube lens is placed image side to the light, also by `add_lens`, and it and the FTH100-1064 have their real housings.
- **"Switch to RayCrafter"** on a lesson's page brings RayCrafter to the front on Windows; it stayed behind the browser ([#113](https://github.com/raycrafter-optical-design/raycrafter/issues/113)).
- **A scanner in front of a curved mirror** is no longer called "off F" of a lens behind that mirror, as in the *Parabolic scan engine* example.
- **Black-box lenses in the list** are all shown; those the beams' wavelengths cannot use are faded. One used beyond its fitted range says which limit and by how much ([#575](https://github.com/raycrafter-optical-design/raycrafter/issues/575)).
- **Dragging** is several times faster on a bench that scans many beams: only the selected field's clipped spot is measured until you let go.
- **Smaller changes:** scan beams take the side view's colours, the plane captions are faint until pointed at, and *File > New from Example* is gone (use *Help > Examples*). *Re-import Original ZMX* asks before dropping coatings and other edits ([#544](https://github.com/raycrafter-optical-design/raycrafter/issues/544)).
- **Scripts and agents, MTF and Strehl** ([#551](https://github.com/raycrafter-optical-design/raycrafter/issues/551), [#578](https://github.com/raycrafter-optical-design/raycrafter/issues/578)): `mtf` / `get_mtf` give a geometric MTF (`geometric` true) where they gave only a reason, and take a list of frequencies. A Strehl ratio "about 0" is 0, not NaN, with `strehl_bound`.
- **Scripts and agents, elements:** `add_lens` / `insert_lens` of a collimating asphere add two elements, and `new_element_index` is the lens's ([#144](https://github.com/raycrafter-optical-design/raycrafter/issues/144)). A rectangular aperture's `diameter_mm` is null. 93 Edmund coating names changed, e.g. "UV coating" is "BBAR (250-425 nm)".
- **Kind of mount in a tolerance analysis** ([#259](https://github.com/raycrafter-optical-design/raycrafter/issues/259)): a drop-down sets decentre, tilt and gap together, and says which numbers are stated, derived or judged; you can still change each. Scripts and agents pass `mount`, `"thorlabs_parts"` or `"custom_machined"`.
- **Scripts and agents, other results:** `get_tolerances` lists vendors by kind of lens; `singlet_centre_thickness_mm` and `doublet_centre_thickness_mm` are gone ([#259](https://github.com/raycrafter-optical-design/raycrafter/issues/259)). Collimated output with no focus has no Airy radius in the summary ([#562](https://github.com/raycrafter-optical-design/raycrafter/issues/562)). `reimport_original_zmx` now refuses to drop coatings or labels without `discard_changes` ([#544](https://github.com/raycrafter-optical-design/raycrafter/issues/544)).
- **Agents (MCP)**: importing a ZMX or Optiland file with a glass that has no absorption data, such as CaF2, printed a warning into the channel agents use ([evaluation#14](https://github.com/raycrafter-optical-design/evaluation/issues/14)).


## [0.1.7](https://github.com/raycrafter-optical-design/raycrafter/releases/tag/v0.1.7) (2026-12-23)

- **Optiland 0.7.1** is the version RayCrafter installs and is tested with. Designs with cylindrical lenses or obstructions are saved to ZMX with it ([#543](https://github.com/raycrafter-optical-design/raycrafter/issues/543)).
- **Behind a tilted plate** the exit pupil is where Zemax has it ([#542](https://github.com/raycrafter-optical-design/raycrafter/issues/542)). The wavefront, Strehl ratio and Zernike terms change where the plate has a different medium on each side, and away from focus for a plate in air. A plate in front of the lens could make a design well out of focus look diffraction-limited. The teaching overlays draw the exit pupil at the right distance too.


## [0.1.6](https://github.com/raycrafter-optical-design/raycrafter/releases/tag/v0.1.6) (2026-12-23)

**New**

- **Coatings** for lenses the catalogue does not know, such as imported ones: single-layer MgF2, a vendor's or a fixed reflectance, at normal incidence ([#316](https://github.com/raycrafter-optical-design/raycrafter/issues/316)).
- **471 Edmund mirrors** ([#534](https://github.com/raycrafter-optical-design/raycrafter/issues/534)): concave spherical, parabolic and convex ones under *Mirrors*, and 132 more 90° off-axis parabolas.
- **More lenses**: Thorlabs' TL200-2P2 tube lens and FTH100-1064 F-theta scan lens as black boxes, 26 acylindrical lenses, and 99 designs under "Other", which all have short names now ([#359](https://github.com/raycrafter-optical-design/raycrafter/issues/359)).
- **Conic and aspheric image surfaces** ([#195](https://github.com/raycrafter-optical-design/raycrafter/issues/195)), used by every analysis and kept in ZMX files. Set one in the bar (*Conic*) or with `set_image_radius`.
- Any catalogue glass can fill a gap ([#200](https://github.com/raycrafter-optical-design/raycrafter/issues/200)). Six glasses take Zemax's data, and newer Ohara, CDGM and Sumita glasses are in ([#221](https://github.com/raycrafter-optical-design/raycrafter/issues/221)).

**Results that change**

- Collimated output: the wavefront is compared with a plane wave at the exit pupil, as in Zemax ([#509](https://github.com/raycrafter-optical-design/raycrafter/issues/509)). The RMS wavefront, Strehl ratio and Zernike terms of an aberrated beam move by a few per cent.
- Seidel coefficients are for the beams as launched, not always for a stop at the first lens ([#503](https://github.com/raycrafter-optical-design/raycrafter/issues/503)). Coma, astigmatism, distortion and lateral colour can change, and match Zemax.
- Scanning mirrors: the relative illumination and teaching overlays are those of the laser beam as you set it ([#502](https://github.com/raycrafter-optical-design/raycrafter/issues/502)), an overfilled scanner is lit to its corners ([#507](https://github.com/raycrafter-optical-design/raycrafter/issues/507), [#532](https://github.com/raycrafter-optical-design/raycrafter/issues/532)), and the wavefront no longer depends on how far away a collimated source is.
- The RMS wavefront no longer drops by about 1% as soon as a rim cuts a sliver of the pupil, in tolerancing too ([#298](https://github.com/raycrafter-optical-design/raycrafter/issues/298), [#530](https://github.com/raycrafter-optical-design/raycrafter/issues/530)).
- The equivalent Airy radius of a Gaussian beam uses the light that gets through the stop ([#506](https://github.com/raycrafter-optical-design/raycrafter/issues/506)).
- Datasheet objectives: the magnification is right in every medium, and the back aperture is the stop when none is chosen ([#361](https://github.com/raycrafter-optical-design/raycrafter/issues/361), [#363](https://github.com/raycrafter-optical-design/raycrafter/issues/363)).
- An ideal lens at the source plane has only the light in front of it in the source's medium ([#521](https://github.com/raycrafter-optical-design/raycrafter/issues/521)).

**ZMX files**

- RayCrafter 0.1.5 can install with Optiland 0.7.1, and then cannot save designs with cylindrical lenses or obstructions. RayCrafter is now pinned to Optiland 0.7.0 exactly.
- Import solves thicknesses set by the marginal ray's height ([#491](https://github.com/raycrafter-optical-design/raycrafter/issues/491)), and reads more off-axis parabola files ([#497](https://github.com/raycrafter-optical-design/raycrafter/issues/497), [#533](https://github.com/raycrafter-optical-design/raycrafter/issues/533)) and files that name VACUUM ([#528](https://github.com/raycrafter-optical-design/raycrafter/issues/528)).
- Mirrors and tilted plates in a medium are written and read back ([#201](https://github.com/raycrafter-optical-design/raycrafter/issues/201), [#525](https://github.com/raycrafter-optical-design/raycrafter/issues/525)).
- Export keeps field signs and coated part numbers ([#508](https://github.com/raycrafter-optical-design/raycrafter/issues/508), [#518](https://github.com/raycrafter-optical-design/raycrafter/issues/518)), and writes a cage cube's openings as round apertures ([#471](https://github.com/raycrafter-optical-design/raycrafter/issues/471)).

**Window and agents**

- A scanner that is not on the scan lens's focal point is pointed out again, with "Put scanner on F" ([#501](https://github.com/raycrafter-optical-design/raycrafter/issues/501)). For black-box scan lenses it belongs on the vendor's *scan plane* ([#529](https://github.com/raycrafter-optical-design/raycrafter/issues/529)).
- Image simulation works with spider vanes, off-axis obstructions and fold mirrors that cut some of the light ([#392](https://github.com/raycrafter-optical-design/raycrafter/issues/392)).
- An agent's edit waits while you drag something or have a menu or dialog open ([#516](https://github.com/raycrafter-optical-design/raycrafter/issues/516), [#531](https://github.com/raycrafter-optical-design/raycrafter/issues/531)). It switches *Lock focus* off, and says so, if it places the image plane ([#515](https://github.com/raycrafter-optical-design/raycrafter/issues/515)).
- An agent can read the numbers of a saved tolerance report you reopen ([#296](https://github.com/raycrafter-optical-design/raycrafter/issues/296)).
- An analysis pane that fails no longer holds up the others ([#517](https://github.com/raycrafter-optical-design/raycrafter/issues/517)), and undo survives a drag that a dialog cuts short ([#519](https://github.com/raycrafter-optical-design/raycrafter/issues/519)).
- A gap you are typing stays open when the window's layout shifts; before, the number was lost.


## [0.1.5](https://github.com/raycrafter-optical-design/raycrafter/releases/tag/v0.1.5) (2026-12-22)

**New on the bench**

- **Curved mirrors** and **off-axis parabolas** ([#373](https://github.com/raycrafter-optical-design/raycrafter/issues/373), [#376](https://github.com/raycrafter-optical-design/raycrafter/issues/376)): spheres, parabolas and conics, also as the stop. Off-axis parabolas come from the catalogue: Thorlabs' 14 MPD and Edmund's 17 90° parts ([#481](https://github.com/raycrafter-optical-design/raycrafter/issues/481)). They snap by their focal points ([#495](https://github.com/raycrafter-optical-design/raycrafter/issues/495)).
- **Scanners** ([#375](https://github.com/raycrafter-optical-design/raycrafter/issues/375), [#451](https://github.com/raycrafter-optical-design/raycrafter/issues/451)): any flat mirror can scan, anywhere along the path. The Scanner tool (S) has 34 Thorlabs, ScannerMAX and CRS scanners with their real mirror outlines and angle limits. The bench warns when the beam is too wide for one.
- **Cylindrical lenses** ([#365](https://github.com/raycrafter-optical-design/raycrafter/issues/365)): 1263 Thorlabs and Edmund lenses, turned by 0 or 90°. Most analyses show both sections, an "x/z" button shows the bench from above ([#449](https://github.com/raycrafter-optical-design/raycrafter/issues/449)), and a line focus has its light sheet ([#439](https://github.com/raycrafter-optical-design/raycrafter/issues/439)).
- **Cage cubes** ([#450](https://github.com/raycrafter-optical-design/raycrafter/issues/450)): the Cube tool (C) places Thorlabs cubes with a mirror or a dichroic, which clip the light as their bores do.
- **Telescopes** (Instruments menu): Newtonian ([#369](https://github.com/raycrafter-optical-design/raycrafter/issues/369)), refractor ([#420](https://github.com/raycrafter-optical-design/raycrafter/issues/420)), Schmidt-Cassegrain ([#421](https://github.com/raycrafter-optical-design/raycrafter/issues/421)) and Hubble ([#422](https://github.com/raycrafter-optical-design/raycrafter/issues/422)), with eyepieces ([#419](https://github.com/raycrafter-optical-design/raycrafter/issues/419)). Star field and star test pictures ([#379](https://github.com/raycrafter-optical-design/raycrafter/issues/379)), and an eyepiece view of double stars and Jupiter through the seeing ([#417](https://github.com/raycrafter-optical-design/raycrafter/issues/417)).
- **Obstructions** with spider vanes ([#374](https://github.com/raycrafter-optical-design/raycrafter/issues/374)), and flat plates traced tilted, round ([#425](https://github.com/raycrafter-optical-design/raycrafter/issues/425)) or rectangular ([#438](https://github.com/raycrafter-optical-design/raycrafter/issues/438)).
- **Custom parts** ([#368](https://github.com/raycrafter-optical-design/raycrafter/issues/368)): make a singlet or a mirror from its focal length and diameter. *File > Insert custom optics* adds the lenses of a `.zmx` or Optiland `.json` file ([#479](https://github.com/raycrafter-optical-design/raycrafter/issues/479)).

**Analyses and report**

- Zernike terms of the wavefront ([#504](https://github.com/raycrafter-optical-design/raycrafter/issues/504)), and a "Card" tab showing the light on an alignment card ([#448](https://github.com/raycrafter-optical-design/raycrafter/issues/448)).
- Seidel coefficients work with ideal lenses ([#232](https://github.com/raycrafter-optical-design/raycrafter/issues/232)), curved mirrors ([#381](https://github.com/raycrafter-optical-design/raycrafter/issues/381)) and scanning mirrors ([#388](https://github.com/raycrafter-optical-design/raycrafter/issues/388)).
- "Light delivered" opens a breakdown of where the light goes. The report's glass and coating transmission leaves the objective out unless you ask for it ([#429](https://github.com/raycrafter-optical-design/raycrafter/issues/429)).
- Image simulation has two photographs to choose from, and shows the image the same way up as the picture.
- Field curvature can be measured from the focus on the axis ([#443](https://github.com/raycrafter-optical-design/raycrafter/issues/443)).

**Window and files**

- New layout: one continuous bench, with the analyses below it and drawers at the side ([#454](https://github.com/raycrafter-optical-design/raycrafter/issues/454)). The bench list and 3D view are docked ([#499](https://github.com/raycrafter-optical-design/raycrafter/issues/499)), and folded designs have a Fold button ([#498](https://github.com/raycrafter-optical-design/raycrafter/issues/498)).
- *Export SVG* writes any plot, not only the bench ([#364](https://github.com/raycrafter-optical-design/raycrafter/issues/364)). STEP files hold curved mirrors ([#385](https://github.com/raycrafter-optical-design/raycrafter/issues/385)) and cylindrical lenses ([#475](https://github.com/raycrafter-optical-design/raycrafter/issues/475)).
- Five new examples: a parabolic scan engine, a galvo pair with scan and tube lens, a 4f relay between galvos, and two of Optiland's sample lenses.
- *Help > Connect to Codex* connects OpenAI's Codex, as for Claude ([#512](https://github.com/raycrafter-optical-design/raycrafter/issues/512)).
- Optiland 0.7.0 (was 0.6.3).

**Changed: check these if you compare numbers or use scripts**

- The wavefront map and OPD fan have Zemax's sign; it was the opposite ([#505](https://github.com/raycrafter-optical-design/raycrafter/issues/505)).
- For Gaussian light the Airy radius shown (`airy_radius_um` for agents) is that of an evenly lit pupil whose spot is as wide ([#139](https://github.com/raycrafter-optical-design/raycrafter/issues/139)).
- The scan mirror on the source plane is gone: put a scanning mirror at the front of the bench. `set_scan_mirror` and `Bench.scan_mirror` are replaced by `set_mirror_scan`. Old files open, with a note ([#482](https://github.com/raycrafter-optical-design/raycrafter/issues/482)).
- The Instruments menu starts a new design instead of adding to the open one.

**Fixes**

- Distortion and the star test keep beams that pivot away from the source plane ([#490](https://github.com/raycrafter-optical-design/raycrafter/issues/490)).
- The RMS spot of light cut by something other than a rim read up to 6 % small ([#474](https://github.com/raycrafter-optical-design/raycrafter/issues/474)), and the perfect lens's encircled energy was read off too coarse a grid ([#472](https://github.com/raycrafter-optical-design/raycrafter/issues/472)).
- Relative illumination was missing for fields leaning in x ([#473](https://github.com/raycrafter-optical-design/raycrafter/issues/473)).
- Changing the wavelength of a tissue-phantom preset in the window now scales its scattering ([#362](https://github.com/raycrafter-optical-design/raycrafter/issues/362)).
- ZMX: rectangular lenses ([#416](https://github.com/raycrafter-optical-design/raycrafter/issues/416)) and spider vanes at any angle ([#418](https://github.com/raycrafter-optical-design/raycrafter/issues/418)) survive a round trip.
- macOS: the window's title no longer covers the context bar after the 3D view is opened.

## [0.1.0](https://github.com/raycrafter-optical-design/raycrafter/releases/tag/v0.1.0) (2026-12-14)

- A light guide can draw **beams across the core** instead of cones from points (Rays box in the context bar and the Field panel, or right-click the source label > Fibre rays; `set_light_guide(rays="directions")`; saved in projects without a new format version). Three beams, each from across the whole core: one straight ahead, two at the cone's edge up and down. Each beam's rays are parallel, so a lens focuses it to a point, which shows the second set of conjugate planes in Köhler illumination (the field diaphragm and the sample), while the cones show the first (the lamp, the aperture diaphragm). Only the drawn rays change: spots, the core image, the detector and the light delivered are as with cones ([#96](https://github.com/raycrafter-optical-design/raycrafter/issues/96)).
- New example, Paraxial Kohler illumination (Help > Examples and File > New from Example): a light guide, a field and an aperture diaphragm and ideal lenses.
- Fix: an object point whose entrance pupil lies behind it (as in the patent water-immersion objectives) had its pupil points mirrored when the fields fill the stop: (px, py) was Zemax's (-px, -py). Rays at the image, stopped rays and footprint rim rays now match Zemax ray by ray; totals such as RMS spot were not affected ([#325](https://github.com/raycrafter-optical-design/raycrafter/issues/325)).
- Datasheet objective (#355): a new part, "Objective (datasheet)", an aplanatic virtual objective made of an objective's datasheet numbers (focal length, NA, immersion index, working distance, back aperture, optional field limit), with no lenses. It maps rays by the Abbe sine condition, so the wavefront, Strehl ratio, PSF and MTF are those of a perfect objective, with a back aperture of 2 f NA in any immersion and no coma linear in the field. Marked "datasheet-only". Scripts and agents use `Bench.add_objective` and `set_objective`; project files hold it as an `objective` element, with no new format version.

- `set_tissue_phantom(preset, wavelength_nm=...)` scales a tissue-phantom preset's scattering from 520 nm to the wavelength (brain power law, Jacques 2013; 400-1300 nm; #37 of 2p_tissue_phantom).

- A detector can have an acceptance half-angle (Half-angle box in the detector's bar, `acceptance_half_angle_deg` in `set_detector` for scripts and agents; empty/0 = any angle), for a recessed photocathode such as the Hamamatsu H7422. A ray counts only if it lands on the active area within that angle of the axis; the detector fraction, the light delivered and the phantom's detector count all use it. Saved in projects without a new format version: older files load with no limit ([#27](https://github.com/raycrafter-optical-design/2p_tissue_phantom/issues/27) of 2p_tissue_phantom).
- Help > Comparison with Zemax (web) links the evaluation site to the open window: each design page there has an "Open in RayCrafter" button that opens that design here (it asks first if the bench has unsaved changes). The window only listens on this computer, only answers a request that carries the token from the Help link, and downloads only `.raycrafter` files from the evaluation site ([#292](https://github.com/raycrafter-optical-design/raycrafter/issues/292)).
- **Breaking:** only the current project (format 35) and user-part (format 13) files open. To use an older file, open it and save it with [v0.0.15](https://github.com/raycrafter-optical-design/raycrafter/releases/tag/v0.0.15) first. A new setting no longer needs a new format version ([#341](https://github.com/raycrafter-optical-design/raycrafter/issues/341)).
- A dry patent objective in the Other catalogue: the Olympus UPLSAPO10X of US 7,158,310 (10x/0.4, WD 3.8 mm). Add its 0.17 mm cover glass as a window (see its notes).
- **Analysis modes** Summary | Rays | Field | Wavefront in the window; the OPD fan and wavefront map are now window tabs; distortion is folded into the field of view, with one Quality-vs-field tab; the web report's sections follow the same order ([#345](https://github.com/raycrafter-optical-design/raycrafter/issues/345), [#346](https://github.com/raycrafter-optical-design/raycrafter/issues/346)). The Colour tab left the window; its plots stay in the web report ([#347](https://github.com/raycrafter-optical-design/raycrafter/issues/347)).
- **Colour by height**: rays, spot rings and ray fan points coloured by pupil height. The ray fan and focus rays are now always live, and the image plane can be dragged in the focus rays for fine focus ([#360](https://github.com/raycrafter-optical-design/raycrafter/issues/360)).
- More catalogue lenses (Edmund balls, drums and eyepieces; lenses of a Zemax model glass) and more glass catalogues (LightPath, Corning, Heraeus, Vital, Sellmeier-4 crystals such as germanium) ([#144](https://github.com/raycrafter-optical-design/raycrafter/issues/144)). Catalogue designs carry a provenance tag.
- Tissue phantom: the focus is measured about the ideal image of each photon's origin, which changes the scattered-focus numbers ([#339](https://github.com/raycrafter-optical-design/raycrafter/issues/339)); report cards for angles and detector density, afocal designs handled, clearer warnings and hover texts ([#332](https://github.com/raycrafter-optical-design/raycrafter/issues/332)–[#336](https://github.com/raycrafter-optical-design/raycrafter/issues/336), [#348](https://github.com/raycrafter-optical-design/raycrafter/issues/348), [#71](https://github.com/raycrafter-optical-design/raycrafter/issues/71)).
- Faster tracing of aspheres that some rays miss ([#161](https://github.com/raycrafter-optical-design/raycrafter/issues/161)); an infinite or NaN focal length is refused for a paraxial lens ([#324](https://github.com/raycrafter-optical-design/raycrafter/issues/324)).
- Fix: ZMX import read a high-NA objective's object NA too small (0.73 for a 0.94 water objective); with real ray aiming in the file it now aims the marginal ray at the stop edge ([#311](https://github.com/raycrafter-optical-design/raycrafter/issues/311)).
- Fix: a ray totally reflected at the objective's last surface counted as collected in the light delivered ([#314](https://github.com/raycrafter-optical-design/raycrafter/issues/314)).
- Fix: wavefront autofocus could put a high-NA lens's focus ~170 mm away; it now starts from the spot focus ([#321](https://github.com/raycrafter-optical-design/raycrafter/issues/321)).
- Fix: 31 Other designs exported to ZMX could not be imported again. The import reads a dated catalogue name (OHARA-2018-10-19) as its maker's, and the export also names the catalogue each glass is in ([#358](https://github.com/raycrafter-optical-design/raycrafter/issues/358)).


## [0.0.15](https://github.com/raycrafter-optical-design/raycrafter/releases/tag/v0.0.15) (2026-12-10)

- Start-up splash screen: a picture of the default bench with the version, and each loading step (Qt, Optiland, the window, numba compiling) written on it, so a Windows desktop icon no longer shows nothing for the first seconds. The same steps are still printed.
- `raycrafter connect-claude-desktop` edits Claude desktop's config file for you: adds the entry, or corrects a stale one, and leaves the rest alone. Help > Connect to Claude leads with it ([#340](https://github.com/raycrafter-optical-design/raycrafter/issues/340)).


## [0.0.14](https://github.com/raycrafter-optical-design/raycrafter/releases/tag/v0.0.14) (2026-12-10)

- Update button: a uv tool install is now updated with `uv tool install --force --upgrade`, so a version pin in the install's receipt no longer holds it on the old release; the CAD install no longer writes such a pin.
- Python 3.15 is excluded (`requires-python <3.15`): the CAD extra has no wheels for it, and uv would otherwise pick 3.15 and fall back to an old release. Raise the cap once `cadquery-ocp-novtk` ships 3.15 wheels.


## [0.0.13](https://github.com/raycrafter-optical-design/raycrafter/releases/tag/v0.0.13) (2026-12-10)

- Tissue phantom in the web report: the light the objective collects, how much of it is ballistic, photon loss through the system for ballistic and scattered light, where each focuses and lands ([#332](https://github.com/raycrafter-optical-design/raycrafter/issues/332), [#334](https://github.com/raycrafter-optical-design/raycrafter/issues/334), [#336](https://github.com/raycrafter-optical-design/raycrafter/issues/336)). The window's phantom readout gives the share of the collected light reaching the image plane or detector.
- Releases are published only once `main`'s tests have passed on the tagged commit.


## [0.0.12](https://github.com/raycrafter-optical-design/raycrafter/releases/tag/v0.0.12) (2026-12-10)

- Tissue phantom (beta): fluorescence from an emitter in scattering tissue (the Monte Carlo of Zinter & Levene, 2011) traced through the design; the share of emitted light reaching each aperture and the detector, live in the window, with the scattered light in the side view, footprint diagram and Detector tab; tools, scripting and ray export ([#306](https://github.com/raycrafter-optical-design/raycrafter/issues/306), [#315](https://github.com/raycrafter-optical-design/raycrafter/issues/315), [#317](https://github.com/raycrafter-optical-design/raycrafter/issues/317), [#326](https://github.com/raycrafter-optical-design/raycrafter/issues/326), [#327](https://github.com/raycrafter-optical-design/raycrafter/issues/327), [#328](https://github.com/raycrafter-optical-design/raycrafter/issues/328); [phantom site](https://raycrafter.org/2p_tissue_phantom/)).
- Light guide: a fibre end (core and NA) as the design's light, imaged as its whole core on the detector; analyses of one field say they do not apply ([#330](https://github.com/raycrafter-optical-design/raycrafter/issues/330), [#331](https://github.com/raycrafter-optical-design/raycrafter/issues/331)). A detector can have an acceptance NA.
- A paraxial lens with Seidel aberrations, for teaching, and the Seidel card in waves ([#323](https://github.com/raycrafter-optical-design/raycrafter/issues/323)).
- Update notice: the window says when a newer release is on PyPI, links its notes and can update and restart ([#329](https://github.com/raycrafter-optical-design/raycrafter/issues/329)). MCP is installed by default; Help > Connect to Claude gives the lines to paste; Windows gets desktop and Start menu shortcuts.
- Patent water objectives in the Other catalogue ([#318](https://github.com/raycrafter-optical-design/raycrafter/issues/318)); user parts keep their stop and back aperture ([#308](https://github.com/raycrafter-optical-design/raycrafter/issues/308)).
- Examples: a relay imaging a tissue phantom, and one imaging a fibre.
- Project files are now format 35; older files still open.


## [0.0.11](https://github.com/raycrafter-optical-design/raycrafter/releases/tag/v0.0.11) (2026-12-07)

- The packaged default design (an ACT508-200-A, three Gaussian beams) is what a fresh launch, `Bench()`, `OpticalModel()` and the MCP server start with; `OpticalModel(add_default_lens=...)` is now `empty`.
- A redesigned web report: key numbers and indicators with stated thresholds, interactive charts, linked fields, a comparison table, the tolerance report on the same layout; cards that do not apply are left out ([#285](https://github.com/raycrafter-optical-design/raycrafter/issues/285), [#290](https://github.com/raycrafter-optical-design/raycrafter/issues/290)). The Seidel card shows the sums, with a "Full report" button; the Focus indicator allows a quarter wave of defocus (half the depth of focus), in line with the Strehl indicator.
- Black boxes: the Pacific Optica Cousa objective ([evaluation#26](https://github.com/raycrafter-optical-design/evaluation/issues/26)), now from 405 to 1300 nm and to 7 degrees, so that it works with visible light ([#299](https://github.com/raycrafter-optical-design/raycrafter/issues/299)); GDD from the surrogate's path and a measured transmission ([#289](https://github.com/raycrafter-optical-design/raycrafter/issues/289)); clipping at the vendor file's stop ([#294](https://github.com/raycrafter-optical-design/raycrafter/issues/294)); Seidel with a box behind the evaluation plane ([#276](https://github.com/raycrafter-optical-design/raycrafter/issues/276)); object points with a box first ([#273](https://github.com/raycrafter-optical-design/raycrafter/issues/273)).
- The evaluation plane in tolerancing ([#253](https://github.com/raycrafter-optical-design/raycrafter/issues/253), [#281](https://github.com/raycrafter-optical-design/raycrafter/issues/281)), the summary, status bar and report chips ([#282](https://github.com/raycrafter-optical-design/raycrafter/issues/282), [#283](https://github.com/raycrafter-optical-design/raycrafter/issues/283)); no caption over the plots ([#297](https://github.com/raycrafter-optical-design/raycrafter/issues/297)).
- Fields: every angle at every wavelength ([#137](https://github.com/raycrafter-optical-design/raycrafter/issues/137)); an automatic colour rule ([#284](https://github.com/raycrafter-optical-design/raycrafter/issues/284)); beams at several angles pivot on the source plane ([#286](https://github.com/raycrafter-optical-design/raycrafter/issues/286)); a scanner off F is flagged ([#279](https://github.com/raycrafter-optical-design/raycrafter/issues/279)); a chief ray blocked behind the stop is searched for again ([#242](https://github.com/raycrafter-optical-design/raycrafter/issues/242)).
- A first lens put on an empty bench stays where it is dropped with any source except a collimated beam at one angle, and a lens's front focal point snaps to a point source ([#300](https://github.com/raycrafter-optical-design/raycrafter/issues/300), as [#265](https://github.com/raycrafter-optical-design/raycrafter/issues/265), [#286](https://github.com/raycrafter-optical-design/raycrafter/issues/286)).
- Agents: background tolerance jobs ([#256](https://github.com/raycrafter-optical-design/raycrafter/issues/256)) and the open tolerance report ([#295](https://github.com/raycrafter-optical-design/raycrafter/issues/295)).
- Window: a safety net on the update path ([#277](https://github.com/raycrafter-optical-design/raycrafter/issues/277)); footprint diagram, field curvature, paraxial lens and evaluation-plane row fixes ([#238](https://github.com/raycrafter-optical-design/raycrafter/issues/238), [#288](https://github.com/raycrafter-optical-design/raycrafter/issues/288), [#290](https://github.com/raycrafter-optical-design/raycrafter/issues/290), [#287](https://github.com/raycrafter-optical-design/raycrafter/issues/287), [#280](https://github.com/raycrafter-optical-design/raycrafter/issues/280)); Help links to the Zemax comparison ([#291](https://github.com/raycrafter-optical-design/raycrafter/issues/291)). Wavefront autofocus uses the RMS's pupil points ([#275](https://github.com/raycrafter-optical-design/raycrafter/issues/275)).
- A black box can be turned round and traced backwards (the Cousa collecting light from points at its focus), at up to twice the cost of one facing forwards ([#299](https://github.com/raycrafter-optical-design/raycrafter/issues/299), [#302](https://github.com/raycrafter-optical-design/raycrafter/issues/302)).
- Light delivered: of the light the objective collects from an evenly sampled object field, the share that reaches the detector, in the report, the comparison, the status bar and for scripts and agents; "Transmission" is now "Glass and coatings" (central ray), and a lens with a label keeps its coating ([#301](https://github.com/raycrafter-optical-design/raycrafter/issues/301)).
- Project files are now format 30; older files still open. A git checkout reports its version from git.
- Known problems: see the [`known problem` label](https://github.com/raycrafter-optical-design/raycrafter/issues?q=is%3Aissue+is%3Aopen+label%3A%22known+problem%22).


## [0.0.10](https://github.com/raycrafter-optical-design/raycrafter/releases/tag/v0.0.10) (2026-12-06)

There is no 0.0.9.

- Black boxes: Thorlabs scan lenses as Whitebox parts, traced from surrogates fitted to the vendors' data ([#267](https://github.com/raycrafter-optical-design/raycrafter/pull/267), [#268](https://github.com/raycrafter-optical-design/raycrafter/issues/268), [#270](https://github.com/raycrafter-optical-design/raycrafter/issues/270)).
- An evaluation plane anywhere in the system, with every analysis done there ([#245](https://github.com/raycrafter-optical-design/raycrafter/issues/245), [#249](https://github.com/raycrafter-optical-design/raycrafter/issues/249)); tolerancing ([#252](https://github.com/raycrafter-optical-design/raycrafter/issues/252)); a footprint diagram; an iPython prompt beside the side view ([#227](https://github.com/raycrafter-optical-design/raycrafter/issues/227)).
- Closer to Zemax: RMS wavefront from Gauss-Legendre pupil points, amplitude-weighted ([#271](https://github.com/raycrafter-optical-design/raycrafter/issues/271), [#244](https://github.com/raycrafter-optical-design/raycrafter/issues/244)); Seidel sums with an even asphere's r⁴ term and behind an intermediate image ([#237](https://github.com/raycrafter-optical-design/raycrafter/issues/237), [#229](https://github.com/raycrafter-optical-design/raycrafter/issues/229)); Strehl and PSF from Huygens wavelets ([#198](https://github.com/raycrafter-optical-design/raycrafter/issues/198)); the ideal lens ([#217](https://github.com/raycrafter-optical-design/raycrafter/issues/217), [#233](https://github.com/raycrafter-optical-design/raycrafter/issues/233)); vignetting factors ([#222](https://github.com/raycrafter-optical-design/raycrafter/issues/222), [#234](https://github.com/raycrafter-optical-design/raycrafter/issues/234), [#263](https://github.com/raycrafter-optical-design/raycrafter/issues/263)). Results: [evaluation](https://raycrafter.org/evaluation/).
- ZMX import of patent and scan-system files: ray aiming, galvo scans, f-theta lenses, stops on folds, fixed apertures, model glasses ([#204](https://github.com/raycrafter-optical-design/raycrafter/issues/204), [#168](https://github.com/raycrafter-optical-design/raycrafter/issues/168), [#210](https://github.com/raycrafter-optical-design/raycrafter/issues/210), [#211](https://github.com/raycrafter-optical-design/raycrafter/issues/211), [#205](https://github.com/raycrafter-optical-design/raycrafter/issues/205), [#223](https://github.com/raycrafter-optical-design/raycrafter/issues/223)); export of media and every glass catalogue used ([#241](https://github.com/raycrafter-optical-design/raycrafter/issues/241), [#216](https://github.com/raycrafter-optical-design/raycrafter/issues/216)).
- A beam round across itself, an underfilled scan mirror, and fields filling part of the stop ([#208](https://github.com/raycrafter-optical-design/raycrafter/issues/208), [#204](https://github.com/raycrafter-optical-design/raycrafter/issues/204)); relative illumination and overlays follow the scan mirror ([#134](https://github.com/raycrafter-optical-design/raycrafter/issues/134)).
- The Web report moved to the Analyse menu and no longer has Ctrl+R. Project files are now format 28; older files still open.
- Known problems: see the [`known problem` label](https://github.com/raycrafter-optical-design/raycrafter/issues?q=is%3Aissue+is%3Aopen+label%3A%22known+problem%22).


## [0.0.8](https://github.com/raycrafter-optical-design/raycrafter/releases/tag/v0.0.8) (2026-12-02)

- Fold mirrors, traced unfolded, in the window, scripts, agent tools, 3D, STEP and ZMX ([#150](https://github.com/raycrafter-optical-design/raycrafter/issues/150), [#152](https://github.com/raycrafter-optical-design/raycrafter/issues/152)–[#158](https://github.com/raycrafter-optical-design/raycrafter/issues/158)).
- Windows, and immersion media in any gap, with the analyses done in the medium ([#185](https://github.com/raycrafter-optical-design/raycrafter/issues/185)–[#188](https://github.com/raycrafter-optical-design/raycrafter/issues/188)).
- A curved (spherical or toroidal) image surface ([#191](https://github.com/raycrafter-optical-design/raycrafter/issues/191)).
- The MTF from RayCrafter's own rays: right off axis, with pivots, folds and cut beams ([#174](https://github.com/raycrafter-optical-design/raycrafter/issues/174), [#10](https://github.com/raycrafter-optical-design/raycrafter/issues/10), [#169](https://github.com/raycrafter-optical-design/raycrafter/issues/169), [#142](https://github.com/raycrafter-optical-design/raycrafter/issues/142)).
- Heavily stopped-down beams: spots, autofocus and gap optimisation trace rays fitted to the light that gets through ([#129](https://github.com/raycrafter-optical-design/raycrafter/issues/129), [#193](https://github.com/raycrafter-optical-design/raycrafter/issues/193)); one test for a real focus in every analysis ([#167](https://github.com/raycrafter-optical-design/raycrafter/issues/167)).
- ZMX import: apertures in air, a clear aperture for each surface, finite objects, the stop, model glasses, ignored surfaces; Re-import Original ZMX ([#22](https://github.com/raycrafter-optical-design/raycrafter/issues/22), [#148](https://github.com/raycrafter-optical-design/raycrafter/issues/148), [#65](https://github.com/raycrafter-optical-design/raycrafter/issues/65), [#106](https://github.com/raycrafter-optical-design/raycrafter/issues/106), [#177](https://github.com/raycrafter-optical-design/raycrafter/issues/177), [#182](https://github.com/raycrafter-optical-design/raycrafter/issues/182), [#61](https://github.com/raycrafter-optical-design/raycrafter/issues/61)). ZMX export writes a Gaussian beam as apodization and says what it leaves out ([#140](https://github.com/raycrafter-optical-design/raycrafter/issues/140), [#173](https://github.com/raycrafter-optical-design/raycrafter/issues/173)).
- User parts from any lens, renamed and deleted ([#90](https://github.com/raycrafter-optical-design/raycrafter/issues/90), [#62](https://github.com/raycrafter-optical-design/raycrafter/issues/62)); RayMan drawings in lessons ([#94](https://github.com/raycrafter-optical-design/raycrafter/issues/94)); slow agent calls no longer freeze the window ([#127](https://github.com/raycrafter-optical-design/raycrafter/issues/127)).
- A glass name in several makers' catalogues (e.g. F2) now gets the same glass on every machine ([evaluation#60](https://github.com/raycrafter-optical-design/evaluation/issues/60)).
- Known problems: see the [`known problem` label](https://github.com/raycrafter-optical-design/raycrafter/issues?q=is%3Aissue+is%3Aopen+label%3A%22known+problem%22), e.g. [#194](https://github.com/raycrafter-optical-design/raycrafter/issues/194), [#196](https://github.com/raycrafter-optical-design/raycrafter/issues/196), [#198](https://github.com/raycrafter-optical-design/raycrafter/issues/198).


## [0.0.7](https://github.com/raycrafter-optical-design/raycrafter/releases/tag/v0.0.7) (2026-12-01)

- Edmund Optics lenses, and a lens browser for several vendors ([#143](https://github.com/raycrafter-optical-design/raycrafter/issues/143)).
- Aspheric lenses, and Thorlabs' fused silica lenses ([#2](https://github.com/raycrafter-optical-design/raycrafter/issues/2)).
- A scan mirror overfilled by the laser, and Gaussian beams ([#79](https://github.com/raycrafter-optical-design/raycrafter/issues/79), [#133](https://github.com/raycrafter-optical-design/raycrafter/issues/133)).
- ZMX export that Zemax reads correctly, with the stop at the source plane ([#9](https://github.com/raycrafter-optical-design/raycrafter/issues/9), [#106](https://github.com/raycrafter-optical-design/raycrafter/issues/106)).
- Right data for the old glasses SF5, SF10 and SF11, and no dummy surfaces left in lenses ([#9](https://github.com/raycrafter-optical-design/raycrafter/issues/9), [#147](https://github.com/raycrafter-optical-design/raycrafter/issues/147)).
- Elements have ids. In `Bench` and the agent tools, `element_index` is now `element`, an index or an id; `raycrafter.mcp_server.tools` and `.link` moved to `raycrafter.control` ([#32](https://github.com/raycrafter-optical-design/raycrafter/issues/32), [#33](https://github.com/raycrafter-optical-design/raycrafter/issues/33)).
- An open back aperture is drawn as a plane; "Move back" makes room for an aperture; Lock focus comes back after a named design ([#138](https://github.com/raycrafter-optical-design/raycrafter/issues/138), [#57](https://github.com/raycrafter-optical-design/raycrafter/issues/57), [#81](https://github.com/raycrafter-optical-design/raycrafter/issues/81)).
- Known problems: see the [`known problem` label](https://github.com/raycrafter-optical-design/raycrafter/issues?q=is%3Aissue+is%3Aopen+label%3A%22known+problem%22), e.g. [#134](https://github.com/raycrafter-optical-design/raycrafter/issues/134), [#145](https://github.com/raycrafter-optical-design/raycrafter/issues/145), [#160](https://github.com/raycrafter-optical-design/raycrafter/issues/160).


## [0.0.6](https://github.com/raycrafter-optical-design/raycrafter/releases/tag/v0.0.6) (2026-11-30)

- Guided lessons in the web browser, which drive the window; teaching overlays ([#92](https://github.com/raycrafter-optical-design/raycrafter/issues/92), [#93](https://github.com/raycrafter-optical-design/raycrafter/issues/93), [#85](https://github.com/raycrafter-optical-design/raycrafter/issues/85)).
- Named designs to switch between and compare, and example designs ([#81](https://github.com/raycrafter-optical-design/raycrafter/issues/81)).
- Wavefront, PSF and Strehl ratio; vignetting and relative illumination; all wavelengths together ([#47](https://github.com/raycrafter-optical-design/raycrafter/issues/47), [#49](https://github.com/raycrafter-optical-design/raycrafter/issues/49), [#50](https://github.com/raycrafter-optical-design/raycrafter/issues/50), [#89](https://github.com/raycrafter-optical-design/raycrafter/issues/89)).
- Glass transmission and pulse dispersion; image simulation ([#88](https://github.com/raycrafter-optical-design/raycrafter/issues/88), [#87](https://github.com/raycrafter-optical-design/raycrafter/issues/87), [#125](https://github.com/raycrafter-optical-design/raycrafter/issues/125)).
- Footprint, back aperture, RMS against field, rays through focus and collimated-output readouts ([#45](https://github.com/raycrafter-optical-design/raycrafter/issues/45), [#44](https://github.com/raycrafter-optical-design/raycrafter/issues/44), [#46](https://github.com/raycrafter-optical-design/raycrafter/issues/46), [#82](https://github.com/raycrafter-optical-design/raycrafter/issues/82), [#39](https://github.com/raycrafter-optical-design/raycrafter/issues/39)).
- Plots that mean nothing for a design say why; planes taken off a focal point are reported ([#114](https://github.com/raycrafter-optical-design/raycrafter/issues/114), [#57](https://github.com/raycrafter-optical-design/raycrafter/issues/57)).
- STEP export for CAD, with an optional library ([#115](https://github.com/raycrafter-optical-design/raycrafter/issues/115), [#116](https://github.com/raycrafter-optical-design/raycrafter/issues/116)).
- A new look, and File > Open Recent ([#72](https://github.com/raycrafter-optical-design/raycrafter/issues/72)).
- Fixes from the pre-release review: wavefronts of diverging beams, image simulation, the report's transmission, lost work with named designs and lessons, and benches that saved but would not open.
- Known problems: see the [`known problem` label](https://github.com/raycrafter-optical-design/raycrafter/issues?q=is%3Aissue+is%3Aopen+label%3A%22known+problem%22), e.g. [#126](https://github.com/raycrafter-optical-design/raycrafter/issues/126), [#127](https://github.com/raycrafter-optical-design/raycrafter/issues/127), [#128](https://github.com/raycrafter-optical-design/raycrafter/issues/128).


## [0.0.5](https://github.com/raycrafter-optical-design/raycrafter/releases/tag/v0.0.5) (2026-11-29)

- New layout: a tool palette and a context bar, with the lens browser and field editor in the main window [#70](https://github.com/raycrafter-optical-design/raycrafter/issues/70).
- Variable apertures (irises), which can sit inside locked gaps and assemblies [#71](https://github.com/raycrafter-optical-design/raycrafter/issues/71).
- Choose the aperture stop, and let the fields fill it, with every ray aimed through it [#83](https://github.com/raycrafter-optical-design/raycrafter/issues/83).
- A detector on the image plane, and the share of each field's light that lands on it [#91](https://github.com/raycrafter-optical-design/raycrafter/issues/91).
- Focal points of lenses and assemblies are marked; elements snap to them or move there exactly [#77](https://github.com/raycrafter-optical-design/raycrafter/issues/77), [#107](https://github.com/raycrafter-optical-design/raycrafter/issues/107).
- Finite objects (object points), with grid distortion [#29](https://github.com/raycrafter-optical-design/raycrafter/issues/29), [#30](https://github.com/raycrafter-optical-design/raycrafter/issues/30).
- Field editor with sliders and colour rules; choose the number of rays drawn [#86](https://github.com/raycrafter-optical-design/raycrafter/issues/86), [#84](https://github.com/raycrafter-optical-design/raycrafter/issues/84).
- Optimise a gap to collimate or focus; replace a lens with one of the same focal length; Plossl pairs [#38](https://github.com/raycrafter-optical-design/raycrafter/issues/38), [#56](https://github.com/raycrafter-optical-design/raycrafter/issues/56), [#63](https://github.com/raycrafter-optical-design/raycrafter/issues/63), [#66](https://github.com/raycrafter-optical-design/raycrafter/issues/66).
- A 3D view, and a web report that updates live [#51](https://github.com/raycrafter-optical-design/raycrafter/issues/51), [#52](https://github.com/raycrafter-optical-design/raycrafter/issues/52), [#68](https://github.com/raycrafter-optical-design/raycrafter/issues/68).
- Elements may come within 1 mm of the start of the axis; plane labels stay readable [#80](https://github.com/raycrafter-optical-design/raycrafter/issues/80).
- Known problems: ZMX files do not carry the detector or the stop [#105](https://github.com/raycrafter-optical-design/raycrafter/issues/105), [#106](https://github.com/raycrafter-optical-design/raycrafter/issues/106).


## [0.0.4](https://github.com/raycrafter-optical-design/raycrafter/releases/tag/v0.0.4) (2026-11-26)

Version 0.0.3 was skipped.

- Project files (`.raycrafter`) keep the whole design, and the Zemax file it was imported from ([#40](https://github.com/raycrafter-optical-design/raycrafter/issues/40)).
- Undo and redo ([#37](https://github.com/raycrafter-optical-design/raycrafter/issues/37)).
- Gaps between lenses are shown, can be typed and locked ([#35](https://github.com/raycrafter-optical-design/raycrafter/issues/35), [#36](https://github.com/raycrafter-optical-design/raycrafter/issues/36)).
- Assemblies: group lenses, flip them as one, save them as user parts. Plossl pairs are assemblies ([#43](https://github.com/raycrafter-optical-design/raycrafter/issues/43)).
- Fields are defined at a source plane with its own position ([#41](https://github.com/raycrafter-optical-design/raycrafter/issues/41)).
- Python scripting API, `raycrafter.Bench` ([#31](https://github.com/raycrafter-optical-design/raycrafter/issues/31)).
- MCP server for AI agents, which can also drive the open window ([#26](https://github.com/raycrafter-optical-design/raycrafter/issues/26), [#28](https://github.com/raycrafter-optical-design/raycrafter/issues/28)).
- Bench viewer and part metadata ([#34](https://github.com/raycrafter-optical-design/raycrafter/issues/34), [#42](https://github.com/raycrafter-optical-design/raycrafter/issues/42)).
- Zemax import aims fields through the stop and reads apertures properly; the side view fits the design ([#17](https://github.com/raycrafter-optical-design/raycrafter/issues/17)–[#21](https://github.com/raycrafter-optical-design/raycrafter/issues/21)).


## [0.0.2](https://github.com/raycrafter-optical-design/raycrafter/releases/tag/v0.0.2) (2026-11-24)

- Lens picker dialog and the full Thorlabs catalogue ([#1](https://github.com/raycrafter-optical-design/raycrafter/issues/1)).
- Rays outside a lens's clear aperture are blocked; slow analyses wait until a drag ends ([#3](https://github.com/raycrafter-optical-design/raycrafter/issues/3)).
- Paraxial (ideal thin) lenses ([#6](https://github.com/raycrafter-optical-design/raycrafter/issues/6)).
- Several fields (beams), edited live in a field window ([#7](https://github.com/raycrafter-optical-design/raycrafter/issues/7)).
- File menu: new, save and load Zemax `.zmx` files ([#8](https://github.com/raycrafter-optical-design/raycrafter/issues/8)).
- Requires Python 3.12+ and PyQt6 6.8+.


## 0.0.1 (2026-11-23)

First preview release.
