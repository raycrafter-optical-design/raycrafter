# catalog: lens catalogues, lens selection, user parts

## Scope
`l.catalog` `l.vendors` `l.thorlabs` `l.edmund_optics` `l.other` `l.whitebox` `l.selection`
`l/data/` (packaged `thorlabs.json.gz`, `edmund_optics.json.gz`, `other.json.gz`,
`whitebox.json.gz`),
`c.lens_support` `c.user_parts`, `scripts/make_catalogs.py`.
Tests: unit `test_lenscatalog` `test_lens_support` `test_lens_selection` `test_part_metadata`
`test_user_parts`;
gui `test_lens_browser`. A test checks the catalogue is in the wheel (dev.md).

## Map
- `l.catalog`: `CatalogEntry` (incl. coating reflectances; for a design whose source states
  them, `numerical_aperture`, `working_distance_mm`, `immersion`, `apertures_derived`, `notes`,
  #318); `LensCatalog` (all vendors, looked up by part number and optional vendor);
  `read_packaged_catalog`; category constants (`ACHROMATS`, `SPHERICAL_LENSES`, `UNCOATED`, ...).
- `l.vendors`: `VENDORS` (the vendor modules); `load_catalog`, what OM, `Bench` and
  transmission load: read once and shared, so never change an entry.
- `l.thorlabs`, `l.edmund_optics`: the vendor modules: records -> `CatalogEntry` (coating,
  reflectance, category, mount), `exclusion_reason` (records left out whatever their shape),
  `load_lenses`.
- `l.other`: vendor "Other" (for testing): complete designs, in the categories
  `DESIGN_CATEGORIES`; the description stands in for the product family. Two inputs, merged:
  lens-designs.com (MIT, `LICENCE_NOTICE`) and lens-vault's patent water objectives (#318), whose
  `patent_objective` record gives the stated NA/WD/immersion, caveats and licence
  (`licence_notice`, per record) for `CatalogEntry` (`_stated_values`).
- `l.whitebox` (`short_name`: the name without its maker, for the stamp on the drawings; `BOX_TRANSMISSION` / `transmission`: a box's measured whole-box transmission, #289; `BOX_INPUT_STOP_MM` / `input_stop` / `input_stop_diameter_mm`: the vendor file's stop on a box's input plane, put on `surrogate(...)`, #294, optics.md): vendor "Whitebox" (#266; Rob's choice, 2026-12-05, "for now"): vendors'
  black-box lenses as fitted surrogates (`c.black_box`), listed by maker and part number
  ("Thorlabs LSM54-850"), category `SCAN_LENSES`, or `MICROSCOPE_OBJECTIVES` for "Pacific Optica
  Cousa" (405-1300 nm in two fitted bands that meet at 780 nm, #299; EFL 20.01 mm at 920 nm).
  Rob agreed to ship the surrogates (fitted from vendors' black-box files; the evaluation repo
  keeps them out of git).
  `zmx_text` is empty: `c.placement.black_box_surfaces` makes the two flat surfaces from
  `body`. `surrogate(part_number)` (cached); `coating_range_nm` = the fitted wavelengths, `CatalogEntry.gaps_nm` the gaps between a surrogate's bands that do not meet (none for the packaged boxes; the browser's wavelength filter leaves a box out for a beam in one).
  Built by `package(folder)` from the evaluation's `blackbox_files/surrogates_range/*.json`,
  each named in `KNOWN_BLACK_BOXES` (maker, category, family).
- `l.selection`: filtering and grouping for the lens browser: `LensFilter`, `matches_search`,
  `search_catalog` (scripts and agents), vendors, coatings, |f| and diameter spans, tree order.
- `c.lens_support`: `unsupported_reason`: can RaCr model a lens file faithfully? In `c` as it
  needs the prescription reader and glass data. A model glass on `SURF 0` is the object's
  medium, allowed; the focal length check starts in it (`c.immersion.object_medium`, #318); one
  it cannot hold is a reason, not a crash.
- `c.user_parts`: single lenses, or asms (may hold apertures; all listed under "lenses"), saved by
  the user as JSON (`raycrafter-part`) in the platform data folder (`default_parts_folder`);
  `part_from_bench` (a lens alone may record vendor and part number, never a catalogue lens's:
  lookups by them would give it that lens's coating and f); save/load, `rename_part`,
  `delete_part`; inserted like a catalogue lens, two or more elements as an asm. A part keeps
  each element's stop and back-aperture marks (part format 13, #308); insertion hands them on
  only to a bench without one (`c.placement.insert_elements`). GUI: `g.user_part_dialog`.
- `scripts/make_catalogs.py`: builds each vendor's packaged file from its full catalogue (JSON),
  keeping what `unsupported_reason` accepts. `--vendor` remakes only the named ones. A tuple
  `BUILD_INPUT_PATH` names several full catalogues, merged (`merged_catalogs`; `l.other`). A
  vendor module with `package` (`l.whitebox`) is given its `BUILD_INPUT_PATH` folder instead.

## How to add a vendor
1. `l/<vendor>.py` with `VENDOR_NAME`, `VENDOR_CODE`, `CATALOG_FILE_NAME`, `BUILD_INPUT_PATH`,
   `PER_SURFACE_APERTURES`, `exclusion_reason`, `load_lenses` (map families to categories, coatings to names, ranges
   and reflectances).
2. Add it to `l.vendors.VENDORS`; run `scripts/make_catalogs.py`.
3. Update #144 with what it leaves out.

## Rules and pitfalls
- `l` must import without Qt or the GUI (`from raycrafter.lenscatalog import thorlabs`), and
  must not import `raycrafter.core` at module level: `c` imports `l` as it loads (cycle).
  `l.whitebox` imports `c.black_box` inside its functions.
- Only lenses `c.lens_support` accepts are shipped: a `LensSurface` holds spheres, conics and
  even aspheres, and would silently drop a toroid, say. Missing types are all listed in #144.
- Edmund records left out by name (`exclusion_reason`): inked twins, and the aspheres whose
  file has a wrong thickness (`WRONG_THICKNESS_PARTS`). The focal length check cannot find a
  wrong thickness or asphere term: after adding aspheres, trace their spots, on axis and off,
  with and without the asphere. `l.other` leaves out `WRONG_CONIC_PARTS`, found that way, and
  `NOT_YET_REVIEWED_PARTS`: 20 lens-designs.com designs that pass only since #216 (#319).
- An immersion design's object medium (`SURF 0`) is not part of the lens on the bench: the
  user fills the gap on its front; `c.immersion` warns until then (bench.md). A
  design whose file has a medium there that its record does not state (`stated_immersion`)
  stops `make_catalogs.py`. Notes shown to users name no person and no private path.
- Offer every lens that can be traced, but none likely to be odd (log 261201). Thorlabs'
  fused silica lenses arrive from the full catalogue with their glass already named SILICA.
- A part number may be used by two vendors: look up with the vendor (`LensCatalog.find`/`get`).
- A packaged file's `source` block keeps only vendor, date, OL version and count (tested).
- Edmund: coating values are published limits; sources in the comment above `COATINGS`
  (their site refuses automated reading). Corning 7980 lenses trace as SILICA.
  Glass choices are to be checked in Zemax (evaluation#4). #145: Thorlabs apertures are the
  full diameter, Edmund's the clear one.
- The bench keeps only glass names, so a lens whose file means another glass by a name
  (Schott `F2`) is left out (`unsupported_reason`); a name no catalogue has is refused (#213,
  `c.glass_catalogues`).
- Design categories have no diameter level in the tree (`group_for_tree` keys them None).
  Coating "Not stated" with an unlimited range, so "Suits the beams" lists them.
- `CatalogEntry.per_surface_apertures` (set by the vendor's `PER_SURFACE_APERTURES`; designs
  only): each surface gets the file's `DIAM` (read from its text, as OL keeps only the stop's),
  `semi_aperture` is the widest. The file's STOP is marked and kept wherever it is, except one
  listed a negative distance in front of the glass (a pupil, not a part); designs left with no
  stop are not offered. On a bench with no stop a design becomes it, filled (bench.md).
  Designs whose surfaces cross within those sizes are left out. Many `DIAM`s are real sizes,
  others only what the design's own fields need (the browser's tooltip says so, #146).
- Coating variants share prescriptions (hence the heavy compression).
- A lens is listed and filtered by `CatalogEntry.outer_diameter_mm` (mechanical, from the lens
  file's MEMA lines, added by the build); optics use the clear aperture.

## Log
### 261123 Ship only the lenses the GUI offers
D: packaged only 2" A-coated achromats and negative achromats (`make_thorlabs_subset.py`).
X: superseded by 261124 "Ship the whole Thorlabs catalogue, gzipped".

### 261124 Ship the whole Thorlabs catalogue, gzipped
D: every Thorlabs lens except cylindrical (1564) as `thorlabs.json.gz` (~110 KB), from
`scripts/make_thorlabs_catalog.py`. All listed in the picker (#1); near-duplicate f kept.
Aspheres in the file but not offered (#2).
X: 261123 "Ship only the lenses the GUI offers".
W: picker categories and filters need the full range; 3 MB JSON compresses ~27x.

### 261130 Several vendors; ship only what can be modelled (#143)
D: one module per vendor, listed in `l.vendors`, combined in `LensCatalog` keyed by part number
plus optional vendor. One build script ships only lenses `c.lens_support` accepts (spherical,
focal length within 0.5%); data bundled in the wheel.
W: Edmund has hybrids and conics a category filter would trace as spheres; clashes of numbers
are plausible; a few vendors are only a few MB. Rob agreed.
X: 261124 "Ship the whole Thorlabs catalogue, gzipped" (aspheres in the file but not offered).

### 261130 Camera lenses and the like are not this catalogue (#143)
N: Rob: the next imports (camera lenses etc.) will need much more filtering, and will probably
be separate tools. Not decided in detail.

### 261130 Browse by mechanical diameter (#143)
D: the browser groups and filters by outside diameter; `search_lenses`' `min_diameter_mm` stays
the clear diameter.
W: Edmund's 72 clear diameters (24.4 for a 25.4 mm lens) would clutter the tree and hide the
size one buys by. Rob agreed.

### 261130 Add Edmund Optics (#143)
D: spherical singlets and achromats only (4958): no inked twins, balls, rods, eyepieces or
unclassified lenses. A coating the file does not state is "Not stated", traced uncoated with a
note. Reflectance: the vendor's published limit; none found for 2000 nm and RAR; 980 and
1310 nm V-coats assumed like the others. Laser-line coatings get no design range, as Thorlabs'.
W: Rob's choices. The vendor file used is from 2019, the newest there is.

### 261201 Offer every lens that can be traced, unless it is likely to be odd (#2)
D: both vendors' aspheres and Thorlabs' 1235 fused silica lenses (as SILICA) are offered.
Out: balls, rods, eyepieces, relay, unclassified and inked parts; hybrids (model glass);
Edmund 33009-33020, whose file thickness cannot be right; Thorlabs' two -Z numbers.
W: Rob's choice. X: 261130 "Add Edmund Optics" (spherical singlets and achromats only).

### 261201 An aperture for each surface of a design (#146)
D: designs take each surface's `DIAM`, including those worked out from the design's own rays;
designs whose surfaces cross or overlap within them are left out (34 -> 82 offered).
W: Rob agreed. Shrinking diameters would invent sizes; ray-derived ones are as the file draws
them. A survey: files' own rays reach a median 96% of the fixed ones.

### 261201 Only designs with a real stop (#146)
D: a design whose file gives only a pupil inside the glass (stop a negative distance in front
of it) is not offered (82 -> 67; 14 of the 15 are microscope objectives).
W: Rob chose this over keeping them with a warning: their stop would sit at the front surface.
X: in 261201 "An aperture for each surface of a design", the number offered.

### 261206 Pacific Optica Cousa as a Whitebox part (evaluation #26)
D: "Pacific Optica Cousa", a 10x air objective for two-photon microscopy, is a fourth packaged
black box (`KNOWN_BLACK_BOXES["Cousa"]`, `MICROSCOPE_OBJECTIVES`), fitted from the vendor's loose
`.zmx`/`.ZBB` over 0.80-1.30 um, 13 mm beam radius, fields to 5.5 deg, at polynomial order 9
(the evaluation's `fit_blackbox` now picks the lowest order whose held-out path error is at most
0.001 waves; Thorlabs' three stay at 7, Cousa at 7 had 0.010 waves). Same code path as the
Thorlabs boxes; nothing about Cousa is in `core`. Cousa's record was added to the packaged file
with the three older records left byte for byte as they were (Rob's instruction).
W: Rob asked for it. The catalogue lists the focal length at the middle of the range
(20.03 mm at 1.05 um); at 0.92 um the fit gives 20.0097 mm, Zemax's 20.0097.

### 261207 Patent water objectives in "Other" (#318)
D: lens-vault's 8 patent objectives (Olympus 20x/0.95W, Nikon 16x/0.8W, Olympus 40x/0.8W, with
variants and other examples) are a second input of `l.other`, each with its own licence notice
and its stated NA/WD/immersion on `CatalogEntry`. The object's water stays off the bench part.
W: Rob asked (#318) and confirmed publishing them (2026-12-07). Water as for the 20x user part
of 2p_tissue_phantom, not a second way (a placed 20x collects the same light, 0.148287 of 4 pi).

### 261207 Designs that pass only since #216 stay out until reviewed (#319)
D: 20 lens-designs.com designs left out by name (`NOT_YET_REVIEWED_PARTS`); the coordinator agreed.
W: unreviewed and mostly without short names; keeps the 74 shipped designs as they were.

### 261207 Review of #320: immersion, wording, search notes
D: immersion as bench.md 261207; tooltip in GUI terms ("Immersion tool", turned round). Notes say
"Source/licence:", no person or lens-vault path (fixed in lens-vault); the 20x is "0.94W", its
patent's NA; `search_lenses` gives a note's first sentence; merged source values keep their order.
W: the coordinator's decisions, under Rob's standing instruction, on the review of #320.
N: immersion superseded by bench.md 261207 "An immersion objective fills nothing" (Rob's preference).
