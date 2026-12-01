# catalog: lens catalogues, lens selection, user parts

## Scope
`l.catalog` `l.vendors` `l.thorlabs` `l.edmund_optics` `l.selection` `l/data/` (packaged
`thorlabs.json.gz`, `edmund_optics.json.gz`),
`c.lens_support` `c.user_parts`, `scripts/make_catalogs.py`.
Tests: unit `test_lenscatalog` `test_lens_support` `test_lens_selection` `test_part_metadata`;
gui `test_lens_browser`. A test checks the catalogue is in the wheel (dev.md).

## Map
- `l.catalog`: `CatalogEntry` (incl. coating reflectances); `LensCatalog` (all vendors, looked
  up by part number and optional vendor); `read_packaged_catalog`; category constants
  (`ACHROMATS`, `SPHERICAL_LENSES`, `UNCOATED`, ...).
- `l.vendors`: `VENDORS` (the vendor modules); `load_catalog`, what OM, `Bench` and
  transmission load: read once and shared, so never change an entry.
- `l.thorlabs`, `l.edmund_optics`: the vendor modules: records -> `CatalogEntry` (coating,
  reflectance, category, mount), `exclusion_reason` (records left out whatever their shape),
  `load_lenses`.
- `l.selection`: filtering and grouping for the lens browser: `LensFilter`, `matches_search`,
  `search_catalog` (scripts and agents), vendors, coatings, |f| and diameter spans, tree order.
- `c.lens_support`: `unsupported_reason`: can RaCr model a lens file faithfully? In `c` as it
  needs the prescription reader and glass data.
- `c.user_parts`: asms (may hold apertures; listed under "lenses") saved by the user as JSON
  (`raycrafter-part` v1) in the platform data
  folder (`default_parts_folder`); save/load; inserted like a catalogue lens.
- `scripts/make_catalogs.py`: builds each vendor's packaged file from its full catalogue (JSON),
  keeping what `unsupported_reason` accepts.

## How to add a vendor
1. `l/<vendor>.py` with `VENDOR_NAME`, `CATALOG_FILE_NAME`, `BUILD_INPUT_PATH`,
   `exclusion_reason`, `load_lenses` (map families to categories, coatings to names, ranges
   and reflectances).
2. Add it to `l.vendors.VENDORS`; run `scripts/make_catalogs.py`.
3. Update #144 with what it leaves out.

## Rules and pitfalls
- `l` must import without Qt or the GUI (`from raycrafter.lenscatalog import thorlabs`).
- Only lenses `c.lens_support` accepts are shipped: a `LensSurface` holds spheres, conics and
  even aspheres, and would silently drop a toroid, say. Missing types are all listed in #144.
- Edmund records left out by name (`exclusion_reason`): inked twins, and the aspheres whose
  file has a wrong thickness (`WRONG_THICKNESS_PARTS`). The focal length check cannot find a
  wrong thickness or asphere term: after adding aspheres, trace their on-axis spots.
- Offer every lens that can be traced, but none likely to be odd (log 261201). Thorlabs'
  fused silica lenses arrive from the full catalogue with their glass already named SILICA.
- A part number may be used by two vendors: look up with the vendor (`LensCatalog.find`/`get`).
- A packaged file's `source` block keeps only vendor, date, OL version and count (tested).
- Edmund: coating values are published limits; sources in the comment above `COATINGS`
  (their site refuses automated reading). Corning 7980 lenses trace as SILICA.
  Glass choices are to be checked in Zemax (evaluation#4). #145: Thorlabs apertures are the
  full diameter, Edmund's the clear one.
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
