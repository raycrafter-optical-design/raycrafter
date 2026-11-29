# catalog: lens catalogues, lens selection, user parts

## Scope
`l.catalog` `l.thorlabs` `l.selection` `l/data/` (packaged `thorlabs.json.gz`), `c.user_parts`,
`scripts/make_thorlabs_catalog.py`.
Tests: unit `test_lenscatalog` `test_lens_selection` `test_part_metadata`; gui
`test_lens_browser`. A test checks the catalogue is in the wheel (dev.md).

## Map
- `l.catalog`: `CatalogEntry`; `read_packaged_catalog`; category constants (`ACHROMATS`,
  `SPHERICAL_LENSES`, `UNCOATED`, ...).
- `l.thorlabs`: Thorlabs records -> `CatalogEntry` (coating, category, mount); `load_lenses`.
- `l.selection`: filtering and grouping for the lens browser: `LensFilter`, `search_catalog`,
  coatings, focal-length and diameter spans, tree order.
- `c.data_folders`: `default_data_folder`, where user parts and mounts are saved.
- `c.user_parts`: asms (may hold apertures; listed under "lenses") saved by the user as JSON
  (`raycrafter-part` v1) in the platform data
  folder (`default_parts_folder`); save/load; inserted like a catalogue lens.
- `scripts/make_thorlabs_catalog.py`: builds the packaged file from the full decoded catalogue
  (drops cylindrical lenses).

## Rules and pitfalls
- `l` must import without Qt or the GUI (`from raycrafter.lenscatalog import thorlabs`).
- Aspheres are in the data but not offered until `LensSurface` can represent them (#2).
- Coating variants share prescriptions (hence the 27x compression).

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
