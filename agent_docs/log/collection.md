# collection log

Decisions behind `collection.md` (format: README "Maintaining these docs").

### 261207 Light delivered: of the light the objective collects, the share on the detector (#301)
D: `c.collection` gives, averaged over an evenly sampled object disc (radius of the farthest field point), of the light from isotropic points that the objective (up to the back aperture, else the first element) lets through, the share reaching the detector (else the IP), times the glass and coating losses behind the objective where known. Shown in the report (tile + card), the comparison row, the status bar, `Bench.light_delivered`, `get_light_delivered`; the old "Transmission" is renamed "Glass and coatings" (central ray). Rob, 2026-12-07: "I am only interested in counting rays that were within the collection angle of the objective ... The question is whether the optics downstream of the objective are able to funnel the collected light onto the detector."
W: the old number was one beamlet's coating loss, and the drawn fields may sample the object unevenly; the share of all 4 pi light was the first idea and is kept only in the API (`collected_of_all`), as a bigger NA is known to give more light. The back aperture marks the objective because a first element alone (an ideal lens before its iris) would count the objective's own aperture as a downstream loss.

### 261207 Stage A owns the flat layers above the tissue (2p_tissue_phantom #32)
D: `c.tissue_scattering.escaping_photons` takes `layers_above` and walks each photon through them (`through_layers`: s/p-mean Fresnel at each face, incoherent, TIR where there is no ray); light sent back re-enters the tissue displaced by its runs in the layers and scatters on. `c.scattered_collection` passes the bench's layers up to the objective's front. Coordinator, 2026-12-07, under Rob's standing instruction for routine choices.
W: one face missed the coverslip's back face: Z1 fresnel depth 0 failed (escape +7 sigma, radius D 0.035), and passes with the stack. A stack transmission weight alone overshoots (the reflected light mostly re-escapes, farther out). Stage B stays geometric, so nothing counts twice. Limitations: a far window reflects as if infinitely wide; windows are bare glass (their AR coatings are not used; see #316).

### 261208 No coverslip: the tissue's own face onto the immersion or air
D: Rob 261208: support phantoms without a coverslip. Agent's choices, open to change: traced as the coverslip stack with
no glass (`layers_above` = ((n of the SP gap, WD),)); refused only when the SP gap still holds the medium the phantom put
there (`OS.source_gap_tissue`; not its index or kind: an index-matched immersion runs, a leftover tissue medium of another index is refused); export
metadata names the layers.
W: tests: same arrivals as a 1 nm coverslip of the medium above, fates sum to 1 with escape = hemisphere Fresnel transmission
(air, water), TIR at asin(1/n).

### 261209 The footprint diagram and Detector tab show the phantom's photons
D: with a phantom, both show its Monte Carlo photons on the surface (`c.phantom_footprint`) as a density image, default
sampling (shares the kept Stage A and OBA rays); the object points' rays are left out, not overlaid (they are its emitters,
not its light). Shares are of emitted photons, geometric, as `c.scattered_collection` (equal to its `PlaceArrival`s).
W: Rob: changing the scattering changed nothing in the footprint diagram; both drew only object-point rays. N: at a
Fourier plane (the relay's back aperture) the shape barely changes with scattering, only the share does; at a field plane
(image) the halo grows.

### 261209 The phantom's scattered light drawn as a 90 % envelope (demo)
D: `c.scattered_paths`: radius holding 90 % of the photons going, up to the OBA of those collected only, behind it of those still going; symmetric about the axis (radius, not y); geometric; no fold mirrors. Agent's choice, open to change.
W: Rob: the side view showed only the ballistic light. All escaped photons in front of the objective would fill the view (most leave at angles it does not take); y percentiles would put the band inside the ballistic marginal rays at a filled pupil.
