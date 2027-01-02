"""Plain-language explanations of each analysis plot, shown by the report's "?" buttons.

Each entry is plot key -> (heading, list of paragraphs). The paragraphs may contain simple
HTML (<b>, <i>). Kept separate from the page code so the wording is easy to find and edit,
and so the GUI can reuse it later.
"""

EXPLANATIONS = {
    "evaluation_plane": (
        "At the evaluation plane",
        [
            "The plots of this section are worked out at the <b>evaluation plane</b>, a plane "
            "chosen along the axis, instead of at the image plane: what the light is doing there, "
            "such as at the intermediate image of a relay or 1f behind a scan lens.",
            "The design is cut off at the plane. The elements behind it are left out, as the "
            "light has not reached them yet, but a stop behind it still sets which light is "
            "traced (the rays are aimed through it). The plane is flat, in the medium of the gap "
            "it is in; the curved image surface and the detector stay with the image plane.",
            "Where the light is collimated at the plane, the plots say so, as for a collimated "
            "output. The rest of this report is of the image plane.",
        ],
    ),
    "colour_spot": (
        "Spot at all wavelengths",
        [
            "Where the selected field's rays land on the image plane at <b>every wavelength</b> "
            "of the design, drawn together about the middle of them all.",
            "The <b>combined RMS radius</b> takes in all of them, with each wavelength given the "
            "same power. <b>Lateral colour</b> is how far apart the wavelengths' own middles "
            "are: it grows off the axis and shows as coloured edges.",
        ],
    ),
    "colour_mtf": (
        "Polychromatic MTF",
        [
            "How much contrast is left in fine detail when the light holds <b>every wavelength</b> "
            "of the design, each with the same power: 1 is full contrast, 0 none.",
            "Both kinds of colour error lower it: wavelengths focusing at different distances, "
            "and landing in different places. The dashed curve is the <b>diffraction limit</b>, "
            "the same apertures with no aberrations at all.",
            "Where the aberrations are too large for a diffraction MTF it is the <b>geometric "
            "MTF</b>, from where the rays of every wavelength land (see the MTF).",
        ],
    ),
    "focal_shift": (
        "Focus shift with wavelength",
        [
            "Glass bends short wavelengths more than long ones, so each colour has its <b>best "
            "focus</b> at a different distance. The curve gives it, measured from the image "
            "plane; the dots are the design's own wavelengths.",
            "A single lens gives a steep curve (about its focal length over its Abbe number "
            "from blue to red). An <b>achromat</b> bends the curve back, so that two colours "
            "share one focus.",
        ],
    ),
    "two_photon": (
        "Two-photon spot",
        [
            "Two-photon excitation goes as the <b>square</b> of the light's intensity, so it "
            "happens only close to the focus. The sizes are the full widths at half maximum "
            "(<b>FWHM</b>) of that square: across the light (x and y) and along it (z). Under an objective the z size "
            "is the depth resolution of the microscope.",
            "Beside them are the best sizes this light could give, in a lens with no aberrations. "
            "If yours are close to those, only a wider beam at the objective (a higher "
            "<b>NA</b>) makes the spot smaller. If they are larger, the lenses are the cause.",
            "Makers and papers quote the FWHM of an objective whose whole aperture is evenly lit. "
            "Where the objective's NA is stated that is given too: a Gaussian beam that does not "
            "overfill the objective makes a larger spot.",
            "The beam's polarisation counts: at high NA the spot of linearly polarised light is "
            "longer along the polarisation. Pulses are taken at their central wavelength.",
        ],
    ),
    "two_photon_scan": (
        "Two-photon spot across the scan",
        [
            "The same sizes (FWHM) as the beam is scanned; dashed, those of a lens with no aberrations.",
            "The <b>signal</b> is for the same laser power, 1 in the middle of the scan. That of a "
            "<b>large object</b>, bigger than the spot, falls mostly where light is cut off, as "
            "the square of what is left. That of a <b>tiny object</b> falls wherever the spot is "
            "spread out too.",
        ],
    ),
    "two_photon_images": (
        "Simulated 2-photon images",
        [
            "What a lower Strehl ratio costs depends on what you image. Here three invented samples are "
            "imaged with the light of this design: <b>cell bodies</b> 30 µm across, labelled "
            "as with a calcium indicator (a bright rim round a dark nucleus), <b>dendrites</b> "
            "1 to 3 µm thick with spines, and <b>axons</b> of 0.5 to 1 µm.",
            "Each <b>picture</b> is nine separate fields of view, one at each of nine positions of the "
            "scan. They show different pieces of the same sample, chosen to be equally bright, on one "
            "scale of brightness: the scan is what makes some dimmer and less sharp. Click it to see it larger.",
            "The <b>maps</b> give the mean brightness of the structures in the focal plane, for the same "
            "laser power, in % of the brightest position. Aberrations spread the light: a cell body "
            "is large enough to catch most of what is spread, an axon is not.",
            "The <b>graph</b> has the same numbers against the Strehl ratio, without what is lost "
            "where light is cut off. A tiny bead would lose more than the axons: it goes as the "
            "square of the Strehl ratio.",
            "Twice the laser power gives four times the signal, so a dim corner can be made bright "
            "again, as far as the tissue bears it. The blur stays.",
            "Not counted: scattering and absorption in the tissue, noise, bleaching, saturation, and light lost "
            "on the way to the detector.",
        ],
    ),
    "psf": (
        "Point spread function (PSF)",
        [
            "The image of a single point of light, with diffraction: what the system makes of a "
            "star. A perfect system gives the <b>Airy pattern</b>, a bright disc with faint rings; "
            "the dashed circle is the radius of its first dark ring.",
            "The <b>Strehl ratio</b> is the brightness of the peak compared with that of a "
            "perfect system of the same aperture: 1 is perfect, and 0.8 or more counts as "
            "<b>diffraction limited</b>. The <b>RMS wavefront error</b> is how far the wavefront "
            "is from a sphere, in waves. With a <b>Gaussian</b> beam each part of the aperture counts by "
            "its brightness, and the perfect system is lit the same way; the dashed circle stays that of "
            "an evenly lit aperture.",
            "Both are for the current image plane: defocus lowers them.",
            "Light that leaves <b>collimated</b> (a beam expander) has no image: its PSF is then the "
            "<b>far field</b>, an angle, as a perfect lens behind the design would show it (Zemax's "
            "afocal image space). The Strehl ratio <b>refocused</b>, given where it is higher, is the "
            "best that taking out a slight divergence can give.",
            "There is no PSF where the image plane is so far from a focus, or the aberrations so "
            "large, that the wavefront changes too fast for a diffraction calculation. The RMS "
            "wavefront error is still given, and the Strehl ratio as <b>≈ 0 (&lt; 0.01)</b> where it "
            "is surely that small, or as a bound (e.g. &lt; 0.03): twice what the rays bring within an "
            "Airy radius of the brightest place, over what a perfect image has there.",
        ],
    ),
    "wavefront_map": (
        "Wavefront map",
        [
            "How far each part of the wavefront arriving at the image lags behind or runs ahead "
            "of a perfect spherical wave converging on the point where the chief ray lands: the "
            "<b>optical path difference</b> (OPD), in waves, across the pupil. White is no "
            "error; red and blue are errors of opposite sign.",
            "Nothing is taken away, as in Zemax: a <b>bowl</b> means the image plane is out of "
            "focus, a <b>tilt</b> that the image is not centred on the chief ray, a "
            "<b>saddle</b> astigmatism and a lopsided pattern coma. P-V is the largest "
            "difference, RMS the typical one; the RMS without tilt is the one the Strehl ratio "
            "depends on.",
            "A <b>collimated</b> output is compared with a flat wave.",
        ],
    ),
    "zernike": (
        "Zernike terms",
        [
            "The wavefront map broken into the first 21 <b>Zernike polynomials</b>, the standard "
            "shapes of a wavefront over a round pupil, each with its own coefficient in waves. "
            "They are in Noll's order and normalised so that each coefficient is that shape's "
            'own RMS, as Zemax\'s "Zernike Standard Coefficients" and adaptive-optics '
            "software give them.",
            "Terms 1 to 4 (piston, tilt and defocus) say where the image plane is, not how good "
            "the lenses are: move the image plane and they change. Term 11 is spherical "
            "aberration, 7 and 8 coma, 5 and 6 astigmatism. The <b>residual</b> is what the 21 "
            "terms leave out.",
            "They are only worked out for a whole round pupil: with vignetting, an aperture "
            "that cuts the beam, a central obstruction or an overfilled scanner with corners the "
            "shapes are no longer independent, and the card is left out.",
        ],
    ),
    "opd_fan": (
        "OPD fan",
        [
            "The wavefront error (as in the wavefront map) along two lines across the pupil: "
            "<b>tangential</b>, in the plane of the field angle, and <b>sagittal</b>, across "
            "it, at every wavelength of the design.",
            "A curve that rises as the square of the pupil coordinate is defocus; as its fourth "
            "power, spherical aberration. Curves for different wavelengths that part are "
            "chromatic aberration. Under about a quarter of a wave everywhere is diffraction "
            "limited (Rayleigh).",
            "It is the wavefront version of the ray fan: the ray fan's error follows the slope "
            "of this curve, with the opposite sign.",
        ],
    ),
    "encircled_energy": (
        "Encircled energy",
        [
            "The share of the light of one point that falls within a circle of each radius, "
            "centred on its image: what a <b>pinhole</b>, a <b>fibre core</b> or a "
            "<b>detector pixel</b> of that size would collect.",
            "<b>Diffraction</b> comes from the PSF, <b>geometric</b> from where the rays land "
            "(close to it once the spot is several Airy radii across), and the <b>diffraction "
            "limit</b> is a perfect lens with the same pupil on the same image, uniformly lit: the "
            "Airy curve on the axis, and lower off it, where the pupil is seen obliquely, the image "
            "is tilted to the beam and the lenses may cut it. "
            "With an obstruction in the beam it is a perfect lens with the pupil as it is lit: "
            "the same shadow, vignetting and apodisation, without aberrations. The dotted line "
            "is the Airy radius, within which a perfect, unobstructed lens puts 84 % of the "
            "light (with a Gaussian beam, the equivalent Airy radius).",
            "Specifications often quote the radius holding 80 %: the subtitle gives it.",
        ],
    ),
    "incident_angles": (
        "Angle of incidence against image height",
        [
            "The angle at which light meets the image, for the chief ray (the centre of the "
            "beam) and the rays at the top and bottom of the pupil, as the field is swung "
            "from the axis to its largest angle. It is measured from the normal of the image "
            "surface; positive means heading away from the axis.",
            "If the chief ray meets the image square on (0) at every height, the design is "
            "<b>telecentric</b> in image space: the image does not grow or shift as it goes "
            "out of focus, and every point sends light at the same angles, which matters to "
            "sensors whose pixels accept light only from near the normal. Put the stop (or the "
            "beams' pivot) at the front focal point of the lenses after it to get there.",
        ],
    ),
    "seidel": (
        "Seidel coefficients",
        [
            "The five <b>third-order</b> (primary) aberrations, S1 spherical, S2 coma, S3 "
            "astigmatism, S4 field curvature (Petzval) and S5 distortion, and the two "
            "<b>chromatic</b> ones, axial (CL) and lateral (CT) colour, worked out from two "
            "paraxial rays: one from the edge of the pupil and one from the edge of the field. "
            "Each surface's bar is its share; the sums at the right are the design's.",
            "This is how a design is understood and improved: a large bar of one sign on one "
            "surface, cancelled by others of the opposite sign, shows where the aberration comes "
            "from and what corrects it. Bending a lens changes S1 and S2, not S4; moving the stop "
            "changes S2, S3 and S5, not S1.",
            "They are approximations, good for small apertures and fields; the traced plots "
            "show the real aberrations. The <b>mm | waves</b> switch shows the whole card in "
            "mm (the S, as Zemax gives them) or as the wavefront coefficients in waves: W040 = "
            "S1 / 8 is the spherical aberration at the rim of the pupil. Ideal lenses have no "
            "surfaces to give them, so a design with one gets none.",
        ],
    ),
    "wavefront_vs_field": (
        "Strehl ratio and wavefront error against field angle",
        [
            "How close to perfect the image is across the field of view, for each wavelength. "
            "Above the dashed line at a <b>Strehl ratio of 0.8</b> the image is diffraction "
            "limited; below, aberrations show.",
            "The <b>RMS wavefront error</b> says the same in waves (about 0.075 at the limit) and "
            "still means something where the Strehl ratio is tiny. A hollow marker means part "
            "of the light is cut off at that angle. Where the aberrations are too large to work "
            "the Strehl ratio out, it is drawn at 0 if it is surely below 0.01 (see the PSF).",
            "A <b>collimated</b> output (as from a beam expander) forms no image, but its "
            "wavefront can still be judged: it is compared with a flat one, and the Strehl "
            "ratio is that of a perfect lens focusing the light.",
        ],
    ),
    "scan_map": (
        "Quality over the scan",
        [
            "How good the image is at every pair of scan angles, both signs of each, at the "
            "wavelength stated. Each cell is the field at the angles of its middle; hover for "
            "its numbers. The fields of the design do not set the grid.",
            "A framed cell is <b>diffraction limited</b>: a Strehl ratio of 0.8 or more, or an RMS "
            "wavefront error of about 0.075 waves or less. Light colours are good in both maps, and "
            "the Strehl ratio's always run from 0 to 1. A missing corner means part of the light is "
            "cut off there.",
            "The image plane is flat and stays where it is, so a curved or tilted focus counts as "
            "error here. The plots against scan angle follow one line of this map: the row, or "
            "column, where the slow scanner stands.",
        ],
    ),
    "vignetting": (
        "Vignetting and relative illumination",
        [
            "<b>Transmitted</b> is the share of the selected field's light that reaches the image "
            "plane at each field angle. The thin curves show which lens rim or aperture "
            "stops the rest.",
            "<b>Relative illumination</b> is how bright the image of an evenly bright scene is "
            "there, compared with on the axis, with the aperture filled. It falls off even with "
            "nothing cut off: for a thin lens as cos⁴ of the angle. Distortion and the focus "
            "of the image plane change it, and it can rise above 100%.",
            "With <b>scanning mirrors</b> it is the brightness of a scan at an even rate, with "
            "the beam as wide as it is set: the power that gets through, over the area the scan "
            "covers. Where the spot moves more slowly the image is brighter.",
            "Losses in the glass and at surfaces are not included (see Glass and coating "
            "transmission). There is "
            "no relative illumination for a collimated output, which forms no image.",
        ],
    ),
    "transmission": (
        "Glass and coating transmission",
        [
            "The share of the light that gets through the lenses along the central ray of the "
            "selected field. Light is lost by <b>reflection</b> at each surface and by "
            "<b>absorption</b> in the glass. It is not the share of a field's light that reaches "
            "the image: see Light delivered for that.",
            "Uncoated and cemented surfaces reflect as their refractive indices say, at normal "
            "incidence. A coated surface is taken to reflect the limit its vendor publishes for "
            "the coating, within the coating's range: an <b>assumption</b>, as a real coating "
            "varies with wavelength and angle. Outside the range it is treated as uncoated.",
            "A lens whose coating is not known (an imported one, say) is taken as uncoated unless "
            "you give it a coating: select it and choose one at the top of the window.",
            "Light cut off by lens rims and apertures is not counted here.",
            "A microscope <b>objective</b> is not counted unless you tick the box: its coatings are "
            "rarely known, and taken as bare glass it would hide the losses in the rest. The "
            "objective is a known one, or the elements from the back aperture you marked to the "
            "sample.",
        ],
    ),
    "polarisation": (
        "Polarisation along the central ray",
        [
            "The state of the light behind each <b>wave plate</b>, <b>polariser</b>, <b>beam splitter "
            "cube</b> and its share that is left, for each wavelength. Angles are from +x (away from "
            "you in the side view) towards +y (up). Behind a fold they turn with the light's path.",
            "Circular light is <b>right-handed</b> if its field turns clockwise for an eye that the "
            "light comes to.",
            "A plate met twice, going in and on the way back from a mirror, has the same angle both "
            "times. A quarter-wave plate at 45 degrees then acts as a half-wave plate: linear light "
            "comes back turned by 90 degrees, and a polarising cube sends it out of its side.",
            "A share with a range beside it depends on the phase that a mirror, cube or polariser adds "
            "between two directions of polarisation (at a mirror or cube: in the plane of the turn, "
            "<b>p</b>, and across it, <b>s</b>), which makers rarely give. For the little that a "
            "polariser or polarising cube leaks, the share is the middle of the range.",
            "Only the central ray is followed. Spots, wavefront and MTF do not depend on it.",
        ],
    ),
    "target": (
        "Light on the detector",
        [
            "Of the light each beam sends in, the share that lands on the detector (or the image "
            "plane where there is none). It is the product of three shares, and each loss is in one "
            "of them only.",
            "<b>Rays that reach it</b>: those that no lens rim, aperture or obstruction stops, that "
            "clear a named detector's housing and land on its active area. They are spread over the "
            "beam and weighed by its profile; a Gaussian beam's light is counted within its width. "
            "What of a scanned beam misses the first scan mirror counts as lost.",
            "<b>Glass and coatings</b>: what those rays keep, each at its own angles and along its own "
            "path. <b>Left by polarisation</b>: what wave plates, polarisers and beam splitter cubes "
            "leave of the light along the central ray.",
        ],
    ),
    "collection": (
        "Light delivered",
        [
            "Of the light the <b>objective</b> collects from the object, the share that reaches "
            "the detector (or the image plane where there is none): how well the optics behind "
            "the objective carry the light, e.g. fluorescence, to it.",
            "The object is a disc as wide as the farthest field point, sampled evenly over its "
            "area, not at the drawn points. Each point emits equally in all directions, as a "
            "fluorophore does. The objective is everything up to the back aperture where one is "
            "marked, else the first element: the light it lets through is the light collected.",
            "A light guide has no objective, so with one (and no back aperture marked) the share "
            "is of all the light the guide sends: what misses the first lens is lost, and that "
            "lens's glass and coatings count too.",
            "Every lens rim, aperture and black box on the way counts, and so do the edges of "
            "the detector. So do the losses in glass and at its faces: each ray loses what it "
            "does at its own angle to each face and along its own path in the glass. (Glass and "
            "coating transmission is for the central ray alone.) Where they are unknown (a "
            "black box without measured data) they are left out and the page says so.",
            "How much a maker's broadband coating reflects at an angle is <b>assumed</b>: makers "
            "publish it at normal incidence. Where it matters, the range the share can be in is "
            "given beside it.",
            "With several wavelengths the share is their mean. The rays are spread evenly and "
            "traced four times, each sampling moved at random, to give the sampling "
            "uncertainty. Scattering is not included.",
        ],
    ),
    "dispersion": (
        "Pulse dispersion",
        [
            "Glass delays some colours more than others. The <b>group delay dispersion</b> "
            "(GDD) is how much, and it lengthens a short laser pulse, which matters for "
            "two-photon microscopy.",
            "It is added up along the central ray of the selected field: each glass's group "
            "velocity dispersion, from its dispersion formula, times the length of the path in it.",
            "Only the lenses on the bench count. Paraxial lenses contain no glass; coatings, "
            "air and third-order dispersion are left out.",
        ],
    ),
    "spot": (
        "Spot diagram",
        [
            "Where a bundle of rays lands on the image plane, seen face-on. Each dot is one ray; the "
            "picture is centred on the middle of the cloud so you can judge its size and shape.",
            "A <b>small, round, tight</b> cloud means a sharp focus. Comet or fan shapes point to "
            "off-axis aberrations such as coma.",
            "The <b>dashed grey circle</b> is the Airy disk, the smallest spot even a perfect lens can make "
            "because of diffraction. If the cloud sits inside it, the system is <i>diffraction limited</i>. "
            "With a Gaussian beam the circle is the <b>equivalent Airy radius</b>: the Airy radius "
            "of an evenly lit pupil whose spot is as wide (FWHM) as the Gaussian pupil's, from "
            "how much of the beam gets through (1.10 times the Airy radius if it is cut at its "
            "1/e² radius, less if something cuts it closer in). It is not a "
            "dark ring, and ignores aberrations and obstructions.",
            "Each field (beam) is drawn in its own colour, centred on its own spot. The Airy disk and "
            "the RMS radius quoted are those of the selected field.",
        ],
    ),
    "detector": (
        "Detector",
        [
            "The <b>teal outline</b> is the sensor's active area on the image plane, seen face-on, "
            "and each dot is where one ray lands. Unlike the spot diagram, every field is drawn "
            "where it really falls.",
            "The percentage is the share of the light <i>launched</i> that lands on the active area: "
            "light cut off by a lens rim or an aperture counts as lost, as does light that arrives "
            "beside the sensor. For a detector chosen by name, so does light that meets its housing.",
            "The light is taken to be uniform across each beam or cone, with no losses in the glass. "
            "The share is good to about half a percentage point.",
        ],
    ),
    "through_focus": (
        "Through-focus RMS radius",
        [
            "How the spot size changes as the image plane is slid back and forth. The horizontal axis is the "
            "distance from the current image plane; the vertical axis is the RMS spot radius (smaller is "
            "better).",
            "The <b>green line</b> marks where the image plane is now. The <b>dotted blue line</b> marks "
            "the best focus, the lowest point of the curve. If they differ, moving the image plane to the "
            "dotted line would sharpen the image (the Autofocus button does this).",
            "The <b>dashed grey line</b> is the Airy radius, the diffraction limit of an evenly lit "
            "pupil. With a Gaussian beam it is the <b>equivalent Airy radius</b> (see the spot "
            "diagram). A curve that dips "
            "below it is diffraction limited at its best focus. A narrow dip means a shallow depth of focus.",
            "There is no curve where the light comes to no focus behind the last lens, for "
            "example when it leaves collimated.",
        ],
    ),
    "mtf": (
        "Modulation transfer function (MTF)",
        [
            "How much contrast the lens keeps at each level of fine detail. The horizontal axis is spatial "
            "frequency (cycles per millimetre at the image; high numbers are fine detail). The vertical axis "
            "is the contrast that survives, from 1 (perfect) down to 0 (detail is lost).",
            "The <b>dashed grey curve</b> is the diffraction limit, the best any lens could do for the light "
            "that gets through (where the tangential and sagittal limits differ, because something clips the "
            "beam unevenly, there is one dashed curve for each). The closer the blue (tangential) and orange "
            "(sagittal) curves lie to it, the better the lens. With a <b>Gaussian</b> beam the limit is that "
            "of a perfect lens lit the same way: its "
            "dim rim adds less fine detail.",
            "Tangential and sagittal refer to detail oriented across and along the line to the field centre; "
            "when they split apart the image is astigmatic.",
            'The <b>geometric MTF</b> (the Geometric button, or marked "geometric") is worked out from '
            "where the rays land, without diffraction, times the diffraction limit (Zemax's Geometric "
            'MTF with "Multiply by diffraction limit"). With many waves of aberration it is the MTF, '
            "and it is shown without asking where the aberrations are too large for the diffraction "
            "MTF to be worked out from the rays. Near the diffraction limit (about a wave of "
            "aberration or less) it is too high: there the diffraction MTF is the one to read. "
            "For a large spot either ends where the contrast has faded, not at the cutoff.",
        ],
    ),
    "ray_fan": (
        "Ray fan",
        [
            "Shows where each ray across the aperture lands relative to the chief ray (the ray through the "
            "centre of the pupil). The horizontal axis is the position of the ray in the pupil, from one edge "
            "(-1) to the other (+1); for a beam that overfills a scanner these are the edges of its face. "
            "The vertical axis is how far from ideal it lands, in micrometres.",
            "A perfect system gives a <b>flat line on zero</b>. A cubic S-shape means spherical aberration, a "
            "straight tilted line means the image plane is out of focus, and a curve that is not symmetric "
            "means coma.",
            "Blue is the tangential fan (rays in the plane containing the axis and beam); orange dashed is "
            "the sagittal fan (rays across it).",
        ],
    ),
    "field": (
        "Field curvature",
        [
            "Where the focus lies for beams arriving at different angles, as Zemax's field curvature plot gives "
            "it: that of rays very close to the chief ray, not the best focus of the whole beam. The vertical "
            "axis is the beam angle from the axis; the horizontal axis is how far the focus is from that <b>on the "
            "axis</b>, which is always the zero (negative is in front of it). The line above the plot says how "
            "far that zero is from the image plane.",
            "A flat detector can only be at one distance, so the further these curves bend away from "
            "zero, the more out of focus the edges of the field are when the centre is sharp.",
            "Blue (tangential) and orange (sagittal) separating from each other is astigmatism. The dashed "
            "horizontal line, when present, marks the selected field's angle.",
            "It is given only for a design with a field off the axis whose light comes to a focus.",
        ],
    ),
    "footprint": (
        "Field of view on the image plane",
        [
            "The image plane seen face-on, with everything drawn <b>where it really lands</b> (the "
            "spot diagram instead centres each field on itself). The design's fields are in their "
            "colours, each with a ring around its chief ray, the central ray of the beam.",
            "The <b>darker grey line</b> is the path of the chief ray as the selected field is swung "
            "up and down, with the whole spots along the way. The <b>pale grid</b> is where the "
            "chief ray goes as it is scanned in x and y together (for scanning mirrors, the fast "
            "scanner and the next): its "
            "width and height are the <b>field of view</b> in this plane, and a bowed grid shows "
            "distortion. A teal outline is the detector.",
            "Beams swing about the point where they cross the source plane, so put the source plane "
            "at a scanner; while the fields fill the aperture stop they swing about the stop.",
        ],
    ),
    "footprint_diagram": (
        "Footprint diagram",
        [
            "Where the beam of <b>every field</b> crosses one surface of the design, seen face-on, as "
            "Zemax's Footprint Diagram: the surface is the marked back aperture, else the stop, "
            "else the front of the first lens (the window lets you choose any element, any surface "
            "of a lens, or the image plane). The colours are those of the "
            "fields at the top of the page, where fields may share one; rest on a field there to pick "
            "out its beam here, or click to hide it. A cross marks each chief ray. Only the rays round the "
            "edge of each beam are drawn, so each field is an outline (a ring) of its beam, as in "
            'Zemax; the window\'s "Fill beams" box adds the rays over the area.',
            "The <b>dark circle</b> is the surface's clear aperture. Rays outside it are drawn "
            "hollow: they are cut off there. The line above the plot gives the largest radius of "
            "any ray, the aperture diameter, and the share of the light inside it.",
            "Use it to see whether the beams fit the hardware, and how far each field walks across "
            "a lens. The extremes are the beam's edge.",
        ],
    ),
    "rms_vs_field": (
        "RMS spot radius against field angle",
        [
            "How sharp the image is across the field of view: the vertical axis is the RMS spot "
            "radius on the current image plane (smaller is better), the horizontal axis the angle "
            "of the beam, or of the chief ray from an object point. There is one curve for each "
            "wavelength of the design's fields.",
            "Each <b>dashed line</b> is the Airy radius of its wavelength on the axis, the "
            "diffraction limit. Where a curve lies below it, diffraction sets the sharpness.",
            "Each spot is measured about its own centre, so a shift of one colour against another "
            "does not count. <b>Hollow markers</b> show angles where a lens rim or an aperture cuts "
            "off some of the light, which can make a spot smaller.",
        ],
    ),
    "back_aperture": (
        "Back aperture",
        [
            "The plane of the element marked as the back aperture, seen face-on. The <b>dark "
            "circle</b> is its clear aperture. Each field's beam is drawn in its colour: an outline "
            "round the rays from the rim of the beam, and a cross at its centre.",
            "Light outside the circle is lost. The percentage is the share of each field's light "
            "that lands inside, taking the light to be uniform across the beam.",
        ],
    ),
    "pupil_walk": (
        "Beam centre against scan angle",
        [
            "Where the centre of the beam is on the back aperture as the selected field is swung "
            "up and down. A <b>flat line on zero</b> means the scanner is imaged onto this plane "
            "(they are <i>conjugate</i>), so the beam stays put and only changes its angle.",
            "A sloping line means the beam walks across the aperture as it scans, and light is "
            "lost towards the edges of the field. Beams swing about where they cross the source "
            "plane (or about the aperture stop while the fields fill it).",
            "The scan angle is the <b>optical</b> one, of the beam to the axis. A scan mirror "
            "turns half of it.",
        ],
    ),
    "pupil_power": (
        "Power against scan angle",
        [
            "How much light there is as the selected field is swung up and down. With a "
            "<b>scanning mirror</b> and a Gaussian beam, the dashed line is the share of the whole "
            "laser that comes off the mirror: the laser stands still while the mirror turns, "
            "so more of it is caught at one end of the scan than at the other.",
            "The solid line is the share inside the back aperture (all that reaches it, if it "
            "has no size set), of the laser's power with a mirror, else of the beam's light. "
            "Losses in the glass and its coatings are not counted here.",
        ],
    ),
    "beam_crossing": (
        "Where the beams cross",
        [
            "A scanning system tilts a beam about the source plane (e.g. a scan mirror). Behind "
            "the lenses the tilted beams cross one another. Where they cross, the beam <b>stays "
            "still</b> and only changes its angle: that is the place for an objective's back "
            "aperture. For a telescope it is the exit pupil.",
            "In an ideal <b>4f relay</b> the source plane is on the front focal point F of the "
            "first lens, the second lens's F is on the first lens's back focal point F′, and "
            "the beams cross at F′ of the second lens. The first table shows how far each plane "
            "is from that; a lens made of several parts counts as one when they are an assembly.",
            "Autofocus puts the image plane on the image of the source plane, which is where "
            "beams <i>near the axis</i> cross. Beams at larger angles cross elsewhere in real "
            "lenses (<i>spherical aberration of the pupil</i>), as the second table lists.",
            "The right plot shows how far the beam's centre is from the on-axis beam's at each "
            "scan angle, on the image plane, on F′, and on the plane where it moves least. A "
            "flat line on zero means the beam does not move there.",
        ],
    ),
    "focal_rays": (
        "Rays at focus",
        [
            "A close-up side view of the rays crossing near the image plane (the green line), for "
            "every wavelength of the design, each in its colour. The horizontal axis is the distance "
            "from the image plane, the vertical axis the height, on its own, much finer, scale. "
            "Heights are measured from one central ray, so a colour that lands higher than another "
            "shows <i>lateral colour</i>.",
            "Each <b>pale line</b> is the best focus of its wavelength: where the whole beam's spot "
            "is smallest. Lines apart are <i>axial colour</i>. Rays from the rim crossing short of "
            "those from the middle are <i>spherical aberration</i>; a lopsided bundle off axis is "
            "<i>coma</i>.",
            "Only the rays in the plane of the side view are drawn. Off axis the best focus, which "
            "uses the whole beam, need not be where these cross (e.g. with astigmatism).",
        ],
    ),
    "grid_distortion": (
        "Grid distortion",
        [
            "How a square grid on the object comes out in the image, seen face-on. The <b>dashed grey "
            "grid</b> is a perfectly scaled copy of the object grid; the <b>blue grid</b> shows where "
            "its points really land. The corners of the grid are as far from the axis as the "
            "farthest object point.",
            "With beams the grid is one of field angles, equally spaced in x and y, out to the most "
            "oblique beam. The perfect copy then follows the rule <b>f-tan θ</b> (an ideal camera "
            "lens; the report's choice) or <b>f-θ</b> (an ideal scan lens).",
            "If the light <b>leaves collimated</b> (a relay or beam expander) there is no image to "
            "measure: the plot then shows the <b>directions</b> the rays leave in, against the "
            "directions they came in at, scaled by the angular magnification. This is what Zemax "
            "calls the afocal image space. The same goes for an object imaged at infinity, as by "
            "an infinity-corrected objective: there the directions are compared with the heights "
            "of the object points, scaled by one over the focal length.",
            "Blue corners outside the grey ones is <i>pincushion</i> distortion; inside them is "
            "<i>barrel</i> distortion. Distortion moves image points without blurring them.",
            "The grey grid is scaled by the magnification (or, for beams, the focal length) measured "
            "next to the axis on the image plane. Each image point is that of the chief ray: the "
            "central ray of a beam, or from an object point the ray aimed at the centre of the "
            "first lens (while the fields fill the aperture stop, through the centre of the "
            "stop). A missing point means its chief ray is blocked.",
        ],
    ),
    "distortion": (
        "Distortion against field",
        [
            "The vertical axis is the height of an object point above the axis; the horizontal axis is "
            "how much further from the axis its image lands than it would without distortion, in "
            "percent.",
            "Positive values are <b>pincushion</b> distortion, negative values <b>barrel</b> distortion. "
            "A system free of distortion gives a line on zero. The dashed horizontal line marks the "
            "selected field.",
            "With beams the vertical axis is the field angle, and there are two curves: against "
            "<b>f-tan θ</b> and against <b>f-θ</b>. A scan lens aims for zero on the second.",
        ],
    ),
}


# The teaching overlays (``raycrafter.core.overlays``, #85), by the kind of each item: a
# heading, one line for the app's tooltips, and paragraphs for the report's notes.
TEACHING_EXPLANATIONS = {
    "chief": (
        "Chief ray",
        "Chief ray: from the edge of the field through the centre of the aperture stop",
        [
            "The <b>chief ray</b> leaves the object point (or arrives at the beam's angle) and "
            "passes through the <i>centre</i> of the aperture stop. Where it meets the image "
            "plane is where the image of that point is: it sets the image's size.",
            "Seen from in front of the lenses it heads for the centre of the entrance pupil; "
            "behind them it seems to come from the centre of the exit pupil.",
        ],
    ),
    "marginal": (
        "Marginal rays",
        "Marginal rays: from the point on the axis through the edges of the aperture stop",
        [
            "The <b>marginal rays</b> leave the object point on the axis (or a beam along the "
            "axis) and pass through the <i>edges</i> of the aperture stop. They are the widest "
            "rays that get through, so they set how much light is gathered and the cone that "
            "comes to focus: the f-number and numerical aperture.",
            "Where they cross the axis again is the image. Where they are furthest from the "
            "axis, a lens must be at least that big.",
        ],
    ),
    "stop": (
        "Aperture stop",
        "Aperture stop: the opening that limits how much light gets through",
        [
            "The <b>aperture stop</b> is the opening, a lens rim or an iris, that limits the "
            "cone of light from each object point. Choose it by right-clicking a lens or an "
            "aperture. With none chosen, an objective's back aperture, or else the front of the "
            "first lens, stands in for it.",
        ],
    ),
    "entrance_pupil": (
        "Entrance pupil",
        "Entrance pupil: the stop as seen from in front, through the lenses before it",
        [
            "The <b>entrance pupil</b> is the image of the stop formed by the elements in front "
            "of it. Light that enters it gets through the stop. The chief ray aims at its centre.",
            "It is often not where the stop is, and may be <i>virtual</i>: inside or behind the "
            "lenses, where the light only seems to go. The dashed lines carry the rays on to it.",
            "It is found with rays very close to the axis (paraxially), so the real rays drawn "
            "need not pass exactly through it.",
        ],
    ),
    "exit_pupil": (
        "Exit pupil",
        "Exit pupil: the stop as seen from behind, through the lenses after it",
        [
            "The <b>exit pupil</b> is the image of the stop formed by the elements behind it. "
            "The light arriving at the image seems to come from it, and its size and distance "
            "set the cone of light at the image.",
            "When it is very far away the chief rays leave parallel to the axis: the system is "
            "<i>telecentric</i> on that side.",
        ],
    ),
    "principal": (
        "Principal planes",
        "Principal planes P and P′: where the lenses together seem to bend the light",
        [
            "A thick lens or several lenses bend light as if at two planes. A ray parallel to "
            "the axis seems to bend once at the rear principal plane <b>P′</b> and heads for F′; "
            "a ray through F seems to bend at the front principal plane <b>P</b>.",
            "Focal lengths are measured from them. For a thin lens both are at the lens.",
        ],
    ),
    "focal": (
        "Focal points",
        "Focal points F and F′: where light parallel to the axis comes to focus",
        [
            "A beam parallel to the axis comes to focus at the rear focal point <b>F′</b>; light "
            "from the front focal point <b>F</b> leaves parallel to the axis.",
            "These are paraxial: they belong to rays close to the axis, so a real wide beam may "
            "focus a little short of F′ (spherical aberration).",
        ],
    ),
    "nodal": (
        "Nodal points",
        "Nodal points N and N′: a ray towards N leaves from N′ at the same angle",
        [
            "A ray aimed at the front nodal point <b>N</b> leaves as if from the rear nodal "
            "point <b>N′</b>, at the same angle to the axis. In air they are at the principal "
            "planes.",
        ],
    ),
    "efl": (
        "Effective focal length",
        "Effective focal length (EFL): from P′ to F′",
        [
            "The <b>effective focal length</b> is the distance from the rear principal plane to "
            "the rear focal point. It sets the scale of the image: a beam at angle θ lands "
            "EFL × tan θ from the axis.",
        ],
    ),
    "ffd": (
        "Front focal distance",
        "Front focal distance (FFD): from F to the first lens",
        ["The distance from the front focal point to the first lens's front vertex."],
    ),
    "bfl": (
        "Back focal length",
        "Back focal length (BFL): from the last lens to F′",
        [
            "The distance from the last lens's back vertex to the rear focal point: how far "
            "behind the lenses a beam from far away comes to focus. Unlike the EFL it can be "
            "measured with a ruler.",
        ],
    ),
    "working_distance": (
        "Working distance",
        "Working distance (WD): from the last element to the image plane",
        [
            "The room between the last element and the image plane, e.g. between an "
            "objective and the specimen.",
        ],
    ),
}

# Which explanation each kind of overlay uses, where it differs from its kind.
TEACHING_EXPLANATION_OF = {
    "principal_front": "principal",
    "principal_rear": "principal",
    "focal_front": "focal",
    "focal_rear": "focal",
    "nodal_front": "nodal",
    "nodal_rear": "nodal",
}


def teaching_explanation(kind: str) -> tuple[str, str, list[str]]:
    """The heading, one-line tooltip and paragraphs of an overlay of this kind."""
    return TEACHING_EXPLANATIONS[TEACHING_EXPLANATION_OF.get(kind, kind)]
