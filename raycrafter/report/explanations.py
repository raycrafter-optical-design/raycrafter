"""Plain-language explanations of each analysis plot, shown by the report's "?" buttons.

Each entry is plot key -> (heading, list of paragraphs). The paragraphs may contain simple
HTML (<b>, <i>). Kept separate from the page code so the wording is easy to find and edit,
and so the GUI can reuse it later.
"""

EXPLANATIONS = {
    "spot": (
        "Spot diagram",
        [
            "Where a bundle of rays lands on the image plane, seen face-on. Each dot is one ray; the "
            "picture is centred on the middle of the cloud so you can judge its size and shape.",
            "A <b>small, round, tight</b> cloud means a sharp focus. Comet or fan shapes point to "
            "off-axis aberrations such as coma.",
            "The <b>dashed grey circle</b> is the Airy disk, the smallest spot even a perfect lens can make "
            "because of diffraction. If the cloud sits inside it, the system is <i>diffraction limited</i>.",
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
            "beside the sensor.",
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
            "The <b>dashed grey line</b> is the Airy radius, the diffraction limit. A curve that dips "
            "below it is diffraction limited at its best focus. A narrow dip means a shallow depth of focus.",
        ],
    ),
    "mtf": (
        "Modulation transfer function (MTF)",
        [
            "How much contrast the lens keeps at each level of fine detail. The horizontal axis is spatial "
            "frequency (cycles per millimetre at the image; high numbers are fine detail). The vertical axis "
            "is the contrast that survives, from 1 (perfect) down to 0 (detail is lost).",
            "The <b>dashed grey curve</b> is the diffraction limit, the best any lens could do for this "
            "aperture. The closer the blue (tangential) and orange (sagittal) curves lie to it, the better the "
            "lens.",
            "Tangential and sagittal refer to detail oriented across and along the line to the field centre; "
            "when they split apart the image is astigmatic.",
        ],
    ),
    "ray_fan": (
        "Ray fan",
        [
            "Shows where each ray across the aperture lands relative to the chief ray (the ray through the "
            "centre of the pupil). The horizontal axis is the position of the ray in the pupil, from one edge "
            "(-1) to the other (+1). The vertical axis is how far from ideal it lands, in micrometres.",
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
            "Where the best focus lies for beams arriving at different angles. The vertical axis is the beam "
            "angle from the axis; the horizontal axis is how far the best focus is from the current image plane "
            "(zero is on the green line, negative is in front of it).",
            "A flat detector can only be at one distance, so the further these curves bend away from the "
            "green line, the more out of focus the edges of the field are when the centre is sharp.",
            "Blue (tangential) and orange (sagittal) separating from each other is astigmatism. The dashed "
            "horizontal line, when present, marks the selected field's angle.",
        ],
    ),
    "footprint": (
        "Footprint on the image plane",
        [
            "The image plane seen face-on, with everything drawn <b>where it really lands</b> (the "
            "spot diagram instead centres each field on itself). The design's fields are in their "
            "colours, each with a ring around its chief ray, the central ray of the beam.",
            "The <b>darker grey line</b> is the path of the chief ray as the selected field is swung "
            "up and down, with the whole spots along the way. The <b>pale grid</b> is where the "
            "chief ray goes as it is scanned in x and y together, like a two-mirror scanner: its "
            "width and height are the <b>field of view</b> in this plane, and a bowed grid shows "
            "distortion. A teal outline is the detector.",
            "Beams swing about the point where they cross the source plane, so put the source plane "
            "at a scanner; while the fields fill the aperture stop they swing about the stop.",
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
            "Blue corners outside the grey ones is <i>pincushion</i> distortion; inside them is "
            "<i>barrel</i> distortion. Distortion moves image points without blurring them.",
            "The grey grid is scaled by the magnification (or, for beams, the focal length) measured "
            "next to the axis on the image plane. Each image point is that of the chief ray: the "
            "central ray of a beam, or from an object point the ray aimed at the centre of the "
            "first lens. A missing point means its chief ray is blocked.",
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
