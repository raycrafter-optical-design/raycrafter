"""Plain-language notes for the "?" buttons of the tolerance report (#252).

Each entry is card key -> (heading, list of paragraphs), as ``explanations.EXPLANATIONS``. The
paragraphs may hold simple HTML (<b>, <i>). The report is meant to be read on its own by
someone building the design, so every number on it is explained here in plain terms.
"""

TOLERANCE_EXPLANATIONS = {
    "tol_design": (
        "What was checked",
        [
            "Every part on the bench, and what was done to it in the simulated builds. The blue "
            "arrows show which ways a part was moved: across and along the light, and tipped. The "
            "table gives each amount. <b>Not tried</b> means the part could have that error but the "
            "analysis left it out.",
            "<b>Taken as perfect</b> means the part was never moved, so the report says nothing "
            "about how well it must be placed. A lens or mirror taken as perfect is marked NOT "
            "CHECKED, and named in a warning at the top.",
            "Parts named in <b>red</b> need a better holder than assumed; "
            "in <b>orange</b>, a holder at least as good as assumed (see <i>In plain terms</i>).",
            "An orange arrow over a gap marks the gap to make adjustable (a shim, spacer or "
            "threaded tube), with how far 95 % of builds need it moved.",
        ],
    ),
    "tol_verdict": (
        "In plain terms",
        [
            "The verdict sums up the analysis for whoever builds the design: how good a real "
            "build will be, and what to do so that it is.",
            "<b>Must do</b>: an error that, at the tolerance assumed, costs more than the design "
            "can afford, so the part needs a better holder, an adjustment, or a tighter spec; "
            "and any gap worth shimming, which comes first. The table has a row for each part: the limit "
            "of each error, what the analysis assumed, and the Strehl ratio that the worst of them "
            "costs alone. <b>Take care</b>: an error whose limit is within twice "
            "its tolerance, so a holder a little worse than assumed would be felt. "
            "<b>Relaxed</b>: errors so harmless that an ordinary holder will do. A design that is "
            "blurred before any error (a Strehl ratio below 0.1) has nothing left to lose, so "
            "none of this can be told of it.",
            "While the simulated builds are still running, the numbers are those of the builds "
            "so far; the page reloads itself as more come in.",
            "The quality of a build is its <b>worst Strehl ratio</b> over the field: 1 is a "
            "perfect image, 0.8 is the usual mark of a <i>diffraction-limited</i> one (Marechal's "
            "criterion: an RMS wavefront error of about 1/14 of a wave).",
        ],
    ),
    "tol_adjust": (
        "What to make adjustable",
        [
            "Every tolerance here is an <b>alignment error</b>: what is left in a part once it is "
            "mounted and, if it can be, adjusted. The rest of the report takes the parts as left "
            "there. This card asks what builds reach if a few parts are then set by looking at the "
            "image.",
            "Starting from the focus alone, the adjustment that helps most is added, then the next "
            "beside it, until none adds enough to be worth it. A mirror's tip and tilt count as "
            "one (an ordinary mirror mount), its turn about the light as another; a lens can be "
            "centred, and a gap set. Errors of different parts can cancel, so a few adjustments "
            "often make up for parts that are not adjustable.",
            "<b>Travel</b> is enough for 95 % of builds. <b>Set to within</b> is the coarsest "
            "setting that costs no more than 0.01, with the others at their best; the part must "
            "also stay there. The aberrations of every field are taken as measured perfectly.",
        ],
    ),
    "tol_yield": (
        "How good real builds are",
        [
            "The large yellow number is the one to quote: the worst Strehl ratio over the field "
            "that 9 builds in 10 reach or beat. Beside it: the design itself, the typical "
            "(median) build, the share of builds diffraction-limited everywhere, and how far "
            "any gap worth shimming has to move.",
            "Where the angles of mirrors matter, there are two results: after <b>coarse alignment "
            "only</b>, and after <b>fine alignment</b>. They are the same simulated builds, with the "
            "mirrors' angles made smaller, so the difference is what the alignment is worth. How "
            "far off each leaves a mirror is assumed, and can be changed in the dialog. Finer "
            "alignment may be possible, depending on skill and equipment, such as a wavefront "
            "sensor. All else on the page is for coarse alignment.",
            "Many builds are simulated, each with every error drawn at random within its "
            "tolerance (the Monte Carlo). The curve gives, for each Strehl ratio along the "
            "bottom, the share of builds whose <b>worst field</b> is at least that good.",
            "Read it from a share you want: e.g. where the curve crosses 90 %, 9 builds in 10 are "
            "at least that good. The steeper and further right the curve, the more forgiving the "
            "design.",
            "The solid curve is with the compensators set (the image plane refocused, and any "
            "gap shimmed); the dashed one, where shown, is the same builds with the image plane "
            "refocused alone and the gap left as it was built, with its own error, "
            "so the space between them is what the shim buys. The dotted line marks the design "
            "itself, as drawn.",
        ],
    ),
    "tol_ranked": (
        "Which errors cost most",
        [
            "Each error alone, at plus and minus its tolerance, with everything else perfect. "
            "The bar is how much the <b>worst Strehl ratio</b> drops for the worse of the two "
            "signs: the longer the bar, the more that error matters.",
            "<b>With compensators</b> means after refocusing and shimming the chosen gap, as on "
            "the bench. <b>Refocus only</b> is without the shim: where it is much longer, the "
            "shim is what saves the build from that error.",
            "Errors in x and y of a round design cost the same; both are listed so that each "
            "holder adjustment can be found. The table also gives what each error does to the "
            "focal plane (its tilt) and to where the image is (the shift of the axis's image).",
        ],
    ),
    "tol_holder": (
        "Holder spec",
        [
            "For each part and each kind of error: the <b>tolerance assumed</b> (from the "
            "vendor's spec or the mounting tolerance set for the design) and the <b>limit</b>, "
            "how large that error may be, alone, before the worst Strehl ratio drops by the "
            "allowed loss (0.02 unless set otherwise).",
            "A limit below the tolerance (red) means the holder or part assumed is not good "
            "enough: tighten it, or make that lens adjustable. A limit within twice the "
            "tolerance (amber) needs a holder of the quality assumed. A dash means no limit was "
            "found within 16 times the tolerance: that error hardly matters.",
            "The limits are for each error on its own. Several errors at once add up (their "
            "losses add, roughly), which is why the Monte Carlo matters for the build as a whole.",
            "The first row, where shown, is the <b>source</b>: the scanner, the input beam or "
            "the object, placed by hand. Off the axis, turned, or nearer or further from the "
            "first lens (its gap behind) than designed.",
        ],
    ),
    "tol_focal": (
        "The focal plane of real builds",
        [
            "Decentres and tilts tip the surface of best focus. The <b>tilt</b> (mrad) is that "
            "of a plane fitted through the best focus of every field; across the half-height h "
            "of the image it puts the edge of the field tilt x h out of focus (1 mrad over 5 mm "
            "is 5 µm).",
            "The <b>flatness</b> is what is left once that tilt is taken away: the field "
            "curvature, as designed plus what the errors add. Compare both with the depth of "
            "focus of your detector or sample.",
            "If the tilt matters, the detector (or sample stage) can often be tilted to match; "
            "the flatness cannot be taken out that way.",
        ],
    ),
    "tol_shim": (
        "How much the gap is shimmed by",
        [
            "With a gap as a compensator, each build has it set (with spacers or a threaded "
            "tube) to the length that gives the best image. The histogram is how far from its "
            "design length that is, over the simulated builds.",
            "Have shims or adjustment for the range shown: <i>In plain terms</i> gives the length "
            "that covers 90 % and 95 % of builds. A build outside it needs a longer adjustment, or "
            "its parts checked.",
            "A gap is changed by at most ±2 mm, and kept 0.1 mm from touching. If many "
            "builds end there, the range shown is that limit, not what they need.",
        ],
    ),
    "tol_light": (
        "Light lost in real builds",
        [
            "A lens off the axis, or a beam that misses the middle of an aperture, cuts off part of "
            "the light. The picture can stay sharp, even get sharper, while it grows dimmer: so read "
            "this beside the Strehl ratio.",
            "The first table is the share of its light that the field losing most still gets past "
            "every rim, in the design and in the simulated builds. The second is what each error "
            "costs alone, at its tolerance.",
        ],
    ),
    "tol_other": (
        "Other effects of the build errors",
        [
            "What the errors do besides blurring the image, over the simulated builds (the "
            "median build and the 9 in 10 range).",
            "<b>Image shift</b>: where the image of the axis lands, from where the design puts "
            "it; re-centre the detector or the field. <b>Chief ray angle on the axis</b>: the "
            "light at the centre of the field arrives tipped by this much (it matters for "
            "telecentric designs and for detectors that accept a narrow cone). <b>Field "
            "scale</b>: how much bigger or smaller the image is (a change of magnification or "
            "focal length). <b>Focus travel</b>: how far the detector (or the image plane; the "
            "evaluation plane where the design has a separate one, which is where builds are "
            "judged) must be moved from where the build puts it, its distance behind the last "
            "lens as designed, to the best focus. <b>Image plane position</b>: where that best focus "
            "ends up along the bench, from the design's; it also counts the gap and thickness "
            "errors (and the shim) that carry the rear of the build, so it matters for a "
            "detector fixed to the bench, not to the last lens. <b>Object focus travel</b> (a design "
            "that magnifies): each build is focused by moving the object, as one focuses a "
            "microscope; this is how far it has to be moved from where the build puts it, "
            "less what the design itself moves it (a negative figure: towards the first lens).",
        ],
    ),
    "tol_method": (
        "Assumptions and method",
        [
            "Everything the numbers on this page depend on: the fields and wavelengths traced, "
            "how image quality is measured, which errors are included and with what spread, the "
            "compensators, and what is left out.",
            "Errors left out are not zero in a real build: surface form (irregularity), glass "
            "index and its homogeneity, decentre between the two halves of a cemented doublet, "
            "coatings and stress in the mount. Allow some margin for them.",
        ],
    ),
}
