# optomech decision log

### 261219 Cubes from vendor STEP files, read offline (#450)
D: six Thorlabs cubes (C4W, DFM05R1, DFM1, DFM1L, DFM2, DFM32R1) become bench parts. A script
reads their STEP files once and packages a mesh, cuts and the light's channels; the STEP files
are not shipped. Rob's decision.
W: building cubes from apertures was needless work; the light really is clipped by their bores.

### 261219 Realistic clipping; only orientations the light can use (#450)
D: every opening the light meets inside a cube clips it with its true outline. Only
orientations where the light enters and leaves through open bores are offered. A C4W holds an
optic in a made-up clip. Rob's decisions.

### 261219 A cube on the bench is a live instrument of three elements (#450)
D: a cube is a live instrument: a front section (its openings up to the optic), the optic (a
fold mirror, or a 45-degree tilted window for a dichroic the light passes, or none), and a back
section. Only the section is a new element type; folding, drawing of the optic, ZMX and undo
come with the existing elements. Rob agreed, provided the cube is one thing to the user.
W: a new element that itself folds the light would have touched every place that knows fold
mirrors (about 110).
