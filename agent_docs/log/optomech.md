# optomech decision log

### 261219 Cubes from vendor STEP files, read offline (#450)
D: six Thorlabs cubes (C4W, DFM05R1, DFM1, DFM1L, DFM2, DFM32R1) become bench parts. A script
reads their STEP files once and packages a mesh, cuts and the light's channels; the STEP files
are not shipped. Rob's decision.
W: building cubes from apertures was needless work; the light really is clipped by their bores.

### 261219 Realistic clipping; only orientations the light can use (#450)
D: every opening the light meets inside a cube clips it with its true outline, but never
narrower than the cube's bore (261220). Only
orientations where the light enters and leaves through open bores are offered. A C4W holds an
optic in a made-up clip. Rob's decisions.

### 261219 A cube on the bench is a live instrument of three elements (#450)
D: a cube is a live instrument: a front section (its openings up to the optic), the optic (a
fold mirror, or a 45-degree tilted window for a dichroic the light passes, or none), and a back
section. Only the section is a new element type; folding, drawing of the optic, ZMX and undo
come with the existing elements. Rob agreed, provided the cube is one thing to the user.
W: a new element that itself folds the light would have touched every place that knows fold
mirrors (about 110).

### 261220 The bore limits the light; dichroics are coated (#450)
D: nothing in a cube clips narrower than its internal bore: the holder, the C4W's clip, the
DFM05T1 insert and the optic are made so as not to. Each part's bore diameter is a stated
number, measured from its STEP file; where a path's two ports differ, what lies between clips
no more than the straight line from one port's bore to the other's. A dichroic the light passes has a generic
anti-reflection coating. Rob's decisions.
W: clipping by the holder's swept edges was not what happens in use, and cost up to 20 traced
surfaces a cube.

### 261223 Save ZMX writes a cube's openings as round apertures (#471)
D: each opening goes to the .zmx as the largest circle inside it, with no user-defined aperture (.uda) file, as
for scanner plates (log/files.md, 261221 #451).
W: light along the axis loses nothing: in every packaged part and orientation the openings together leave exactly
the narrowest circle, since the outlines that are not round stand beside round ones. A passing dichroic shifts the
beam sideways: 0.5 % of a beam wider than the bore is then lost in the DFM1L/M, 0.01 % or less in the others.
