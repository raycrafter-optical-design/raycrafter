# return_pass log

Decisions behind `return_pass.md` (format: README "Maintaining these docs").

### 261225 Send the light back through the same lenses: a rule and generated elements (#588, #565)
D: `OS.return_passes` (agreed with the operator) holds the mirror and how many elements are met again;
the return elements are ordinary elements, made again after every edit. Edits run on the light's first
way alone, then the bench is put back together (`c.return_pass_edits`), behind one guard on OM's methods.
W: every trace, drawing and export works as it is. General links between elements (Zemax's pickups) need the
user to keep signs and order right, and each edit rule would have to know them. Return elements
that are not in `OS.elements` would need new code in every reader. Letting the edit rules see both
passes made a drag swap a lens with itself.

### 261225 What stands behind a return pass keeps its place on the bench (#588)
D: it keeps its distance from where the passes part (the element in front of the run, seen on the way
back), unless the gap behind the return pass is locked or there is no such element.
W: in the user's file (evaluation#5) the detector arm is fixed and the relay moves; its two configurations agree
to 1e-9 mm with this rule. Keeping the gap to the last return element would drag the arm with
every focus change.

### 261225 What cannot be met twice is refused (#588)
D: scanners, curved mirrors, datasheet objectives, given aberrations, cage cubes, live instruments, a second
return pass, and any edit that would make one of the run. An edit asked of a return element acts on the part, except
the stop, which is refused with the element to choose instead.
W: each would be nearly right: a scanner's angle on the way back differs, an objective's surrogate
works one way. A stop on the way back would aim rays at the wrong meeting.

### 261225 A tolerance analysis of a return pass is refused until it can give both passes one error (#588)
D: `tolerancing_unavailable_reason` says so and names releasing as the way to go on with separate parts.
W: treated as two parts, a decentred relay lens would get two independent errors: a wrong budget that
looks right.

### 261225 The guards moved out of `c.model` (#588)
D: `c.model_guards` has `edits_fields`, `keeps_instruments`, `edits_instruments` and `follows_return_pass`.
W: `c.model` was over 1000 lines, and the guards are one subject. `c.model` is still 1080: one wrapper per
edit, the front the rest of the code calls.

### 261225 A part met twice has one set of errors; the tolerance analysis is no longer refused (#588)
D: `perturbed` derives the way back's errors from the parts'. The return mirror's tilt is left out and
every result says so. Supersedes "A tolerance analysis of a return pass is refused".
W: with the mirror at a focus a relay lens's decentre cancels; two independent errors gave 82 um for
0.01 um. A new error kind for one mirror needs a default tolerance, which is the operator's choice.

### 261225 In the window a return element stands for its part (#588)
D: selecting one selects the part on the first pass; its menu is the part's. The way back is drawn
unfolded behind the mirror on a wash, dashed. There is no command to change how far back: undo, or a new mirror.
W: two sets of controls for one lens invite the thought that they differ. Hiding the way back would hide
where the rays go.

### 261225 The tilt of the mirror that sends the light back is a tolerance, 10' (#588)
D: the operator's decision: +-10 arcmin about x and y, the figure for parts in Thorlabs mounts (#259). One value
for the design, saved only with a return pass or when changed. Supersedes what "A part met twice has one
set of errors" says of the mirror.
W: the light turns by twice the tilt, which no relay lens's error does. Turning the parts behind instead
would turn the image plane with them.

### 261225 The window has no "Release the return pass"; the folded view says what is what (#588)
D: the operator's decisions after testing. The command is gone from the Edit and right-click menus;
`release_return_pass` stays for scripts and agents. Refusals say to delete the return mirror instead. The
folded view tags the image plane and the return mirror, and hatches the back of every mirror.
W: release left a mirror-image copy of the lenses on the bench, which no user has a reason to want; undo
and deleting the mirror are enough. In the folded view the operator took the mirror for the image plane.

### 261225 The return mirror's tilt is a field of the mirror, not its angle of incidence (#588)
D: `PlacedMirror.tilt_deg`, 0 to 5 degrees, only at `incidence_deg` 0. The window shows it in the angle box.
W: an incidence turns the axis, and `fold_path`, the files and the drawings all follow it; the lenses met again
do not. One number with two meanings would need every reader to ask whether a return pass exists, and a
ZMX read back has none. A field of `ReturnPass` would be lost by a release or a ZMX.
The limit is a choice: the trace is exact at any tilt, but at 5 degrees a mirror in the focus of f = 100 mm
puts the beam 17 mm off the axis, past a 1-inch lens.

### 261225 A fold mirror's angle still starts at 5 degrees (#588)
D: `INCIDENCE_RANGE_DEG` stays 5 to 85, with 0 apart.
W: the trace would allow less, but nine tests pin the refusal, and a fold at 2 degrees (the axis turns) would
be taken for a return mirror tilted by 2 (it does not), which gives other rays.

### 261226 A beam splitter cube ends the way back (#592)
D: a cube the light leaves another way than it came is the first element of the run by rule, and what is behind keeps its
distance from the cube, not from the element in front of the run.
W: behind it the light stands beside the bench, on the cube's own side; keeping it on the element in front would slide the
detector arm along the light when an unrelated lens in the incoming beam moves.
X: a second kind of rule with a "cube id": the diagonal's two settings already say it.
