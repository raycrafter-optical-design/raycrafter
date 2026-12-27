---
title: 4f scan systems and pupil relays
summary: Why a laser-scanning microscope needs two lenses between its scan mirror and objective.
order: 4
---

A laser-scanning microscope moves a focused spot over a specimen by tilting a laser beam with a
**scan mirror**. (Angles here are of the beam to the axis, the *optical* scan angle: twice the
angle the mirror turns.) The objective turns the beam's angle into a position: a tilted beam focuses to
one side. But the beam must also still enter the objective, through the opening at its back, the
**back aperture**. In this lesson you will:

- see what goes wrong if the scanner shines straight at the objective;
- build a relay of two lenses, one lens at a time;
- see why the relay must put an image of the scanner on the back aperture.

The scan mirror stands at the source plane, where a beam 3 mm wide leaves it straight ahead
(green), and tilted by 5° up (red) or down (blue). Every lens is ideal.

## Straight at the objective

An objective of focal length 20 mm stands about 300 mm from the scanner, with its **13 mm** back
aperture one focal length in front of it.

The straight beam goes in. The tilted beams do not: over 300 mm, a tilt of 5° carries a beam
**26.2 mm** from the axis, far outside the opening. **0%** of the red beam gets through.

![The beams on the back aperture: only the straight one enters](step:1/back_aperture)

Moving the scanner right up to the objective would help, but there is no room for it, and a
second mirror, to scan in the other direction, could not be in the same place. We need to move
an **image** of the scanner to the back aperture instead.

## The scan lens

Take the objective away. A lens of 50 mm, the **scan lens**, stands one focal length behind the
scanner, and the image plane one focal length behind the lens.

The three beams were turning about the scanner, the lens's front focal point. Behind the lens,
their central rays therefore run **parallel to the axis**, and each beam comes to a focus. The
tilted ones focus **4.37 mm** from the axis: f × tan 5°. The angle of the mirror has become the
position of a spot.

![The image plane seen face-on: where each beam focuses](step:2/image_plane)

**In RayCrafter**

- Select the scan lens and change its focal length. Where do the spots go?
- A real scan lens must focus well over this whole flat plane. See the lesson on real lenses.

## The tube lens

A second lens, of 200 mm, the **tube lens**, stands one focal length behind those foci. Each
spot becomes a parallel beam again.

The two lenses are spaced by f₁ + f₂, with the scanner at f₁ in front and the outgoing pupil at
f₂ behind: four focal lengths in all, hence the name **4f**. At that last plane:

- every beam crosses the axis at the same place, wherever the mirror points;
- the beam is **12.0 mm** wide, four times what left the mirror (f₂ / f₁);
- the scan angle has shrunk from 5° to **1.25°**, a quarter.

This plane is an image of the scanner: the two are **conjugate planes**. The scanner's tilt
happens there too, only smaller, and spread over a wider beam. Width times angle is the same
before and after. You cannot have both a wide beam and a large angle.

**In RayCrafter**

- Right-click the gaps to lock them, then move the whole relay.
- Change the tube lens to 150 mm and move it so the output is parallel again (right-click the
  gap between the lenses). How wide is the beam now, and what is the scan angle?

## The objective at the pupil

The objective is back, with its back aperture at the image of the scanner.

Now **100%** of the red beam gets in, at every angle: the beam turns about the middle of the
opening and does not move across it. The tube lens made the beam 12 mm wide, so it nearly fills
the 13 mm aperture, and the focus is nearly as small as this objective can make it.

![All three beams on the back aperture, on top of each other](step:4/back_aperture)

The spot lands **0.437 mm** from the axis: 20 mm × tan 1.25°. And because the back aperture is
in the objective's back focal plane, the central ray of the beam leaves the objective parallel
to the axis, at **0.0°**. The system is **telecentric** at the specimen: if the specimen moves a
little out of focus, the spot blurs but does not shift sideways, and every part of the field is
lit the same way.

## The objective in the wrong place

Here the objective and its aperture are 100 mm too far from the tube lens.

The beam now **walks** across the back aperture as the mirror turns, by **2.19 mm** at 5°. Only
**84%** of the red beam enters, so the picture would be darker towards its edges
(**vignetting**), and the beam that does enter is no longer centred. The central ray also meets
the specimen at **6.2°** to the axis, so moving the focus shifts the picture sideways.

![The beams on the back aperture, moved apart](step:5/back_aperture)

![How far the beam moves as the mirror turns: in place, then out of place](step:4,5/pupil_walk)

![In place, then out of place](step:4,5/ray_diagram)

So the rule of every scanning system: **image the scanner onto the back aperture**. With two
scan mirrors, often a second relay images one onto the other.

**In RayCrafter**

- The **Back aperture** tab shows the beams on the element marked as the back aperture
  (right-click one to mark it). The objective and its aperture are locked together: drag them
  back towards the tube lens and watch the beams come together.
- **Help ▸ Examples: scanning ▸ 4f relay between two galvos** builds such a relay from real lenses. How far do its
  beams walk?
