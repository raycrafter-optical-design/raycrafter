---
title: Telescopes and afocal systems
summary: How two lenses turn parallel light into parallel light, and why that magnifies.
order: 3
---

A telescope takes in parallel beams from a distant scene and sends out parallel beams. It
focuses nowhere, so it is called **afocal**. What it changes is the **angle** of each beam: a
star 2° from the one you are pointing at looks many times further away from it. In this lesson
you will:

- build a telescope from two ideal lenses and find where its magnification comes from;
- find where to put your eye;
- replace the ideal lenses with real ones, and then with better ones.

Two beams 30 mm wide arrive at the **objective**, the front lens: a red one along the axis and a
blue one tilted by 2°, both in yellow light (588 nm).

## The objective

On the bench is an ideal lens of focal length 300 mm, the **objective**, with the image plane at
its focus.

Each beam comes to a point in the focal plane. The tilted beam's point is f × tan 2° from the
axis: **10.48 mm**. A camera sensor placed here would record the scene. To look at it by eye,
you need a magnifying glass.

![Each beam's focus, seen face-on](step:1/sensor)

**In RayCrafter**

- Open the **Spot** tab. Each beam's spot is a point, inside its Airy disk.
- To build this yourself: **File ▸ New**, choose the **Add paraxial lens** tool, set the focal
  length to 300 mm in the bar at the top, click on the axis, and press **Autofocus**. The
  **Add field** tool sets a beam's width and angle.

## The eyepiece

A second ideal lens, of 30 mm, stands 30 mm behind the first lens's focus: the two lenses are
330 mm apart, the sum of their focal lengths. This lens is the **eyepiece**. The focal point of
one lens is also the focal point of the other, so each beam's point of light becomes a parallel
beam again.

Look at what has changed:

- The beam leaving the eyepiece is only **3.0 mm** wide, a tenth of what went in. The widths
  are in the ratio of the focal lengths, as the two cones of light meet at the same focus.
- The beam that arrived at 2° leaves at **19.25°**, on the other side of the axis. Near the axis
  the telescope makes angles **10.0 times** larger: its **angular magnification**, the ratio of
  the focal lengths.

The reason is the little picture in the middle, 10.48 mm tall. The objective makes it from
300 mm away, and the eyepiece looks at it from only 30 mm, so it covers ten times the angle. It
is upside down: this arrangement, with two positive lenses, is a **Keplerian** telescope.

**In RayCrafter**

- With a collimated output, the status bar shows the divergence, the beam's width and the
  magnification instead of a spot size.
- Right-click the gap between the lenses and lock it. Then drag one lens: both move together.
- Change the eyepiece to 50 mm. What happens to the magnification, and where must the eyepiece
  go for the output to be parallel again?

## Where to put your eye

The objective is what limits how much light gets in, so it is the **aperture stop**. The
eyepiece forms an image of the stop behind itself. This image is the **exit pupil**: every ray
that got through the objective passes through it, whichever direction it came from.

Here it is **3.0 mm** wide (30 mm divided by the magnification) and **33.0 mm** behind the
eyepiece. Notice that the red and blue beams cross there. An eye placed at the exit pupil
catches all of the light from the whole view. Closer or further, it would catch the middle of
the view but lose the edges. That comfortable distance behind the eyepiece is the **eye
relief**.

**In RayCrafter**

- **View ▸ Teaching overlays** shows the pupils for any design.
- A telescope is brighter than the eye alone because it gathers light over 30 mm and delivers
  it through 3 mm. How wide would the exit pupil be with an eyepiece of 60 mm?

## The eye

An ideal lens of 17 mm now stands at the exit pupil, with the image plane 17 mm behind it: a
simple model of an eye and its **retina**. It is drawn 12 mm wide, more than a real pupil, so
that it hides nothing.

The eye focuses each parallel beam to a point. The tilted beam lands **5.94 mm** from the middle
of the retina. Without the telescope it would land only **0.59 mm** from the middle: the image
on the retina is ten times larger.

![The retina: where each beam lands](step:4/sensor)

The beam entering the eye is 3 mm wide, so the Airy disk on the retina has a radius of
**4.1 µm**. With ideal lenses the spots are points, inside it.

## Real lenses

The objective is now a biconvex lens of 300 mm (LB1917, 2 inches across) and the eyepiece a
biconvex lens of about 30 mm (LB1757, 1 inch). The gap between them is set so that the red beam
leaves parallel, and the eye sits at the new exit pupil, **30.2 mm** behind the eyepiece.

On the axis the spot on the retina has an **RMS radius** of **7.5 µm**, larger than the Airy
disk, and the light leaves the eyepiece with a spread of **444 µrad**. The tilted beam is much
worse: its spot is **399 µm**, nearly a hundred times the radius of the Airy disk, and its centre lands
**7.86 mm** out, well beyond the ideal 5.94 mm (**distortion**). About **10%** of its rays miss
the 1 inch eyepiece altogether (**vignetting**).

![The spots on the retina: ideal lenses, then single lenses](step:4,5/spots)

![The ray errors of the single-lens telescope](step:5/ray_fans)

The eyepiece is to blame for most of this. The tilted beam crosses it far from its centre,
through steeply curved glass. Replace only the objective with an ideal lens and the spot hardly
improves; replace only the eyepiece and it shrinks more than twentyfold.

## Better lenses

The objective is now an achromat of 300 mm (ACT508-300-A) and the eyepiece a **Plössl** pair:
two achromats of 60 mm (AC254-060-A) facing each other, which share the bending between more
surfaces.

On the axis the spot shrinks to **0.5 µm** and the spread of the light leaving to
**28 µrad**. The tilted beam's spot is **28 µm**, fourteen times smaller than with single
lenses, and it lands **6.09 mm** out, close to ideal. Only **4%** of its rays are lost. The
telescope now magnifies **9.8 times**, and the eye relief is **26.8 mm**.

![Single lenses beside the achromat and Plössl eyepiece](step:5,6/spots)

![The ray diagrams of the two real telescopes](step:5,6/ray_diagram)

| Telescope | Ideal | Single lenses | Achromat and Plössl |
|---|---|---|---|
| Spot on the axis (RMS radius) | 0.0 µm | 7.5 µm | 0.5 µm |
| Spot at 2° | 0.0 µm | 399 µm | 28 µm |
| 2° beam lands at | 5.94 mm | 7.86 mm | 6.09 mm |

**In RayCrafter**

- Press **Compare** to see every step's design side by side.
- Swap the Plössl pair's lenses (right-click, **Swap lens…**) for other focal lengths. How do
  the magnification and the eye relief change?
- **Help ▸ Examples ▸ Galilean telescope** has a negative eyepiece. How does its image on the
  retina differ in direction, and how long is it?
