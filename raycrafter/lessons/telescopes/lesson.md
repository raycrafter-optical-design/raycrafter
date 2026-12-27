---
title: Telescopes and afocal systems
summary: How two lenses turn parallel light into parallel light, and why that magnifies.
order: 3
---

A telescope takes in parallel beams from a distant scene and sends out parallel beams. It
focuses nowhere, so it is called **afocal**. What it changes is the **angle** of each beam: a
star 1.6° from the one you are pointing at looks many times further away from it. In this lesson
you will:

- build a telescope from two ideal lenses and find where its magnification comes from;
- find where to put your eye;
- replace the ideal lenses with real ones, and then with better ones.

Two beams 30 mm wide arrive at the **objective**, the front lens: a red one along the axis and a
blue one tilted by 1.6°, both in yellow light (588 nm).

## The objective

On the bench is an ideal lens of focal length 300 mm, the **objective**, with the image plane at
its focus.

Each beam comes to a point in the focal plane. The tilted beam's point is f × tan 1.6° from the
axis: **8.38 mm**. A camera sensor placed here would record the scene. To look at it by eye,
you need a magnifying glass.

![Each beam's focus, seen face-on](step:1/image_plane)

**In RayCrafter**

- Open the **Spot** tab. Each beam's spot is a point, inside its Airy disk.
- To build this yourself: **File ▸ New** (this ends the lesson, asking about your own design
  first), choose the **Add paraxial lens** tool, set the focal length to 300 mm in the bar at
  the top, click on the axis, and press the focus button at
  the bottom left (**Spot**). The **Field** button at the bottom right sets a beam's width and
  angle. **Reset step** on this page brings the lesson back; what you built is kept
  aside until you end it.

## The eyepiece

A second ideal lens, of 30 mm, stands 30 mm behind the first lens's focus: the two lenses are
330 mm apart, the sum of their focal lengths. This lens is the **eyepiece**. The focal point of
one lens is also the focal point of the other, so each beam's point of light becomes a parallel
beam again.

Look at what has changed:

- The beam leaving the eyepiece is only **3.0 mm** wide, a tenth of what went in. The widths
  are in the ratio of the focal lengths, as the two cones of light meet at the same focus.
- The beam that arrived at 1.6° leaves at **15.61°**, on the other side of the axis. Near the axis
  the telescope makes angles **10.0 times** larger: its **angular magnification**, the ratio of
  the focal lengths.

The reason is the little picture in the middle, 8.38 mm tall. The objective makes it from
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
- A star looks brighter through the telescope than to the eye alone, because it gathers light
  over 30 mm and delivers it through 3 mm. (An extended object, such as the Moon, looks
  larger, but its surface no brighter.) How wide would the exit pupil be with an eyepiece of
  60 mm?

## The eye

An ideal lens of 17 mm now stands at the exit pupil, with the image plane 17 mm behind it: a
simple model of an eye and its **retina**. It is drawn 12 mm wide, more than a real pupil, so
that it hides nothing.

The eye focuses each parallel beam to a point. The tilted beam lands **4.75 mm** from the middle
of the retina. Without the telescope it would land only **0.47 mm** from the middle: the image
on the retina is ten times larger.

![The retina: where each beam lands](step:4/image_plane)

The beam entering the eye is 3 mm wide, so the Airy disk on the retina has a radius of
**4.1 µm**. With ideal lenses the spots are points, inside it.

## Real lenses

The objective is now a biconvex lens of 300 mm (LB1917, 2 inches across) and the eyepiece a
biconvex lens of about 30 mm (LB1757, 1 inch). The gap between them is set so that the red beam
leaves parallel, and the eye sits at the new exit pupil, **30.2 mm** behind the eyepiece.

On the axis the spot on the retina has an **RMS radius** of **6.3 µm**, larger than the Airy
disk, and the light leaves the eyepiece with a spread of **371 µrad**. The tilted beam is much
worse: its spot is **197 µm**, about fifty times the radius of the Airy disk, and its centre
lands **5.55 mm** out, well beyond the ideal 4.75 mm (**distortion**).

![The spots on the retina: ideal lenses, then single lenses](step:4,5/spots)

![The ray errors of the single-lens telescope](step:5/ray_fans)

The eyepiece is to blame for most of this. The tilted beam crosses it far from its centre,
through steeply curved glass. Replace only the objective with an ideal lens and the spot hardly
improves; replace only the eyepiece and it shrinks more than fifteenfold.

## Better lenses

The objective is now an achromat of 300 mm (ACT508-300-A) and the eyepiece a **Plössl** pair:
two achromats of 60 mm (AC254-060-A) facing each other, which share the bending between more
surfaces.

On the axis the spot shrinks to **0.4 µm** and the spread of the light leaving to
**24 µrad**. The tilted beam's spot is **14 µm**, fourteen times smaller than with single
lenses, and it lands **4.80 mm** out, close to ideal. The telescope now magnifies
**9.8 times**, and the eye relief is **26.8 mm**.

![Single lenses beside the achromat and Plössl eyepiece](step:5,6/spots)

![The ray diagrams of the two real telescopes](step:5,6/ray_diagram)

| Telescope | Ideal | Single lenses | Achromat and Plössl |
|---|---|---|---|
| Spot on the axis (RMS radius) | 0.0 µm | 6.3 µm | 0.4 µm |
| Spot at 1.6° | 0.0 µm | 197 µm | 14 µm |
| 1.6° beam lands at | 4.75 mm | 5.55 mm | 4.80 mm |

**In RayCrafter**

- Press **Compare** to see every step's design side by side.
- Swap the Plössl pair's lenses (right-click, **Swap lens…**) for other focal lengths. Then
  delete the eye and collimate the output again (right-click the gap between the objective and
  the eyepiece, unlocking it first if need be); the status bar shows the magnification. How do
  it and the eye relief change?
- **Help ▸ Examples: basic ▸ Galilean telescope** has a negative eyepiece. How does its
  image on the retina differ in direction, and how long is it?
