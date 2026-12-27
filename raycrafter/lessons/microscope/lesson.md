---
title: The infinity-corrected microscope
summary: An objective, a tube lens and parallel light between them. Magnification, stops and field.
order: 5
---

A modern microscope objective does not form an image by itself. It sends the light from each
point of the specimen out as a **parallel** beam, and a second lens, the **tube lens**, brings
those beams to a focus on the camera. In this lesson you will:

- see why the space between the two lenses is called **infinity space**;
- find what sets the magnification;
- add the aperture stop and the field stop;
- replace the ideal lenses with real ones.

The object is on the source plane. Three of its points send out light: on the axis (green),
0.5 mm from it (red) and 1 mm from it (blue), each in a cone of **numerical aperture** (NA, the
sine of the cone's half-angle) 0.2.

## The objective

An ideal objective of 30 mm stands one focal length from the object.

Each point's cone leaves the objective as a parallel beam, **12.2 mm** wide, since the cone had
spread for 30 mm. The points differ only in the **direction** of their beams: the beam from the
point at 1 mm leaves at **1.91°** (its height over the focal length). Position at the object has
become angle behind the objective, the reverse of what a lens did in the camera lesson.

Parallel beams look as if they came from infinitely far away: this is infinity space. Filters
and mirrors put there do not move the image much, which is why microscopes are built this way.

## The tube lens

A tube lens of 200 mm turns each beam back into a point, on the camera one focal length behind
it.

The point 1 mm from the axis is imaged **6.67 mm** from it, on the other side: the microscope
magnifies **6.67 times**, the tube lens's focal length divided by the objective's. The distance
between the two lenses does not appear in it.

![The image: three points, three spots](step:2/spots)

Each spot is a point inside its Airy disk of radius **11.1 µm**. At the specimen that is a
radius of about 1.7 µm: roughly the closest two points can be and still be told apart.

Now suppose the specimen moves 0.5 mm along the axis, while the camera stays. The picture blurs,
and it also changes **size**: the 1 mm point's centre moves to **6.56 mm** or **6.78 mm**,
depending on the direction.

**In RayCrafter**

- Drag the tube lens along the axis, then autofocus. The image does not change size.
- Move the source plane (click its gap and type a new one) and watch the image.
- What focal length of tube lens gives a magnification of 10?

## The aperture stop

An aperture 12 mm across stands in the objective's **back focal plane**, 30 mm behind it, and is
now the **aperture stop**: every point's cone is made to fill it. It sets the NA to **0.196**.

The **chief ray** of each point, through the centre of the stop, now leaves the specimen
parallel to the axis. Seen from the specimen, the stop is infinitely far away: the **entrance
pupil is at infinity**, and the microscope is **telecentric** there. Move the specimen 0.5 mm
towards or away from the lens, and the centre of the 1 mm point's blur stays **6.67 mm** from the axis. The
picture blurs but keeps its size, so lengths can be measured from it.

**In RayCrafter**

- Drag the stop away from the back focal plane and repeat the movement of the source plane.
- Make the stop smaller. What happens to the Airy disk, and so to the resolution?

## The field stop

An aperture 10 mm across now stands just in front of the camera, where the image is. It cuts the
view to a circle without dimming what is left: it is a **field stop**.

At a magnification of 6.67, the camera sees a circle of specimen **1.5 mm** across. The point at
0.5 mm gets through; none of the light from the point at 1 mm does.

The two stops do different jobs. The **aperture stop** sits where all the points' light crosses
the same area, and sets how wide each cone is: brightness and resolution. The **field stop**
sits where each point's light is in its own place, and sets which points are seen.

## Single lenses

The objective is now a biconvex lens of 30 mm (LB1757) and the tube lens one of 200 mm
(LB1945), with the stop in the objective's back focal plane. Each microscope is focused on the
point on the axis: the object distance makes the light as nearly parallel as it can be in
infinity space, and the camera
is at the focus behind the tube lens.

The spots grow enormously, to RMS radii of **455 µm**, **478 µm** and **554 µm** from the middle
of the field outwards, against an Airy disk of **10.7 µm**. This microscope resolves nothing
finer than about a tenth of a millimetre. The cause is **spherical aberration**: an NA of 0.2 is
a very wide cone for one piece of glass.

![The single-lens spots](step:5/spots)

## Achromats

Two achromats take their place: AC254-030-A as the objective and AC254-200-A as the tube lens.

The spots are **91 µm**, **99 µm** and **138 µm**: five times better, and still about ten times
the diffraction limit. A doublet is designed for a beam of modest width, and this one is far wider.
That is why a microscope objective, which must be diffraction limited at a large NA over its
whole field, contains many lenses.

![Single lenses, then achromats, on the same scales](step:5,6/spots)

| Spot RMS radius | on the axis | 0.5 mm | 1 mm |
|---|---|---|---|
| Ideal lenses | 0 µm | 0 µm | 0 µm |
| Single lenses | 455 µm | 478 µm | 554 µm |
| Achromats | 91 µm | 99 µm | 138 µm |

**In RayCrafter**

- Close the stop, pressing the focus button (**Spot**) after each change, until the achromats' spot on the
  axis is no larger than the Airy disk. What NA have you got to?
