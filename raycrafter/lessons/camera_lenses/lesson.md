---
title: Camera lenses and focal length
summary: How the focal length of a lens sets the size of the image and the field of view.
order: 1
---

A camera lens forms an image of a distant scene on its **image plane**. Light from one point of the
scene arrives as a parallel beam, at an angle to the axis that depends on where the point is:
its **field angle**. The lens brings each beam to a point in its **focal plane**, and where
that point is depends on the focal length.

In this lesson you will:

- see where a beam at a given angle lands, and why;
- find what changes, and what does not, when the focal length is five times longer;
- see why a long lens is a "telephoto" lens.

Each step uses an ideal (paraxial) lens, which bends every ray perfectly, so the only thing
that changes is the focal length. Two beams 10 mm wide arrive: one along the axis and one
tilted by 2°. The image plane is at the focal plane.

## A 50 mm lens

On the bench is an ideal lens of focal length 50 mm, with the image plane at its focus.

The **chief ray** of a beam is its central ray; the tilted beam's is drawn in red. It passes
straight through the centre of the lens without being bent, and every other ray of the beam
meets it in the focal plane. So the tilted beam comes to a point f × tan 2° from the axis:
**1.746 mm**.

![The image plane seen face-on: where each beam lands](step:1/image_plane)

The lens is **f/5**: its focal length is five times the width of the beam. An ideal lens
brings every ray to one point, but light is a wave, so the spot cannot be smaller than the
**Airy disk**. Its radius is 0.61 λ / NA, where NA is the sine of the half-angle of the cone
of light coming to the focus. Here it is **3.4 µm**.

![Each beam's spot, with the Airy disk dashed. The rays all meet at one point](step:1/spots)

**In RayCrafter**

- The **Footprint** tab shows the image plane face-on, and where each beam lands on it.
- Open the **Spot** tab to see the dashed Airy circle.
- Click the lens, change its focal length in the bar at the top, then press the
  **Autofocus** button on the left. Watch where the tilted beam lands.

## A 250 mm lens

Now the lens has a focal length of 250 mm, five times longer. Everything else is the same.

The tilted beam now lands **8.730 mm** from the axis, five times further. The image of the
whole scene is five times larger.

![The image plane again: the same picture, on a scale five times larger](step:2/image_plane)

The beam is as wide as before but comes to its focus five times further away, so the lens is
**f/25** and the cone of light is five times narrower. The Airy disk is therefore five times
larger, **16.9 µm**. The image is larger, but so is the smallest detail in it.

![Each beam's spot: still a point, inside a larger Airy disk](step:2/spots)

## Comparing the two

The two designs, the 50 mm lens first, drawn to the same scale:

![The ray diagrams](step:1,2/ray_diagram)

![Where the beams land on the image plane](step:1,2/image_plane)

![The spots and their Airy disks, on the same scale](step:1,2/spots)

A given area of the image plane catches only the beams that land on it. Behind the 250 mm
lens, the image is five times larger, so the same area takes in much less of the scene. A
longer lens sees a **narrower field of view**, spread over more of the image plane: it is a
telephoto lens, and the shorter one is a wider-angle lens.

| | 50 mm lens | 250 mm lens |
|---|---|---|
| 2° beam lands at | 1.746 mm | 8.730 mm |
| f-number | f/5 | f/25 |
| Airy radius | 3.4 µm | 16.9 µm |

**In RayCrafter**

- Each step is kept as a named design. Press **Option + ← or →** (Alt on Windows and Linux)
  to flip between them, or **Compare** to see them side by side.
- Change the angle of the tilted beam to 1° (the **Add field** tool shows the fields). Where
  does it land?

What would happen to the f-number, and to the Airy disk, if the 250 mm lens had a beam five
times wider? (Work it out first: to try it, the lens must be made wider too.)
