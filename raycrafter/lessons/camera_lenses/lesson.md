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

- draw by hand where two beams land, behind a short lens and a long one;
- see where a beam at a given angle lands, and why;
- find what changes, and what does not, when the focal length is five times longer;
- see why a long lens is a "telephoto" lens.

The lenses are ideal (paraxial) lenses, which bend every ray perfectly, so the only thing
that changes is the focal length. Two parallel beams arrive: one along the axis and one
tilted by 2°. You first draw their rays by hand, then check your drawing in RayCrafter.

## Draw it by hand

Below are two lenses, of focal length 50 mm and 250 mm. Each receives a green beam along the
axis and a red beam tilted by 2°. Their rays are drawn as far as the lens. Open the diagram
in RayMan and carry them on.

![Two lenses and two beams: finish the rays](rayman:two_lenses.json)

1. Pick the **Ray** tool (R) and click the end of a ray at the lens to carry it on. The two
   beams meet the lens at the same places: the ray in the current ray colour is the one
   carried on (the small triangle on the Ray tool sets the colour).
2. The middle ray of each beam meets the centre of the lens, so it goes **straight on**.
3. Parallel rays come to a point in the **back focal plane** (to see it, select the lens and
   turn on **Show focal planes** in its panel). Aim the other two rays of the beam at the
   point where the middle ray crosses that plane.

Before moving on:

- For each lens, how far apart are the points where the green and the red beam come to a
  focus?
- What does this tell you about the lenses that press photographers carry at sporting events?

RayMan comes from the web, so drawing in it needs a connection to the internet. When you come
back to the lesson, your drawing is shown here. It is kept until this page is closed or
reloaded. RayCrafter's bench is empty for this step.

## A 50 mm lens

On the bench is an ideal lens of focal length 50 mm, with the image plane at its focus, and
the two beams, 10 mm wide.

The **chief ray** of a beam is its central ray; the tilted beam's is drawn in red. It passes
straight through the centre of the lens without being bent, and every other ray of the beam
meets it in the focal plane. So the tilted beam comes to a point f × tan 2° from the axis:
**1.746 mm**.

![The image plane seen face-on: where each beam lands](step:2/image_plane)

The lens is **f/5**: its focal length is five times the width of the beam. An ideal lens
brings every ray to one point, but light is a wave, so the spot cannot be smaller than the
**Airy disk**. Its radius is 0.61 λ / NA, where NA is the sine of the half-angle of the cone
of light coming to the focus. Here it is **3.4 µm**.

![Each beam's spot, with the Airy disk dashed. The rays all meet at one point](step:2/spots)

**In RayCrafter**

- The **Field of view** tab shows the image plane face-on, and where each beam lands on it.
- Open the **Spot** tab to see the dashed Airy circle.
- Click the lens, change its focal length in the bar at the top, then press the
  focus button at the bottom left (**Spot**). Watch where the tilted beam lands.

## A 250 mm lens

Now the lens has a focal length of 250 mm, five times longer. Everything else is the same.

The tilted beam now lands **8.730 mm** from the axis, five times further. The image of the
whole scene is five times larger.

![The image plane again: the same picture, on a scale five times larger](step:3/image_plane)

The beam is as wide as before but comes to its focus five times further away, so the lens is
**f/25** and the cone of light is five times narrower. The Airy disk is therefore five times
larger, **16.9 µm**. The image is larger, but so is the smallest detail in it.

![Each beam's spot: still a point, inside a larger Airy disk](step:3/spots)

## Comparing the two

The two designs, the 50 mm lens first, drawn to the same scale:

![The ray diagrams](step:2,3/ray_diagram)

![Where the beams land on the image plane](step:2,3/image_plane)

![The spots and their Airy disks, on the same scale](step:2,3/spots)

A given area of the image plane catches only the beams that land on it. Behind the 250 mm
lens, the image is five times larger, so the same area takes in much less of the scene. A
longer lens sees a **narrower field of view**, spread over more of the image plane: it is a
telephoto lens, and the shorter one is a wider-angle lens. A photographer at the side of a
sports ground carries a long lens so that a distant player fills the sensor.

| | 50 mm lens | 250 mm lens |
|---|---|---|
| 2° beam lands at | 1.746 mm | 8.730 mm |
| f-number | f/5 | f/25 |
| Airy radius | 3.4 µm | 16.9 µm |

**In RayCrafter**

- Each step is kept as a named design. Press **Option + ← or →** (Alt on Windows and Linux)
  to flip between them, or **Compare** to see them side by side.
- Change the angle of the tilted beam to 1° (the **Field** button at the bottom right shows the fields). Where
  does it land?

What would happen to the f-number, and to the Airy disk, if the 250 mm lens had a beam five
times wider? (Work it out first: to try it, the lens must be made wider too.)
