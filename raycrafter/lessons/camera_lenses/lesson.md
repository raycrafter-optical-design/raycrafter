---
title: Camera lenses and focal length
summary: How the focal length of a lens sets the size of the image and the field of view.
---

A camera lens forms an image of a distant scene on its sensor. Light from one point of the
scene arrives as a parallel beam, at an angle to the axis that depends on where the point is:
its **field angle**. The lens brings each beam to a point in its **focal plane**, and where
that point is depends on the focal length. This lesson shows how.

Each step uses an ideal (paraxial) lens, which bends every ray perfectly, so the only thing
that changes is the focal length.

## A 50 mm lens

On the bench is an ideal lens of focal length 50 mm, with the image plane at its focus. Two
beams 10 mm wide arrive: one along the axis, and one tilted by 2°.

The **chief ray** of each beam is its central ray, drawn in red. It passes straight through
the centre of the lens. So the tilted beam comes to a point f × tan 2° from the axis: the
tilted beam lands **1.746 mm** from the axis.

![Where the beams land on the image plane](step:1/footprint)

An ideal lens focuses each beam to a point, but light is a wave, so the spot cannot be
smaller than the **Airy disk**. Its radius is 0.61 λ / NA, where NA is the sine of the angle
of the cone of light. Here it is **3.4 µm**: open the Spot tab to see the dashed circle.

## A 250 mm lens

Now the lens has a focal length of 250 mm, five times longer. Everything else is the same.

The tilted beam now lands **8.730 mm** from the axis, five times further: the image is five
times larger. A longer lens magnifies the scene.

![Where the beams land with the longer lens](step:2/footprint)

The cone of light coming to the focus is now five times narrower, so the Airy disk is five
times larger, **16.9 µm**. The image is larger, but so is the smallest detail it can show.

## Comparing the two

The two lenses side by side, the 50 mm lens first:

![The 50 mm lens](step:1/footprint)

![The 250 mm lens](step:2/footprint)

A sensor of a given size catches only the beams that land on it. Between -2° and +2° the
beams of the 250 mm lens cover **17.46 mm** of the image plane, five times as much as with
the 50 mm lens. So on the same sensor the longer lens sees a **narrower field of view**: it
is a telephoto lens, and the shorter one a wide-angle lens.

Try it: change the focal length of the lens, or the angle of the tilted beam, and watch where
it lands.
