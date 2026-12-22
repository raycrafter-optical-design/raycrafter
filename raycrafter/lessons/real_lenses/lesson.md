---
title: Real lenses against paraxial lenses
summary: Paraxial lenses look perfect. Real ones are not, and a better lens does not fix everything.
order: 2
---

An ideal (paraxial) lens brings every parallel beam to a point, in one flat focal plane, in
every colour. No real lens does all of that. In this lesson you will replace an ideal lens
with three real ones of about the same focal length, and find which faults each one cures.

Every step has the same light. Beams 10 mm wide arrive on the axis, at 5° and at 10°, all
centred on the front of the first lens, which is where the **aperture stop** is. The beam on
the axis comes in three colours: blue (486 nm), yellow (588 nm) and red (656 nm). The image
plane is at the best focus of the yellow beam on the axis, and the 5° and 10° beams are
yellow light too, drawn green and purple to tell them apart.

## An ideal lens

This is the standard to compare with. All the rays of each beam meet at a point, off the axis
as well as on it, so the spots are smaller than the **Airy disk** (radius **3.6 µm**), which
is the limit set by diffraction. Blue, yellow and red focus at the same place.

![The spots at 0°, 5° and 10°, with the Airy disk dashed](step:1/spots)

![The rays near the focus, in each colour](step:1/focal_rays)

Keep in mind one number for the colour errors to come: the focus stays sharp over about
λ / NA² = **0.06 mm** along the axis, the **depth of focus**. An error much smaller than that
does not matter.

## A biconvex lens

The ideal lens is now a single piece of glass, Thorlabs LB1471, curved the same on both
sides. The spots are no longer points. Their **RMS radius** is **13.2 µm** on the axis,
**41.8 µm** at 5° and **145.6 µm** at 10°.

![The biconvex lens's spots. All three panels have one scale](step:2/spots)

**Spherical aberration.** On the axis, rays through the edge of the lens are bent too much
and cross the axis before the central ones. The edge ray misses by **27 µm**. In the ray fan,
which plots where each ray lands against where it crossed the beam, this is the S-shaped
curve.

**Colour.** Glass bends blue light more than red, so the red focus is **0.75 mm** further
from the lens than the blue one, more than ten depths of focus. With the image plane at the
yellow focus, the blue spot has an RMS radius of **40.1 µm**.

![Each colour focuses in its own place](step:2/focal_rays)

**Field curvature and astigmatism.** At 10° the sharpest image is not on the flat image
plane. Rays just beside the chief ray, in the plane of the diagram (the *tangential* focus),
meet **1.81 mm** in front of it, nearer the lens, and rays just beside it across the diagram
(the *sagittal* focus) meet **0.60 mm** in front of it. The surface of best focus is curved (**field curvature**), and there are
two of them (**astigmatism**). Moving the image plane to suit the 10° beam alone shrinks its
spot to **63.2 µm**, so defocus is more than half the problem.

![Best focus against field angle](step:2/field_curvature)

**Coma.** The rest of the 10° fan is lopsided: one edge ray lands **442 µm** from the chief
ray and the other only **123 µm**, so the spot is drawn out to one side like a comet.

![The ray errors at each angle, all on one scale](step:2/ray_fans)

**Distortion** moves points of the image without blurring them. Here it is slight: at most
**0.21%**.

**In RayCrafter**

- Look at the **Spot**, **Focus rays**, **Ray fan** and **Field curvature** tabs.
- The ray fan shows the selected field. Open the **Field** button at the bottom right and click the 10° field.
- Right-click the lens, choose **Swap lens…** and pick the plano-convex LA1131. Then
  **Flip** it. Which way round gives the smaller spot on the axis, and why?

## An achromat

The lens is now AC254-050-A, two glasses cemented together and chosen so that their colour
errors nearly cancel. Its RMS spot radius is **2.1 µm** on the axis, **35.9 µm** at 5° and
**146.4 µm** at 10°.

![The achromat's spots](step:3/spots)

On the axis it is transformed. Spherical aberration is nearly gone, and the spot is now
smaller than the Airy disk: at its best focus the lens is **diffraction limited** there. The colour focal shift
is **0.12 mm**, less than a sixth of the single lens's.

![The single lens, then the achromat, on the same scales](step:2,3/focal_rays)

Coma is nearly gone too: at 10° the two edge rays miss by **272 µm** and **272 µm**, equally
and oppositely.

But at 10° the spot is as large as before. The tangential and sagittal foci are
**2.43 mm** and **1.08 mm** in front of the image plane, not far from where the single lens put them. At its
own best focus the 10° spot shrinks to **49.7 µm**, better than the single lens, thanks to the
loss of coma. Distortion is **0.16%**.

![Field curvature: the single lens beside the achromat](step:2,3/field_curvature)

## A Plössl pair

Two achromats of twice the focal length (AC254-100-A), facing each other almost touching,
make a **Plössl pair** of about 50 mm. Each surface now has less bending to do. The RMS spot
radius is **4.6 µm** on the axis, **37.8 µm** at 5° and **133.4 µm** at 10°.

![The Plössl pair's spots](step:4/spots)

The colour focal shift is down to **0.04 mm**, inside the depth of focus. On the axis the
spot is a little larger than the single achromat's. Off the axis little has changed: the
tangential and sagittal foci at 10° are **1.97 mm** and **0.92 mm** in front of the image
plane,
and the spot at its own best focus is **57.9 µm**: coma is back, about as large as in the
single lens, because the stop is now at the front of the pair. Distortion is the
largest of the three, **0.53%**, though still small.

![The achromat beside the Plössl pair](step:3,4/field_curvature)

## Comparing the lenses

All four lenses, with one scale down each column:

![Spots of the four designs](step:1,2,3,4/spots)

![The rays near the focus: ideal, single lens, achromat, Plössl](step:1,2,3,4/focal_rays)

| RMS spot radius | Ideal | Biconvex | Achromat | Plössl |
|---|---|---|---|---|
| on the axis | 0.0 µm | 13.2 µm | 2.1 µm | 4.6 µm |
| at 5° | 0.0 µm | 41.8 µm | 35.9 µm | 37.8 µm |
| at 10° | 0.0 µm | 145.6 µm | 146.4 µm | 133.4 µm |
| Colour focal shift | 0.00 mm | 0.75 mm | 0.12 mm | 0.04 mm |

The better lenses gain mainly **on the axis and in colour**. At 10° they barely differ. The
reason is that field curvature and astigmatism dominate there, and for a thin lens with the
stop at the lens, these are set almost entirely by its focal length, and hardly at all by its
shape or its glass. Swapping one 50 mm lens for a better one cannot remove them.

![The tangential and sagittal foci hardly differ between the real lenses](step:2,3,4/field_curvature)

**Moving the stop** can help where a better lens cannot. Choose the biconvex lens again
(Option or Alt with the arrow keys), add an aperture 10 mm across 15 mm in front of it,
right-click it and tick **Aperture stop**, tick **Fields fill the stop** in the field editor,
and autofocus with the yellow beam on the axis selected. The spot on the axis is unchanged,
**13.2 µm**, but the spot at 5° falls to **25.9 µm** and at 10° to **90.3 µm**. Each beam
now passes through a different part of the lens, which changes its coma and astigmatism.

Field curvature that remains needs more lenses, such as a *field flattener* near the image.
That is why a good camera lens has many elements.

**In RayCrafter**

- Press **Compare** to see every step's design side by side.
- With the stop in place, drag it nearer to the lens and further away. Where is the 10° spot
  smallest?
