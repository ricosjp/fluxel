# Immersed boundaries

The two methods share the background mesh and cell intersection tests.
A surface can enter a cell without crossing a particular search path.
An intersection flag alone tells you neither the fluid side nor the number
of axis-projected hits.

## APIBM · two directed searches

Consider an internal face on axis $a$. Each search starts at its own cell
sample and advances along that axis towards the opposite sample's coordinate.
The first hit on each path supplies its own triangle, point and distance.
For a thin wall and two aligned samples, the two distances add up to the
sample spacing. Several sheets can give different first hits.

- On a Cartesian periodic face the search continues from the opposite edge
  and adds both path lengths.
- At a Cartesian coarse-fine face the two paths can be offset. If one misses,
  the other hit's triangle plane supplies a completion on the missed path.
  The distance is clamped to the available span.
- In cylindrical coordinates, radial and axial searches follow straight
  lines. An angular search follows a circle at the starting radius and
  height. Its length is $r\,\delta\theta$ for the forward angle across the
  interval, including a possible wrap. Cylindrical faces require both hits.

Each tangent follows the directed search. Triangle winding sets the normal.
For distance $d$, local width $h$ along the search and domain length $L$,
the near-boundary flag is set when

$$
\frac{d}{h} \leq \frac{h}{L}.
$$

$L$ is the longest side of a box or the larger of the outer diameter and
height of a cylindrical domain. The flag lets a solver detect short distances.
See the [baffle](../gallery/plot_04_baffle.rst) for a plot of points and normals.

## GCIBM · classification

Choose a seed in a cell clear of a closed surface. A flood visits
face-connected, non-intersecting cells starting at the seed. For each
intersected cell, the inside/outside parity of its sample is compared with
that of the seed. Matching parity marks the cell as fluid. There is no
second flood through these cells, so unreachable, non-intersecting regions
stay non-fluid. Check the classification in narrow passages.

## GCIBM · image values

For a ghost sample $\mathbf g$, let $\mathbf b$ be the closest point on
the surface. Reflect the sample to $\mathbf q=2\mathbf b-\mathbf g$.
Fluxel probes the eight sign combinations of offsets of 0.1 ghost widths
around $\mathbf q$ in the ghost's local frame. Each distinct fluid cell
found contributes one sample.

Express the displacement from $\mathbf q$ to sample $i$ in that frame and
divide each component by the corresponding ghost width, floored at $10^{-12}$.
Call the scaled displacement $\boldsymbol\delta_i$. For a linear fit, define

$$
p_i = (1,\delta_{ix},\delta_{iy},\delta_{iz})^T,\qquad
w_i = \frac{1}{\max(\|\boldsymbol\delta_i\|,10^{-9})},\qquad
M = \sum_i w_i p_i p_i^T.
$$

The fitted value at the image point is the intercept of the fit. With
$e_0=(1,0,0,0)^T$ and sample values $u_i$, the estimate is

$$
a_i = w_i e_0^T M^{-1}p_i,\qquad
u(\mathbf q) \approx \frac{\sum_i a_i u_i}{\sum_i a_i}.
$$

With fewer than four candidates, a singular matrix or
$|\sum_i a_i|\leq 10^{-12}$, the method substitutes inverse-distance
weights $w_i$ for $a_i$. With zero candidates the row points to the ghost
itself with unit weight. Treat this as unresolved. The
[solver example](../guide/immersed.md) checks for those rows before use.
See `crates/fluxel-ibm/src/gcibm/stencil.rs` for the implementation.
