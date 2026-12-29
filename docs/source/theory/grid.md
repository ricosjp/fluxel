# From octrees to physical measures

## Morton order

A forest with root counts $(n_x,n_y,n_z)$ numbers root $(i,j,k)$ by
$i+n_x(j+n_y k)$. Within one root, integer coordinates refer to a grid of
$2^{32}$ positions per axis. A level $\ell$ cell starts on a multiple of
$2^{32-\ell}$ along each axis.

Interleave the coordinate bits to get the Morton code. If $x_b$ is bit $b$
of the logical X coordinate, then

$$
M = \sum_{b=0}^{31} (x_b + 2 y_b + 4 z_b)\, 2^{3b}.
$$

A `Key` packs the root number, Morton code and level into 26, 96 and 6 bits,
respectively, from high to low. Descendants share a prefix and occupy a
contiguous interval in the sorted leaves. For example, splitting the first
of two roots shifts the second root from row 1 to row 8. This is why a cell
index can change even far from the refined region.

## Balance and connectivity

Each split halves all three logical widths. The balance pass compares leaves
in all 26 directions, including edges and corners. It splits the coarser
leaf when two touching leaves differ by more than one level and propagates
the check to neighbours. Periodic axes include contacts across the seam.

A balanced face meets at most four finer leaves. For a single coarse face of
area vector $\mathbf A$, the four vectors with the same orientation satisfy
$\sum_{j=1}^4 \mathbf A_j=\mathbf A$. In the split cube, each vector is
$(1/4,0,0)$. A flux per unit area therefore contributes one quarter of the
whole-face rate to each row when the flux density is uniform.

Try the [balance example](../gallery/plot_02_balance.rst) to see which leaves
change and the [array guide](../guide/arrays.md) to find these rows.

## Cylindrical cells

The map adds $(r\cos\theta,r\sin\theta,z)$ to the domain origin. Let $r_-$
and $r_+$ bound a cell radially. Define $\Delta\theta=\theta_+-\theta_-$
in radians and $\Delta z=z_+-z_-$. Integrating the Jacobian $r$ gives

$$
V = \tfrac12 (r_+^2-r_-^2)\,\Delta\theta\,\Delta z.
$$

For a full annulus of radii 1 and 2 and height 1, the sum of `cell_volumes`
is $3\pi$ at any refinement level. The sample in `cell_centers` lies at
the radial midpoint $r_m=(r_++r_-)/2$. This explains why the arc width
$r_m\Delta\theta$ in `cell_sizes` gives the same volume when multiplied
by the radial and axial widths. Use `cell_volumes` for integration.
The volume centroid lies on the same
angular bisector at radius

$$
r_c = \frac{2(r_+^3-r_-^3)}{3(r_+^2-r_-^2)}
      \frac{\sin(\Delta\theta/2)}{\Delta\theta/2}.
$$

At constant radius $r$, the scalar area is $r\,\Delta\theta\,\Delta z$.
Integrating the positive radial normal over the face gives

$$
\mathbf A_r = r\,\Delta z
\begin{pmatrix}
\sin\theta_+ - \sin\theta_- \\
\cos\theta_- - \cos\theta_+ \\
0
\end{pmatrix}.
$$

The normal rotates across the face, so its integrated magnitude is smaller
than the scalar area. Use the vector for a constant world-space flux dotted
with the normal. For a spatially varying flux, choose quadrature appropriate
to the field. See `fluxel-geometry/src/cylindrical/metrics.rs` under `crates/`.
