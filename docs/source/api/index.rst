API reference
=============

Python
------

Import these names from ``fluxel``. The Python pages use the installed
extension's signatures and docstrings. ``Float3``, ``Int3`` and ``Bool3``
denote three-component tuples of floats, integers and booleans.

Create a mesh
~~~~~~~~~~~~~

.. autosummary::
   :toctree: generated

   fluxel.BoundingBox
   fluxel.Cylindrical
   fluxel.FluxelManager
   fluxel.Forest
   fluxel.ApibmSession

Read the arrays
~~~~~~~~~~~~~~~

.. autosummary::
   :toctree: generated

   fluxel.ICfdMesh
   fluxel.CfdAxisProjectedMesh
   fluxel.ApIbmFaceData
   fluxel.CfdGhostCellMesh

Axes and rigid motion
~~~~~~~~~~~~~~~~~~~~~

.. autosummary::
   :toctree: generated

   fluxel.Axis
   fluxel.Direction
   fluxel.CoordinateType
   fluxel.quaternion_from_axis_angle
   fluxel.split_axis_into_directions
   fluxel.get_axis_from_direction
   fluxel.get_opposite_direction
   fluxel.get_sign_from_direction
   fluxel.get_unit_vector_from_direction

Rust
----

Start with `fluxel_cfd <../rust/fluxel_cfd/index.html>`_. The Cargo package
is called ``fluxel-cfd``. It re-exports the engine and the types needed to
configure a domain and a boundary. The default ``mesh-io`` feature adds STL
and OBJ loading. For in-memory builds, disable default features.

`build_apibm <../rust/fluxel_engine/fn.build_apibm.html>`_ and
`build_gcibm <../rust/fluxel_engine/fn.build_gcibm.html>`_ return a mesh
and a diagnostic report. Use ``Boundary::None`` to build a grid without a surface.

.. list-table::
   :header-rows: 1

   * - Crate
     - Responsibility
   * - `fluxel_cfd <../rust/fluxel_cfd/index.html>`_
     - Single dependency for Rust applications
   * - `fluxel_sfc <../rust/fluxel_sfc/index.html>`_
     - Logical coordinates, Morton keys and levels
   * - `fluxel_core <../rust/fluxel_core/index.html>`_
     - Forest operations, neighbour search and balance
   * - `fluxel_geometry <../rust/fluxel_geometry/index.html>`_
     - Coordinate maps, measures, poses and point location
   * - `fluxel_mesh <../rust/fluxel_mesh/index.html>`_
     - Immutable background geometry and topology
   * - `fluxel_ibm <../rust/fluxel_ibm/index.html>`_
     - Surface queries, intersection masks and method payloads
   * - `fluxel_engine <../rust/fluxel_engine/index.html>`_
     - Build policy, diagnostics and transactional sessions
   * - `fluxel_pyo3 <../rust/fluxel_pyo3/index.html>`_
     - Python binding layer
