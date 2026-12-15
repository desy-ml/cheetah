.. Documents converters

Converters
==========

.. automodule:: converters.astra
    :members:
    :undoc-members:

.. automodule:: converters.bmad
    :members:
    :undoc-members:

.. rubric:: Bmad multipoles

The Bmad importer supports only thin ``multipole`` elements with integrated
quadrupole strength ``k1l`` and optional rotation ``t1``. ``l`` must be zero or
omitted. A bare boolean ``t1`` selects the Bmad skew convention, a rotation of
``pi / 4`` radians; numeric ``t1`` values are rotations in radians.

These elements become zero-length ``Multipole`` objects with
``polynom_b = [0.0, k1l]``. A missing ``k1l`` defaults to zero. For an unrotated
element, the kicks are ``delta_px = -k1l * x`` and ``delta_py = k1l * y``.
At ``t1 = pi / 4``, they are ``delta_px = -k1l * y`` and
``delta_py = -k1l * x``.

Finite lengths, other multipole orders and unsupported properties (including
apertures) raise ``ValueError`` rather than being silently dropped. The usual
``alias`` and ``type`` metadata and shared superimposition properties are retained.
The importer's restricted scope does not limit the separately constructed
``Multipole`` class to quadrupoles or zero-length elements.

.. automodule:: converters.elegant
    :members:
    :undoc-members:

.. automodule:: converters.nxtables
    :members:
    :undoc-members:

.. automodule:: converters.ocelot
    :members:
    :undoc-members:

.. automodule:: converters.utils.fortran_namelist
    :members:
    :undoc-members:

.. automodule:: converters.utils.rpn
    :members:
    :undoc-members:
