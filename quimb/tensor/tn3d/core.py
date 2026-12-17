"""Classes and algorithms related to 3D tensor networks."""

import functools
import itertools
from itertools import combinations, product
from numbers import Integral
from operator import add

from autoray import dag, do

from ...gen.rand import randn, seed_rand
from ...utils import check_opt, ensure_dict, pairwise
from ...utils import progbar as Progbar
from .. import array_ops as ops
from ..tensor_core import (
    Tensor,
    bonds,
    bonds_size,
    oset,
    parse_layer_tags,
    parse_site_tag_groups,
    tags_to_oset,
)
from ..tn2d.core import parse_boundary_method
from ..tnag.core import (
    LatticeBondMap,
    TensorNetworkGen,
    TensorNetworkGenVector,
    get_bra_inds,
)


def gen_3d_bonds(Lx, Ly, Lz, steppers=None, coo_filter=None, cyclic=False):
    """Generate pairs of bond coordinates on a 3D lattice given a function like
    ``lambda i, j, k: (i + 1, j + 1, k + 1)``.

    Parameters
    ----------
    Lx : int
        The number of x-slices.
    Ly : int
        The number of y-slices.
    Lz : int
        The number of z-slices.
    steppers : callable or sequence of callable, optional
        One or more functions that map ``(i, j, k)`` to a second coordinate.
        Each valid pair of coordinates defines a bond. The default functions
        generate nearest-neighbor bonds.
    coo_filter : callable, optional
        A function that returns ``True`` when ``(i, j, k)`` is a valid
        starting coordinate. The default accepts every coordinate.
    cyclic : bool or tuple[bool, bool, bool], optional
        Whether the lattice is cyclic in the x, y, and z directions.

    Yields
    ------
    bond : tuple[tuple[int, int, int], tuple[int, int, int]]
        A pair of coordinates.

    Examples
    --------

    Generate nearest neighbor bonds:

        >>> for bond in gen_3d_bonds(2, 2, 2, [lambda i, j, k: (i + 1, j, k),
        ...                                    lambda i, j, k: (i, j + 1, k),
        ...                                    lambda i, j, k: (i, j, k + 1)]):
        ...     print(bond)
        ((0, 0, 0), (1, 0, 0))
        ((0, 0, 0), (0, 1, 0))
        ((0, 0, 0), (0, 0, 1))
        ((0, 0, 1), (1, 0, 1))
        ((0, 0, 1), (0, 1, 1))
        ((0, 1, 0), (1, 1, 0))
        ((0, 1, 0), (0, 1, 1))
        ((0, 1, 1), (1, 1, 1))
        ((1, 0, 0), (1, 1, 0))
        ((1, 0, 0), (1, 0, 1))
        ((1, 0, 1), (1, 1, 1))
        ((1, 1, 0), (1, 1, 1))

    """
    if steppers is None:
        steppers = [
            lambda i, j, k: (i, j, k + 1),
            lambda i, j, k: (i, j + 1, k),
            lambda i, j, k: (i + 1, j, k),
        ]

    if callable(steppers):
        steppers = (steppers,)

    try:
        cyclic_x, cyclic_y, cyclic_z = cyclic
    except (TypeError, ValueError):
        cyclic_x = cyclic_y = cyclic_z = cyclic

    def _maybe_wrap_coo(w, Lw, cyclic):
        if 0 <= w < Lw:
            return w
        if cyclic:
            return w % Lw
        return None

    for i, j, k in product(range(Lx), range(Ly), range(Lz)):
        if (coo_filter is None) or coo_filter(i, j, k):
            for stepper in steppers:
                i2, j2, k2 = stepper(i, j, k)

                i2 = _maybe_wrap_coo(i2, Lx, cyclic_x)
                j2 = _maybe_wrap_coo(j2, Ly, cyclic_y)
                k2 = _maybe_wrap_coo(k2, Lz, cyclic_z)

                if all(x is not None for x in (i2, j2, k2)):
                    yield (i, j, k), (i2, j2, k2)


def gen_3d_plaquette(coo0, steps):
    """Generate a plaquette at site ``coo0`` by stepping first in ``steps`` and
    then the reverse steps.

    Parameters
    ----------
    coo0 : tuple
        The coordinate of the first site in the plaquette.
    steps : tuple
        The steps that generate the plaquette. Each element must be one of
        ``('x+', 'x-', 'y+', 'y-', 'z+', 'z-')``.

    Yields
    ------
    coo : tuple
        The coordinates of the plaquette sites. The last coordinate equals the
        first coordinate.
    """
    x, y, z = coo0
    smap = {"+": +1, "-": -1}
    step_backs = []
    yield x, y, z
    for step in steps:
        d, s = step
        x, y, z = {
            "x": (x + smap[s], y, z),
            "y": (x, y + smap[s], z),
            "z": (x, y, z + smap[s]),
        }[d]
        yield x, y, z
        step_backs.append(d + "-" if s == "+" else "-")
    for step in step_backs:
        d, s = step
        x, y, z = {
            "x": (x + smap[s], y, z),
            "y": (x, y + smap[s], z),
            "z": (x, y, z + smap[s]),
        }[d]
        yield x, y, z


def gen_3d_plaquettes(Lx, Ly, Lz, tiling="1"):
    """Generate a tiling of plaquettes in a cubic 3D lattice.

    Parameters
    ----------
    Lx : int
        The length of the lattice in the x direction.
    Ly : int
        The length of the lattice in the y direction.
    Lz : int
        The length of the lattice in the z direction.
    tiling : {'1', '2', '4', 'full'}
        The tiling to use:

        - '1': plaquettes in a sparse checkerboard pattern, such that each edge
          is covered by a maximum of one plaquette.
        - '2': less sparse checkerboard pattern, such that each edge is covered
          by a maximum of two plaquettes.
        - '4' or 'full': dense tiling of plaquettes. Each bulk edge is covered
          four times.

    Yields
    ------
    plaquette : tuple[tuple[int]]
        The coordinates of each plaquette. The last coordinate equals the first
        coordinate.
    """
    if isinstance(tiling, int):
        tiling = str(tiling)

    if tiling == "1":
        for x, y, z in itertools.product(range(Lx), range(Ly), range(Lz)):
            if (x % 2 == 0) and (y % 2 == 0) and (x < Lx - 1 and y < Ly - 1):
                yield tuple(gen_3d_plaquette((x, y, z), ("x+", "y+")))
            if (y % 2 == 1) and (z % 2 == 0) and (y < Ly - 1 and z < Lz - 1):
                yield tuple(gen_3d_plaquette((x, y, z), ("y+", "z+")))
            if (z % 2 == 1) and (x % 2 == 1) and (z < Lz - 1 and x < Lx - 1):
                yield tuple(gen_3d_plaquette((x, y, z), ("z+", "x+")))
    elif tiling == "2":
        for x, y, z in itertools.product(range(Lx), range(Ly), range(Lz)):
            if ((x + y) % 2 == 0) and (x < Lx - 1 and y < Ly - 1):
                yield tuple(gen_3d_plaquette((x, y, z), ("x+", "y+")))
            if ((y + z) % 2 == 0) and (y < Ly - 1 and z < Lz - 1):
                yield tuple(gen_3d_plaquette((x, y, z), ("y+", "z+")))
            if ((x + z) % 2 == 1) and (z < Lz - 1 and x < Lx - 1):
                yield tuple(gen_3d_plaquette((x, y, z), ("z+", "x+")))
    elif tiling in ("4", "full"):
        for x, y, z in itertools.product(range(Lx), range(Ly), range(Lz)):
            if x < Lx - 1 and y < Ly - 1:
                yield tuple(gen_3d_plaquette((x, y, z), ("x+", "y+")))
            if y < Ly - 1 and z < Lz - 1:
                yield tuple(gen_3d_plaquette((x, y, z), ("y+", "z+")))
            if z < Lz - 1 and x < Lx - 1:
                yield tuple(gen_3d_plaquette((x, y, z), ("z+", "x+")))
    else:
        raise ValueError(
            "Invalid tiling: {}. Must be one of '1', '2', '4', 'full'."
        )


def gen_3d_strings(Lx, Ly, Lz):
    """Generate all straight strings that span a cubic 3D lattice.

    Parameters
    ----------
    Lx : int
        The number of x-slices.
    Ly : int
        The number of y-slices.
    Lz : int
        The number of z-slices.

    Yields
    ------
    string : tuple[tuple[int, int, int], ...]
        The coordinates of a string that spans one lattice direction.
    """
    for x, y in itertools.product(range(Lx), range(Ly)):
        yield tuple((x, y, z) for z in range(Lz))
    for y, z in itertools.product(range(Ly), range(Lz)):
        yield tuple((x, y, z) for x in range(Lx))
    for x, z in itertools.product(range(Lx), range(Lz)):
        yield tuple((x, y, z) for y in range(Ly))


class Rotator3D:
    """Map coordinates and contraction functions between lattice directions.

    This mapping lets the core algorithms operate without modifying the tensor
    network.
    """

    def __init__(self, tn, xrange, yrange, zrange, from_which):
        check_opt(
            "from_which",
            from_which,
            {"xmin", "xmax", "ymin", "ymax", "zmin", "zmax"},
        )

        if xrange is None:
            xrange = (0, tn.Lx - 1)
        if yrange is None:
            yrange = (0, tn.Ly - 1)
        if zrange is None:
            zrange = (0, tn.Lz - 1)

        self.xrange = xrange
        self.yrange = yrange
        self.zrange = zrange
        self.from_which = from_which
        self.plane = from_which[0]

        if self.plane == "x":
            # -> no rotation needed
            self.imin, self.imax = sorted(xrange)
            self.jmin, self.jmax = sorted(yrange)
            self.kmin, self.kmax = sorted(zrange)
            self.x_tag = tn.x_tag
            self.y_tag = tn.y_tag
            self.z_tag = tn.z_tag
            self.site_tag = tn.site_tag
            self.is_cyclic_x = tn.is_cyclic_x
            self.is_cyclic_y = tn.is_cyclic_y
            self.is_cyclic_z = tn.is_cyclic_z

        elif self.plane == "y":
            # -> (y, z, x)
            self.imin, self.imax = sorted(yrange)
            self.jmin, self.jmax = sorted(zrange)
            self.kmin, self.kmax = sorted(xrange)
            self.x_tag = tn.y_tag
            self.y_tag = tn.z_tag
            self.z_tag = tn.x_tag
            self.site_tag = lambda i, j, k: tn.site_tag(k, i, j)
            self.is_cyclic_x = tn.is_cyclic_y
            self.is_cyclic_y = tn.is_cyclic_z
            self.is_cyclic_z = tn.is_cyclic_x

        else:  # self.plane == 'z'
            # -> (z, x, y)
            self.imin, self.imax = sorted(zrange)
            self.jmin, self.jmax = sorted(xrange)
            self.kmin, self.kmax = sorted(yrange)
            self.x_tag = tn.z_tag
            self.y_tag = tn.x_tag
            self.z_tag = tn.y_tag
            self.site_tag = lambda i, j, k: tn.site_tag(j, k, i)
            self.is_cyclic_x = tn.is_cyclic_z
            self.is_cyclic_y = tn.is_cyclic_x
            self.is_cyclic_z = tn.is_cyclic_y

        if "min" in self.from_which:
            # -> sweeps are increasing
            self.sweep = range(self.imin, self.imax + 1, +1)
            self.istep = +1
        else:  # 'max'
            # -> sweeps are decreasing
            self.sweep = range(self.imax, self.imin - 1, -1)
            self.istep = -1

    @property
    def sweep_other(self):
        return itertools.product(
            range(self.jmin, self.jmax + 1),
            range(self.kmin, self.kmax + 1),
        )

    @functools.cached_property
    def cyclic_x(self):
        return self.is_cyclic_x(
            (self.jmin + self.jmax) // 2,
            (self.kmin + self.kmax) // 2,
            self.imin,
            self.imax,
        )

    @functools.cached_property
    def cyclic_y(self):
        return self.is_cyclic_y(
            (self.kmin + self.kmax) // 2,
            (self.imin + self.imax) // 2,
            self.jmin,
            self.jmax,
        )

    @functools.cached_property
    def cyclic_z(self):
        return self.is_cyclic_z(
            (self.imin + self.imax) // 2,
            (self.jmin + self.jmax) // 2,
            self.kmin,
            self.kmax,
        )

    def get_jnext(self, j):
        if j == self.jmax:
            if self.cyclic_y:
                # wrap around
                return self.jmin
            # no more steps
            return None
        # normal step
        return j + 1

    def get_knext(self, k):
        if k == self.kmax:
            if self.cyclic_z:
                # wrap around
                return self.kmin
            # no more steps
            return None
        # normal step
        return k + 1


# reference for viewing a cube from each direction
#
#      ┌──┐        ┌──┐        ┌──┐        ┌──┐        ┌──┐        ┌──┐
#      │y+│        │z+│        │x-│        │y-│        │z-│        │x+│
#   ┌──┼──┼──┐  ┌──┼──┼──┐  ┌──┼──┼──┐  ┌──┼──┼──┐  ┌──┼──┼──┐  ┌──┼──┼──┐
#   │z-│x-│z+│  │x-│y-│x+│  │y+│z-│y-│  │z-│x+│z+│  │x-│y+│x+│  │y+│z+│y-│
#   └──┼──┼──┘, └──┼──┼──┘, └──┼──┼──┘, └──┼──┼──┘, └──┼──┼──┘, └──┼──┼──┘
#      │y-│        │z-│        │x+│        │y+│        │z+│        │x-│
#      └──┘        └──┘        └──┘        └──┘        └──┘        └──┘


_canonize_plane_opts = {
    "xmin": {
        "yreverse": False,
        "zreverse": False,
        "coordinate_order": "yz",
        "stepping_order": "zy",
    },
    "ymin": {
        "zreverse": False,
        "xreverse": True,
        "coordinate_order": "zx",
        "stepping_order": "xz",
    },
    "zmin": {
        "xreverse": True,
        "yreverse": True,
        "coordinate_order": "xy",
        "stepping_order": "yx",
    },
    "xmax": {
        "yreverse": True,
        "zreverse": True,
        "coordinate_order": "yz",
        "stepping_order": "zy",
    },
    "ymax": {
        "zreverse": True,
        "xreverse": False,
        "coordinate_order": "zx",
        "stepping_order": "xz",
    },
    "zmax": {
        "xreverse": False,
        "yreverse": False,
        "coordinate_order": "xy",
        "stepping_order": "yx",
    },
}


_compress_plane_opts = {
    "xmin": {
        "yreverse": True,
        "zreverse": True,
        "coordinate_order": "yz",
        "stepping_order": "zy",
    },
    "ymin": {
        "zreverse": True,
        "xreverse": False,
        "coordinate_order": "zx",
        "stepping_order": "xz",
    },
    "zmin": {
        "xreverse": False,
        "yreverse": False,
        "coordinate_order": "xy",
        "stepping_order": "yx",
    },
    "xmax": {
        "yreverse": False,
        "zreverse": False,
        "coordinate_order": "yz",
        "stepping_order": "zy",
    },
    "ymax": {
        "zreverse": False,
        "xreverse": True,
        "coordinate_order": "zx",
        "stepping_order": "xz",
    },
    "zmax": {
        "xreverse": True,
        "yreverse": True,
        "coordinate_order": "xy",
        "stepping_order": "yx",
    },
}

BOUNDARY_SEQUENCE_MAP = {
    "xmin": "xmin",
    "xmax": "xmax",
    "ymin": "ymin",
    "ymax": "ymax",
    "zmin": "zmin",
    "zmax": "zmax",
}


def parse_boundary_sequence(sequence):
    if isinstance(sequence, str) and sequence in BOUNDARY_SEQUENCE_MAP:
        return (sequence,)
    return tuple(BOUNDARY_SEQUENCE_MAP[s] for s in sequence)


class TensorNetwork3D(TensorNetworkGen):
    """Mixin class for tensor networks with a cubic lattice three-dimensional
    structure.
    """

    _NDIMS = 3
    _EXTRA_PROPS = (
        "_site_tag_id",
        "_x_tag_id",
        "_y_tag_id",
        "_z_tag_id",
        "_Lx",
        "_Ly",
        "_Lz",
    )

    def _compatible_3d(self, other):
        """Check whether ``self`` and ``other`` are compatible 3D tensor
        networks such that they can remain a 3D tensor network when combined.
        """
        return isinstance(other, TensorNetwork3D) and all(
            getattr(self, e) == getattr(other, e)
            for e in TensorNetwork3D._EXTRA_PROPS
        )

    def combine(self, other, *, virtual=False, check_collisions=True):
        """Combine this tensor network with another tensor network.

        Return a :class:`TensorNetwork3D` instance when the inputs are
        compatible.

        Parameters
        ----------
        other : TensorNetwork3D or TensorNetwork
            The tensor network to combine with this tensor network.
        virtual : bool, optional
            If ``False``, copy the tensors from both inputs. If ``True``,
            reference the input tensors as virtual tensors.
        check_collisions : bool, optional
            Whether to check for index collisions before combining the tensor
            networks. If ``True``, rename conflicting inner indices.

        Returns
        -------
        TensorNetwork3D or TensorNetwork
            The combined tensor network.
        """
        new = super().combine(
            other, virtual=virtual, check_collisions=check_collisions
        )
        if self._compatible_3d(other):
            new.view_as_(TensorNetwork3D, like=self)
        return new

    @property
    def Lx(self):
        """The number of x-slices."""
        return self._Lx

    @property
    def Ly(self):
        """The number of y-slices."""
        return self._Ly

    @property
    def Lz(self):
        """The number of z-slices."""
        return self._Lz

    @property
    def nsites(self):
        """The total number of sites."""
        return self._Lx * self._Ly * self._Lz

    def site_tag(self, i, j=None, k=None):
        """Return the tag for a site.

        Parameters
        ----------
        i : int or tuple[int, int, int]
            The x-coordinate, or all three coordinates as a tuple.
        j : int, optional
            The y-coordinate. Required when ``i`` is not a coordinate tuple.
        k : int, optional
            The z-coordinate. Required when ``i`` is not a coordinate tuple.

        Returns
        -------
        str
            The site tag.
        """
        if j is None:
            i, j, k = i
        if not isinstance(i, str):
            i = i % self.Lx
        if not isinstance(j, str):
            j = j % self.Ly
        if not isinstance(k, str):
            k = k % self.Lz
        return self.site_tag_id.format(i, j, k)

    @property
    def x_tag_id(self):
        """The format string for x-slice tags."""
        return self._x_tag_id

    def x_tag(self, i):
        if not isinstance(i, str):
            i = i % self.Lx
        return self.x_tag_id.format(i)

    @property
    def x_tags(self):
        """A tuple of all of the ``Lx`` different x-slice tags."""
        return tuple(map(self.x_tag, range(self.Lx)))

    @property
    def y_tag_id(self):
        """The format string for y-slice tags."""
        return self._y_tag_id

    def y_tag(self, j):
        if not isinstance(j, str):
            j = j % self.Ly
        return self.y_tag_id.format(j)

    @property
    def y_tags(self):
        """A tuple of all of the ``Ly`` different y-slice tags."""
        return tuple(map(self.y_tag, range(self.Ly)))

    @property
    def z_tag_id(self):
        """The format string for z-slice tags."""
        return self._z_tag_id

    def z_tag(self, k):
        if not isinstance(k, str):
            k = k % self.Lz
        return self.z_tag_id.format(k)

    @property
    def z_tags(self):
        """A tuple of all of the ``Lz`` different z-slice tags."""
        return tuple(map(self.z_tag, range(self.Lz)))

    def maybe_convert_coo(self, coo):
        """Convert a coordinate triplet to its site tag.

        Parameters
        ----------
        coo : object
            The value to convert.

        Returns
        -------
        str or object
            The site tag, or the unchanged input if it is not a coordinate
            triplet.
        """
        if not isinstance(coo, str):
            try:
                i, j, k = map(int, coo)
                return self.site_tag(i, j, k)
            except (ValueError, TypeError):
                pass
        return coo

    def has_site(self, site):
        """Check whether a value is a valid site coordinate.

        Parameters
        ----------
        site : object
            The value to check.

        Returns
        -------
        bool
            Whether ``site`` is an integer coordinate within the lattice
            bounds.
        """
        if not isinstance(site, tuple) or len(site) != 3:
            return False
        i, j, k = site
        return (
            isinstance(i, Integral)
            and isinstance(j, Integral)
            and isinstance(k, Integral)
            and (0 <= i < self.Lx)
            and (0 <= j < self.Ly)
            and (0 <= k < self.Lz)
        )

    def _get_tids_from_tags(self, tags, which="all"):
        """Support coordinates in methods that select tensors by tag."""
        tags = self.maybe_convert_coo(tags)
        return super()._get_tids_from_tags(tags, which=which)

    def gen_site_coos(self):
        """Generate coordinates for all the sites in this 3D tensor network."""
        return product(range(self.Lx), range(self.Ly), range(self.Lz))

    def gen_bond_coos(self):
        """Generate coordinate pairs for all bonds in this tensor network."""
        return gen_3d_bonds(
            self.Lx,
            self.Ly,
            self.Lz,
            steppers=[
                lambda i, j, k: (i + 1, j, k),
                lambda i, j, k: (i, j + 1, k),
                lambda i, j, k: (i, j, k + 1),
            ],
            cyclic=(
                self.is_cyclic_x(),
                self.is_cyclic_y(),
                self.is_cyclic_z(),
            ),
        )

    def valid_coo(self, coo, xrange=None, yrange=None, zrange=None):
        """Check whether ``coo`` is in-bounds.

        Parameters
        ----------
        coo : (int, int, int)
            The coordinate to check.
        xrange, yrange, zrange : (int, int), optional
            The range of allowed values for the x, y, and z coordinates.

        Returns
        -------
        bool
        """
        if xrange is None:
            xrange = (0, self.Lx - 1)
        if yrange is None:
            yrange = (0, self.Ly - 1)
        if zrange is None:
            zrange = (0, self.Lz - 1)
        return all(
            mn <= u <= mx for u, (mn, mx) in zip(coo, (xrange, yrange, zrange))
        )

    def get_ranges_present(self):
        """Return the range of site coordinates in this tensor network.

        Returns
        -------
        xrange, yrange, zrange : tuple[tuple[int, int]]
            The minimum and maximum site coordinates present in each direction.

        Examples
        --------

            >>> tn = qtn.TN3D_rand(4, 4, 4, 2)
            >>> tn_sub = tn.select_local('I1,2,3', max_distance=1)
            >>> tn_sub.get_ranges_present()
            ((0, 2), (1, 3), (2, 3))

        """
        xmin = ymin = zmin = float("inf")
        xmax = ymax = zmax = float("-inf")
        for i, j, k in self.gen_sites_present():
            xmin = min(i, xmin)
            ymin = min(j, ymin)
            zmin = min(k, zmin)
            xmax = max(i, xmax)
            ymax = max(j, ymax)
            zmax = max(k, zmax)
        return (xmin, xmax), (ymin, ymax), (zmin, zmax)

    def is_cyclic_x(self, j=None, k=None, imin=None, imax=None):
        """Check for a periodic bond in the x direction.

        Parameters
        ----------
        j, k : int, optional
            The y- and z-coordinates. Each default is at the lattice center.
        imin, imax : int, optional
            The x-coordinates. The defaults are ``0`` and ``Lx - 1``.

        Returns
        -------
        bool
            Whether a bond connects ``(imin, j, k)`` and ``(imax, j, k)``. The
            result is ``False`` when ``imin`` and ``imax`` are adjacent.
        """
        if imin is None:
            imin = 0
        if imax is None:
            imax = self.Lx - 1

        if abs(imax - imin) <= 1:
            # first and last sites already connected -> a bit undefined
            return False

        if j is None:
            j = self.Ly // 2
        if k is None:
            k = self.Lz // 2

        return bool(
            bonds(
                self[self.site_tag(imin, j, k)],
                self[self.site_tag(imax, j, k)],
            )
        )

    def is_cyclic_y(self, k=None, i=None, jmin=None, jmax=None):
        """Check for a periodic bond in the y direction.

        Parameters
        ----------
        k, i : int, optional
            The z- and x-coordinates. Each default is at the lattice center.
        jmin, jmax : int, optional
            The y-coordinates. The defaults are ``0`` and ``Ly - 1``.

        Returns
        -------
        bool
            Whether a bond connects ``(i, jmin, k)`` and ``(i, jmax, k)``. The
            result is ``False`` when ``jmin`` and ``jmax`` are adjacent.
        """
        if jmin is None:
            jmin = 0
        if jmax is None:
            jmax = self.Ly - 1

        if abs(jmax - jmin) <= 1:
            # first and last sites already connected -> a bit undefined
            return False

        if i is None:
            i = self.Lx // 2
        if k is None:
            k = self.Lz // 2
        return bool(
            bonds(
                self[self.site_tag(i, jmin, k)],
                self[self.site_tag(i, jmax, k)],
            )
        )

    def is_cyclic_z(self, i=None, j=None, kmin=None, kmax=None):
        """Check for a periodic bond in the z direction.

        Parameters
        ----------
        i, j : int, optional
            The x- and y-coordinates. Each default is at the lattice center.
        kmin, kmax : int, optional
            The z-coordinates. The defaults are ``0`` and ``Lz - 1``.

        Returns
        -------
        bool
            Whether a bond connects ``(i, j, kmin)`` and ``(i, j, kmax)``. The
            result is ``False`` when ``kmin`` and ``kmax`` are adjacent.
        """
        if kmin is None:
            kmin = 0
        if kmax is None:
            kmax = self.Lz - 1

        if abs(kmax - kmin) <= 1:
            # first and last sites already connected -> a bit undefined
            return False

        if i is None:
            i = self.Lx // 2
        if j is None:
            j = self.Ly // 2
        return bool(
            bonds(
                self[self.site_tag(i, j, kmin)],
                self[self.site_tag(i, j, kmax)],
            )
        )

    def __getitem__(self, key):
        """Key based tensor selection, checking for integer based shortcut."""
        return super().__getitem__(self.maybe_convert_coo(key))

    def _repr_info(self):
        info = super()._repr_info()
        info["Lx"] = self.Lx
        info["Ly"] = self.Ly
        info["Lz"] = self.Lz
        info["max_bond"] = self.max_bond()
        return info

    def flatten(
        self,
        fuse_multibonds=True,
        inplace=False,
    ) -> "TensorNetwork3DFlat":
        """Contract all tensors at each site into one tensor per site.

        By default, also fuse multiple bonds between flattened sites.

        Parameters
        ----------
        fuse_multibonds : bool, optional
            Whether to fuse multiple bonds created by flattening.
        inplace : bool, optional
            Whether to modify this tensor network in place.

        Returns
        -------
        TensorNetwork3DFlat
            The flattened tensor network.
        """

        tn = super().flatten(fuse_multibonds=fuse_multibonds, inplace=inplace)

        if not isinstance(tn, TensorNetwork3DFlat):
            tn.view_as_(TensorNetwork3DFlat, like=self)

        return tn

    flatten_ = functools.partialmethod(flatten, inplace=True)

    def gen_pairs(
        self,
        xrange=None,
        yrange=None,
        zrange=None,
        xreverse=False,
        yreverse=False,
        zreverse=False,
        coordinate_order="xyz",
        xstep=None,
        ystep=None,
        zstep=None,
        stepping_order="xyz",
        step_only=None,
    ):
        """Generate coordinate pairs for bonds in a lattice range.

        Parameters
        ----------
        xrange, yrange, zrange : tuple[int, int], optional
            The inclusive coordinate ranges. The full lattice range is the
            default.
        xreverse, yreverse, zreverse : bool, optional
            Whether to reverse each coordinate sweep.
        coordinate_order : str, optional
            The coordinate sweep order. Earlier coordinates change more slowly.
            A direction can be omitted only when its range has length one.
        xstep, ystep, zstep : int, optional
            The step in each bond direction. Each default follows the
            corresponding reverse option.
        stepping_order : str, optional
            The order in which to generate bond directions.
        step_only : int, optional
            Generate only the direction at this position in ``stepping_order``.

        Yields
        ------
        coo_a, coo_b : tuple[int, int, int]
            The coordinates at the ends of each bond.
        """
        if xrange is None:
            xrange = (0, self.Lx - 1)
        if yrange is None:
            yrange = (0, self.Ly - 1)
        if zrange is None:
            zrange = (0, self.Lz - 1)

        # generate the sites and order we will visit them in
        sweeps = {
            "x": (
                range(min(xrange), max(xrange) + 1, +1)
                if not xreverse
                else range(max(xrange), min(xrange) - 1, -1)
            ),
            "y": (
                range(min(yrange), max(yrange) + 1, +1)
                if not yreverse
                else range(max(yrange), min(yrange) - 1, -1)
            ),
            "z": (
                range(min(zrange), max(zrange) + 1, +1)
                if not zreverse
                else range(max(zrange), min(zrange) - 1, -1)
            ),
        }

        # for convenience, allow subselecting part of stepping_order only
        if step_only is not None:
            stepping_order = stepping_order[step_only]

        # at each step generate the bonds
        if xstep is None:
            xstep = -1 if xreverse else +1
        if ystep is None:
            ystep = -1 if yreverse else +1
        if zstep is None:
            zstep = -1 if zreverse else +1
        steps = {
            "x": lambda i, j, k: (i + xstep, j, k),
            "y": lambda i, j, k: (i, j + ystep, k),
            "z": lambda i, j, k: (i, j, k + zstep),
        }

        # make sure all coordinates exist - only allow them not to be specified
        # if their range is a unit slice
        for w in "xyz":
            if w not in coordinate_order:
                if len(sweeps[w]) > 1:
                    raise ValueError(
                        f"{w} not in coordinate_order and is not size 1."
                    )
                else:
                    # just append -> it won't change order as coord is constant
                    coordinate_order += w
        xi, yi, zi = map(coordinate_order.index, "xyz")

        # generate the pairs
        for perm_coo_a in product(*(sweeps[xyz] for xyz in coordinate_order)):
            coo_a = perm_coo_a[xi], perm_coo_a[yi], perm_coo_a[zi]
            for xyz in stepping_order:
                coo_b = steps[xyz](*coo_a)
                # filter out bonds with are out of bounds
                if self.valid_coo(coo_b, xrange, yrange, zrange):
                    yield coo_a, coo_b

    def canonize_plane(
        self,
        xrange,
        yrange,
        zrange,
        equalize_norms=False,
        canonize_opts=None,
        **gen_pair_opts,
    ):
        """Canonize tensor pairs in a lattice range.

        Parameters
        ----------
        xrange, yrange, zrange : tuple[int, int]
            The inclusive coordinate ranges.
        equalize_norms : bool or float, optional
            The norm-equalization option passed to :meth:`canonize_between`.
        canonize_opts : dict, optional
            Additional options passed to :meth:`canonize_between`.
        gen_pair_opts
            Additional options passed to :meth:`gen_pairs`.
        """
        canonize_opts = ensure_dict(canonize_opts)
        canonize_opts.setdefault("equalize_norms", equalize_norms)

        pairs = self.gen_pairs(
            xrange=xrange,
            yrange=yrange,
            zrange=zrange,
            **gen_pair_opts,
        )

        for coo_a, coo_b in pairs:
            tag_a = self.site_tag(*coo_a)
            tag_b = self.site_tag(*coo_b)

            # make sure single tensor at each site, skip if none
            try:
                num_a = len(self.tag_map[tag_a])
                if num_a > 1:
                    self ^= tag_a
            except KeyError:
                continue
            try:
                num_b = len(self.tag_map[tag_b])
                if num_b > 1:
                    self ^= tag_b
            except KeyError:
                continue

            self.canonize_between(tag_a, tag_b, **canonize_opts)

    def compress_plane(
        self,
        xrange,
        yrange,
        zrange,
        max_bond=None,
        cutoff=1e-10,
        equalize_norms=False,
        compress_opts=None,
        **gen_pair_opts,
    ):
        """Compress tensor pairs in a lattice range.

        Parameters
        ----------
        xrange, yrange, zrange : tuple[int, int]
            The inclusive coordinate ranges.
        max_bond : int, optional
            The maximum bond dimension after compression.
        cutoff : float, optional
            The singular-value cutoff.
        equalize_norms : bool or float, optional
            The norm-equalization option passed to :meth:`compress_between`.
        compress_opts : dict, optional
            Additional options passed to :meth:`compress_between`.
        gen_pair_opts
            Additional options passed to :meth:`gen_pairs`.
        """
        compress_opts = ensure_dict(compress_opts)
        compress_opts.setdefault("absorb", "both")
        compress_opts.setdefault("equalize_norms", equalize_norms)

        pairs = self.gen_pairs(
            xrange=xrange,
            yrange=yrange,
            zrange=zrange,
            **gen_pair_opts,
        )

        for coo_a, coo_b in pairs:
            tag_a = self.site_tag(*coo_a)
            tag_b = self.site_tag(*coo_b)

            # make sure single tensor at each site, skip if none
            try:
                num_a = len(self.tag_map[tag_a])
                if num_a > 1:
                    self ^= tag_a
            except KeyError:
                continue
            try:
                num_b = len(self.tag_map[tag_b])
                if num_b > 1:
                    self ^= tag_b
            except KeyError:
                continue

            self.compress_between(
                tag_a, tag_b, max_bond=max_bond, cutoff=cutoff, **compress_opts
            )

    def _contract_boundary_core_via_2d(
        self,
        xrange,
        yrange,
        zrange,
        from_which,
        max_bond,
        cutoff=1e-10,
        method="local-early",
        layer_tags=None,
        **compress_opts,
    ):
        from quimb.tensor.tn2d.compress import tensor_network_2d_compress

        r2d = Rotator3D(self, xrange, yrange, zrange, from_which)
        site_tag = r2d.site_tag
        istep = r2d.istep

        def _do_compress(site_tags):
            nonlocal self

            site_tags, untag_groups = parse_site_tag_groups(self, site_tags)
            self, tn_boundary = self.partition(site_tags, inplace=True)

            tensor_network_2d_compress(
                tn_boundary,
                max_bond=max_bond,
                cutoff=cutoff,
                method=method,
                site_tags=site_tags,
                inplace=True,
                **compress_opts,
            )

            self |= tn_boundary

            # also clean tensors replaced during compression
            untag_groups(self)

        # the initial plane can contain several layers
        site_tags = [site_tag(r2d.sweep[0], j, k) for j, k in r2d.sweep_other]
        if any(len(self.tag_map[st]) > 1 for st in site_tags):
            _do_compress(site_tags)

        if layer_tags is None:
            layer_tags = [None]

        for i in r2d.sweep[:-1]:
            for layer_tag in layer_tags:
                if layer_tag is None:
                    # group all tensors tagged (i,j,k) OR (i+istep,j,k)
                    site_tags = [
                        (site_tag(i, j, k), site_tag(i + istep, j, k))
                        for j, k in r2d.sweep_other
                    ]
                else:
                    # group all tagged (i,j,k) OR ((i+istep,j,k) AND layer_tag)
                    site_tags = [
                        (
                            site_tag(i, j, k),
                            (site_tag(i + istep, j, k), layer_tag),
                        )
                        for j, k in r2d.sweep_other
                    ]

                _do_compress(site_tags)

    def _contract_boundary_core(
        self,
        xrange,
        yrange,
        zrange,
        from_which,
        max_bond,
        cutoff=1e-10,
        canonize=True,
        canonize_interleave=True,
        layer_tags=None,
        compress_late=True,
        equalize_norms=False,
        compress_opts=None,
        canonize_opts=None,
    ):
        """Core function for the 'peps' method boundary contraction, which
        eagerly contracts two layers of tensors, then compresses all the bonds,
        possibly interleaving canonization between e.g. each direction of
        compression sweep.
        """
        canonize_opts = ensure_dict(canonize_opts)
        canonize_opts.setdefault("absorb", "right")
        compress_opts = ensure_dict(compress_opts)
        compress_opts.setdefault("absorb", "both")

        r3d = Rotator3D(self, xrange, yrange, zrange, from_which)
        site_tag = r3d.site_tag
        plane, istep = r3d.plane, r3d.istep
        jmin, jmax = r3d.jmin, r3d.jmax
        kmin, kmax = r3d.kmin, r3d.kmax

        if canonize_interleave:
            # interleave canonizing and compressing in each direction
            step_onlys = [0, 1]
        else:
            # perform whole sweep of canonizing before compressing
            step_onlys = [None]

        if layer_tags is None:
            layer_tags = [None]

        for i in r3d.sweep[:-1]:
            for layer_tag in layer_tags:
                for j in range(jmin, jmax + 1):
                    for k in range(kmin, kmax + 1):
                        tag1 = site_tag(i, j, k)  # outer
                        tag2 = site_tag(i + istep, j, k)  # inner

                        if (tag1 not in self.tag_map) or (
                            tag2 not in self.tag_map
                        ):
                            # allow completely missing sites
                            continue

                        if (layer_tag is None) or len(self.tag_map[tag2]) == 1:
                            # contract *any* tensors with pair of coordinates
                            self.contract_((tag1, tag2), which="any")
                        else:
                            # ensure boundary is single tensor per site
                            if len(self.tag_map[tag1]) > 1:
                                self ^= tag1

                            # contract specific pair (i.e. one 'inner' layer)
                            self.contract_between(
                                tag1,
                                (tag2, layer_tag),
                                equalize_norms=equalize_norms,
                            )

                            # drop inner site tag merged into outer boundary so
                            # we can still uniquely identify inner tensors
                            if layer_tag != layer_tags[-1]:
                                self[tag1].drop_tags(tag2)

                        if not compress_late:
                            (tid1,) = self.tag_map[tag1]
                            for tidn in self._get_neighbor_tids(tid1):
                                t1, tn = self._tids_get(tid1, tidn)
                                if bonds_size(t1, tn) > max_bond:
                                    self._compress_between_tids(
                                        tid1,
                                        tidn,
                                        max_bond=max_bond,
                                        cutoff=cutoff,
                                        equalize_norms=equalize_norms,
                                        **compress_opts,
                                    )

                if compress_late:
                    for step_only in step_onlys:
                        if canonize:
                            self.canonize_plane(
                                xrange=xrange if plane != "x" else (i, i),
                                yrange=yrange if plane != "y" else (i, i),
                                zrange=zrange if plane != "z" else (i, i),
                                equalize_norms=equalize_norms,
                                canonize_opts=canonize_opts,
                                step_only=step_only,
                                **_canonize_plane_opts[from_which],
                            )
                        self.compress_plane(
                            xrange=xrange if plane != "x" else (i, i),
                            yrange=yrange if plane != "y" else (i, i),
                            zrange=zrange if plane != "z" else (i, i),
                            max_bond=max_bond,
                            cutoff=cutoff,
                            equalize_norms=equalize_norms,
                            compress_opts=compress_opts,
                            step_only=step_only,
                            **_compress_plane_opts[from_which],
                        )

    def _contract_boundary_projector(
        self,
        xrange,
        yrange,
        zrange,
        from_which,
        max_bond=None,
        cutoff=1e-10,
        canonize=False,
        layer_tags=None,
        lazy=False,
        equalize_norms=False,
        optimize="auto-hq",
        compress_opts=None,
        canonize_opts=None,
    ):
        compress_opts = ensure_dict(compress_opts)

        r = Rotator3D(self, xrange, yrange, zrange, from_which)

        for i, inext in pairwise(r.sweep):
            if canonize:
                # do some simple gauging of the layers we will be contracting
                canonize_opts = ensure_dict(canonize_opts)
                canonize_opts.setdefault("max_iterations", 2)
                tn_x_layers = self.select_any([r.x_tag(i), r.x_tag(inext)])
                tn_x_layers.gauge_all_(**canonize_opts)

            # we compute the projectors from an untouched copy
            tn_calc = self.copy()

            for j, k in r.sweep_other:
                # get next neighboring sites, wrapping around if necessary
                jnext = r.get_jnext(j)
                knext = r.get_knext(k)

                tag_ijk = r.site_tag(i, j, k)
                tag_ip1jk = r.site_tag(inext, j, k)
                rtags = (tag_ijk, tag_ip1jk)

                poss_ltags = []
                if jnext is not None:
                    poss_ltags.append(
                        (r.site_tag(i, jnext, k), r.site_tag(inext, jnext, k))
                    )
                if knext is not None:
                    poss_ltags.append(
                        (r.site_tag(i, j, knext), r.site_tag(inext, j, knext))
                    )

                for ltags in poss_ltags:
                    tn_calc.insert_compressor_between_regions(
                        ltags,
                        rtags,
                        new_ltags=ltags,
                        new_rtags=rtags,
                        insert_into=self,
                        max_bond=max_bond,
                        cutoff=cutoff,
                        **compress_opts,
                    )

            if not lazy:
                # contract each pair of boundary tensors with their projectors
                for j, k in r.sweep_other:
                    self.contract_tags_(
                        (r.site_tag(i, j, k), r.site_tag(inext, j, k)),
                        optimize=optimize,
                    )

            if equalize_norms:
                for t in self.select_tensors(r.x_tag(inext)):
                    self.strip_exponent(t, equalize_norms)

    def _contract_boundary_l2bp(
        self,
        xrange,
        yrange,
        zrange,
        from_which,
        max_bond=None,
        cutoff=1e-10,
        canonize=False,
        layer_tags=None,
        lazy=False,
        equalize_norms=False,
        optimize="auto-hq",
        compress_opts=None,
    ):
        from quimb.tensor.belief_propagation import l2bp

        compress_opts = ensure_dict(compress_opts)
        r = Rotator3D(self, xrange, yrange, zrange, from_which)

        for i0, i1 in pairwise(r.sweep):
            tnp = self.partition([r.x_tag(i0), r.x_tag(i1)], inplace=True)[1]

            regions = [
                (r.site_tag(i0, j, k), r.site_tag(i1, j, k))
                for j, k in r.sweep_other
            ]
            regions, untag_groups = parse_site_tag_groups(tnp, regions)

            l2bp.compress_l2bp(
                tnp,
                max_bond=max_bond,
                cutoff=cutoff,
                site_tags=regions,
                optimize=optimize,
                lazy=lazy,
                inplace=True,
                **compress_opts,
            )
            untag_groups(tnp)
            self |= tnp

            if equalize_norms:
                for t in self.select_tensors(r.x_tag(i1)):
                    self.strip_exponent(t, equalize_norms)

    def contract_boundary_from(
        self,
        xrange,
        yrange,
        zrange,
        from_which,
        max_bond=None,
        *,
        cutoff=1e-10,
        method=None,
        equalize_norms=False,
        compress_opts=None,
        inplace=False,
        **contract_boundary_opts,
    ):
        """Contract a rectangular region from one boundary.

        Parameters
        ----------
        xrange, yrange, zrange : tuple[int, int]
            The inclusive bounds of the region.
        from_which : {'xmin', 'xmax', 'ymin', 'ymax', 'zmin', 'zmax'}
            The boundary from which to contract.
        max_bond : int, optional
            The maximum bond dimension after compression.
        cutoff : float, optional
            The singular-value cutoff.
        method : str, optional
            The boundary compression method, see :meth:`contract_boundary`.
            Defaults to ``"peps"``. ``mode`` is a deprecated alias.
        equalize_norms : bool or float, optional
            Whether to equalize tensor norms during contraction.
        compress_opts : dict, optional
            Additional options for compression.
        inplace : bool, optional
            Whether to modify this tensor network in place.
        contract_boundary_opts
            Additional options for the selected boundary-contraction method.
            For ``layer_tags``, supply tags identifying the layers to
            contract one by one in this order, or ``None`` to contract all
            layers together. Booleans and integers are not accepted.
        """
        parse_layer_tags(contract_boundary_opts.get("layer_tags"))
        method = parse_boundary_method(
            method, contract_boundary_opts, default="peps"
        )
        tn = self if inplace else self.copy()

        # universal options
        contract_boundary_opts["xrange"] = xrange
        contract_boundary_opts["yrange"] = yrange
        contract_boundary_opts["zrange"] = zrange
        contract_boundary_opts["from_which"] = from_which
        contract_boundary_opts["max_bond"] = max_bond
        contract_boundary_opts["cutoff"] = cutoff
        contract_boundary_opts["equalize_norms"] = equalize_norms
        contract_boundary_opts["compress_opts"] = compress_opts

        if method == "peps":
            return tn._contract_boundary_core(**contract_boundary_opts)

        if method == "l2bp3d":
            return tn._contract_boundary_l2bp(**contract_boundary_opts)

        if method == "projector3d":
            return tn._contract_boundary_projector(**contract_boundary_opts)

        return tn._contract_boundary_core_via_2d(
            method=method, **contract_boundary_opts
        )

    contract_boundary_from_ = functools.partialmethod(
        contract_boundary_from, inplace=True
    )

    def _contract_interleaved_boundary_sequence(
        self,
        *,
        contract_boundary_opts=None,
        sequence=None,
        xmin=None,
        xmax=None,
        ymin=None,
        ymax=None,
        zmin=None,
        zmax=None,
        max_separation=1,
        max_unfinished=1,
        around=None,
        strip_exponent=False,
        equalize_norms="auto",
        final_contract=True,
        final_contract_opts=None,
        optimize="auto-hq",
        progbar=False,
        inplace=False,
    ):
        """Unified handler for performing interleaved contractions in a
        sequence of inward boundary directions.
        """
        tn = self if inplace else self.copy()

        contract_boundary_opts = ensure_dict(contract_boundary_opts)

        if equalize_norms == "auto":
            # if we are going to extract exponent at end, assume we
            # should do it throughout the computation as well
            if strip_exponent:
                # but we won't redistribute norms (`True`) during contraction
                equalize_norms = 1.0
            else:
                equalize_norms = False

        # set default starting borders
        if any(d is None for d in (xmin, xmax, ymin, ymax, zmin, zmax)):
            (
                (auto_xmin, auto_xmax),
                (auto_ymin, auto_ymax),
                (auto_zmin, auto_zmax),
            ) = self.get_ranges_present()

        # location of current boundaries
        boundaries = {
            "xmin": auto_xmin if xmin is None else xmin,
            "xmax": auto_xmax if xmax is None else xmax,
            "ymin": auto_ymin if ymin is None else ymin,
            "ymax": auto_ymax if ymax is None else ymax,
            "zmin": auto_zmin if zmin is None else zmin,
            "zmax": auto_zmax if zmax is None else zmax,
        }
        separations = {
            d: boundaries[f"{d}max"] - boundaries[f"{d}min"] for d in "xyz"
        }
        if around is not None:
            target_xmin = min(x[0] for x in around)
            target_xmax = max(x[0] for x in around)
            target_ymin = min(x[1] for x in around)
            target_ymax = max(x[1] for x in around)
            target_zmin = min(x[2] for x in around)
            target_zmax = max(x[2] for x in around)
            target_check = {
                "xmin": lambda x: x >= target_xmin - 1,
                "xmax": lambda x: x <= target_xmax + 1,
                "ymin": lambda y: y >= target_ymin - 1,
                "ymax": lambda y: y <= target_ymax + 1,
                "zmin": lambda z: z >= target_zmin - 1,
                "zmax": lambda z: z <= target_zmax + 1,
            }

        if sequence is None:
            sequence = []
            if tn.is_cyclic_x():
                sequence.append("xmin")
            else:
                sequence.extend(["xmin", "xmax"])

            if tn.is_cyclic_y():
                sequence.append("ymin")
            else:
                sequence.extend(["ymin", "ymax"])

            if tn.is_cyclic_z():
                sequence.append("zmin")
            else:
                sequence.extend(["zmin", "zmax"])

        else:
            sequence = parse_boundary_sequence(sequence)

        def _is_finished(direction):
            return (
                # two opposing sides have got sufficiently close
                (separations[direction[0]] <= max_separation)
                or (
                    # there is a target region
                    (around is not None)
                    and
                    # and we have reached it
                    target_check[direction](boundaries[direction])
                )
            )

        if progbar:
            pbar = Progbar()
            pbar.set_description(
                f"contracting boundary, Lx={tn.Lx}, Ly={tn.Ly}, Lz={tn.Lz}"
            )
        else:
            pbar = None

        sequence = [d for d in sequence if not _is_finished(d)]
        while sequence:
            direction = sequence.pop(0)
            if _is_finished(direction):
                # just remove direction from sequence
                continue
            # do a contraction, and keep direction in sequence to try again
            sequence.append(direction)

            if pbar is not None:
                pbar.set_description(
                    f"contracting {direction}, "
                    f"Lx={separations['x'] + 1}, "
                    f"Ly={separations['y'] + 1}, "
                    f"Lz={separations['z'] + 1}"
                )

            if direction[0] == "x":
                if direction[1:] == "min":
                    xrange = (boundaries["xmin"], boundaries["xmin"] + 1)
                else:  # xmax
                    xrange = (boundaries["xmax"] - 1, boundaries["xmax"])
                yrange = (boundaries["ymin"], boundaries["ymax"])
                zrange = (boundaries["zmin"], boundaries["zmax"])
            elif direction[0] == "y":
                if direction[1:] == "min":
                    yrange = (boundaries["ymin"], boundaries["ymin"] + 1)
                else:  # ymax
                    yrange = (boundaries["ymax"] - 1, boundaries["ymax"])
                xrange = (boundaries["xmin"], boundaries["xmax"])
                zrange = (boundaries["zmin"], boundaries["zmax"])
            else:  # z
                if direction[1:] == "min":
                    zrange = (boundaries["zmin"], boundaries["zmin"] + 1)
                else:  # zmax
                    zrange = (boundaries["zmax"] - 1, boundaries["zmax"])
                xrange = (boundaries["xmin"], boundaries["xmax"])
                yrange = (boundaries["ymin"], boundaries["ymax"])

            # do the contractions!
            tn.contract_boundary_from_(
                xrange=xrange,
                yrange=yrange,
                zrange=zrange,
                from_which=direction,
                equalize_norms=equalize_norms,
                **contract_boundary_opts,
            )

            # update the boundaries and separations
            xyz, minmax = direction[0], direction[1:]
            separations[xyz] -= 1
            if minmax == "min":
                boundaries[direction] += 1
            else:
                boundaries[direction] -= 1

            if pbar is not None:
                pbar.update()

            # check if enough directions are finished -> reached max separation
            if (
                sum(separations[d] > max_separation for d in "xyz")
                <= max_unfinished
            ):
                break

        if equalize_norms is True:
            tn.equalize_norms_()

        if pbar is not None:
            pbar.set_description(
                f"contracted boundary, "
                f"Lx={separations['x'] + 1}, "
                f"Ly={separations['y'] + 1}, "
                f"Lz={separations['z'] + 1}"
            )
            pbar.close()

        if final_contract and (around is None):
            final_contract_opts = ensure_dict(final_contract_opts)
            final_contract_opts.setdefault("optimize", optimize)
            final_contract_opts.setdefault("strip_exponent", strip_exponent)
            return tn.contract(inplace=inplace, **final_contract_opts)

        return tn

    def contract_boundary(
        self,
        max_bond=None,
        *,
        cutoff=1e-10,
        method=None,
        canonize=True,
        compress_opts=None,
        sequence=None,
        xmin=None,
        xmax=None,
        ymin=None,
        ymax=None,
        zmin=None,
        zmax=None,
        max_separation=1,
        max_unfinished=1,
        around=None,
        strip_exponent=False,
        equalize_norms="auto",
        final_contract=True,
        final_contract_opts=None,
        optimize="auto-hq",
        progbar=False,
        inplace=False,
        **contract_boundary_opts,
    ):
        """Contract this 3D tensor network by sweeping a sequence of the 2D
        boundaries inward.

        Parameters
        ----------
        max_bond : int, optional
            The maximum bond dimension. If ``None``, use only the cutoff for
            compression. A finite value is recommended for networks with loops.
        cutoff : float, optional
            The cutoff to use when compressing the bonds.
        method : {"peps", "projector3d", "l2bp3d", "projector", "l2bp",
                  "local-early", "local-late", "su", ...}, optional
            The method to use for the contraction, by default ``"peps"``.
            ``mode`` is a deprecated alias.

            - "peps" : eagerly contract two layers of tensors, then compress
              all bonds, possibly interleaving canonization between. This
              method is specific to 3D.
            - "projector3d" : use CTMRG/HOTRG boundary projectors inserted
              between layers to compress lazily. This method is specific to
              3D.
            - "l2bp3d" : use lazy 2-norm belief propagation compression to
              insert projectors between layers. This method is specific to
              3D.
            - "projector", "l2bp", "local-early", "local-late", "su" :
              use any 'arbitrary' geometry compression method (see
              `quimb.tensor.tnag.compress`) to compress the boundary.

        canonize : bool, optional
            Whether to perform canonization/gauging while compressing. What
            this means depends on the method.
        compress_opts : dict, optional
            Low-level options to pass to the individual compression routine.
        sequence : tuple[str, ...], optional
            The boundary sequence. The default contains all three directions.
            The allowed values are ``"xmin"``, ``"xmax"``, ``"ymin"``,
            ``"ymax"``, ``"zmin"``, and ``"zmax"``. The sequence is applied
            cyclically.
        xmin, xmax, ymin, ymax, zmin, zmax : int, optional
            The initial boundaries to start contracting from. By default
            these are chosen as the outermost boundaries which contain
            tensors.
        max_separation : int, optional
            The maximum separation to contract the boundaries to. By default
            this is 1, meaning that the contraction stops when two opposing
            boundaries are adjacent.
        max_unfinished : int, optional
            The maximum number of directions that can remain unfinished before
            the contraction stops.
        around : ((int, int, int), ...), optional
            A set of coordinates to contract around. The contraction stops
            when all coordinates are within the current boundaries.
        strip_exponent : bool, optional
            Whether to strip an overall exponent, log10, from the *final*
            contraction result. If ``True``, a tuple of ``(scalar, exponent)``
            is returned instead of a single scalar.
        equalize_norms : bool, float, or "auto", optional
            Whether to keep tensor norms similar during contraction and store
            the base-10 logarithm of the overall scale in ``tn.exponent``.
            By default, ``"auto"`` follows ``strip_exponent``. A float
            specifies the target norm and is not redistributed at the end.
        final_contract : bool, optional
            Whether to perform the final, exact contraction of the remaining
            tensors once the boundary contraction is finished. If ``around``
            is specified, this is automatically set to ``False``.
        final_contract_opts : dict, optional
            Additional options to pass to the final contraction step.
        optimize : str or list, optional
            The contraction path optimizer to use for the final contraction
            step, if performed. By default uses "auto-hq".
        progbar : bool, optional
            Whether to show a progress bar of the boundary contraction.
        inplace : bool, optional
            Whether to perform the contraction in place or on a copy.
        contract_boundary_opts
            Additional options passed to :meth:`contract_boundary_from`.
            For ``layer_tags``, supply tags identifying the layers to
            contract one by one in this order, or ``None`` to contract all
            layers together. Booleans and integers are not accepted.
        """
        parse_layer_tags(contract_boundary_opts.get("layer_tags"))
        method = parse_boundary_method(
            method, contract_boundary_opts, default="peps"
        )
        contract_boundary_opts["max_bond"] = max_bond
        contract_boundary_opts["cutoff"] = cutoff
        contract_boundary_opts["method"] = method
        contract_boundary_opts["canonize"] = canonize
        contract_boundary_opts["compress_opts"] = compress_opts

        if (method == "peps") and (
            self.is_cyclic_x() or self.is_cyclic_y() or self.is_cyclic_z()
        ):
            raise NotImplementedError(
                "Cannot yet use _contract_boundary_core "
                '(i.e. `method="peps"`) on cyclic networks.'
            )

        return self._contract_interleaved_boundary_sequence(
            contract_boundary_opts=contract_boundary_opts,
            sequence=sequence,
            xmin=xmin,
            xmax=xmax,
            ymin=ymin,
            ymax=ymax,
            zmin=zmin,
            zmax=zmax,
            max_separation=max_separation,
            max_unfinished=max_unfinished,
            around=around,
            strip_exponent=strip_exponent,
            equalize_norms=equalize_norms,
            final_contract=final_contract,
            final_contract_opts=final_contract_opts,
            optimize=optimize,
            progbar=progbar,
            inplace=inplace,
        )

    contract_boundary_ = functools.partialmethod(
        contract_boundary, inplace=True
    )

    def contract_peps_sweep(
        self,
        max_bond,
        cutoff=0.0,
        from_which=None,
        method=None,
        canonize=True,
        canonize_interleave=True,
        peps_opts=None,
        mps_opts=None,
        strip_exponent=False,
        equalize_norms="auto",
        progbar=False,
        inplace=False,
        **kwargs,
    ):
        """Contract this 3D tensor network with a PEPS-to-MPS sweep.

        First contract one lattice direction to produce a 2D tensor network.
        Then contract its rows and columns as matrix product states. This
        method is primarily a reference method.

        Parameters
        ----------
        max_bond : int
            The maximum bond dimension to allow during the contraction. By
            default the MPS bond dimension is set to twice this value.
        cutoff : float, optional
            The cutoff to use when compressing the MPS.
        from_which : {'xmin', 'xmax', 'ymin', 'ymax', 'zmin', 'zmax'}, optional
            Which direction to contract the PEPS from. By default the
            direction which requires the smallest area PEPS is chosen.
        method : {"peps", "projector", ...}, optional
            The boundary contraction method to use, by default ``"peps"``.
            See :meth:`contract_boundary`. ``mode`` is a deprecated alias.
        canonize : bool, optional
            Whether to perform canonization/gauging during the PEPS and MPS
            compression steps. By default applies to both. What this means
            depends on the method.
        canonize_interleave : bool, optional
            If ``method=='peps'``, whether to interleave canonization and
            compression sweeps, or do all canonization then all compression.
        peps_opts : dict, optional
            Additional options to pass to the PEPS compression steps.
        mps_opts : dict, optional
            Additional options to pass to the MPS compression steps.
        strip_exponent : bool, optional
            Whether to strip an overall exponent, log10, from the *final*
            contraction result. If ``True``, a tuple of ``(scalar, exponent)``
            is returned instead of a single scalar.
        equalize_norms : bool, float, or "auto", optional
            Whether to keep tensor norms similar during contraction and store
            the base-10 logarithm of the overall scale in ``tn.exponent``.
            By default, ``"auto"`` follows ``strip_exponent``. A float
            specifies the target norm and is not redistributed at the end.
        progbar : bool, optional
            Whether to show a progress bar of the boundary contraction.
        inplace : bool, optional
            Whether to perform the contraction in place or on a copy.
        kwargs
            Additional options to pass to :meth:`contract_boundary` for the
            PEPS compression steps.
        """
        from quimb.tensor.tn2d.core import TensorNetwork2D

        method = parse_boundary_method(method, kwargs, default="peps")
        tn = self if inplace else self.copy()

        if equalize_norms == "auto":
            # if we are going to extract exponent at end, assume we
            # should do it throughout the computation as well
            if strip_exponent:
                # but we won't redistribute norms (`True`) during contraction
                equalize_norms = 1.0
            else:
                equalize_norms = False

        peps_opts = kwargs | ensure_dict(peps_opts)
        peps_opts.setdefault("max_bond", max_bond)
        peps_opts.setdefault("cutoff", cutoff)
        peps_opts.setdefault("canonize", canonize)
        peps_opts.setdefault("equalize_norms", equalize_norms)
        peps_opts.setdefault("progbar", progbar)

        mps_opts = ensure_dict(mps_opts)
        mps_opts.setdefault("max_bond", 2 * max_bond)
        mps_opts.setdefault("cutoff", cutoff)
        mps_opts.setdefault("sequence", ["b"])
        mps_opts.setdefault("canonize", canonize)
        mps_opts.setdefault("equalize_norms", equalize_norms)
        mps_opts.setdefault("strip_exponent", strip_exponent)
        mps_opts.setdefault("progbar", progbar)
        mps_opts.setdefault("inplace", inplace)

        if from_which is None:
            # choose to contract with the smallest area boundary plane
            plane_sizes = {
                "xmin": tn.Ly * tn.Lz,
                "ymin": tn.Lx * tn.Lz,
                "zmin": tn.Lx * tn.Ly,
            }
            from_which = min(plane_sizes, key=plane_sizes.get)
        else:
            check_opt(
                "from_which",
                from_which,
                ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax"),
            )

        if method == "peps":
            # this specifies that we canonize <- and compress -> in one
            # direction then move on to the second direction (^ v), rather than
            # doing both in a single step
            peps_opts.setdefault("canonize_interleave", canonize_interleave)
            peps_opts.setdefault("compress_opts", {})
            peps_opts["compress_opts"].setdefault("absorb", "right")
            peps_opts.setdefault("canonize_opts", {})
            peps_opts["canonize_opts"].setdefault("absorb", "right")

        tn.contract_boundary_(
            method=method,
            sequence=[from_which],
            max_separation=0,
            final_contract=False,
            **peps_opts,
        )

        site_tag_id = {
            "x": "I0,{},{}",
            "y": "I{},0,{}",
            "z": "I{},{},0",
        }[from_which[0]]

        tn.view_as_(
            TensorNetwork2D, Lx=tn.Lx, Ly=tn.Ly, site_tag_id=site_tag_id
        )

        return tn.contract_boundary(**mps_opts)

    def contract_simple_sweep(
        self,
        max_bond,
        power=1.0,
        smudge=1e-12,
        max_iterations=5,
        equalize_norms=False,
        peps_opts=None,
        mps_opts=None,
        inplace=False,
    ):
        tn = self if inplace else self.copy()

        # sweep across the z-direction with a peps
        peps_opts = ensure_dict(peps_opts)
        peps_opts.setdefault("max_bond", max_bond)
        peps_opts.setdefault("power", power)
        peps_opts.setdefault("smudge", smudge)
        peps_opts.setdefault("max_iterations", max_iterations)
        for k in range(tn.Lz - 1):
            for i, j in itertools.product(range(tn.Lx), range(tn.Ly)):
                tn.contract_between(
                    tn.site_tag(i, j, k),
                    tn.site_tag(i, j, k + 1),
                    equalize_norms=equalize_norms,
                )
            tnz = tn.select("Z0")
            tnz.compress_all_simple_(**peps_opts)

        # now 2D - sweep across the x-direction with an mps
        mps_opts = ensure_dict(mps_opts)
        mps_opts.setdefault("max_bond", max_bond)
        mps_opts.setdefault("power", power)
        mps_opts.setdefault("smudge", smudge)
        mps_opts.setdefault("max_iterations", max_iterations)
        for i in range(tn.Lx - 2):
            for j in range(tn.Ly):
                tn.contract_between(
                    tn.site_tag(i, j, 0),
                    tn.site_tag(i + 1, j, 0),
                    equalize_norms=equalize_norms,
                )
            tnx = tn.select("X0")
            tnx.compress_all_simple_(**mps_opts)

        return tn.contract(optimize="auto-hq")

    def contract_ctmrg(
        self,
        max_bond=None,
        *,
        cutoff=1e-10,
        canonize=False,
        canonize_opts=None,
        lazy=False,
        method=None,
        sequence=None,
        xmin=None,
        xmax=None,
        ymin=None,
        ymax=None,
        zmin=None,
        zmax=None,
        max_separation=1,
        max_unfinished=1,
        around=None,
        strip_exponent=False,
        equalize_norms="auto",
        optimize="auto-hq",
        contract_opts=None,
        reduce_opts=None,
        compress_opts=None,
        final_contract=True,
        final_contract_opts=None,
        progbar=False,
        inplace=False,
        **contract_boundary_opts,
    ):
        """Contract this tensor network with finite 3D CTMRG.

        See https://arxiv.org/abs/cond-mat/9507087. Insert oblique projectors
        between boundary pairs in each direction in ``sequence``. Optionally
        contract these projectors into effective sites. Stop when enough
        directions have length at most ``max_separation + 1``. Then contract
        the remaining tensor network exactly.

        Parameters
        ----------
        max_bond : int, optional
            The maximum bond dimension of the projector pairs inserted.
        cutoff : float, optional
            The cutoff for the singular values of the projector pairs.
        canonize : bool, optional
            Whether to canonize the boundary tensors before each contraction.
        canonize_opts : None or dict, optional
            Additional options for canonization.
        lazy : bool, optional
            Whether to contract the coarse graining projectors or leave them
            in the tensor network lazily. Default is to contract them.
        method : str, optional
            The method to perform the boundary contraction. Defaults to
            ``'projector'``. ``mode`` is a deprecated alias.
        sequence : sequence of str, optional
            The boundaries from which to contract inward. The default contains
            all directions.
        xmin : int, optional
            The initial bottom boundary row, defaults to 0.
        xmax : int, optional
            The initial top boundary row, defaults to ``Lx - 1``.
        ymin : int, optional
            The initial left boundary column, defaults to 0.
        ymax : int, optional
            The initial right boundary column, defaults to ``Ly - 1``.
        zmin : int, optional
            The initial front boundary layer, defaults to 0.
        zmax : int, optional
            The initial back boundary layer, defaults to ``Lz - 1``.
        max_separation : int, optional
            A direction is complete when its boundaries are no farther apart
            than this value.
        max_unfinished : int, optional
            The maximum number of directions that can be unfinished before the
            contraction terminates.
        around : None or sequence of (int, int, int), optional
            Coordinates to preserve. Boundary contraction stops at the
            rectangular region that contains these coordinates.
        strip_exponent : bool, optional
            Whether to strip an overall exponent, log10, from the *final*
            contraction result. If ``True``, a tuple of ``(scalar, exponent)``
            is returned instead of a single scalar.
        equalize_norms : bool, float, or "auto", optional
            Whether to equalize the norms of the boundary tensors after each
            contraction, gathering the overall scaling coefficient, log10, in
            ``tn.exponent``. By default (``"auto"``) this follows
            ``strip_exponent``.
        optimize : str or PathOptimizer, optional
            How to optimize the contraction of the projection tensors. Note any
            value in ``contract_opts`` takes precedence over this.
        contract_opts : dict, optional
            Explicit options for contracting the projectors to pass to
            :meth:`~quimb.tensor.TensorNetwork.to_dense`. Values
            set here take precedence over any defaults such as ``optimize``.
        reduce_opts : dict, optional
            Explicit options to pass to :func:`squared_op_to_reduced_factor`,
            for example ``method="cholesky"``. Values set here take precedence
            over any defaults.
        compress_opts : dict, optional
            Explicit options to pass to :func:`compute_oblique_projectors`.
            Values set here take precedence over any defaults.
        final_contract : bool, optional
            Whether to exactly contract the remaining tensor network after the
            boundary contraction.
        final_contract_opts : None or dict, optional
            Options to pass to :meth:`contract`, if ``final_contract=True``.
            Defaults to same as ``contract_opts``.
        progbar : bool, optional
            Whether to show a progress bar.
        inplace : bool, optional
            Whether to perform the boundary contraction in place.
        contract_boundary_opts
            Additional options to pass to :meth:`contract_boundary_from`.

        Returns
        -------
        scalar or TensorNetwork3D
            Either the fully contracted scalar (if ``final_contract=True`` and
            ``around=None``) or the partially contracted tensor network.

        See Also
        --------
        contract_boundary_from, contract_hotrg,
        TensorNetwork.insert_compressor_between_regions
        """
        contract_opts = ensure_dict(contract_opts)
        contract_opts.setdefault("optimize", optimize)
        if final_contract_opts is None:
            final_contract_opts = contract_opts
        else:
            final_contract_opts = ensure_dict(final_contract_opts)
            final_contract_opts.setdefault("optimize", optimize)

        contract_boundary_opts["max_bond"] = max_bond
        contract_boundary_opts["cutoff"] = cutoff
        method = parse_boundary_method(
            method, contract_boundary_opts, default="projector"
        )
        contract_boundary_opts["method"] = method
        contract_boundary_opts["contract_opts"] = contract_opts
        contract_boundary_opts["reduce_opts"] = reduce_opts
        contract_boundary_opts["compress_opts"] = compress_opts
        contract_boundary_opts["lazy"] = lazy
        contract_boundary_opts["canonize"] = canonize
        contract_boundary_opts["canonize_opts"] = canonize_opts

        if lazy:
            # we are implicitly asking for the tensor network
            final_contract = False

        if sequence is None:
            sequence = []
            if self.is_cyclic_x():
                sequence.append("xmin")
            else:
                sequence.extend(["xmin", "xmax"])

            if self.is_cyclic_y():
                sequence.append("ymin")
            else:
                sequence.extend(["ymin", "ymax"])

            if self.is_cyclic_z():
                sequence.append("zmin")
            else:
                sequence.extend(["zmin", "zmax"])

        return self._contract_interleaved_boundary_sequence(
            contract_boundary_opts=contract_boundary_opts,
            sequence=sequence,
            xmin=xmin,
            xmax=xmax,
            ymin=ymin,
            ymax=ymax,
            zmin=zmin,
            zmax=zmax,
            max_separation=max_separation,
            max_unfinished=max_unfinished,
            around=around,
            strip_exponent=strip_exponent,
            equalize_norms=equalize_norms,
            final_contract=final_contract,
            final_contract_opts=final_contract_opts,
            progbar=progbar,
            inplace=inplace,
        )

    contract_ctmrg_ = functools.partialmethod(contract_ctmrg, inplace=True)

    def _compute_plane_envs(
        self,
        xrange,
        yrange,
        zrange,
        from_which,
        envs=None,
        storage_factory=None,
        **contract_boundary_opts,
    ):
        """Compute all 'plane' environments for the cube given by
        ``xrange``, ``yrange``, ``zrange``, with direction given by
        ``from_which``.
        """
        tn = self.copy()

        # rotate virtually
        r3d = Rotator3D(tn, xrange, yrange, zrange, from_which)
        plane, p_tag, istep = r3d.plane, r3d.x_tag, r3d.istep

        # 0th plane has no environment, 1st plane's environment is the 0th
        if envs is None:
            if storage_factory is not None:
                envs = storage_factory()
            else:
                envs = {}

        envs[r3d.sweep[1]] = tn.select_any(p_tag(r3d.sweep[0]), virtual=False)

        for i in r3d.sweep[:-2]:
            # contract the boundary in one step
            tn.contract_boundary_from_(
                xrange=xrange if plane != "x" else (i, i + istep),
                yrange=yrange if plane != "y" else (i, i + istep),
                zrange=zrange if plane != "z" else (i, i + istep),
                from_which=from_which,
                **contract_boundary_opts,
            )
            # set the boundary as the environment for the next plane beyond
            envs[i + 2 * istep] = tn.select_any(
                p_tag(i + istep), virtual=False
            )

        return envs

    def _maybe_compute_cell_env(
        self,
        key,
        envs=None,
        storage_factory=None,
        boundary_order=None,
        **contract_boundary_opts,
    ):
        """Recursively compute the necessary 2D, 1D, and 0D environments."""
        if not key:
            # env is the whole TN
            return self.copy()

        if envs is None:
            if storage_factory is not None:
                envs = storage_factory()
            else:
                envs = {}

        if key in envs:
            return envs[key].copy()

        if boundary_order is None:
            scores = {"x": -self.Lx, "y": -self.Ly, "z": -self.Lz}
            boundary_order = sorted(scores, key=scores.__getitem__)

        # check already available parent environments
        for parent_key in itertools.combinations(key, len(key) - 1):
            if parent_key in envs:
                parent_tn = envs[parent_key].copy()
                break
        else:
            # choose which to compute next based on `boundary_order`
            ranked = sorted(key, key=lambda x: boundary_order.index(x[0]))[:-1]
            parent_key = tuple(sorted(ranked))

            # else choose a parent to compute
            parent_tn = self._maybe_compute_cell_env(
                key=parent_key,
                envs=envs,
                storage_factory=storage_factory,
                boundary_order=boundary_order,
                **contract_boundary_opts,
            )

        # need to compute parent first - first set the parents range
        Ls = {"x": self.Lx, "y": self.Ly, "z": self.Lz}
        plane_tags = {"x": self.x_tag, "y": self.y_tag, "z": self.z_tag}
        ranges = {"xrange": None, "yrange": None, "zrange": None}
        for d, s, bsz in parent_key:
            ranges[f"{d}range"] = (max(0, s - 1), min(s + bsz, Ls[d] - 1))

        # then compute the envs for the new direction ``d``
        ((d, _, bsz),) = (x for x in key if x not in parent_key)

        envs_s_min = parent_tn._compute_plane_envs(
            from_which=f"{d}min",
            storage_factory=storage_factory,
            **ranges,
            **contract_boundary_opts,
        )
        envs_s_max = parent_tn._compute_plane_envs(
            from_which=f"{d}max",
            storage_factory=storage_factory,
            **ranges,
            **contract_boundary_opts,
        )

        for s in range(Ls[d] - bsz + 1):
            # the central non-boundary slice of tensors
            tags_s = tuple(map(plane_tags[d], range(s, s + bsz)))
            tn_s = parent_tn.select_any(tags_s, virtual=False)

            # the min boundary
            if s in envs_s_min:
                tn_s &= envs_s_min[s]
            # the max boundary
            imax = s + bsz - 1
            if imax in envs_s_max:
                tn_s &= envs_s_max[imax]

            # store the newly created cell along with env
            key_s = tuple(sorted((*parent_key, (d, s, bsz))))
            envs[key_s] = tn_s

        # one of key_s == key
        return envs[key].copy()

    def coarse_grain_hotrg(
        self,
        direction,
        max_bond=None,
        cutoff=1e-10,
        canonize=False,
        canonize_opts=None,
        gauge_power=1.0,
        lazy=False,
        strip_exponent=False,
        equalize_norms="auto",
        optimize="auto-hq",
        contract_opts=None,
        reduce_opts=None,
        compress_opts=None,
        inplace=False,
    ):
        """Coarse grain this tensor network in ``direction`` using HOTRG. This
        inserts oblique projectors between tensor pairs and then optionally
        contracts them into new sites to form a lattice half the size.

        Parameters
        ----------
        direction : {'x', 'y', 'z'}
            The direction to coarse grain in.
        max_bond : int, optional
            The maximum bond dimension of the projector pairs inserted.
        cutoff : float, optional
            The cutoff for the singular values of the projector pairs.
        canonize : bool, optional
            Whether to canonize all tensors before computing projectors,
            via :meth:`gauge_all_simple_`.
        canonize_opts : None or dict, optional
            Additional options to pass to :meth:`gauge_all_simple_`.
        gauge_power : float, optional
            If `canonize=True`, the power to which to raise the computed bond
            gauge weights before computing the compressed projectors.
        lazy : bool, optional
            Whether to contract the coarse graining projectors or leave them
            in the tensor network lazily. Default is to contract them.
        strip_exponent : bool, optional
            If ``True``, enable norm equalization during the coarse graining.
        equalize_norms : bool or "auto", optional
            Whether to equalize the norms of the tensors in the coarse grained
            lattice. By default (``"auto"``) this follows ``strip_exponent``.
        optimize : str or PathOptimizer, optional
            How to optimize the contraction of the projection tensors. Note any
            value in ``contract_opts`` takes precedence over this.
        contract_opts : dict, optional
            Explicit options for contracting the projectors to pass to
            :meth:`~quimb.tensor.TensorNetwork.to_dense`. Values
            set here take precedence over any defaults such as ``optimize``.
        reduce_opts : dict, optional
            Explicit options to pass to :func:`squared_op_to_reduced_factor`,
            for example ``method="cholesky"``. Values set here take precedence
            over any defaults.
        compress_opts : dict, optional
            Explicit options to pass to :func:`compute_oblique_projectors`.
            Values set here take precedence over any defaults.
        inplace : bool, optional
            Whether to perform the coarse graining in place.

        Returns
        -------
        TensorNetwork3D
            The coarse grained tensor network, with size halved in
            ``direction``.

        See Also
        --------
        contract_hotrg, insert_compressor_between_regions
        """
        check_opt("direction", direction, ("x", "y", "z"))

        if equalize_norms == "auto":
            # if we are going to extract exponent at end, assume we
            # should do it throughout the computation as well
            if strip_exponent:
                # but we won't redistribute norms (`True`) during contraction
                equalize_norms = 1.0
            else:
                equalize_norms = False

        contract_opts = ensure_dict(contract_opts)
        contract_opts.setdefault("optimize", optimize)

        tn = self if inplace else self.copy()

        if canonize:
            canonize_opts = ensure_dict(canonize_opts)
            # extract simple gauges
            gauges = {}
            tn.gauge_all_simple_(gauges=gauges, **canonize_opts)
            # compute projectors from gauged network
            tn_calc = tn.copy()
            # insert gauges back into target before inserting projectors
            tn.gauge_simple_insert(gauges)
        else:
            gauges = None
            tn_calc = tn.copy()

        r = Rotator3D(tn, None, None, None, f"{direction}min")

        retag_map = {}

        for i in range(r.imin, r.imax + 1, 2):
            # since we are partitioning into pairs in the `x` direction, we
            # don't have to worry about PBC here - the boundary is never coarse
            # grained over
            next_i_in_lattice = i + 1 <= r.imax

            for j, k in r.sweep_other:
                # however when computing neighboring sites in the orthogonal
                # direction, we do need to consider PBC
                jnext = r.get_jnext(j)
                knext = r.get_knext(k)

                tag_ijk = r.site_tag(i, j, k)
                tag_ip1jk = r.site_tag(i + 1, j, k)
                new_tag = r.site_tag(i // 2, j, k)
                retag_map[tag_ijk] = new_tag

                if next_i_in_lattice:
                    retag_map[tag_ip1jk] = new_tag

                    rtags = (tag_ijk, tag_ip1jk)
                    poss_ltags = []
                    if jnext is not None:
                        poss_ltags.append(
                            (
                                r.site_tag(i, jnext, k),
                                r.site_tag(i + 1, jnext, k),
                            )
                        )
                    if knext is not None:
                        poss_ltags.append(
                            (
                                r.site_tag(i, j, knext),
                                r.site_tag(i + 1, j, knext),
                            )
                        )
                    for ltags in poss_ltags:
                        tn_calc.insert_compressor_between_regions(
                            ltags,
                            rtags,
                            new_ltags=ltags,
                            new_rtags=rtags,
                            insert_into=tn,
                            max_bond=max_bond,
                            cutoff=cutoff,
                            gauges=gauges,
                            contract_opts=contract_opts,
                            reduce_opts=reduce_opts,
                            compress_opts=compress_opts,
                            gauge_power=gauge_power,
                        )

            retag_map[r.x_tag(i)] = r.x_tag(i // 2)
            if next_i_in_lattice:
                retag_map[r.x_tag(i + 1)] = r.x_tag(i // 2)

        # then we retag the tensor network and adjust its size
        tn.retag_(retag_map)
        if direction == "x":
            tn._Lx = tn.Lx // 2 + tn.Lx % 2
        elif direction == "y":
            tn._Ly = tn.Ly // 2 + tn.Ly % 2
        else:  # direction == "z":
            tn._Lz = tn.Lz // 2 + tn.Lz % 2

        # need this since we've fundamentally changed the geometry
        tn.reset_cached_properties()

        if not lazy:
            # contract each pair of tensors with their projectors
            for st in tn.site_tags:
                tn.contract_tags_(st, **contract_opts)

        if equalize_norms:
            tn.equalize_norms_(value=equalize_norms)

        return tn

    coarse_grain_hotrg_ = functools.partialmethod(
        coarse_grain_hotrg, inplace=True
    )

    def contract_hotrg(
        self,
        max_bond=None,
        *,
        cutoff=1e-10,
        canonize=False,
        canonize_opts=None,
        gauge_power=1.0,
        sequence=("x", "y", "z"),
        max_separation=1,
        max_unfinished=1,
        lazy=False,
        strip_exponent=False,
        equalize_norms="auto",
        optimize="auto-hq",
        contract_opts=None,
        reduce_opts=None,
        compress_opts=None,
        final_contract=True,
        final_contract_opts=None,
        progbar=False,
        inplace=False,
        **coarse_grain_opts,
    ):
        """Contract this tensor network using the finite version of HOTRG.
        See https://arxiv.org/abs/1201.1144v4 and
        https://arxiv.org/abs/1905.02351 for the improved computation of
        the projectors used here. The tensor network is contracted
        sequentially in ``sequence`` directions by inserting oblique
        projectors between tensor pairs. It can then contract the projectors
        into new effective sites. The algorithm stops when at most one
        direction has length greater than 2. It then contracts exactly.

        Parameters
        ----------
        max_bond : int, optional
            The maximum bond dimension of the projector pairs inserted.
        cutoff : float, optional
            The cutoff for the singular values of the projector pairs.
        canonize : bool, optional
            Whether to canonize all tensors before computing projectors,
            via :meth:`gauge_all_simple_`.
        canonize_opts : None or dict, optional
            Additional options to pass to :meth:`gauge_all_simple_`.
        gauge_power : float, optional
            If `canonize=True`, the power to which to raise the computed bond
            gauge weights before computing the compressed projectors.
        sequence : tuple of str, optional
            The directions to contract in.  Default is to contract in all
            directions.
        max_separation : int, optional
            The maximum distance between sides (i.e. length - 1) of the tensor
            network before that direction is considered finished.
        max_unfinished : int, optional
            The maximum number of directions that can be unfinished (i.e. are
            still longer than max_separation + 1) before the coarse graining
            terminates.
        lazy : bool, optional
            Whether to contract the coarse graining projectors or leave them
            in the tensor network lazily. Default is to contract them.
        strip_exponent : bool, optional
            Whether to strip an overall exponent, log10, from the *final*
            contraction result. If ``True``, a tuple of ``(scalar, exponent)``
            is returned instead of a single scalar.
        equalize_norms : bool, float, or "auto", optional
            Whether to equalize the norms of the tensors in the tensor network
            after each coarse graining step. By default (``"auto"``) this
            follows ``strip_exponent``.
        optimize : str or PathOptimizer, optional
            How to optimize the contraction of the projection tensors. Note any
            value in ``contract_opts`` takes precedence over this.
        contract_opts : dict, optional
            Explicit options for contracting the projectors to pass to
            :meth:`~quimb.tensor.TensorNetwork.to_dense`. Values
            set here take precedence over any defaults such as ``optimize``.
        reduce_opts : dict, optional
            Explicit options to pass to :func:`squared_op_to_reduced_factor`,
            for example ``method="cholesky"``. Values set here take precedence
            over any defaults.
        compress_opts : dict, optional
            Explicit options to pass to :func:`compute_oblique_projectors`.
            Values set here take precedence over any defaults.
        final_contract : bool, optional
            Whether to exactly contract the remaining tensor network after the
            coarse graining contractions.
        final_contract_opts : None or dict, optional
            Options to pass to :meth:`contract`, if ``final_contract=True``.
            Defaults to same as ``contract_opts``.
        progbar : bool, optional
            Whether to show a progress bar.
        inplace : bool, optional
            Whether to perform the coarse graining in place.
        coarse_grain_opts
            Additional options to pass to :meth:`coarse_grain_hotrg`.

        Returns
        -------
        TensorNetwork3D
            The contracted tensor network. At most one direction has length
            greater than 2.

        See Also
        --------
        coarse_grain_hotrg, insert_compressor_between_regions
        """
        tn = self if inplace else self.copy()

        if equalize_norms == "auto":
            # if we are going to extract exponent at end, assume we
            # should do it throughout the computation as well
            if strip_exponent:
                # but we won't redistribute norms (`True`) during contraction
                equalize_norms = 1.0
            else:
                equalize_norms = False

        contract_opts = ensure_dict(contract_opts)
        contract_opts.setdefault("optimize", optimize)

        if lazy:
            # we are implicitly asking for the tensor network
            final_contract = False

        if canonize:
            canonize_opts = ensure_dict(canonize_opts)
            canonize_opts.setdefault("max_iterations", 2)

        if progbar:
            pbar = Progbar(
                desc=f"contracting HOTRG, Lx={tn.Lx}, Ly={tn.Ly}, Lz={tn.Lz}"
            )
        else:
            pbar = None

        def _is_finished(direction):
            return getattr(tn, "L" + direction) <= max_separation + 1

        sequence = [d for d in sequence if not _is_finished(d)]
        while sequence:
            direction = sequence.pop(0)
            if _is_finished(direction):
                # just remove direction from sequence
                continue
            # do a contraction, and keep direction in sequence to try again
            sequence.append(direction)

            if pbar is not None:
                pbar.set_description(
                    f"contracting {direction}, "
                    f"Lx={tn.Lx}, Ly={tn.Ly}, Lz={tn.Lz}"
                )

            tn.coarse_grain_hotrg_(
                direction=direction,
                max_bond=max_bond,
                canonize=canonize,
                canonize_opts=canonize_opts,
                gauge_power=gauge_power,
                cutoff=cutoff,
                lazy=lazy,
                equalize_norms=equalize_norms,
                contract_opts=contract_opts,
                reduce_opts=reduce_opts,
                compress_opts=compress_opts,
                **coarse_grain_opts,
            )

            if pbar is not None:
                pbar.update()

            # check if enough directions are finished -> reached max separation
            if sum(not _is_finished(d) for d in "xyz") <= max_unfinished:
                break

        if equalize_norms is True:
            # redistribute the exponent equally among all tensors
            tn.equalize_norms_()

        if pbar is not None:
            pbar.set_description(
                f"contracted HOTRG, Lx={tn.Lx}, Ly={tn.Ly}, Lz={tn.Lz}"
            )
            pbar.close()

        if final_contract:
            if final_contract_opts is None:
                final_contract_opts = dict(contract_opts)
            else:
                final_contract_opts = ensure_dict(final_contract_opts)
                final_contract_opts.setdefault("optimize", optimize)
            final_contract_opts.setdefault("strip_exponent", strip_exponent)
            return tn.contract(inplace=inplace, **final_contract_opts)

        return tn

    contract_hotrg_ = functools.partialmethod(contract_hotrg, inplace=True)


def is_lone_coo(where):
    """Check whether ``where`` is one coordinate triplet.

    Parameters
    ----------
    where : sequence
        The value to check.

    Returns
    -------
    bool
        Whether ``where`` is a coordinate triplet.
    """
    return (len(where) == 3) and (isinstance(where[0], Integral))


def calc_cell_sizes(coo_groups, autogroup=True):
    # get the rectangular size of each coordinate pair
    bszs = set()
    for coos in coo_groups:
        if is_lone_coo(coos):
            bszs.add((1, 1, 1))
            continue
        xs, ys, zs = zip(*coos)
        xsz = max(xs) - min(xs) + 1
        ysz = max(ys) - min(ys) + 1
        zsz = max(zs) - min(zs) + 1
        bszs.add((xsz, ysz, zsz))

    # remove block size pairs that can be contained in another block pair size
    bszs = tuple(
        sorted(
            b
            for b in bszs
            if not any(
                (b[0] <= b2[0]) and (b[1] <= b2[1]) and (b[2] <= b2[2])
                for b2 in bszs - {b}
            )
        )
    )

    # return each cell size separately
    if autogroup:
        return bszs

    # else choose a single blocksize that will cover all terms
    return (tuple(map(max, zip(*bszs))),)


def cell_to_sites(p):
    """Return the sites in a rectangular cell.

    Parameters
    ----------
    p : tuple[tuple[int, int, int], tuple[int, int, int]]
        The cell origin and cell size.

    Returns
    -------
    tuple[tuple[int, int, int], ...]
        The sites in the cell.

    Examples
    --------

        >>> cell_to_sites([(3, 4, 5), (2, 2, 1)])
        ((3, 4, 5), (3, 5, 5), (4, 4, 5), (4, 5, 5))
    """
    (i0, j0, k0), (di, dj, dk) = p
    return tuple(
        (i, j, k)
        for i in range(i0, i0 + di)
        for j in range(j0, j0 + dj)
        for k in range(k0, k0 + dk)
    )


def sites_to_cell(sites):
    """Return the smallest rectangular cell that contains ``sites``.

    Parameters
    ----------
    sites : iterable[tuple[int, int, int]]
        The site coordinates.

    Returns
    -------
    tuple[tuple[int, int, int], tuple[int, int, int]]
        The cell origin and cell size.

    Examples
    --------

        >>> sites_to_cell([(1, 3, 3), (2, 2, 4)])
        ((1, 2, 3), (2, 2, 2))
    """
    imin = jmin = kmin = float("inf")
    imax = jmax = kmax = float("-inf")
    for i, j, k in sites:
        imin, jmin, kmin = min(imin, i), min(jmin, j), min(kmin, k)
        imax, jmax, kmax = max(imax, i), max(jmax, j), max(kmax, k)
    x_bsz, y_bsz, z_bsz = imax - imin + 1, jmax - jmin + 1, kmax - kmin + 1
    return (imin, jmin, kmin), (x_bsz, y_bsz, z_bsz)


def calc_cell_map(cells):
    # sort in descending total cell size
    cs = sorted(cells, key=lambda c: (-c[1][0] * c[1][1] * c[1][2], c))

    mapping = {}
    for c in cs:
        sites = cell_to_sites(c)
        for site in sites:
            mapping[site] = c
        # this will generate all coordinate pairs with ijk_a < ijk_b
        for ijk_a, ijk_b in combinations(sites, 2):
            mapping[ijk_a, ijk_b] = c

    return mapping


class TensorNetwork3DVector(TensorNetwork3D, TensorNetworkGenVector):
    """Mixin for 3D cubic-lattice vector tensor networks.

    Each site has one physical index.
    """

    _EXTRA_PROPS = (
        "_site_tag_id",
        "_x_tag_id",
        "_y_tag_id",
        "_z_tag_id",
        "_Lx",
        "_Ly",
        "_Lz",
        "_site_ind_id",
    )

    def site_ind(self, i, j=None, k=None):
        if j is None:
            i, j, k = i
        if not isinstance(i, str):
            i = i % self.Lx
        if not isinstance(j, str):
            j = j % self.Ly
        if not isinstance(k, str):
            k = k % self.Lz
        return self.site_ind_id.format(i, j, k)

    def reindex_sites(self, new_id, where=None, inplace=False):
        if where is None:
            where = self.gen_sites_present()

        return self.reindex(
            {self.site_ind(*coo): new_id.format(*coo) for coo in where},
            inplace=inplace,
        )

    def phys_dim(self, i=None, j=None, k=None):
        """Return the physical index dimension.

        Parameters
        ----------
        i, j, k : int, optional
            The coordinate of a physical index. If no complete coordinate is
            given, use the first physical index that remains in the tensor
            network.

        Returns
        -------
        int
            The physical index dimension.
        """
        if (i is not None) and (j is not None) and (k is not None):
            pix = self.site_ind(i, j, k)
        else:
            # allow for when some physical indices might have been contracted
            pix = next(iter(ix for ix in self.site_inds if ix in self.ind_map))
        return self.ind_size(pix)

    def gate(
        self,
        G,
        where,
        contract=False,
        tags=None,
        info=None,
        inplace=False,
        **compress_opts,
    ):
        """Apply a gate to one or more sites.

        Parameters
        ----------
        G : array_like
            The gate array.
        where : tuple[int, int, int] or sequence of tuple[int, int, int]
            The site or sites on which to apply the gate.
        contract : bool or str, optional
            How to contract and compress the gate. See :meth:`gate_inds`.
        tags : str or sequence of str, optional
            Tags to add to the gate tensor.
        info : dict, optional
            A dictionary for optional contraction information.
        inplace : bool, optional
            Whether to modify this tensor network in place.
        compress_opts
            Additional options passed to :meth:`gate_inds`.

        Returns
        -------
        TensorNetwork3DVector
            The tensor network after applying the gate.
        """
        if self.has_site(where):
            where = (where,)
        else:
            where = tuple(where)

        inds = tuple(map(self.site_ind, where))
        return super().gate_inds(
            G,
            inds,
            contract=contract,
            tags=tags,
            info=info,
            inplace=inplace,
            **compress_opts,
        )

    gate_ = functools.partialmethod(gate, inplace=True)


class TensorNetwork3DFlat(TensorNetwork3D):
    """Mixin for 3D cubic-lattice tensor networks with one tensor per site."""

    _EXTRA_PROPS = (
        "_site_tag_id",
        "_x_tag_id",
        "_y_tag_id",
        "_z_tag_id",
        "_Lx",
        "_Ly",
        "_Lz",
    )


class PEPS3D(TensorNetwork3DVector, TensorNetwork3DFlat):
    r"""A 3D projected entangled-pair state.

    Parameters
    ----------
    arrays : sequence of sequence of sequence of array
        The tensor data arrays.
    shape : str, optional
        The index order in each array. The default ``"urfdlbp"`` means up,
        right, front, down, left, back, and physical. Boundary arrays omit
        dimensions for missing bonds.
    tags : set[str], optional
        Global tags to add to the tensor network.
    site_ind_id : str, optional
        The format string for site indices.
    site_tag_id : str, optional
        The format string for site tags.
    x_tag_id, y_tag_id, z_tag_id : str, optional
        The format strings for slice tags.
    cyclic : None, bool, or tuple[bool, bool, bool], optional
        Whether each lattice direction is cyclic. If ``None``, infer the
        boundary conditions from the array shapes.
    tn_opts
        Additional options for
        :class:`~quimb.tensor.tensor_core.TensorNetwork`.
    """

    _EXTRA_PROPS = (
        "_site_tag_id",
        "_x_tag_id",
        "_y_tag_id",
        "_z_tag_id",
        "_Lx",
        "_Ly",
        "_Lz",
        "_site_ind_id",
    )

    def __init__(
        self,
        arrays,
        *,
        shape="urfdlbp",
        tags=None,
        site_ind_id="k{},{},{}",
        site_tag_id="I{},{},{}",
        x_tag_id="X{}",
        y_tag_id="Y{}",
        z_tag_id="Z{}",
        cyclic=None,
        **tn_opts,
    ):
        if isinstance(arrays, PEPS3D):
            super().__init__(arrays)
            return

        tags = tags_to_oset(tags)
        self._site_ind_id = site_ind_id
        self._site_tag_id = site_tag_id
        self._x_tag_id = x_tag_id
        self._y_tag_id = y_tag_id
        self._z_tag_id = z_tag_id

        arrays = tuple(tuple(tuple(z for z in y) for y in x) for x in arrays)
        self._Lx = len(arrays)
        self._Ly = len(arrays[0])
        self._Lz = len(arrays[0][0])

        if cyclic is None:
            # infer boundary conditions from array shapes
            shape_on_xmin_edge = arrays[0][self._Ly // 2][self._Lz // 2].shape
            shape_on_ymin_edge = arrays[self._Lx // 2][0][self._Lz // 2].shape
            shape_on_zmin_edge = arrays[self._Lx // 2][self._Ly // 2][0].shape
            ndim_xmin_edge = len(shape_on_xmin_edge)
            ndim_ymin_edge = len(shape_on_ymin_edge)
            ndim_zmin_edge = len(shape_on_zmin_edge)

            cyclicx = (sum(d > 1 for d in shape_on_xmin_edge) == 7) or (
                # handle D=1 PBC case
                (ndim_xmin_edge == 7)
                and (sum(d == 1 for d in shape_on_xmin_edge) == 6)
            )
            cyclicy = (sum(d > 1 for d in shape_on_ymin_edge) == 7) or (
                # handle D=1 PBC case
                (ndim_ymin_edge == 7)
                and (sum(d == 1 for d in shape_on_ymin_edge) == 6)
            )
            cyclicz = (sum(d > 1 for d in shape_on_zmin_edge) == 7) or (
                # handle D=1 PBC case
                (ndim_zmin_edge == 7)
                and (sum(d == 1 for d in shape_on_zmin_edge) == 6)
            )
        else:
            try:
                cyclicx, cyclicy, cyclicz = cyclic
            except (TypeError, ValueError):
                cyclicx = cyclicy = cyclicz = cyclic

        # cache for both creating and retrieving bond indices
        bond = LatticeBondMap(self.Lx, self.Ly, self.Lz)
        tensors = []

        for i, j, k in self.gen_site_coos():
            array = arrays[i][j][k]

            # figure out if we need to transpose the arrays from some order
            #     other than up right front down left behind physical
            array_order = shape
            if (not cyclicx) and (i == self.Lx - 1):
                array_order = array_order.replace("u", "")
            if (not cyclicy) and (j == self.Ly - 1):
                array_order = array_order.replace("r", "")
            if (not cyclicz) and (k == self.Lz - 1):
                array_order = array_order.replace("f", "")
            if (not cyclicx) and (i == 0):
                array_order = array_order.replace("d", "")
            if (not cyclicy) and (j == 0):
                array_order = array_order.replace("l", "")
            if (not cyclicz) and (k == 0):
                array_order = array_order.replace("b", "")

            # allow convention of missing bonds to be singlet dimensions
            if len(array.shape) != len(array_order):
                array = do("squeeze", array)

            transpose_order = tuple(
                array_order.find(x) for x in "urfdlbp" if x in array_order
            )
            if transpose_order != tuple(range(len(array_order))):
                array = do("transpose", array, transpose_order)

            # get the relevant indices corresponding to neighbours
            inds = []
            if "u" in array_order:
                inds.append(bond((i, j, k), (i + 1, j, k)))
            if "r" in array_order:
                inds.append(bond((i, j, k), (i, j + 1, k)))
            if "f" in array_order:
                inds.append(bond((i, j, k), (i, j, k + 1)))
            if "d" in array_order:
                inds.append(bond((i, j, k), (i - 1, j, k)))
            if "l" in array_order:
                inds.append(bond((i, j, k), (i, j - 1, k)))
            if "b" in array_order:
                inds.append(bond((i, j, k), (i, j, k - 1)))
            inds.append(self.site_ind(i, j, k))

            # mix site, slice and global tags
            ijk_tags = tags | oset(
                (
                    self.site_tag(i, j, k),
                    self.x_tag(i),
                    self.y_tag(j),
                    self.z_tag(k),
                )
            )

            # create the site tensor!
            tensors.append(Tensor(data=array, inds=inds, tags=ijk_tags))

        super().__init__(tensors, virtual=True, **tn_opts)

    def permute_arrays(self, shape="urfdlbp"):
        """Permute each tensor to a specified index order.

        This in-place operation changes only the array layout.

        Parameters
        ----------
        shape : str, optional
            A permutation of ``"urfdlbp"`` for the up, right, front, down,
            left, back, and physical indices.
        """
        steps = {
            "u": lambda i, j, k: (i + 1, j, k),
            "r": lambda i, j, k: (i, j + 1, k),
            "f": lambda i, j, k: (i, j, k + 1),
            "d": lambda i, j, k: (i - 1, j, k),
            "l": lambda i, j, k: (i, j - 1, k),
            "b": lambda i, j, k: (i, j, k - 1),
        }
        for i, j, k in self.gen_site_coos():
            t = self[i, j, k]
            inds = []
            for s in shape:
                if s == "p":
                    inds.append(self.site_ind(i, j, k))
                else:
                    coo2 = steps[s](i, j, k)
                    if self.valid_coo(coo2):
                        t2 = self[coo2]
                        (bix,) = t.bonds(t2)
                        inds.append(bix)
            t.transpose_(*inds)

    @classmethod
    def from_fill_fn(
        cls,
        fill_fn,
        Lx,
        Ly,
        Lz,
        bond_dim,
        phys_dim=2,
        cyclic=False,
        shape="urfdlbp",
        **peps3d_opts,
    ):
        """Create a 3D PEPS from a filling function.

        Parameters
        ----------
        fill_fn : callable
            A function with signature ``fill_fn(shape)`` that returns a tensor
            array.
        Lx : int
            The number of x-slices.
        Ly : int
            The number of y-slices.
        Lz : int
            The number of z-slices.
        bond_dim : int
            The bond dimension.
        phys_dim : int, optional
            The physical index dimension.
        cyclic : bool or tuple[bool, bool, bool], optional
            Whether the lattice is cyclic in each direction.
        shape : str, optional
            The tensor index order. The default ``"urfdlbp"`` means up, right,
            front, down, left, back, and physical. This order determines the
            shape passed to ``fill_fn``.
        peps3d_opts
            Additional options for :class:`PEPS3D`.

        Returns
        -------
        PEPS3D
            The new tensor network.
        """
        arrays = [
            [[None for _ in range(Lz)] for _ in range(Ly)] for _ in range(Lx)
        ]

        try:
            cyclicx, cyclicy, cyclicz = cyclic
        except (TypeError, ValueError):
            cyclicx = cyclicy = cyclicz = cyclic

        for i, j, k in product(range(Lx), range(Ly), range(Lz)):
            shp = []

            for which in shape:
                if (
                    ((which == "u") and (cyclicx or (i != Lx - 1)))  # up
                    or ((which == "r") and (cyclicy or (j != Ly - 1)))  # right
                    or ((which == "f") and (cyclicz or (k != Lz - 1)))  # front
                    or ((which == "d") and (cyclicx or (i != 0)))  # down
                    or ((which == "l") and (cyclicy or (j != 0)))  # left
                    or ((which == "b") and (cyclicz or (k != 0)))  # back
                ):
                    shp.append(bond_dim)

            shp.append(phys_dim)

            arrays[i][j][k] = fill_fn(shp)

        return cls(arrays, shape=shape, cyclic=cyclic, **peps3d_opts)

    @classmethod
    def empty(
        self,
        Lx,
        Ly,
        Lz,
        bond_dim,
        phys_dim=2,
        like="numpy",
        **peps3d_opts,
    ):
        """Create a 3D PEPS with zero-filled tensors.

        Parameters
        ----------
        Lx : int
            The number of x-slices.
        Ly : int
            The number of y-slices.
        Lz : int
            The number of z-slices.
        bond_dim : int
            The bond dimension.
        phys_dim : int, optional
            The physical index dimension.
        like : array_like or str, optional
            The array backend for the tensor data.
        peps3d_opts
            Additional options for :class:`PEPS3D`.

        Returns
        -------
        PEPS3D
            The new tensor network.
        """
        return self.from_fill_fn(
            lambda shape: do("zeros", shape, like=like),
            Lx,
            Ly,
            Lz,
            bond_dim,
            phys_dim,
            **peps3d_opts,
        )

    @classmethod
    def ones(
        self,
        Lx,
        Ly,
        Lz,
        bond_dim,
        phys_dim=2,
        like="numpy",
        **peps3d_opts,
    ):
        """Create a 3D PEPS with one-filled tensors.

        Parameters
        ----------
        Lx : int
            The number of x-slices.
        Ly : int
            The number of y-slices.
        Lz : int
            The number of z-slices.
        bond_dim : int
            The bond dimension.
        phys_dim : int, optional
            The physical index dimension.
        like : array_like or str, optional
            The array backend for the tensor data.
        peps3d_opts
            Additional options for :class:`PEPS3D`.

        Returns
        -------
        PEPS3D
            The new tensor network.
        """
        return self.from_fill_fn(
            lambda shape: do("ones", shape, like=like),
            Lx,
            Ly,
            Lz,
            bond_dim,
            phys_dim,
            **peps3d_opts,
        )

    @classmethod
    def rand(
        cls,
        Lx,
        Ly,
        Lz,
        bond_dim,
        phys_dim=2,
        dist="normal",
        loc=0.0,
        dtype="float64",
        seed=None,
        **peps3d_opts,
    ):
        """Create a random, unnormalized 3D PEPS.

        Parameters
        ----------
        Lx : int
            The number of x-slices.
        Ly : int
            The number of y-slices.
        Lz : int
            The number of z-slices.
        bond_dim : int
            The bond dimension.
        phys_dim : int, optional
            The physical index dimension.
        dist : {'normal', 'uniform', 'rademacher', 'exp'}, optional
            The random distribution.
        loc : float, optional
            The additive offset for the random values.
        dtype : dtype, optional
            The data type of the tensor arrays.
        seed : int, optional
            The random seed.
        peps3d_opts
            Additional options for :class:`PEPS3D`.

        Returns
        -------
        PEPS3D
            The new tensor network.
        """
        if seed is not None:
            seed_rand(seed)

        def fill_fn(shape):
            return ops.sensibly_scale(
                ops.sensibly_scale(
                    randn(shape, dist=dist, loc=loc, dtype=dtype)
                )
            )

        return cls.from_fill_fn(
            fill_fn, Lx, Ly, Lz, bond_dim, phys_dim, **peps3d_opts
        )

    def partial_trace_cluster(
        self,
        keep,
        max_bond=None,
        *,
        cutoff=1e-10,
        max_distance=0,
        fillin=0,
        gauges=False,
        flatten=False,
        normalized=True,
        symmetrized="auto",
        get=None,
        **contract_boundary_opts,
    ):
        if self.has_site(keep):
            keep = (keep,)

        tags = [self.site_tag(i, j, k) for i, j, k in keep]

        k = self.select_local(
            tags,
            "any",
            max_distance=max_distance,
            fillin=fillin,
            virtual=False,
        )

        k.add_tag("KET")
        if gauges:
            k.gauge_simple_insert(gauges)

        kix = [self.site_ind(i, j, k) for i, j, k in keep]
        bix = get_bra_inds(self, keep, warn=get == "tn")

        b = k.H.reindex_(dict(zip(kix, bix))).retag_({"KET": "BRA"})
        rho_tn = k | b
        rho_tn.fuse_multibonds_()

        if get == "tn":
            return rho_tn

        # contract boundaries largest dimension last
        ri, rj, rk = zip(*keep)
        imin, imax = min(ri), max(ri)
        jmin, jmax = min(rj), max(rj)
        kmin, kmax = min(rk), max(rk)
        sequence = sorted(
            [
                ((imax - imin), ("xmin", "xmax")),
                ((jmax - jmin), ("ymin", "ymax")),
                ((kmax - kmin), ("zmin", "zmax")),
            ]
        )
        sequence = [x for s in sequence for x in s[1]]

        rho_t = rho_tn.contract_boundary(
            max_bond=max_bond,
            cutoff=cutoff,
            sequence=sequence,
            layer_tags=None if flatten else ("KET", "BRA"),
            **contract_boundary_opts,
        )

        if symmetrized == "auto":
            symmetrized = not flatten

        rho = rho_t.to_dense(kix, bix)

        # maybe fix up
        if symmetrized:
            rho = (rho + dag(rho)) / 2
        if normalized:
            rho = rho / do("trace", rho)

        return rho

    def partial_trace(
        self,
        keep,
        max_bond=None,
        *,
        cutoff=1e-10,
        canonize=True,
        flatten=False,
        normalized=True,
        symmetrized="auto",
        envs=None,
        storage_factory=None,
        boundary_order=None,
        contract_cell_optimize="auto-hq",
        contract_cell_method="boundary",
        contract_cell_opts=None,
        get=None,
        **contract_boundary_opts,
    ):
        contract_cell_opts = ensure_dict(contract_cell_opts)

        norm = self.make_norm()

        contract_boundary_opts["max_bond"] = max_bond
        contract_boundary_opts["cutoff"] = cutoff
        contract_boundary_opts["canonize"] = canonize
        contract_boundary_opts["layer_tags"] = (
            None if flatten else ("KET", "BRA")
        )
        if symmetrized == "auto":
            symmetrized = not flatten

        # get minimal covering cell, allow single coordinate
        if self.has_site(keep):
            keep = (keep,)
        cell = sites_to_cell(keep)

        # get the environment surrounding the cell, allowing reuse via ``envs``
        (i, j, k), (x_bsz, y_bsz, z_bsz) = cell
        key = (("x", i, x_bsz), ("y", j, y_bsz), ("z", k, z_bsz))
        tn_cell = norm._maybe_compute_cell_env(
            key=key,
            envs=envs,
            storage_factory=storage_factory,
            boundary_order=boundary_order,
            **contract_boundary_opts,
        )

        # cut the bonds between target norm sites to make density matrix
        tags = [tn_cell.site_tag(*site) for site in keep]
        kix = [self.site_ind(site) for site in keep]
        bix = get_bra_inds(self, keep, warn=get == "tn")
        for tag, ind_k, ind_b in zip(tags, kix, bix):
            tn_cell.cut_between((tag, "KET"), (tag, "BRA"), ind_k, ind_b)

        if get == "tn":
            return tn_cell

        if contract_cell_method == "boundary":
            # perform the contract to single tensor as boundary contraction
            # -> still likely far too expensive to contract exactly
            xmin, xmax = max(0, i - 1), min(i + x_bsz, self.Lx - 1)
            ymin, ymax = max(0, j - 1), min(j + y_bsz, self.Ly - 1)
            zmin, zmax = max(0, k - 1), min(k + z_bsz, self.Lz - 1)

            sequence = []
            if i > 0:
                sequence.append("xmin")
            if i < self.Lx - 1:
                sequence.append("xmax")
            if j > 0:
                sequence.append("ymin")
            if j < self.Ly - 1:
                sequence.append("ymax")
            if k > 0:
                sequence.append("zmin")
            if k < self.Lz - 1:
                sequence.append("zmax")

            # contract longest boundary first
            scores = {"x": xmax - xmin, "y": ymax - ymin, "z": zmax - zmin}
            sequence.sort(key=lambda s: scores[s[0]], reverse=True)

            rho_tn = tn_cell.contract_boundary_(
                xmin=xmin,
                xmax=xmax,
                ymin=ymin,
                ymax=ymax,
                zmin=zmin,
                zmax=zmax,
                sequence=sequence,
                optimize=contract_cell_optimize,
                **contract_boundary_opts,
            )
        else:
            contract_cell_opts.setdefault("optimize", contract_cell_optimize)
            contract_cell_opts.setdefault("max_bond", max_bond)
            contract_cell_opts.setdefault("cutoff", cutoff)
            rho_tn = tn_cell.contract_compressed_(
                output_inds=kix + bix, **contract_cell_opts
            )

        # turn into raw array
        rho = rho_tn.to_dense(kix, bix)

        # maybe fix up
        if symmetrized:
            rho = (rho + dag(rho)) / 2
        if normalized:
            rho = rho / do("trace", rho)

        return rho

    def compute_local_expectation(
        self,
        terms,
        max_bond=None,
        *,
        cutoff=1e-10,
        canonize=True,
        flatten=False,
        normalized=True,
        symmetrized="auto",
        return_all=False,
        envs=None,
        storage_factory=None,
        progbar=False,
        **contract_boundary_opts,
    ):
        if envs is None:
            if storage_factory is not None:
                envs = storage_factory()
            else:
                envs = {}

        if progbar:
            items = Progbar(terms.items())
        else:
            items = terms.items()

        expecs = {}
        for where, G in items:
            rho = self.partial_trace(
                where,
                max_bond=max_bond,
                cutoff=cutoff,
                canonize=canonize,
                flatten=flatten,
                symmetrized=symmetrized,
                normalized=normalized,
                envs=envs,
                storage_factory=storage_factory,
                **contract_boundary_opts,
            )
            expecs[where] = do("tensordot", G, rho, ((0, 1), (1, 0)))

        if return_all:
            return expecs

        return functools.reduce(add, expecs.values())
