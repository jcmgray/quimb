"""Draw 2D and pseudo-3D diagrams programmatically using matplotlib."""

import warnings
from contextlib import contextmanager
from math import atan2, ceil, cos, degrees, floor, pi, sin

import matplotlib as mpl
import matplotlib.pyplot as plt

_PROJECTION_DEFAULTS = {
    "orthographic": ("orthographic", 20, 40),
    "axonometric": ("axonometric", 15, 120),
    "isometric": ("axonometric", 30, 150),
}


def _readable_angle(angle):
    """Normalize an angle to (-90, 90] so text reads right-way-up.

    Returns
    -------
    normalized : float
        The angle in (-90, 90].
    flipped : bool
        Whether the angle was flipped by 180 degrees.
    """
    angle = angle % 360
    if angle > 90 and angle <= 270:
        angle -= 180
        flipped = True
    else:
        flipped = False
    if angle > 180:
        angle -= 360
    return angle, flipped


def parse_projection(projection):
    """Parse a projection specification into a normalized tuple of
    ``(mode, arg1, arg2)``.

    Parameters
    ----------
    projection : str or tuple
        The projection specification. Can be:

        - A 3-tuple ``(mode, arg1, arg2)`` specifying the projection
          mode and its parameters explicitly, e.g.
          ``("orthographic", 20, 40)`` or ``("axonometric", 50, 12)``.
        - A 2-tuple ``(arg1, arg2)`` which defaults to orthographic,
          e.g. ``(20, 40)`` is equivalent to
          ``("orthographic", 20, 40)``.
        - A string ``"orthographic"`` or ``"axonometric"`` which uses
          the default parameters for that mode.

    Returns
    -------
    tuple
        A 3-tuple of ``(mode, arg1, arg2)``.
    """
    if isinstance(projection, str):
        try:
            return _PROJECTION_DEFAULTS[projection]
        except KeyError:
            raise ValueError(
                f"Unknown projection mode: {projection!r}. "
                "Expected 'orthographic' or 'axonometric'."
            )

    mode, *args = projection
    if isinstance(mode, str):
        if mode not in _PROJECTION_DEFAULTS:
            raise ValueError(
                f"Unknown projection mode: {mode!r}. "
                "Expected 'orthographic' or 'axonometric'."
            )
        return (mode, *args)

    # no string mode given, assume orthographic with (arg1, arg2)
    return ("orthographic", mode, *args)


class Drawing:
    """Draw 2D or pseudo-3D diagrams using matplotlib. This handles the
    3D projection and the z-ordering of the elements, as well as named
    preset styles for repeated elements, and the automatic adjustment of the
    figure limits. It also has basic support for drawing smooth curves and
    shaded areas around certain elements automatically.

    Parameters
    ----------
    background : color, optional
        The background color of the figure, defaults to transparent.
    drawcolor : color, optional
        The default color to draw lines and text in.
    shapecolor : color, optional
        The default color to fill shapes with.
    projection : tuple, optional
        The 3D projection mode and parameters, specified as a tuple of
        ``(mode, *args)``. Available modes:

        - ``("orthographic", azimuth, elevation)`` : Orthographic
          projection (camera at infinity). ``azimuth`` is the horizontal
          camera angle in degrees (0 means looking along +y, i.e. the
          y-axis extends into the page). ``elevation`` is the vertical
          angle above the horizontal (0 is side-on, 90 is top-down).
          ``("orthographic", 0, 90)`` gives an exact top-down view.
        - ``("axonometric", a, b)`` : Axonometric projection
          where ``a`` and ``b`` are the angles of the x and y axes
          measured counterclockwise from horizontal, in degrees. True
          isometric projection is ``("axonometric", 30, 150)``, which you can
          also specify with the string ``"isometric"``.

        Default is ``("orthographic", 20, 40)``.
    xscale : float
        A factor to scale the x-axis by.
    yscale : float
        A factor to scale the y-axis by.
    zscale : float
        A factor to scale the z-axis by.
    presets : dict[str, dict], optional
        A dictionary of named style presets. When you add an element to the
        drawing, you can specify a preset name to use as default styling.
    ax : matplotlib.axes.Axes
        The axes to draw on. If None, a new figure is created. If an external
        `ax` is supplied, then note that this `Drawing` instance will not
        automatically adjust the limits of the axes as elements are added.
    adjust_lims : bool or "auto", optional
        Whether to automatically adjust the axes limits as elements are added.
        If "auto" (the default), then this is ``True`` if ``ax`` is None, else
        ``False``, i.e. only adjust limits if we own the figure.
    kwargs
        Passed to ``plt.figure`` if ``ax`` is None.
    """

    def __init__(
        self,
        background=(0, 0, 0, 0),
        drawcolor=(0.14, 0.15, 0.16, 1.0),
        shapecolor=(0.45, 0.50, 0.55, 1.0),
        projection=("orthographic", 20, 40),
        xscale=1,
        yscale=1,
        zscale=1,
        presets=None,
        ax=None,
        adjust_lims="auto",
        **kwargs,
    ):
        if ax is None:
            self.fig = plt.figure(**kwargs)
            self.fig.set_facecolor(background)
            self.ax = self.fig.add_subplot(111)
            self.fig_owner = True
            if adjust_lims == "auto":
                adjust_lims = True
        else:
            self.ax = ax
            self.fig = self.ax.figure
            self.fig_owner = False
            if adjust_lims == "auto":
                adjust_lims = False

        self.adjust_lims = adjust_lims

        self.ax.set_axis_off()
        self.ax.set_aspect("equal")
        self.ax.set_clip_on(False)

        self.drawcolor = drawcolor
        self.shapecolor = shapecolor

        self._xmin = None
        self._xmax = None
        self._ymin = None
        self._ymax = None
        self.presets = {} if presets is None else dict(presets)
        self.presets.setdefault(None, {})

        self._project_xscale = xscale
        self._project_yscale = yscale
        self._project_zscale = zscale

        mode, *proj_args = parse_projection(projection)
        self._projection = mode
        if mode == "orthographic":
            self._project_azimuth = proj_args[0]
            self._project_elevation = proj_args[1]
        else:
            self._project_a = proj_args[0]
            self._project_b = proj_args[1]

        self._3d_xmin = None
        self._3d_xmax = None
        self._3d_ymin = None
        self._3d_ymax = None
        self._3d_zmin = None
        self._3d_zmax = None

        self._offset = (0, 0, 0)
        self._screen_offset = (0, 0)

    def _axis_angle(self, axis):
        """Get the screen rotation angle (in degrees) of a 3D axis."""
        coo = [0, 0, 0]
        coo[axis] = 1
        sx, sy = self._3d_project(*coo)
        ox, oy = self._3d_project(0, 0, 0)
        return degrees(atan2(sy - oy, sx - ox))

    def _2d_project(self, x, y):
        return simple_scale(
            x,
            y,
            xscale=self._project_xscale,
            yscale=self._project_yscale,
        )

    def _3d_project(self, x, y, z):
        if self._3d_xmin is None:
            self._3d_xmin = self._3d_xmax = x
        else:
            self._3d_xmin = min(self._3d_xmin, x)
            self._3d_xmax = max(self._3d_xmax, x)

        if self._3d_ymin is None:
            self._3d_ymin = self._3d_ymax = y
        else:
            self._3d_ymin = min(self._3d_ymin, y)
            self._3d_ymax = max(self._3d_ymax, y)

        if self._3d_zmin is None:
            self._3d_zmin = self._3d_zmax = z
        else:
            self._3d_zmin = min(self._3d_zmin, z)
            self._3d_zmax = max(self._3d_zmax, z)

        if self._projection == "orthographic":
            return orthographic_project(
                x,
                y,
                z,
                azimuth=self._project_azimuth,
                elevation=self._project_elevation,
                xscale=self._project_xscale,
                yscale=self._project_yscale,
                zscale=self._project_zscale,
            )
        else:
            return axonometric_project(
                x,
                y,
                z,
                a=self._project_a,
                b=self._project_b,
                xscale=self._project_xscale,
                yscale=self._project_yscale,
                zscale=self._project_zscale,
            )

    def _coo_to_zorder(self, x, y, z):
        if self._projection == "orthographic":
            return orthographic_zorder(
                x,
                y,
                z,
                azimuth=self._project_azimuth,
                elevation=self._project_elevation,
                xscale=self._project_xscale,
                yscale=self._project_yscale,
                zscale=self._project_zscale,
            )
        else:
            return coo_to_zorder(
                x,
                y,
                z,
                a=self._project_a,
                b=self._project_b,
                xscale=self._project_xscale,
                yscale=self._project_yscale,
                zscale=self._project_zscale,
            )

    @contextmanager
    def translate(self, dx=0, dy=0, dz=0):
        """Context manager to temporarily translate all draw operations, in
        coordinate space (i.e. before any projection and scaling).

        Parameters
        ----------
        dx : float
            The x offset.
        dy : float
            The y offset.
        dz : float
            The z offset (only relevant for 3D coordinates).

        Examples
        --------

            >>> d = Drawing()
            >>> with d.translate(10, 5):
            ...     d.circle((0, 0))  # drawn at (10, 5)
        """
        ox, oy, oz = self._offset
        self._offset = (ox + dx, oy + dy, oz + dz)
        try:
            yield self
        finally:
            self._offset = (ox, oy, oz)

    @contextmanager
    def translate_screen(self, dx=0, dy=0):
        """Context manager to temporarily translate all draw operations
        in 2D screen space (i.e. *after* any projection and scaling).

        Parameters
        ----------
        dx : float
            The x screen offset.
        dy : float
            The y screen offset.

        Examples
        --------

            >>> d = Drawing()
            >>> with d.translate_screen(10, 5):
            ...     d.circle((0, 0, 0))  # 3D projected, then shifted
        """
        ox, oy = self._screen_offset
        self._screen_offset = (ox + dx, oy + dy)
        try:
            yield self
        finally:
            self._screen_offset = (ox, oy)

    def _project_coos(
        self,
        coos,
        style,
        zorder_delta=0.0,
        zorder_aggregate="mean",
        project=True,
    ):
        """Possibly project sequence of coordinates and inject zorder."""
        if not project:
            # allow disabling via kwarg
            return coos

        if zorder_aggregate == "mean":
            zorder_aggregate = mean
        elif zorder_aggregate == "max":
            zorder_aggregate = max
        elif zorder_aggregate == "min":
            zorder_aggregate = min
        # else: assume it's a function already

        if len(coos[0]) == 2:
            # 2d specified directly
            dx, dy, _ = self._offset
            coos = [(x + dx, y + dy) for x, y in coos]
            style.setdefault("zorder", zorder_delta)
            projected = [self._2d_project(*coo) for coo in coos]
        else:
            # assume 3d and project to 2d
            dx, dy, dz = self._offset
            coos = [(x + dx, y + dy, z + dz) for x, y, z in coos]
            zm = zorder_aggregate(self._coo_to_zorder(*coo) for coo in coos)
            style.setdefault("zorder", zm + zorder_delta)
            projected = [self._3d_project(*coo) for coo in coos]

        sx, sy = self._screen_offset
        if sx or sy:
            projected = [(x + sx, y + sy) for x, y in projected]
        return projected

    def _adjust_lims(self, x, y):
        if not self.adjust_lims:
            # if we don't own the figure, we shouldn't adjust the limits
            return

        xchange = ychange = False
        if self._xmin is None or x < self._xmin:
            xchange = True
            self._xmin = x

        if self._xmax is None or x > self._xmax:
            xchange = True
            self._xmax = x

        if self._ymin is None or y < self._ymin:
            ychange = True
            self._ymin = y

        if self._ymax is None or y > self._ymax:
            ychange = True
            self._ymax = y

        if xchange and self._xmin != self._xmax:
            dx = self._xmax - self._xmin
            plot_xmin = self._xmin - dx * 0.01
            plot_xmax = self._xmax + dx * 0.01
            self.ax.set_xlim(plot_xmin, plot_xmax)
        if ychange and self._ymin != self._ymax:
            dy = self._ymax - self._ymin
            plot_ymin = self._ymin - dy * 0.01
            plot_ymax = self._ymax + dy * 0.01
            self.ax.set_ylim(plot_ymin, plot_ymax)

    def text(self, coo, text, preset=None, **kwargs):
        """Place text at the specified coordinate.

        Parameters
        ----------
        coo : tuple[int, int] or tuple[int, int, int]
            The 2D or 3D coordinate of the text. If 3D, the coordinate will be
            projected onto the 2D plane, and a z-order will be assigned.
        text : str
            The text to place.
        preset : str, optional
            A preset style to use for the text.
        kwargs
            Specific style options passed to ``matplotlib.axes.Axes.text``.
        """
        style = parse_style_preset(self.presets, preset, **kwargs)
        style.setdefault("color", self.drawcolor)
        style.setdefault("horizontalalignment", "center")
        style.setdefault("verticalalignment", "center")
        style.setdefault("clip_on", False)
        ((x, y),) = self._project_coos(
            [coo],
            style,
            zorder_delta=style.pop("zorder_delta", 0.02),
        )
        self.ax.text(x, y, text, **style)
        self._adjust_lims(x, y)

    def text_between(self, cooa, coob, text, preset=None, **kwargs):
        """Place text between two coordinates.

        Parameters
        ----------
        cooa, coob : tuple[int, int] or tuple[int, int, int]
            The 2D or 3D coordinates of the text endpoints. If 3D, the
            coordinates will be projected onto the 2D plane, and a z-order
            will be assigned based on average z-order of the endpoints.
        text : str
            The text to place.
        center : float, optional
            The position of the text along the line, where 0.0 is the start and
            1.0 is the end. Default is 0.5.
        shorten : float or tuple[float, float], optional
            Shorten the implicit line by this *absolute* amount at each end.
            If a tuple, the first value is the start shortening, the second the
            end shortening.
        preset : str, optional
            A preset style to use for the text.
        kwargs
            Specific style options passed to ``matplotlib.axes.Axes.text``.
        """
        style = parse_style_preset(self.presets, preset, **kwargs)
        style.setdefault("color", self.drawcolor)
        style.setdefault("horizontalalignment", "center")
        style.setdefault("verticalalignment", "center")
        style.setdefault("clip_on", False)
        center = style.pop("center", 0.5)
        shorten = style.pop("shorten", None)

        if shorten is not None:
            cooa, coob = shorten_line(cooa, coob, shorten)

        (xa, ya), (xb, yb) = self._project_coos(
            [cooa, coob],
            style,
            zorder_delta=style.pop("zorder_delta", 0.02),
            zorder_aggregate=style.pop("zorder_aggregate", "mean"),
        )

        # compute midpoint
        x = xa * (1 - center) + xb * center
        y = ya * (1 - center) + yb * center

        # compute angle
        if xa <= xb:
            angle = atan2(yb - ya, xb - xa) * 180 / pi
        else:
            angle = atan2(ya - yb, xa - xb) * 180 / pi
        style.setdefault("rotation", angle)

        self.ax.text(x, y, text, **style)
        self._adjust_lims(x, y)

    def label_ax(self, x, y, text, preset=None, **kwargs):
        """Place text at the specified location, using the axis coordinates
        rather than 2D or 3D data coordinates.

        Parameters
        ----------
        x, y : float
            The x and y positions of the text, relative to the axis.
        text : str
            The text to place.
        preset : str, optional
            A preset style to use for the text.
        kwargs
            Specific style options passed to ``matplotlib.axes.Axes.text``.
        """
        style = parse_style_preset(self.presets, preset, **kwargs)
        style.setdefault("color", self.drawcolor)
        style.setdefault("horizontalalignment", "center")
        style.setdefault("verticalalignment", "center")
        style.setdefault("transform", self.ax.transAxes)
        self.ax.text(x, y, text, **style)

    def label_fig(self, x, y, text, preset=None, **kwargs):
        """Place text at the specified location, using the figure coordinates
        rather than 2D or 3D data coordinates.

        Parameters
        ----------
        x, y : float
            The x and y positions of the text, relative to the figure.
        text : str
            The text to place.
        preset : str, optional
            A preset style to use for the text.
        kwargs
            Specific style options passed to ``matplotlib.axes.Axes.text``.
        """
        style = parse_style_preset(self.presets, preset, **kwargs)
        style.setdefault("color", self.drawcolor)
        style.setdefault("horizontalalignment", "center")
        style.setdefault("verticalalignment", "center")
        style.setdefault("transform", self.fig.transFigure)
        self.ax.text(x, y, text, **style)

    def _project_and_parse_style_for_marker(
        self,
        coo,
        preset=None,
        project=True,
        **kwargs,
    ):
        style = parse_style_preset(self.presets, preset, **kwargs)
        if "color" in style:
            # assume coloring whole shape
            style.setdefault("facecolor", style.pop("color"))
        style.setdefault("facecolor", self.shapecolor)
        style.setdefault("edgecolor", darken_color(style["facecolor"]))
        style.setdefault("linewidth", 1)
        style.setdefault("radius", 0.25)
        ((x, y),) = self._project_coos(
            [coo],
            style,
            zorder_delta=style.pop("zorder_delta", 0.01),
            project=project,
        )
        return x, y, style

    def _adjust_lims_for_marker(self, x, y, r):
        for x, y in [
            (x - 1.1 * r, y),
            (x + 1.1 * r, y),
            (x, y - 1.1 * r),
            (x, y + 1.1 * r),
        ]:
            self._adjust_lims(x, y)

    def circle(self, coo, preset=None, **kwargs):
        """Draw a circle at the specified coordinate.

        Parameters
        ----------
        coo : tuple[int, int] or tuple[int, int, int]
            The 2D or 3D coordinate of the circle. If 3D, the coordinate will
            be projected onto the 2D plane, and a z-order will be assigned.
        preset : str, optional
            A preset style to use for the circle.
        kwargs
            Specific style options passed to ``matplotlib.patches.Circle``.
        """
        x, y, style = self._project_and_parse_style_for_marker(
            coo, preset=preset, **kwargs
        )

        if style.pop("marker", "o") != "o":
            warnings.warn(
                "Marker style specified for circle, but circle always uses "
                "a circular marker. Did you mean to use marker() instead?"
            )

        circle = mpl.patches.Circle((x, y), **style)
        self.ax.add_artist(circle)
        self._adjust_lims_for_marker(x, y, style["radius"])

    def wedge(self, coo, theta1, theta2, preset=None, **kwargs):
        """Draw a wedge at the specified coordinate.

        Parameters
        ----------
        coo : tuple[int, int] or tuple[int, int, int]
            The 2D or 3D coordinate of the wedge. If 3D, the coordinate will
            be projected onto the 2D plane, and a z-order will be assigned.
        theta1 : float
            The angle in degrees of the first edge of the wedge.
        theta2 : float
            The angle in degrees of the second edge of the wedge.
        preset : str, optional
            A preset style to use for the wedge.
        kwargs
            Specific style options passed to ``matplotlib.patches.Wedge``.
        """
        x, y, style = self._project_and_parse_style_for_marker(
            coo, preset=preset, **kwargs
        )

        # wedge uses r, not radius
        style["r"] = style.pop("radius")
        # and is not filled by default
        style.setdefault("fill", True)

        wedge = mpl.patches.Wedge(
            (x, y), theta1=theta1, theta2=theta2, **style
        )

        self.ax.add_artist(wedge)
        self._adjust_lims_for_marker(x, y, style["r"])

    def dot(self, coo, preset=None, **kwargs):
        """Draw a small circle with no border. Alias for circle with defaults
        `radius=0.1` and `linewidth=0.0`.

        Parameters
        ----------
        coo : tuple[int, int] or tuple[int, int, int]
            The 2D or 3D coordinate of the dot. If 3D, the coordinate will
            be projected onto the 2D plane, and a z-order will be assigned.
        preset : str, optional
            A preset style to use for the dot.
        kwargs
            Specific style options passed to ``matplotlib.patches.Circle``.
        """
        style = parse_style_preset(self.presets, preset, **kwargs)
        style.setdefault("radius", 0.1)
        style.setdefault("linewidth", 0.0)
        self.circle(coo, **style)

    def regular_polygon(self, coo, preset=None, **kwargs):
        """Draw a regular polygon at the specified coordinate.

        Parameters
        ----------
        coo : tuple[int, int] or tuple[int, int, int]
            The 2D or 3D coordinate of the polygon. If 3D, the coordinate will
            be projected onto the 2D plane, and a z-order will be assigned.
        n : int
            The number of sides of the polygon.
        orientation : float, optional
            The orientation of the polygon in radians. Default is 0.0.
        preset : str, optional
            A preset style to use for the polygon.
        kwargs
            Specific style options passed to ``matplotlib.patches.Polygon``.
        """
        x, y, style = self._project_and_parse_style_for_marker(
            coo, preset=preset, **kwargs
        )

        n = style.pop("n", 3)
        orientation = style.pop("orientation", 0.0)

        rpoly = mpl.patches.RegularPolygon(
            (x, y), numVertices=n, orientation=orientation, **style
        )
        self.ax.add_artist(rpoly)
        self._adjust_lims_for_marker(x, y, style["radius"])

    def star(self, coo, preset=None, **kwargs):
        style = parse_style_preset(self.presets, preset, **kwargs)
        radius = style.pop("radius", 0.1)
        npoint = style.pop("npoint", 9)
        orientation = style.pop("orientation", 0)

        ((x, y),) = self._project_coos(
            [coo],
            style,
            zorder_delta=style.pop("zorder_delta", 0.01),
        )

        for i in range(npoint):
            # start at vertical
            theta = 2 * pi * (i / npoint + 1 / 4) + orientation
            rc = radius * cos(theta)
            rs = radius * sin(theta)
            self.line((x, y), (x + rc, y + rs), **style)

    def cross(self, coo, preset=None, **kwargs):
        style = parse_style_preset(self.presets, preset, **kwargs)
        style.setdefault("npoint", 4)
        style.setdefault("orientation", pi / 4)
        self.star(coo, **style)

    def marker(self, coo, preset=None, **kwargs):
        """Draw a 'marker' at the specified coordinate. This is a shorthand for
        creating polygons with shape specified by a single character.

        Parameters
        ----------
        coo : tuple[int, int] or tuple[int, int, int]
            The 2D or 3D coordinate of the marker. If 3D, the coordinate will
            be projected onto the 2D plane, and a z-order will be assigned.
        marker : str, optional
            The marker shape to draw. One of ``"o.v^<>sDphH8"``.
        preset : str, optional
            A preset style to use for the marker.
        kwargs
            Specific style options.
        """
        x, y, style = self._project_and_parse_style_for_marker(
            coo,
            preset=preset,
            **kwargs,
        )

        marker = style.pop("marker", "s")
        if marker in ("o", "."):
            return self.circle((x, y), **style)

        if isinstance(marker, int):
            n = marker
            orientation = 0.0
        else:
            n, orientation = {
                "v": (3, pi / 3),
                "^": (3, 0),
                "<": (3, pi / 2),
                ">": (3, -pi / 2),
                "s": (4, pi / 4),
                "D": (4, 0),
                "p": (5, 0),
                "h": (6, 0),
                "H": (6, pi / 2),
                "8": (8, 0),
            }[marker]

        self.regular_polygon(
            (x, y), n=n, orientation=orientation, project=False, **style
        )

    def square(self, coo, preset=None, **kwargs):
        """Draw a square of 'radius' `radius` at the specified coordinate.
        This is a shorthand for `Drawing.marker` with marker='s'.
        """
        x, y, style = self._project_and_parse_style_for_marker(
            coo, preset=preset, **kwargs
        )

        if style.pop("marker", "s") != "s":
            warnings.warn(
                "Marker style specified for square, but square always uses "
                "a square marker. Did you mean to use marker() instead?"
            )

        return self.marker((x, y), marker="s", project=False, **style)

    def cube(self, coo, preset=None, **kwargs):
        """Draw a cube at the specified coordinate, which must be 3D.

        Parameters
        ----------
        coo : tuple[int, int, int]
            The 3D coordinate of the cube. The coordinate will
            be projected onto the 2D plane, and a z-order will be assigned.
        preset : str, optional
            A preset style to use for the cube.
        kwargs
            Specific style options passed to ``matplotlib.patches.Polygon``.
        """
        style = parse_style_preset(self.presets, preset, **kwargs)

        r = style.pop("radius", 0.25)
        x, y, z = coo
        xm, xp = x - r, x + r
        ym, yp = y - r, y + r
        zm, zp = z - r, z + r

        faces = [
            ((xm, ym, zm), (xm, ym, zp), (xm, yp, zp), (xm, yp, zm)),
            ((xp, ym, zm), (xp, ym, zp), (xp, yp, zp), (xp, yp, zm)),
            ((xp, ym, zm), (xp, ym, zp), (xm, ym, zp), (xm, ym, zm)),
            ((xp, yp, zm), (xp, yp, zp), (xm, yp, zp), (xm, yp, zm)),
            ((xp, ym, zm), (xp, yp, zm), (xm, yp, zm), (xm, ym, zm)),
            ((xp, ym, zp), (xp, yp, zp), (xm, yp, zp), (xm, ym, zp)),
        ]
        for face in faces:
            self.shape(face, preset=preset, **style)

    def line(self, cooa, coob, preset=None, **kwargs):
        """Draw a line between two coordinates.

        Parameters
        ----------
        cooa, coob : tuple[int, int] or tuple[int, int, int]
            The 2D or 3D coordinates of the line endpoints. If 3D, the
            coordinates will be projected onto the 2D plane, and a z-order
            will be assigned based on average z-order of the endpoints.
        shorten : float or tuple[float, float], optional
            Shorten the line by this *absolute* amount at each end. If a tuple,
            the first value is the start shortening, the second the end
            shortening.
        stretch : float
            Stretch the line by this *relative* factor. 1.0 is no stretch, 0.5
            is half length, 2.0 is double length. Default is 1.0.
        arrowhead : bool or dict, optional
            Draw an arrowhead at the end of the line. Default is False. If a
            dict, it is passed as keyword arguments to the arrowhead method.
        text_between : str, optional
            Add text along the line.
        preset : str, optional
            A preset style to use for the line.
        kwargs
            Specific style options passed to ``matplotlib.lines.Line2D``.

        See Also
        --------
        Drawing.arrowhead, Drawing.curve
        """
        project = kwargs.pop("project", True)

        style = parse_style_preset(self.presets, preset, **kwargs)
        style.setdefault("color", self.drawcolor)
        style.setdefault("solid_capstyle", "round")
        style.setdefault("text", None)
        stretch = style.pop("stretch", None)
        shorten = style.pop("shorten", None)
        arrowhead = style.pop("arrowhead", None)
        text = style.pop("text")
        text_left = style.pop("text_left", None)
        text_right = style.pop("text_right", None)

        if shorten is not None:
            cooa, coob = shorten_line(cooa, coob, shorten)

        (xa, ya), (xb, yb) = self._project_coos(
            [cooa, coob],
            style,
            zorder_delta=style.pop("zorder_delta", 0.0),
            zorder_aggregate=style.pop("zorder_aggregate", "mean"),
            project=project,
        )

        if stretch is not None:
            # stretch around center
            center = (xa + xb) / 2, (ya + yb) / 2
            xa, xb = [center[0] + stretch * (x - center[0]) for x in (xa, xb)]
            ya, yb = [center[1] + stretch * (y - center[1]) for y in (ya, yb)]

        cooa, coob = (xa, ya), (xb, yb)

        if arrowhead is not None:
            if arrowhead is True:
                arrowhead = {}
            else:
                arrowhead = dict(arrowhead)
            self.arrowhead(cooa, coob, preset=preset, **(style | arrowhead))

        line = mpl.lines.Line2D([xa, xb], [ya, yb], **style)
        self.ax.add_artist(line)

        if text:
            if isinstance(text, str):
                text = {"text": text}
            else:
                text = dict(text)

            # don't want to pass full style dict to text_between
            text.setdefault("zorder", style["zorder"] + 0.02)
            self.text_between(cooa, coob, **text)

        if text_left:
            if isinstance(text_left, str):
                text_left = {"text": text_left}
            else:
                text_left = dict(text_left)

            text_left.setdefault("zorder", style["zorder"] + 0.02)
            self.text_between(cooa, coob, center=0.0, **text_left)

        if text_right:
            if isinstance(text_right, str):
                text_right = {"text": text_right}
            else:
                text_right = dict(text_right)

            text_right.setdefault("zorder", style["zorder"] + 0.02)
            self.text_between(cooa, coob, center=1.0, **text_right)

        self._adjust_lims(xa, ya)
        self._adjust_lims(xb, yb)

    def line_offset(
        self,
        cooa,
        coob,
        offset,
        midlength=0.5,
        relative=True,
        preset=None,
        **kwargs,
    ):
        """Draw a line between two coordinates, but curving out by a given
        offset perpendicular to the line.

        Parameters
        ----------
        cooa, coob : tuple[int, int] or tuple[int, int, int]
            The 2D or 3D coordinates of the line endpoints. If 3D, the
            coordinates will be projected onto the 2D plane, and a z-order
            will be assigned based on average z-order of the endpoints.
        offset : float
            The offset of the curve from the line, as a fraction of the total
            line length. This is always processed in the 2D projected plane.
        midlength : float
            The length of the middle straight section, as a fraction of the
            total line length. Default is 0.5.
        arrowhead : bool or dict, optional
            Draw an arrowhead at the end of the line. Default is False. If a
            dict, it is passed as keyword arguments to the arrowhead method.
        text_between : str, optional
            Add text along the line.
        relative : bool, optional
            If ``True`` (the default), then ``offset`` is taken as a fraction
            of the line length, else in absolute units.
        preset : str, optional
            A preset style to use for the line.
        kwargs
            Specific style options passed to ``curve``.
        """
        style = parse_style_preset(self.presets, preset, **kwargs)
        style.setdefault("arrowhead", None)
        style.setdefault("text", None)
        arrowhead = style.pop("arrowhead")
        text = style.pop("text")
        text_left = style.pop("text_left", None)
        text_right = style.pop("text_right", None)

        cooa, coob = self._project_coos(
            [cooa, coob],
            style,
            zorder_delta=style.pop("zorder_delta", 0.0),
            zorder_aggregate=style.pop("zorder_aggregate", "mean"),
        )

        forward, inverse = get_rotator_and_inverse(cooa, coob)
        R = forward(*coob)[0]

        if relative:
            offset *= R

        endlength = (1 - midlength) / 2
        cooml = inverse(endlength * R, offset)
        coomm = inverse(R / 2, offset)
        coomr = inverse((1 - endlength) * R, offset)
        curve_pts = [cooa, cooml, coomm, coomr, coob]

        if arrowhead is not None:
            if arrowhead is True:
                arrowhead = {}
            else:
                arrowhead = dict(arrowhead)

            # want to correct center for midlength
            center = arrowhead.pop("center", 0.5)
            arrowhead["center"] = min(
                max(0.0, 0.5 + (center - 0.5) / midlength), 1.0
            )
            self.arrowhead(cooml, coomr, preset=preset, **(style | arrowhead))

        self.curve(curve_pts, preset=preset, **style)

        if text:
            if isinstance(text, str):
                text = {"text": text}
            else:
                text = dict(text)
            # don't want to pass full style dict to text_between
            text.setdefault("zorder", style["zorder"])
            self.text_between(cooml, coomr, **text)

        if text_left:
            if isinstance(text_left, str):
                text_left = {"text": text_left}
            else:
                text_left = dict(text_left)

            text_left.setdefault("zorder", style["zorder"])
            self.text_between(cooml, coomr, center=0.0, **text_left)

        if text_right:
            if isinstance(text_right, str):
                text_right = {"text": text_right}
            else:
                text_right = dict(text_right)

            text_right.setdefault("zorder", style["zorder"])
            self.text_between(cooml, coomr, center=1.0, **text_right)

        for coo in curve_pts:
            self._adjust_lims(*coo)

    def zigzag(
        self,
        cooa,
        coob,
        preset=None,
        **kwargs,
    ):
        """Draw a zig-zagging line between two coordinates.

        Parameters
        ----------
        cooa, coob : tuple[int, int] or tuple[int, int, int]
            The coordinates of the start and end of the line. If 3D, the
            coordinates will be projected onto the 2D plane, and a z-order
            will be assigned based on average z-order of the endpoints.
        width : float, optional
            The width of the zig-zagging. Default is to aim for 8 zig-zags.
        extend : float, optional
            Only start zig-zagging after this distance from the end-points.
        density : float, optional
            The density of the zig-zags, where 1.0 is the default density
            resulting in approximately 8 zig-zags along the line.
        shorten : float or tuple[float, float], optional
            Shorten the zigzag by this *absolute* amount at each end. If a
            tuple, the first value is the start shortening, the second the end
            shortening.
        preset : str, optional
            A preset style to use for the line.
        kwargs
            Specific style options passed to ``Drawing.curve``.
        """
        style = parse_style_preset(self.presets, preset, **kwargs)

        w = style.pop("width", "auto")
        extend = style.pop("extend", 0.0)
        density = style.pop("density", 1.0)
        shorten = style.pop("shorten", None)
        style.setdefault("smoothing", 0.2)

        if shorten is not None:
            cooa, coob = shorten_line(cooa, coob, shorten)

        (xa, ya), (xb, yb) = self._project_coos(
            [cooa, coob],
            style,
            zorder_delta=style.pop("zorder_delta", 0.0),
            zorder_aggregate=style.pop("zorder_aggregate", "mean"),
        )

        f, b = get_rotator_and_inverse((xa, ya), (xb, yb))
        R = f(xb, yb)[0]
        extend = min(extend, R / 2)
        Rz = R - 2 * extend

        if w == "auto":
            M = round(density * 20)
            wx = Rz / M
            wy = wx * density
        else:
            wy = w
            M = max(4, 4 * round(density * Rz / (4 * w)))
            wx = Rz / M

        pts = []
        if extend != 0.0:
            pts.append((0, 0))
        for i in range(M + 1):
            y = [0, +wy, 0, -wy][i % 4]
            pts.append((extend + i * wx, y))
        if extend != 0.0:
            pts.append((R, 0))

        # transform back to
        pts = [b(*pt) for pt in pts]

        self.curve(pts, project=False, **style)

    def arrowhead(self, cooa, coob, preset=None, **kwargs):
        """Draw just a arrowhead on the line between ``cooa`` and ``coob``.

        Parameters
        ----------
        cooa, coob : tuple[int, int] or tuple[int, int, int]
            The coordinates of the start and end of the line. If 3D, the
            coordinates will be projected onto the 2D plane, and a z-order
            will be assigned based on average z-order of the endpoints.
        reverse : bool or "both", optional
            Reverse the direction by switching ``cooa`` and ``coob``. If
            ``"both"``, draw an arrowhead in both directions. Default is
            False.
        center : float, optional
            The position of the arrowhead along the line, where 0 is the start
            and 1 is the end. Default is 0.5.
        width : float, optional
            The width of the arrowhead. Default is 0.05.
        length : float, optional
            The length of the arrowhead. Default is 0.1.
        relative : bool or float, optional
            If True, the the `width` and `length` parameters are scaled as
            `total_line_length ** relative`.
        preset : str, optional
            A preset style to use for the arrowhead, including the above
            options.
        kwargs
            Specific style options passed to ``matplotlib.lines.Line2D``.
        """
        style = parse_style_preset(self.presets, preset, **kwargs)
        style.setdefault("color", self.drawcolor)
        style.setdefault("center", 0.5)
        style.setdefault("width", 0.05)
        style.setdefault("length", 0.1)
        style.setdefault("reverse", False)

        reverse = style.pop("reverse")
        if reverse == "both":
            self.arrowhead(cooa, coob, preset=preset, **style)
        if reverse:
            cooa, coob = coob, cooa

        cooa, coob = self._project_coos(
            [cooa, coob],
            style,
            zorder_delta=style.pop("zorder_delta", 0.0),
            zorder_aggregate=style.pop("zorder_aggregate", "mean"),
        )

        forward, inverse = get_rotator_and_inverse(cooa, coob)
        rb = forward(*coob)

        center = style.pop("center")
        width = style.pop("width")
        length = style.pop("length")
        relative = style.pop("relative", 1.0)

        lab = rb[0]
        scale = lab**relative
        xc = center * lab
        arrow_x = xc - length * scale
        arrow_y = width * scale

        aa, ab, ac = [
            inverse(arrow_x, arrow_y),
            inverse(xc, 0),
            inverse(arrow_x, -arrow_y),
        ]

        line = mpl.lines.Line2D(*zip(*(aa, ab, ac)), **style)
        self.ax.add_artist(line)
        for x, y in [aa, ab, ac]:
            self._adjust_lims(x, y)

    def curve(self, coos, preset=None, **kwargs):
        """Draw a smooth line through the given coordinates.

        Parameters
        ----------
        coos : Sequence[tuple[int, int]] or Sequence[tuple[int, int, int]]
            The 2D or 3D coordinates of the line. If 3D, the coordinates will
            be projected onto the 2D plane, and a z-order will be assigned
            based on average z-order of the endpoints.
        smoothing : float, optional
            The amount of smoothing to apply to the curve. 0.0 is no smoothing,
            1.0 is maximum smoothing. Default is 0.5.
        shorten : float or tuple[float, float], optional
            Shorten the line by this *absolute* amount at each end. If a tuple,
            the first value is the start shortening, the second the end
            shortening. The shortening is calculated with respect to the first
            and last segments of the curve.
        preset : str, optional
            A preset style to use for the curve.
        kwargs
            Specific style options passed to ``matplotlib.patches.PathPatch``.
        """
        from matplotlib.path import Path

        project = kwargs.pop("project", True)

        style = parse_style_preset(self.presets, preset, **kwargs)
        if "color" in style:
            # presume that edge color is being specified
            style.setdefault("edgecolor", style.pop("color"))
        style.setdefault("edgecolor", self.drawcolor)
        style.setdefault("fill", False)
        style.setdefault("capstyle", "round")
        style.setdefault("smoothing", 1 / 2)
        # match Line2D
        style.setdefault("linewidth", 1.5)
        smoothing = style.pop("smoothing")
        shorten = style.pop("shorten", None)

        coos = self._project_coos(
            coos,
            style,
            project=project,
            zorder_delta=style.pop("zorder_delta", 0.0),
            zorder_aggregate=style.pop("zorder_aggregate", "mean"),
        )
        N = len(coos)

        if shorten is not None:
            try:
                start, end = shorten
            except TypeError:
                start = end = shorten
            # shorten first segment
            _, inverse = get_rotator_and_inverse(coos[0], coos[1])
            ra = (start, 0.0)
            coos[0] = inverse(*ra)
            # shorten last segment
            forward, inverse = get_rotator_and_inverse(coos[-2], coos[-1])
            R = forward(*coos[-1])[0]
            rb = (R - end, 0.0)
            coos[-1] = inverse(*rb)

        if N <= 2 or smoothing == 0.0:
            path = coos
            moves = [Path.MOVETO] + [Path.LINETO] * (N - 1)
            control_pts = {}
        else:
            control_pts = {}
            for i in range(1, N - 1):
                control_pts[i, "l"], control_pts[i, "r"] = get_control_points(
                    coos[i - 1],
                    coos[i],
                    coos[i + 1],
                    spacing=smoothing / 2,
                )

            path = [coos[0], control_pts[1, "l"], coos[1]]
            moves = [Path.MOVETO, Path.CURVE3, Path.CURVE3]

            for i in range(1, N - 2):
                path.extend(
                    (control_pts[i, "r"], control_pts[i + 1, "l"], coos[i + 1])
                )
                moves.extend((Path.CURVE4, Path.CURVE4, Path.CURVE4))

            path.extend((control_pts[N - 2, "r"], coos[N - 1]))
            moves.extend((Path.CURVE3, Path.CURVE3))

        curve = mpl.patches.PathPatch(Path(path, moves), **style)
        self.ax.add_patch(curve)

        for coo in coos:
            self._adjust_lims(*coo)
        for coo in control_pts.values():
            self._adjust_lims(*coo)

    def shape(self, coos, preset=None, **kwargs):
        """Draw a closed shape with (sharp) corners at the given coordinates.

        Parameters
        ----------
        coos : sequence of coordinates
            The coordinates of the corners' of the shape.
        preset : str, optional
            A preset style to use for the shape.
        kwargs
            Specific style options passed to ``matplotlib.patches.PathPatch``.

        See Also
        --------
        Drawing.patch
        """
        from matplotlib.path import Path

        style = parse_style_preset(self.presets, preset, **kwargs)
        if "color" in style:
            style.setdefault("facecolor", style.pop("color"))
        style.setdefault("facecolor", self.shapecolor)
        style.setdefault("edgecolor", darken_color(style["facecolor"]))
        style.setdefault("linewidth", 1)
        style.setdefault("joinstyle", "round")

        coos = self._project_coos(
            coos,
            style,
            zorder_delta=style.pop("zorder_delta", 0.0),
            zorder_aggregate=style.pop("zorder_aggregate", "mean"),
        )

        path = [coos[0]]
        moves = [Path.MOVETO]
        for coo in coos[1:]:
            path.append(coo)
            moves.append(Path.LINETO)
        path.append(coos[0])
        moves.append(Path.CLOSEPOLY)

        curve = mpl.patches.PathPatch(Path(path, moves), **style)
        self.ax.add_patch(curve)

        for coo in coos:
            self._adjust_lims(*coo)

    def rectangle(self, cooa, coob, preset=None, **kwargs):
        style = parse_style_preset(self.presets, preset, **kwargs)
        radius = style.pop("radius", 0.25)

        # XXX: handle 3d?

        forward, inverse = get_rotator_and_inverse(cooa, coob)

        # rotate both onto y=0
        xa, _ = forward(*cooa)
        xb, _ = forward(*coob)
        points = [
            (xa - radius, -radius),
            (xa - radius, +radius),
            (xb + radius, +radius),
            (xb + radius, -radius),
        ]
        points = [inverse(*coo) for coo in points]
        self.shape(points, **style)

    def patch(self, coos, preset=None, **kwargs):
        """Draw a closed smooth patch through given coordinates.

        Parameters
        ----------
        coos : sequence of coordinates
            The coordinates of the 'corners' of the patch, the outline is
            guaranteed to pass through these points.
        smoothing : float
            The smoothing factor, the higher the smoother. The default is
            0.5.
        preset : str, optional
            A preset style to use for the patch.
        kwargs
            Specific style options passed to ``matplotlib.patches.PathPatch``.

        See Also
        --------
        Drawing.shape, Drawing.curve
        """
        from matplotlib.path import Path

        style = parse_style_preset(self.presets, preset, **kwargs)
        style.setdefault("linestyle", ":")
        style.setdefault("edgecolor", (0.5, 0.5, 0.5, 0.75))
        style.setdefault("facecolor", (0.5, 0.5, 0.5, 0.25))
        style.setdefault("smoothing", 1 / 2)
        smoothing = style.pop("smoothing")

        coos = self._project_coos(
            coos,
            style,
            zorder_delta=style.pop("zorder_delta", -0.01),
            # default to min so the patch appears *just*
            # behind the elements its meant to highlight
            zorder_aggregate=style.pop("zorder_aggregate", "min"),
        )
        N = len(coos)

        control_pts = {}
        for i in range(N):
            control_pts[i, "l"], control_pts[i, "r"] = get_control_points(
                coos[(i - 1) % N],
                coos[i],
                coos[(i + 1) % N],
                spacing=smoothing / 2,
            )

        path = [coos[0]]
        moves = [Path.MOVETO]
        for ia in range(N):
            ib = (ia + 1) % N
            path.append(control_pts[ia, "r"])
            path.append(control_pts[ib, "l"])
            path.append(coos[ib])
            moves.append(Path.CURVE4)
            moves.append(Path.CURVE4)
            moves.append(Path.CURVE4)

        curve = mpl.patches.PathPatch(Path(path, moves), **style)
        self.ax.add_patch(curve)

        for coo in coos:
            self._adjust_lims(*coo)
        for coo in control_pts.values():
            self._adjust_lims(*coo)

    def patch_around(self, coos, *, preset=None, **kwargs):
        """Draw a patch around the given coordinates, by contructing a convex
        hull around the points, optionally including an extra uniform or per
        coordinate radius.

        Parameters
        ----------
        coos : sequence[tuple[int, int]] or sequence[tuple[int, int, int]]
            The coordinates of the points to draw the patch around. If 3D, the
            coordinates will be projected onto the 2D plane, and a z-order will
            be assigned based on *min* z-order of the endpoints.
        radius : float or sequence[float], optional
            The radius of the patch around each point. If a sequence, must be
            the same length as ``coos``. Default is 0.0.
        resolution : int, optional
            The number of points to use pad around each point. Default is 12.
        preset : str, optional
            A preset style to use for the patch.
        kwargs
            Specific style options passed to ``matplotlib.patches.PathPatch``.
        """
        import numpy as np
        from scipy.spatial import ConvexHull

        style = parse_style_preset(self.presets, preset, **kwargs)
        radius = style.pop("radius", 0.0)
        resolution = style.pop("resolution", 12)

        if isinstance(radius, (int, float)):
            radius = [radius] * len(coos)

        coos = self._project_coos(
            coos,
            style,
            zorder_delta=style.pop("zorder_delta", -0.01),
            # default to min so the patch appears *just*
            # behind the elements its meant to highlight
            zorder_aggregate=style.pop("zorder_aggregate", "min"),
        )

        expanded_pts = []
        for coo, r in zip(coos, radius):
            if r == 0:
                expanded_pts.append(coo)
            else:
                expanded_pts.extend(gen_points_around(coo, r, resolution))

        if len(expanded_pts) <= 3:
            # need at least 3 points to make convex hull
            boundary_pts = expanded_pts
        else:
            expanded_pts = np.array(expanded_pts)
            hull = ConvexHull(expanded_pts)
            boundary_pts = expanded_pts[hull.vertices]

        self.patch(boundary_pts, **style)

    def bezier(
        self,
        coos,
        preset=None,
        **kwargs,
    ):
        """Draw a bezier curve, explicitly supplying the sequence of
        coordinates and anchors like `[coo0, anchor0, anchor1, coo1, ...]`.

        Parameters
        ----------
        coos : sequence[tuple[int, int]] or sequence[tuple[int, int, int]]
            The coordinates of the points to draw the bezier curve around.
        preset : str, optional
            A preset style to use for the bezier curve.
        kwargs
            Specific style options passed to ``matplotlib.patches.PathPatch``.
        """
        from matplotlib.path import Path

        style = parse_style_preset(self.presets, preset, **kwargs)
        if "color" in style:
            # presume that edge color is being specified
            style.setdefault("edgecolor", style.pop("color"))
        style.setdefault("edgecolor", self.drawcolor)
        style.setdefault("fill", False)
        style.setdefault("capstyle", "round")
        # match Line2D
        style.setdefault("linewidth", 1.5)
        shorten = style.pop("shorten", None)

        if shorten is not None:
            try:
                # different shortening for start and end
                shrt0, shrt1 = shorten
            except TypeError:
                # symmetric shortening
                shrt0 = shrt1 = shorten

            if shrt0:
                # just move first point
                coo0, coo1 = coos[0], coos[1]
                coo0, coo1 = shorten_line(coo0, coo1, (shrt0, 0))
                coos = (coo0, coo1, *coos[2:])
            if shrt1:
                # and just move last point
                cooa, coob = coos[-2], coos[-1]
                cooa, coob = shorten_line(cooa, coob, (0, shrt1))
                coos = (*coos[:-2], cooa, coob)

        coos = self._project_coos(
            coos,
            style,
            zorder_delta=style.pop("zorder_delta", 0.0),
            zorder_aggregate=style.pop("zorder_aggregate", "mean"),
        )

        N = len(coos)
        moves = [Path.MOVETO] + [Path.CURVE4] * (N - 1)
        curve = mpl.patches.PathPatch(Path(coos, moves), **style)
        self.ax.add_patch(curve)
        for coo in coos:
            self._adjust_lims(*coo)

    def cup(
        self,
        cooa,
        coob,
        extend=0.0,
        flatness=1.0,
        which="left",
        preset=None,
        **kwargs,
    ):
        """Draw a cup shape between two points."""
        assert which == "left", "Only left cups are supported so far."

        style = parse_style_preset(self.presets, preset, **kwargs)
        style.setdefault("linewidth", 1.5)
        zorder_delta = style.pop("zorder_delta", 0.0)
        style.setdefault("zorder", zorder_delta)

        # XXX: handle 3d

        xa, ya = cooa
        xb, yb = coob

        forward, backward = get_rotator_and_inverse(cooa, coob)
        diam = forward(*coob)[0]
        if extend == 0.0:
            ea = cooa
            eb = coob
            c0 = backward(diam / 2, 0)
        else:
            ea = backward(0, extend)
            eb = backward(diam, extend)
            c0 = backward(diam / 2, extend)
        cf = backward(diam / 2, diam / 2 + extend)

        # xa, ya = cooa
        # xb, yb = coob

        # # x = min(xa - extend, xb - extend)
        # x = (xa + xb) / 2
        # y = (ya + yb) / 2
        # # diam = max(ya, yb) - min(ya, yb)
        # diam = ((ya - yb) ** 2 + (xa - xb) ** 2) ** 0.5

        theta0 = degrees(atan2(yb - ya, xb - xa)) - 90

        arc = mpl.patches.Arc(
            c0,
            diam / flatness,
            diam,
            theta1=theta0 + 90,
            theta2=theta0 - 90,
            **style,
        )

        if extend != 0.0:
            self.line(cooa, ea)
            self.line(coob, eb)

        self.ax.add_patch(arc)
        for coo in [cooa, coob, ea, eb, c0, cf]:
            self._adjust_lims(*coo)

    def patch_around_circles(
        self,
        cooa,
        ra,
        coob,
        rb,
        padding=0.2,
        pinch=True,
        preset=None,
        **kwargs,
    ):
        """Draw a smooth patch around two circles.

        Parameters
        ----------
        cooa : tuple[int, int] or tuple[int, int, int]
            The coordinates of the center of the first circle. If 3D, the
            coordinates will be projected onto the 2D plane, and a z-order
            will be assigned based on average z-order of the endpoints.
        ra : int
            The radius of the first circle.
        coob : tuple[int, int] or tuple[int, int, int]
            The coordinates of the center of the second circle. If 3D, the
            coordinates will be projected onto the 2D plane, and a z-order
            will be assigned based on average z-order of the endpoints.
        rb : int
            The radius of the second circle.
        padding : float, optional
            The amount of padding to add around the circles. Default is 0.2.
        pinch : bool or float, optional
            If or how much to pinch the patch in between the circles.
            Default is to match the padding.
        preset : str, optional
            A preset style to use for the patch.
        kwargs
            Specific style options passed to ``matplotlib.patches.PathPatch``.

        See Also
        --------
        Drawing.patch
        """
        style = parse_style_preset(self.presets, preset, **kwargs)
        style.setdefault("smoothing", 1.0)

        if pinch is True:
            pinch = 1 - padding

        cooa, coob = self._project_coos(
            [cooa, coob],
            style,
            zorder_delta=style.pop("zorder_delta", -0.01),
            zorder_aggregate=style.pop("zorder_aggregate", "min"),
        )

        forward, inverse = get_rotator_and_inverse(cooa, coob)
        xb = forward(*coob)[0]
        rl = (1 + padding) * ra
        rr = (1 + padding) * rb
        rcoos = [
            # left loop
            (0, -rl),
            (-rl * 2**-0.5, -rl * 2**-0.5),
            (-rl, 0),
            (-rl * 2**-0.5, +rl * 2**-0.5),
            (0, +rl),
            # above pinch point
            (xb / 2, (1 - float(pinch)) * (ra + rb)),
            # right loop
            (xb, +rr),
            (xb + rr * 2**-0.5, +rr * 2**-0.5),
            (xb + rr, 0),
            (xb + rr * 2**-0.5, -rr * 2**-0.5),
            (xb, -rr),
            # below pinch point
            (xb / 2, (float(pinch) - 1) * (ra + rb)),
        ]

        pcoos = [inverse(*rcoo) for rcoo in rcoos]
        self.patch(pcoos, preset=preset, **style)

    def grid(
        self,
        color=(0, 0.7, 0.8),
        alpha=0.3,
        zorder=-100,
        subdivisions=(1 / 4, 2 / 4, 3 / 4),
        margin=0.5,
        overextend=0.0,
        ticklabels=True,
    ):
        if self._xmin is None:
            # nothing has been plotted yet
            xmin, xmax = (-1, 1)
            ymin, ymax = (-1, 1)
        else:
            xmin = self._xmin - margin
            xmax = self._xmax + margin
            ymin = self._ymin - margin
            ymax = self._ymax + margin

        gxmin = floor(xmin)
        gxmax = ceil(xmax)
        gymin = floor(ymin)
        gymax = ceil(ymax)

        ximin = float("inf")
        ximax = float("-inf")
        yimin = float("inf")
        yimax = float("-inf")

        style = {"color": color, "alpha": alpha, "zorder": zorder}

        for xi in range(gxmin - 1, gxmax + 2):
            if xmin <= xi <= xmax:
                ximin = min(ximin, xi)
                ximax = max(ximax, xi)

                if ticklabels:
                    self.text((xi, ymin - 0.25), f"{xi}", va="top", **style)
                self.line(
                    (xi, ymin - overextend),
                    (xi, ymax + overextend),
                    linewidth=0.5,
                    **style,
                )

            for s in subdivisions:
                if xmin <= xi + s <= xmax:
                    ximin = min(ximin, xi + s)
                    ximax = max(ximax, xi + s)
                    # draw subdivision lines
                    self.line(
                        (xi + s, ymin - overextend),
                        (xi + s, ymax + overextend),
                        linewidth=0.25,
                        **style,
                    )

        for yi in range(gymin - 1, gymax + 2):
            if ymin <= yi <= ymax:
                yimin = min(yimin, yi)
                yimax = max(yimax, yi)

                if ticklabels:
                    self.text((xmin - 0.25, yi), f"{yi}", ha="right", **style)
                self.line(
                    (xmin - overextend, yi),
                    (xmax + overextend, yi),
                    linewidth=0.5,
                    **style,
                )

            for s in subdivisions:
                if ymin <= yi + s <= ymax:
                    yimin = min(yimin, yi + s)
                    yimax = max(yimax, yi + s)
                    self.line(
                        (xmin - overextend, yi + s),
                        (xmax + overextend, yi + s),
                        linewidth=0.25,
                        **style,
                    )

        if ticklabels:
            self.text((ximax + 0.3, yimin), "x", ha="left", **style)
            self.text((ximin, yimax + 0.3), "y", va="bottom", **style)

    def grid3d(
        self,
        color=(0, 0.7, 0.8),
        alpha=0.3,
        zorder_delta=-1000,
        subdivisions=(1 / 4, 2 / 4, 3 / 4),
        margin=0.5,
        ticklabels=True,
    ):
        style = {"color": color, "alpha": alpha, "zorder_delta": zorder_delta}

        if self._3d_xmin is None:
            warnings.warn(
                "3D limits are not set, defaulting to (0, 1) for all axes."
            )
            xmin, xmax = 0, 1
            ymin, ymax = 0, 1
            zmin, zmax = 0, 1
        else:
            xmin = floor(self._3d_xmin - margin)
            xmax = ceil(self._3d_xmax + margin)
            ymin = floor(self._3d_ymin - margin)
            ymax = ceil(self._3d_ymax + margin)
            zmin = floor(self._3d_zmin - margin)
            zmax = ceil(self._3d_zmax + margin)

        # determine which plane sides face away from the viewer
        # -> back wall = lower z-order = drawn behind
        zx = self._coo_to_zorder(1, 0, 0)
        zy = self._coo_to_zorder(0, 1, 0)
        zz = self._coo_to_zorder(0, 0, 1)

        xback = xmin if zx >= 0 else xmax
        yback = ymin if zy >= 0 else ymax
        zback = zmin if zz >= 0 else zmax

        # opposite (viewer-facing) sides for tick label placement
        xopp = xmax if xback == xmin else xmin
        yopp = ymax if yback == ymin else ymin

        # tick label offsets (pointing outward from bounding box)
        xopp_off = 0.5 if xopp == xmax else -0.5
        yopp_off = 0.5 if yopp == ymax else -0.5
        yback_off = 0.5 if yback == ymax else -0.5

        # --- x = xback face (yz grid) ---
        plane = xback
        for j in range(ymin, ymax):
            self.line(
                (plane, j, zmin),
                (plane, j, zmax),
                linewidth=0.5,
                **style,
            )
            for s in subdivisions:
                self.line(
                    (plane, j + s, zmin),
                    (plane, j + s, zmax),
                    linewidth=0.25,
                    **style,
                )
        for k in range(zmin, zmax + 1):
            self.line(
                (plane, ymin, k),
                (plane, ymax, k),
                linewidth=0.5,
                **style,
            )
            if k < zmax:
                for s in subdivisions:
                    self.line(
                        (plane, ymin, k + s),
                        (plane, ymax, k + s),
                        linewidth=0.25,
                        **style,
                    )

        # --- y = yback face (xz grid) ---
        plane = yback
        for i in range(xmin, xmax + 1):
            self.line(
                (i, plane, zmin),
                (i, plane, zmax),
                linewidth=0.5,
                **style,
            )
            if i < xmax:
                for s in subdivisions:
                    self.line(
                        (i + s, plane, zmin),
                        (i + s, plane, zmax),
                        linewidth=0.25,
                        **style,
                    )
        for k in range(zmin, zmax + 1):
            self.line(
                (xmin, plane, k),
                (xmax, plane, k),
                linewidth=0.5,
                **style,
            )
            if k < zmax:
                for s in subdivisions:
                    self.line(
                        (xmin, plane, k + s),
                        (xmax, plane, k + s),
                        linewidth=0.25,
                        **style,
                    )

        # --- z = zback face (xy grid) ---
        plane = zback
        for i in range(xmin, xmax + 1):
            if i != xback:
                # skip edge shared with x-plane
                self.line(
                    (i, ymin, plane),
                    (i, ymax, plane),
                    linewidth=0.5,
                    **style,
                )
            if i < xmax:
                for s in subdivisions:
                    self.line(
                        (i + s, ymin, plane),
                        (i + s, ymax, plane),
                        linewidth=0.25,
                        **style,
                    )
        for j in range(ymin, ymax):
            self.line(
                (xmin, j, plane),
                (xmax, j, plane),
                linewidth=0.5,
                **style,
            )
            for s in subdivisions:
                self.line(
                    (xmin, j + s, plane),
                    (xmax, j + s, plane),
                    linewidth=0.25,
                    **style,
                )

        if ticklabels:
            # normalize angles so text is always readable
            x_rot, x_flip = _readable_angle(self._axis_angle(0))
            y_rot, y_flip = _readable_angle(self._axis_angle(1))
            z_rot, z_flip = _readable_angle(self._axis_angle(2))
            x_arrow_str = "$\\leftarrow x$" if x_flip else "$x \\rightarrow$"
            y_arrow_str = "$\\leftarrow y$" if y_flip else "$y \\rightarrow$"
            z_arrow_str = "$\\leftarrow z$" if z_flip else "$z \\rightarrow$"

            # extend z axis label outward so it sits at the top of the
            # z tick column in screen space (which end of the z range is
            # "above" depends on the projection)
            _, oy = self._3d_project(0, 0, 0)
            _, zy = self._3d_project(0, 0, 1)
            z_top = zmax + 1 if (zy - oy) >= 0 else zmin - 1

            for i in range(xmin, xmax + 1):
                self.text(
                    (i, yopp + yopp_off, zback),
                    f"{i}",
                    rotation=x_rot,
                    **style,
                )
            for j in range(ymin, ymax + 1):
                self.text(
                    (xopp + xopp_off, j, zback),
                    f"{j}",
                    rotation=y_rot,
                    **style,
                )
            for k in range(zmin, zmax + 1):
                self.text(
                    (xopp, yback + yback_off, k),
                    f"{k}",
                    rotation=z_rot,
                    **style,
                )

            self.text(
                (xmax + 1, yopp + yopp_off, zback),
                x_arrow_str,
                rotation=x_rot,
                **style,
            )
            self.text(
                (xopp + xopp_off, ymax + 1, zback),
                y_arrow_str,
                rotation=y_rot,
                **style,
            )
            self.text(
                (xopp, yback + yback_off, z_top),
                z_arrow_str,
                rotation=z_rot,
                **style,
            )

    def scale_figsize(self, scale=1.0):
        """Scale this figure's size according to the plot limits, so that one
        unit in the drawing corresponds to `scale` inches in the figure. Note
        this should be called after all drawing including `.grid()` calls.
        """
        if self._xmin is None:
            # nothing has been plotted yet
            return
        xrange = scale * abs(self._xmax - self._xmin)
        yrange = scale * abs(self._ymax - self._ymin)
        self.fig.set_size_inches(xrange, yrange)

    def savefig(self, fname, dpi=300, bbox_inches="tight"):
        """Save this drawing to a file, using matplotlib's savefig and some
        nicer defaults.

        Parameters
        ----------
        fname : str
            The filename to save to.
        dpi : int, optional
            The DPI to use. Default is 300.
        bbox_inches : str or Bbox, optional
            The bbox_inches parameter to pass to matplotlib's savefig.
            Default is 'tight'.
        """
        self.fig.savefig(fname, dpi=dpi, bbox_inches=bbox_inches)


def parse_style_preset(presets, preset, **kwargs):
    """Parse a one or more style presets plus manual kwargs.

    Parameters
    ----------
    presets : dict
        The dictionary of presets.
    preset : str or sequence of str
        The name of the preset(s) to use. If multiple, later presets take
        precedence.
    kwargs
        Any additional manual keyword arguments are added to the style and
        override the presets.

    Returns
    -------
    style : dict
    """
    if (preset is None) or isinstance(preset, str):
        preset = (preset,)

    style = {}
    for p in preset:
        if p not in presets:
            warnings.warn(f"Drawing has no preset '{p}' yet.")
        else:
            style.update(presets[p])
    style.update(kwargs)
    return style


def simple_scale(i, j, xscale=1, yscale=1):
    return i * xscale, j * yscale


def axonometric_project(
    i,
    j,
    k,
    a=15,
    b=120,
    xscale=1,
    yscale=1,
    zscale=1,
):
    """Project the 3D location ``(i, j, k)`` onto the 2D plane, using
    the axonometric projection with the given angles ``a`` and ``b``.

    Both angles are measured counterclockwise from the horizontal
    (3 o'clock direction), following the standard math convention.
    The z-axis always points straight up.

    Parameters
    ----------
    i, j, k : float
        The 3D coordinates of the point to project.
    a, b : float
        The angles of the x and y axes respectively, measured
        counterclockwise from horizontal, in degrees.
    xscale, yscale, zscale : float
        The scaling factor for the x, y and z axes. If negative, the axis
        is flipped.

    Returns
    -------
    x, y : float
        The 2D coordinates of the projected point.
    """
    i *= xscale
    j *= yscale
    k *= zscale
    a_rad = pi * a / 180
    b_rad = pi * b / 180
    return (
        i * cos(a_rad) + j * cos(b_rad),
        i * sin(a_rad) + j * sin(b_rad) + k,
    )


def coo_to_zorder(i, j, k, a=15, b=120, xscale=1, yscale=1, zscale=1):
    """Given the coordinates of a point in 3D space, return a z-order value
    that can be used to draw it on top of other elements in the diagram.

    The depth direction is the null space of the axonometric projection
    matrix: ``(cos(b), -cos(a), sin(b-a))``, with axis flipping from
    the sign of the scale factors.
    """
    a_rad = pi * a / 180
    b_rad = pi * b / 180
    return (
        +i * (xscale / abs(xscale)) * cos(b_rad)
        - j * (yscale / abs(yscale)) * cos(a_rad)
        + k * (zscale / abs(zscale)) * sin(b_rad - a_rad)
    )


def orthographic_project(
    i,
    j,
    k,
    azimuth=20,
    elevation=40,
    xscale=1,
    yscale=1,
    zscale=1,
):
    """Project the 3D location ``(i, j, k)`` onto the 2D plane using an
    orthographic projection (camera at infinity, no perspective distortion)
    with the given camera ``azimuth`` and ``elevation``.

    The camera convention is:

    - ``azimuth=0`` means looking along the +y direction, so the y-axis
      extends "into the page" (y=1 is behind y=0).
    - Increasing ``azimuth`` rotates the camera clockwise when viewed
      from above.
    - ``elevation=0`` is a horizontal (side-on) view, ``elevation=90``
      is directly above. ``(0, 90)`` gives an exact top-down view with
      x to the right and y up.

    Parameters
    ----------
    i, j, k : float
        The 3D coordinates of the point to project.
    azimuth : float
        Horizontal camera angle in degrees.
    elevation : float
        Vertical camera angle above the horizontal, in degrees.
    xscale, yscale, zscale : float
        Scaling factors for each axis. If negative, the axis is flipped.

    Returns
    -------
    x, y : float
        The 2D screen coordinates of the projected point.
    """
    i *= xscale
    j *= yscale
    k *= zscale
    az = pi * azimuth / 180
    el = pi * elevation / 180
    # camera position ∝ (-sin(az)*cos(el), -cos(az)*cos(el), sin(el))
    # screen right = (cos(az), -sin(az), 0)
    # screen up = (sin(el)*sin(az), sin(el)*cos(az), cos(el))
    x = i * cos(az) - j * sin(az)
    y = i * sin(el) * sin(az) + j * sin(el) * cos(az) + k * cos(el)
    return x, y


def orthographic_zorder(
    i,
    j,
    k,
    azimuth=20,
    elevation=40,
    xscale=1,
    yscale=1,
    zscale=1,
):
    """Compute z-order (depth) for orthographic projection by projecting
    onto the camera view direction. Higher values are closer to the
    camera and should be drawn on top.
    """
    i *= xscale
    j *= yscale
    k *= zscale
    az = pi * azimuth / 180
    el = pi * elevation / 180
    # depth toward camera = dot(point, cam_dir), where
    # cam_dir = (-sin(az)*cos(el), -cos(az)*cos(el), sin(el))
    return -i * sin(az) * cos(el) - j * cos(az) * cos(el) + k * sin(el)


# colorblind palettes by Okabe & Ito (https://jfly.uni-koeln.de/color/)

_COLORS_DEFAULT = {
    "blue": "#56B4E9",  # light blue
    "orange": "#E69F00",  # orange
    "green": "#009E73",  # green
    "red": "#D55E00",  # red
    "yellow": "#F0E442",  # yellow
    "pink": "#CC79A7",  # pink
    "bluedark": "#0072B2",  # dark blue
}


def get_color(
    which,
    alpha=None,
    hue_factor=0.0,
    sat_factor=1.0,
    val_factor=1.0,
):
    """Get a color by name, optionally modifying its alpha, hue, saturation
    or value.

    These colorblind friendly colors were ppularized in an article by Wong
    (https://www.nature.com/articles/nmeth.1618) but originally come from
    Okabe & Ito (https://jfly.uni-koeln.de/color/).

    Parameters
    ----------
    which : {'blue', 'orange', 'green', 'red', 'yellow', 'pink', 'bluedark'}
        The name of the color to get.
    alpha : float, optional
        The alpha channel value to set for the color. Default is 1.0.
    hue_factor : float, optional
        The amount to shift the hue of the color. Default is 0.0.
    sat_factor : float, optional
        The amount to scale the saturation of the color. Default is 1.0.
    val_factor : float, optional
        The amount to scale the value of the color. Default is 1.0.

    Returns
    -------
    color : tuple[float, float, float, float]
        The RGBA color as a tuple of floats.
    """
    import matplotlib as mpl

    h = _COLORS_DEFAULT[which]
    rgb = mpl.colors.to_rgb(h)
    h, s, v = mpl.colors.rgb_to_hsv(rgb)
    h = (h + hue_factor) % 1.0
    s = min(max(0.0, s * sat_factor), 1.0)
    v = min(max(0.0, v * val_factor), 1.0)
    r, g, b = mpl.colors.hsv_to_rgb((h, s, v))
    if alpha is not None:
        return (r, g, b, alpha)
    return r, g, b


get_wong_color = get_color


_COLORS_SORTED = [
    _COLORS_DEFAULT["bluedark"],
    _COLORS_DEFAULT["blue"],
    _COLORS_DEFAULT["green"],
    _COLORS_DEFAULT["yellow"],
    _COLORS_DEFAULT["orange"],
    _COLORS_DEFAULT["red"],
    _COLORS_DEFAULT["pink"],
]


def mod_sat(c, mod=None, alpha=None):
    """Modify the luminosity of color ``c``, optionally set the ``alpha``
    channel, and return the final color as a RGBA tuple."""
    import matplotlib as mpl

    r, g, b, a = mpl.colors.to_rgba(c)
    if alpha is None:
        alpha = a

    if mod is None:
        return r, g, b, alpha

    h, s, v = mpl.colors.rgb_to_hsv((r, g, b))
    return (*mpl.colors.hsv_to_rgb((h, mod * s, v)), alpha)


def auto_colors(nc, alpha=None, default_sequence=False):
    """Generate a nice sequence of ``nc`` colors. By default this uses an
    interpolation between the colorblind friendly colors of Okabe & Ito in hue
    sorted order, with luminosity moderated by a sine function to increase
    local distinguishability.

    Parameters
    ----------
    nc : int
        The number of colors to generate.
    alpha : float, optional
        The alpha channel value to set for all colors. Default is 1.0.
    default_sequence : bool, optional
        If ``True``, take from the default sequence of 7 colors, un-sorted and
        un-modulated.

    Returns
    -------
    colors : list[tuple[float, float, float, float]]
    """
    import math

    import numpy as np
    from matplotlib.colors import LinearSegmentedColormap

    if default_sequence:
        if nc > 7:
            raise ValueError(
                "Can only generate 7 colors with default sequence"
            )
        return [
            mod_sat(c, alpha=alpha)
            for c in tuple(_COLORS_DEFAULT.values())[:nc]
        ]

    cmap = LinearSegmentedColormap.from_list("colorblind", _COLORS_SORTED)

    xs = list(map(cmap, np.linspace(0, 1.0, nc)))

    # modulate color saturation with sine to generate local distinguishability
    # ... but only turn on gradually for increasing number of nodes
    sat_mod_period = min(4, nc / 7)
    sat_mod_factor = max(0.0, 2 / 3 * math.tanh((nc - 7) / 4))

    if alpha is None:
        alpha = 1.0

    return [
        mod_sat(
            c,
            1 - sat_mod_factor * math.sin(math.pi * i / sat_mod_period) ** 2,
            alpha,
        )
        for i, c in enumerate(xs)
    ]


def darken_color(color, factor=2 / 3):
    """Take ``color`` and darken it by ``factor``."""
    rgba = mpl.colors.to_rgba(color)
    return tuple(factor * c for c in rgba[:3]) + rgba[3:]


def average_color(colors):
    """Take a sequence of colors and return the RMS average in RGB space."""
    from matplotlib.colors import to_rgba

    # first map to rgba
    colors = [to_rgba(c) for c in colors]

    r, g, b, a = zip(*colors)

    # then RMS average each channel
    rm = (sum(ri**2 for ri in r) / len(r)) ** 0.5
    gm = (sum(gi**2 for gi in g) / len(g)) ** 0.5
    bm = (sum(bi**2 for bi in b) / len(b)) ** 0.5
    am = sum(a) / len(a)

    return (rm, gm, bm, am)


def jitter_color(color, factor=0.05):
    """Take ``color`` and add a random offset to each of its components."""
    import random

    rgba = mpl.colors.to_rgba(color)
    hsv = mpl.colors.rgb_to_hsv(rgba[:3])
    hsv = (
        hsv[0],
        min(max(0, hsv[1] + random.uniform(-factor / 2, factor / 2)), 1),
        min(max(0, hsv[2] + random.uniform(-factor / 2, factor / 2)), 1),
    )
    rgb = mpl.colors.hsv_to_rgb(hsv)
    return tuple(rgb) + rgba[3:]


COLORING_SEED = 8  # 8, 10


def set_coloring_seed(seed):
    """Set the seed for the random color generator.

    Parameters
    ----------
    seed : int
        The seed to use.
    """
    global COLORING_SEED
    COLORING_SEED = seed


def hash_to_nvalues(s, nval, seed=None):
    """Hash the string ``s`` to ``nval`` different floats in the range [0, 1]."""
    import hashlib

    if seed is None:
        seed = COLORING_SEED

    m = hashlib.sha256()
    m.update(f"{seed}".encode())
    m.update(s.encode())
    hsh = m.hexdigest()

    b = len(hsh) // nval
    if b == 0:
        raise ValueError(
            f"Can't extract {nval} values from hash of length {len(hsh)}"
        )
    return tuple(
        int(hsh[i * b : (i + 1) * b], 16) / 16**b for i in range(nval)
    )


def hash_to_color(
    s,
    hmin=0.0,
    hmax=1.0,
    smin=0.3,
    smax=0.8,
    vmin=0.8,
    vmax=0.9,
):
    """Generate a random color for a string  ``s``.

    Parameters
    ----------
    s : str
        The string to generate a color for.
    hmin : float, optional
        The minimum hue value.
    hmax : float, optional
        The maximum hue value.
    smin : float, optional
        The minimum saturation value.
    smax : float, optional
        The maximum saturation value.
    vmin : float, optional
        The minimum value value.
    vmax : float, optional
        The maximum value value.

    Returns
    -------
    color : tuple
        A tuple of floats in the range [0, 1] representing the RGB color.
    """
    from matplotlib.colors import hsv_to_rgb, to_hex

    h, s, v = hash_to_nvalues(s, 3)
    h = hmin + h * (hmax - hmin)
    s = smin + s * (smax - smin)
    v = vmin + v * (vmax - vmin)

    rgb = hsv_to_rgb((h, s, v))
    return to_hex(rgb)


def mean(xs):
    """Get the mean of a list of numbers."""
    s = 0
    i = 0
    for x in xs:
        s += x
        i += 1
    return s / i


def distance(pa, pb):
    """Get the distance between two points, in arbtirary dimensions."""
    d = 0.0
    for a, b in zip(pa, pb):
        d += (a - b) ** 2
    return d**0.5


def get_angle(pa, pb):
    """Get the angle between the line from p1 to p2 and the x-axis."""
    (xa, ya), (xb, yb) = pa, pb
    return atan2(yb - ya, xb - xa)


def get_rotator_and_inverse(pa, pb):
    """Get a rotation matrix that rotates points by theta radians about
    the origin and then translates them by offset.
    """
    theta = get_angle(pa, pb)
    ct = cos(theta)
    st = sin(theta)
    cmt = ct
    smt = -st
    dx, dy = pa

    def forward(x, y):
        """Rotate and translate a point."""
        x, y = x - dx, y - dy
        x, y = (x * cmt - y * smt, x * smt + y * cmt)
        return x, y

    def inverse(x, y):
        """Rotate and translate a point."""
        x, y = x * ct - y * st, x * st + y * ct
        return x + dx, y + dy

    return forward, inverse


def get_rotator_and_inverse_3d(pa, pb):
    """Get forward and inverse functions that translate ``pa`` to the
    origin and rotate so that ``pb`` lies along the positive x-axis.
    """
    xa, ya, za = pa
    xb, yb, zb = pb
    vx, vy, vz = xb - xa, yb - ya, zb - za
    r = (vx * vx + vy * vy + vz * vz) ** 0.5
    ux, uy, uz = vx / r, vy / r, vz / r

    # rotation axis k = u × e_x = (0, uz, -uy); s = |k|, c = u · e_x
    ky, kz = uz, -uy
    s = (ky * ky + kz * kz) ** 0.5
    c = ux

    if s < 1e-12:
        if ux > 0:

            def forward(x, y, z):
                return x - xa, y - ya, z - za

            def inverse(x, y, z):
                return x + xa, y + ya, z + za
        else:
            # 180° about the y-axis
            def forward(x, y, z):
                return -(x - xa), y - ya, -(z - za)

            def inverse(x, y, z):
                return -x + xa, y + ya, -z + za

        return forward, inverse

    ky, kz = ky / s, kz / s
    C = 1 - c

    # Rodrigues matrix (kx = 0)
    r11 = c
    r12 = -kz * s
    r13 = ky * s
    r21 = kz * s
    r22 = c + ky * ky * C
    r23 = ky * kz * C
    r31 = -ky * s
    r32 = ky * kz * C
    r33 = c + kz * kz * C

    def forward(x, y, z):
        """Translate then rotate a point."""
        x, y, z = x - xa, y - ya, z - za
        return (
            r11 * x + r12 * y + r13 * z,
            r21 * x + r22 * y + r23 * z,
            r31 * x + r32 * y + r33 * z,
        )

    def inverse(x, y, z):
        """Inverse rotate then translate a point."""
        return (
            r11 * x + r21 * y + r31 * z + xa,
            r12 * x + r22 * y + r32 * z + ya,
            r13 * x + r23 * y + r33 * z + za,
        )

    return forward, inverse


def shorten_line(pa, pb, amount):
    if len(pa) == 3:
        forward, inverse = get_rotator_and_inverse_3d(pa, pb)
        zero_tail = (0.0, 0.0)
    else:
        forward, inverse = get_rotator_and_inverse(pa, pb)
        zero_tail = (0.0,)
    R = forward(*pb)[0]
    try:
        start, end = amount
    except TypeError:
        start = end = amount
    ra = (start, *zero_tail)
    rb = (R - end, *zero_tail)
    return inverse(*ra), inverse(*rb)


def get_control_points(pa, pb, pc, spacing=1 / 3):
    """Get two points that can be used to construct a bezier curve that
    passes smoothly through the angle `pa`, `pb`, `pc`.
    """
    # rotate onto x-axis (ra always (0, 0))
    forward, inverse = get_rotator_and_inverse(pa, pb)
    _, rb, rc = [forward(*p) for p in [pa, pb, pc]]

    # flip so third point is always above axis
    flip_y = rc[1] < 0
    if flip_y:
        rc = rc[0], -rc[1]

    phi = get_angle(rb, rc) / 2

    # lengths of the two lines
    lab = rb[0]
    lbc = distance(rb, rc)

    # lengths of perpendicular offsets
    oab = lab * cos(phi)
    obc = lbc * cos(phi)

    dx_ab = spacing * oab * cos(phi)
    dy_ab = spacing * oab * sin(phi)

    dx_bc = spacing * obc * cos(phi)
    dy_bc = spacing * obc * sin(phi)

    # get control points in this reference frame
    rc_ab = rb[0] - dx_ab, rb[1] - dy_ab
    rc_bc = rb[0] + dx_bc, rb[1] + dy_bc

    # unflip and un rotate
    if flip_y:
        rc_ab = rc_ab[0], -rc_ab[1]
        rc_bc = rc_bc[0], -rc_bc[1]

    c_ab, c_bc = inverse(*rc_ab), inverse(*rc_bc)

    return c_ab, c_bc


def gen_points_around(coo, radius=1, resolution=12):
    """Generate points around a circle."""
    x, y = coo
    dphi = 2 * pi / resolution
    phis = (i * dphi for i in range(resolution))
    for phi in phis:
        xa = x + radius * cos(phi)
        ya = y + radius * sin(phi)
        yield xa, ya
