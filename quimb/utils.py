"""Misc utility functions."""

import collections
import functools
import itertools
import math
import os
import re
import time
import uuid
from importlib.util import find_spec

try:
    import cytoolz

    last = cytoolz.last
    concat = cytoolz.concat
    frequencies = cytoolz.frequencies
    partition_all = cytoolz.partition_all
    merge_with = cytoolz.merge_with
    valmap = cytoolz.valmap
    partitionby = cytoolz.partitionby
    concatv = cytoolz.concatv
    partition = cytoolz.partition
    partition_all = cytoolz.partition_all
    compose = cytoolz.compose
    identity = cytoolz.identity
    isiterable = cytoolz.isiterable
    unique = cytoolz.unique
    keymap = cytoolz.keymap
except ImportError:
    import toolz

    last = toolz.last
    concat = toolz.concat
    frequencies = toolz.frequencies
    partition_all = toolz.partition_all
    merge_with = toolz.merge_with
    valmap = toolz.valmap
    partition = toolz.partition
    partitionby = toolz.partitionby
    concatv = toolz.concatv
    partition_all = toolz.partition_all
    compose = toolz.compose
    identity = toolz.identity
    isiterable = toolz.isiterable
    unique = toolz.unique
    keymap = toolz.keymap


_CHECK_OPT_MSG = "Option `{}` should be one of {}, but got '{}'."


def check_opt(name, value, valid):
    """Check whether ``value`` takes one of ``valid`` options, and raise an
    informative error if not.
    """
    if value not in valid:
        raise ValueError(_CHECK_OPT_MSG.format(name, valid, value))


def parse_info_extras(info=None, default=()) -> dict:
    """For functions that take an optional ``info`` dict, this function
    populates which quantities to compute based on the keys of ``info``.
    If ``info is None``, nothing is inserted, if ``info == {}``, all default
    keys are inserted, but if ``info`` is a dict with some keys, only those
    keys will remain, assuming they specify a manual subset.
    """
    if info is None:
        # compute nothing
        return {}
    elif info == {}:
        # compute all default keys
        for k in default:
            info[k] = None
        return info
    else:
        # assume manually specified keys
        return info


def find_library(x):
    """Check if library is installed.

    Parameters
    ----------
    x : str
        Name of library

    Returns
    -------
    bool
        If library is available.
    """
    return find_spec(x) is not None


def raise_cant_find_library_function(x, extra_msg=None):
    """Return function to flag up a missing necessary library.

    This is simplify the task of flagging optional dependencies only at the
    point at which they are needed, and not earlier.

    Parameters
    ----------
    x : str
        Name of library
    extra_msg : str, optional
        Make the function print this message as well, for additional
        information.

    Returns
    -------
    callable
        A mock function that when called, raises an import error specifying
        the required library.
    """

    def function_that_will_raise(*_, **__):
        error_msg = f"The library {x} is not installed. "
        if extra_msg is not None:
            error_msg += extra_msg
        raise ImportError(error_msg)

    return function_that_will_raise


FOUND_TQDM = find_library("tqdm")
if FOUND_TQDM:
    from tqdm import tqdm

    class continuous_progbar(tqdm):
        """A continuous version of tqdm, so that it can be updated with a float
        within some pre-given range, rather than a number of steps.

        Parameters
        ----------
        args : (stop) or (start, stop)
            Stopping point (and starting point if ``len(args) == 2``) of window
            within which to evaluate progress.
        total : int
            The number of steps to represent the continuous progress with.
        kwargs
            Supplied to ``tqdm.tqdm``
        """

        def __init__(self, *args, total=100, **kwargs):
            kwargs.setdefault("ascii", True)
            super().__init__(total=total, unit="%", **kwargs)

            if len(args) == 2:
                self.start, self.stop = args
            else:
                self.start, self.stop = 0, args[0]

            self.range = self.stop - self.start
            self.step = 1

        def cupdate(self, x):
            """'Continuous' update of progress bar.

            Parameters
            ----------
            x : float
                Current position within the range ``[self.start, self.stop]``.
            """
            num_update = int(
                (self.total + 1) * (x - self.start) / self.range - self.step
            )
            if num_update > 0:
                self.update(num_update)
                self.step += num_update

    def progbar(*args, **kwargs):
        kwargs.setdefault("ascii", True)
        return tqdm(*args, **kwargs)

else:  # pragma: no cover
    extra_msg = "This is needed to show progress bars."
    progbar = raise_cant_find_library_function("tqdm", extra_msg)
    continuous_progbar = raise_cant_find_library_function("tqdm", extra_msg)


def deprecated(fn, old_name, new_name):
    """Mark a function as deprecated, and indicate the new name."""

    @functools.wraps(fn)
    def new_fn(*args, **kwargs):
        import warnings

        warnings.warn(
            f"The {old_name} function is deprecated in favor of {new_name}",
            Warning,
        )
        return fn(*args, **kwargs)

    return new_fn


def int2tup(x):
    return (
        x if isinstance(x, tuple) else (x,) if isinstance(x, int) else tuple(x)
    )


def ensure_dict(x):
    """Make sure ``x`` is a ``dict``, creating an empty one if ``x is None``."""
    if x is None:
        return {}
    return dict(x)


def pairwise(iterable):
    """Iterate over each pair of neighbours in ``iterable``."""
    a, b = itertools.tee(iterable)
    next(b, None)
    return zip(a, b)


def print_multi_line(*lines, max_width=None):
    """Print multiple lines, with a maximum width."""
    if max_width is None:
        import shutil

        max_width, _ = shutil.get_terminal_size()

    max_line_lenth = max(len(ln) for ln in lines)

    if max_line_lenth <= max_width:
        for ln in lines:
            print(ln)

    else:  # pragma: no cover
        max_width -= 10  # for ellipses and pad
        n_lines = len(lines)
        n_blocks = (max_line_lenth - 1) // max_width + 1

        for i in range(n_blocks):
            if i == 0:
                for j, l in enumerate(lines):
                    print(
                        "..." if j == n_lines // 2 else "   ",
                        l[i * max_width : (i + 1) * max_width],
                        "..." if j == n_lines // 2 else "   ",
                    )
                print(("{:^" + str(max_width) + "}").format("..."))
            elif i == n_blocks - 1:
                for ln in lines:
                    print("   ", ln[i * max_width : (i + 1) * max_width])
            else:
                for j, ln in enumerate(lines):
                    print(
                        "..." if j == n_lines // 2 else "   ",
                        ln[i * max_width : (i + 1) * max_width],
                        "..." if j == n_lines // 2 else "   ",
                    )
                print(("{:^" + str(max_width) + "}").format("..."))


def format_number_with_error(x, err):
    """Given ``x`` with error ``err``, format a string showing the relevant
    digits of ``x`` with two significant digits of the error bracketed, and
    overall exponent if necessary.

    Parameters
    ----------
    x : float
        The value to print.
    err : float
        The error on ``x``.

    Returns
    -------
    str

    Examples
    --------

        >>> print_number_with_uncertainty(0.1542412, 0.0626653)
        '0.154(63)'

        >>> print_number_with_uncertainty(-128124123097, 6424)
        '-1.281241231(64)e+11'

    """
    # compute an overall scaling for both values
    x_exponent = max(
        int(f"{x:e}".split("e")[1]),
        int(f"{err:e}".split("e")[1]) + 1,
    )
    # for readability try and show values close to 1 with no exponent
    hide_exponent = (
        # nicer showing 0.xxx(yy) than x.xx(yy)e-1
        (x_exponent in (0, -1))
        or
        # also nicer showing xx.xx(yy) than x.xxx(yy)e+1
        ((x_exponent == +1) and (err < abs(x / 10)))
    )
    if hide_exponent:
        suffix = ""
    else:
        x = x / 10**x_exponent
        err = err / 10**x_exponent
        suffix = f"e{x_exponent:+03d}"

    # work out how many digits to print
    # format the main number and bracketed error
    mantissa, exponent = f"{err:.1e}".split("e")
    mantissa, exponent = mantissa.replace(".", ""), int(exponent)
    return f"{x:.{abs(exponent) + 1}f}({mantissa}){suffix}"


def save_to_disk(obj, fname, *, atomic=False, **dump_opts):
    """Save an object to disk using joblib.dump.

    Parameters
    ----------
    obj : object
        The object to save.
    fname : str or path-like
        The file to save to. Compression is inferred from the extension as
        usual for joblib.
    atomic : bool, optional
        If True, write to a temporary file in the same directory first, then
        rename it to ``fname``. This means ``fname`` is never left partly
        written, for example if the process is killed during the dump.
    dump_opts
        Supplied to ``joblib.dump``.

    Returns
    -------
    list[str]
        The names of the files written.
    """
    import joblib

    if not atomic:
        return joblib.dump(obj, fname, **dump_opts)

    fname = os.fspath(fname)
    dirname, basename = os.path.split(fname)
    # keep basename at the end so joblib infers the same compression
    tmpname = os.path.join(dirname, f".tmp-{uuid.uuid4().hex}-{basename}")
    try:
        joblib.dump(obj, tmpname, **dump_opts)
        os.replace(tmpname, fname)
    except BaseException:
        if os.path.exists(tmpname):
            os.remove(tmpname)
        raise

    return [fname]


def load_from_disk(fname, **load_opts):
    """Load an object form disk using joblib.load."""
    import joblib

    return joblib.load(fname, **load_opts)


class Verbosify:  # pragma: no cover
    """Decorator for making functions print their inputs. Simply for
    illustrating a MPI example in the docs.
    """

    def __init__(self, fn, highlight=None, mpi=False):
        self.fn = fn
        self.highlight = highlight
        self.mpi = mpi

    def __call__(self, *args, **kwargs):
        if self.mpi:
            from mpi4py import MPI

            pre_msg = f"{MPI.COMM_WORLD.Get_rank()}: "
        else:
            pre_msg = ""

        if self.highlight is None:
            print(f"{pre_msg} args {args}, kwargs {kwargs}")
        else:
            print(f"{pre_msg}{self.highlight}={kwargs[self.highlight]}")
        return self.fn(*args, **kwargs)


class oset:
    """An ordered set which stores elements as the keys of dict (ordered as of
    python 3.6). 'A few times' slower than using a set directly for small
    sizes, but makes everything deterministic.
    """

    __slots__ = ("_d",)

    def __init__(self, it=()):
        self._d = dict.fromkeys(it) if it else {}

    @classmethod
    def _from_dict(cls, d):
        obj = object.__new__(oset)
        obj._d = d
        return obj

    @classmethod
    def from_dict(cls, d):
        """Public method makes sure to copy incoming dictionary."""
        obj = object.__new__(oset)
        obj._d = d.copy()
        return obj

    def copy(self):
        obj = object.__new__(oset)
        obj._d = self._d.copy()
        return obj

    def __deepcopy__(self, memo):
        # always use hashable entries so just take normal copy
        new = self.copy()
        memo[id(self)] = new
        return new

    def add(self, k):
        self._d[k] = None

    def discard(self, k):
        self._d.pop(k, None)

    def remove(self, k):
        del self._d[k]

    def clear(self):
        self._d.clear()

    def update(self, *others):
        for o in others:
            try:
                # oset
                self._d.update(o._d)
            except AttributeError:
                # iterable
                for k in o:
                    self._d[k] = None

    def union(self, *others):
        u = self.copy()
        u.update(*others)
        return u

    def intersection_update(self, *others):
        if len(others) > 1:
            si = set.intersection(*(set(o._d) for o in others))
        else:
            si = others[0]._d
        self._d = {k: None for k in self._d if k in si}

    def intersection(self, *others):
        n_others = len(others)
        if n_others == 0:
            return self.copy()
        elif n_others == 1:
            si = others[0]._d
        else:
            si = set.intersection(*(set(o._d) for o in others))
        return oset._from_dict({k: None for k in self._d if k in si})

    def difference_update(self, *others):
        if len(others) > 1:
            su = set.union(*(set(o._d) for o in others))
        else:
            su = others[0]._d
        self._d = {k: None for k in self._d if k not in su}

    def difference(self, *others):
        if len(others) > 1:
            su = set.union(*(set(o._d) for o in others))
        else:
            su = others[0]._d
        return oset._from_dict({k: None for k in self._d if k not in su})

    def popleft(self):
        k = next(iter(self._d))
        del self._d[k]
        return k

    def popright(self):
        return self._d.popitem()[0]

    pop = popright

    def __eq__(self, other):
        if isinstance(other, oset):
            return self._d == other._d
        return False

    def __or__(self, other):
        return self.union(other)

    def __ior__(self, other):
        self.update(other)
        return self

    def __and__(self, other):
        return self.intersection(other)

    def __iand__(self, other):
        self.intersection_update(other)
        return self

    def __sub__(self, other):
        return self.difference(other)

    def __isub__(self, other):
        self.difference_update(other)
        return self

    def __len__(self):
        return self._d.__len__()

    def __iter__(self):
        return self._d.__iter__()

    def __contains__(self, x):
        return self._d.__contains__(x)

    def __repr__(self):
        return f"oset({list(self._d)})"


class LRU(collections.OrderedDict):
    """Least recently used dict, which evicts old items. Taken from python
    collections OrderedDict docs.
    """

    def __init__(self, maxsize, *args, **kwds):
        self.maxsize = maxsize
        super().__init__(*args, **kwds)

    def __getitem__(self, key):
        value = super().__getitem__(key)
        self.move_to_end(key)
        return value

    def __setitem__(self, key, value):
        if key in self:
            self.move_to_end(key)
        super().__setitem__(key, value)
        if len(self) > self.maxsize:
            oldest = next(iter(self))
            del self[oldest]


class RollingDiffMean:
    """Tracker for the absolute rolling mean of diffs between values, to
    assess effective convergence.
    """

    def __init__(self, size=16):
        self.size = size
        self.diffs = []
        self.last_y = None
        self.dxsum = 0.0

    def update(self, y):
        y = float(y)

        if not math.isfinite(y):
            # just ignore non-finite values
            return

        if self.last_y is not None:
            dy = y - self.last_y
            self.diffs.append(dy)
            self.dxsum += dy / self.size
        if len(self.diffs) > self.size:
            dy = self.diffs.pop(0)
            self.dxsum -= dy / self.size
        self.last_y = y

    def absmeandiff(self):
        if len(self.diffs) < self.size:
            return float("inf")
        return abs(self.dxsum)


class ExponentialGeometricRollingDiffMean:
    """Track the absolute rolling mean of diffs between values, weighted in a
    exponentially decaying geometric fashion.
    """

    def __init__(self, factor=1 / 3, initial=1.0):
        self.y_prev = None
        self.x_prev = None
        self.dy = None
        self.value = initial
        self.factor = factor

    def update(self, y, x=None):
        if self.y_prev is not None:
            # get the absolute change
            self.dy = abs(y - self.y_prev)
            # get the step size
            if (x is not None) and (self.x_prev is not None):
                self.dy /= abs(x - self.x_prev)
            # compute
            self.value = self.value ** (1 - self.factor) * self.dy**self.factor

        self.y_prev = y
        self.x_prev = x


_TIME_UNITS = {
    "s": 1.0,
    "sec": 1.0,
    "secs": 1.0,
    "second": 1.0,
    "seconds": 1.0,
    "m": 60.0,
    "min": 60.0,
    "mins": 60.0,
    "minute": 60.0,
    "minutes": 60.0,
    "h": 3600.0,
    "hr": 3600.0,
    "hrs": 3600.0,
    "hour": 3600.0,
    "hours": 3600.0,
    "d": 86400.0,
    "day": 86400.0,
    "days": 86400.0,
}

_TIME_SPEC_RE = re.compile(r"([0-9]*\.?[0-9]+)\s*([a-z]*)")


def parse_time_spec(spec):
    """Parse a duration into a number of seconds.

    Parameters
    ----------
    spec : str, int or float
        Either a number of seconds, or a string such as ``"30s"``,
        ``"10mins"``, ``"1.5 hours"`` or ``"1h30m"``. The recognized units are
        seconds, minutes, hours and days, with common abbreviations. A bare
        number is taken as seconds.

    Returns
    -------
    float
        The duration in seconds.

    Examples
    --------

        >>> parse_time_spec("10mins")
        600.0

        >>> parse_time_spec("1h30m")
        5400.0

    """
    if not isinstance(spec, str):
        return float(spec)

    total = None
    for value, unit in _TIME_SPEC_RE.findall(spec.strip().lower()):
        if unit and (unit not in _TIME_UNITS):
            raise ValueError(f"Unknown time unit '{unit}' in '{spec}'.")
        total = (total or 0.0) + float(value) * _TIME_UNITS.get(unit, 1.0)

    if total is None:
        raise ValueError(f"Could not parse '{spec}' as a duration.")

    return total


class Every:
    """Tracker for whether a periodic action is due, measured either in counts
    or in wall clock time.

    Parameters
    ----------
    spec : None, int or str
        ``None`` or ``0`` to never be due, an integer to be due every ``spec``
        counts, or a duration such as ``"10mins"`` to be due at most that
        often, see :func:`parse_time_spec`. The first check of a duration
        starts the clock rather than reporting due.

    Examples
    --------

        >>> every = Every("10mins")
        >>> every.due()
        False

    """

    def __init__(self, spec):
        self.spec = spec

        if isinstance(spec, str):
            self.every = None
            self.interval = parse_time_spec(spec)
            if self.interval <= 0.0:
                raise ValueError(f"'{spec}' is not a positive duration.")
        elif spec:
            self.every = int(spec)
            self.interval = None
        else:
            self.every = None
            self.interval = None

        self.last = None

    def __bool__(self):
        """Whether the action ever happens at all."""
        return (self.every is not None) or (self.interval is not None)

    def due(self, count=None):
        """Whether the action is due now, restarting the clock if so.

        Parameters
        ----------
        count : int, optional
            The current count, required for a count based tracker.
        """
        if self.every is not None:
            return count % self.every == 0

        if self.interval is None:
            return False

        now = time.time()

        if self.last is None:
            # first check just starts the clock
            self.last = now
            return False

        if now - self.last < self.interval:
            return False

        self.last = now
        return True

    def reset(self):
        """Restart the clock of a time based tracker."""
        self.last = None

    def __repr__(self):
        return f"<Every({self.spec!r})>"


def gen_bipartitions(it):
    """Generate all unique bipartitions of ``it``. Unique meaning
    ``(1, 2), (3, 4)`` is considered the same as ``(3, 4), (1, 2)``.
    """
    n = len(it)
    if n:
        for i in range(1, 2 ** (n - 1)):
            bitstring_repr = f"{i:0>{n}b}"
            l, r = [], []
            for b, x in zip(bitstring_repr, it):
                (l if b == "0" else r).append(x)
            yield l, r


def gen_bipartitions_balanced_first(it):
    """Generate all unique bipartitions of ``it``, yield most balanced ones
    first. Unique up to swapping the two sites.

    Parameters
    ----------
    it : iterable
        The items to bipartition.

    Yields
    ------
    (left, right) : tuple
        A bipartition of the items, with the most balanced ones first.
    """
    first, *rem = it
    m = len(rem)

    # sizes: we'll add k elements to `first`, sorted by imbalance
    sizes = sorted(range(m), key=lambda k: abs((k + 1) - (m - k)))

    for k in sizes:
        for ladd in itertools.combinations(rem, k):
            left = (first, *ladd)
            right = tuple(x for x in rem if x not in left)
            yield left, right


TREE_MAP_REGISTRY = {}
TREE_APPLY_REGISTRY = {}
TREE_ITER_REGISTRY = {}


def tree_register_container(cls, mapper, iterator, applier):
    """Register a new container type for use with ``tree_map`` and
    ``tree_apply``.

    Parameters
    ----------
    cls : type
        The container type to register.
    mapper : callable
        A function that takes ``f``, ``tree`` and ``is_leaf`` and returns a new
        tree of type ``cls`` with ``f`` applied to all leaves.
    applier : callable
        A function that takes ``f``, ``tree`` and ``is_leaf`` and applies ``f``
        to all leaves in ``tree``.
    """
    TREE_MAP_REGISTRY[cls] = mapper
    TREE_ITER_REGISTRY[cls] = iterator
    TREE_APPLY_REGISTRY[cls] = applier


IS_CONTAINER_CACHE = {}


def is_not_container(x):
    """The default function to determine if an object is a leaf. This simply
    checks if the object is an instance of any of the registered container
    types.
    """
    try:
        return IS_CONTAINER_CACHE[x.__class__]
    except KeyError:
        isleaf = not any(isinstance(x, cls) for cls in TREE_MAP_REGISTRY)
        IS_CONTAINER_CACHE[x.__class__] = isleaf
        return isleaf


def _tmap_identity(f, tree, is_leaf):
    return tree


TREE_MAPPER_CACHE = {}


def tree_map(f, tree, is_leaf=is_not_container):
    """Map ``f`` over all leaves in ``tree``, returning a new pytree.

    Parameters
    ----------
    f : callable
        A function to apply to all leaves in ``tree``.
    tree : pytree
        A nested sequence of tuples, lists, dicts and other objects.
    is_leaf : callable
        A function to determine if an object is a leaf, ``f`` is only applied
        to objects for which ``is_leaf(x)`` returns ``True``.

    Returns
    -------
    pytree
    """
    if is_leaf(tree):
        return f(tree)

    try:
        return TREE_MAPPER_CACHE[tree.__class__](f, tree, is_leaf)
    except KeyError:
        # reverse so later registered classes take precedence
        for cls, mapper in reversed(TREE_MAP_REGISTRY.items()):
            if isinstance(tree, cls):
                break
        else:
            # neither leaf nor container -> simply return it
            mapper = _tmap_identity
        TREE_MAPPER_CACHE[tree.__class__] = mapper
        return mapper(f, tree, is_leaf)


def empty(tree, is_leaf):
    return iter(())


TREE_ITER_CACHE = {}


def tree_iter(tree, is_leaf=is_not_container):
    """Iterate over all leaves in ``tree``.

    Parameters
    ----------
    f : callable
        A function to apply to all leaves in ``tree``.
    tree : pytree
        A nested sequence of tuples, lists, dicts and other objects.
    is_leaf : callable
        A function to determine if an object is a leaf, ``f`` is only applied
        to objects for which ``is_leaf(x)`` returns ``True``.
    """
    if is_leaf(tree):
        yield tree
        return

    try:
        yield from TREE_ITER_CACHE[tree.__class__](tree, is_leaf)
    except KeyError:
        # reverse so later registered classes take precedence
        for cls, iterator in reversed(TREE_ITER_REGISTRY.items()):
            if isinstance(tree, cls):
                break
        else:
            # neither leaf nor container -> simply ignore it
            iterator = empty
        TREE_ITER_CACHE[tree.__class__] = iterator
        yield from iterator(tree, is_leaf)


def nothing(f, tree, is_leaf):
    pass


TREE_APPLIER_CACHE = {}


def tree_apply(f, tree, is_leaf=is_not_container):
    """Apply ``f`` to all leaves in ``tree``, no new pytree is built.

    Parameters
    ----------
    f : callable
        A function to apply to all leaves in ``tree``.
    tree : pytree
        A nested sequence of tuples, lists, dicts and other objects.
    is_leaf : callable
        A function to determine if an object is a leaf, ``f`` is only applied
        to objects for which ``is_leaf(x)`` returns ``True``.
    """
    if is_leaf(tree):
        f(tree)
        return

    try:
        TREE_APPLIER_CACHE[tree.__class__](f, tree, is_leaf)
    except KeyError:
        # reverse so later registered classes take precedence
        for cls, applier in reversed(TREE_APPLY_REGISTRY.items()):
            if isinstance(tree, cls):
                break
        else:
            # neither leaf nor container -> simply ignore it
            applier = nothing
        TREE_APPLIER_CACHE[tree.__class__] = applier
        applier(f, tree, is_leaf)


class Leaf:
    __slots__ = ()

    def __repr__(self):
        return "Leaf"


Leaf = Leaf()


def is_leaf_object(x):
    return x is Leaf


def tree_flatten(tree, get_ref=False, is_leaf=is_not_container):
    """Flatten ``tree`` into a list of leaves.

    Parameters
    ----------
    tree : pytree
        A nested sequence of tuples, lists, dicts and other objects.
    is_leaf : callable
        A function to determine if an object is a leaf, only objects for which
        ``is_leaf(x)`` returns ``True`` are returned in the flattened list.

    Returns
    -------
    objs : list
        The flattened list of leaf objects.
    (ref_tree) : pytree
        If ``get_ref`` is ``True``, a reference tree, with leaves of type
        ``Leaf``, is returned which can be used to reconstruct the original
        tree.
    """
    objs = []
    if get_ref:
        # return a new tree with Leaf leaves, as well as the flattened list

        def f(x):
            objs.append(x)
            return Leaf

        ref_tree = tree_map(f, tree, is_leaf)
        return objs, ref_tree
    else:
        tree_apply(objs.append, tree, is_leaf)
        return objs


def tree_unflatten(objs, tree, is_leaf=is_leaf_object):
    """Unflatten ``objs`` into a pytree of the same structure as ``tree``.

    Parameters
    ----------
    objs : sequence
        A sequence of objects to be unflattened into a pytree.
    tree : pytree
        A nested sequence of tuples, lists, dicts and other objects, the objs
        will be inserted into a new pytree of the same structure.
    is_leaf : callable
        A function to determine if an object is a leaf, only objects for which
        ``is_leaf(x)`` returns ``True`` will have the next item from ``objs``
        inserted. By default checks for the ``Leaf`` object inserted by
        ``tree_flatten(..., get_ref=True)``.

    Returns
    -------
    pytree
    """
    objs = iter(objs)
    return tree_map(lambda _: next(objs), tree, is_leaf)


def tree_map_tuple(f, tree, is_leaf):
    return tuple(tree_map(f, x, is_leaf) for x in tree)


def tree_iter_tuple(tree, is_leaf):
    for x in tree:
        yield from tree_iter(x, is_leaf)


def tree_apply_tuple(f, tree, is_leaf):
    for x in tree:
        tree_apply(f, x, is_leaf)


tree_register_container(
    tuple, tree_map_tuple, tree_iter_tuple, tree_apply_tuple
)


def tree_map_list(f, tree, is_leaf):
    return [tree_map(f, x, is_leaf) for x in tree]


def tree_iter_list(tree, is_leaf):
    for x in tree:
        yield from tree_iter(x, is_leaf)


def tree_apply_list(f, tree, is_leaf):
    for x in tree:
        tree_apply(f, x, is_leaf)


tree_register_container(list, tree_map_list, tree_iter_list, tree_apply_list)


def tree_map_dict(f, tree, is_leaf):
    return {k: tree_map(f, v, is_leaf) for k, v in tree.items()}


def tree_iter_dict(tree, is_leaf):
    for v in tree.values():
        yield from tree_iter(v, is_leaf)


def tree_apply_dict(f, tree, is_leaf):
    for v in tree.values():
        tree_apply(f, v, is_leaf)


tree_register_container(dict, tree_map_dict, tree_iter_dict, tree_apply_dict)


def autocorrect_kwargs(func=None, valid_kwargs=None):
    """A decorator that suggests the right keyword arguments if you get them
    wrong. Useful for functions with many specific options.

    Parameters
    ----------
    func : callable, optional
        The function to decorate.
    valid_kwargs : sequence[str], optional
        The valid keyword arguments for ``func``, if not given these are
        inferred from the function signature.
    """
    if func is None:
        # decorator with options
        return functools.partial(autocorrect_kwargs, valid_kwargs=valid_kwargs)

    if valid_kwargs is None:
        import inspect

        sig = inspect.signature(func)
        params = sig.parameters
        valid_kwargs = set(params.keys())
    else:
        valid_kwargs = set(valid_kwargs)

    @functools.wraps(func)
    def wrapped(*args, **kwargs):
        wrong_opts = {kw for kw in kwargs if kw not in valid_kwargs}
        if wrong_opts:
            import difflib

            right_opts = (
                difflib.get_close_matches(opt, valid_kwargs, n=3)
                for opt in wrong_opts
            )
            msg = "Option(s) {} not valid.\n Did you mean: {}?".format(
                wrong_opts, ", ".join(map(str, right_opts))
            )
            print(msg)
            raise ValueError(msg)

        return func(*args, **kwargs)

    return wrapped


def hash_kwargs_to_int(**kwargs) -> int:
    """Hash a set of keyword arguments to a deterministic integer, which can be
    used for seeding random number generators in tests, for example, allowing a
    varying but reproducible seed.
    """
    import hashlib

    kwargs_str = str(sorted(kwargs.items()))
    kwargs_hash = hashlib.md5(kwargs_str.encode()).hexdigest()
    return int(kwargs_hash, 16) % (2**32 - 1)
