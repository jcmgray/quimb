"""Classes and algorithms related to arbitrary geometry tensor networks."""

import functools
import itertools
import random
import warnings
from collections import defaultdict
from operator import add, mul

from autoray import dag, do

from ...utils import LRU, check_opt, deprecated, ensure_dict
from ...utils import progbar as Progbar
from ..contraction import get_symbol
from ..networking import NetworkPath
from ..tensor_core import (
    Tensor,
    TensorNetwork,
    oset,
    parse_layer_tags,
    rand_uuid,
    tags_to_oset,
    tensor_canonize_bond,
    tensor_gauge_simple_bond,
)


def get_coordinate_formatter(ndims):
    return ",".join("{}" for _ in range(ndims))


def prod(xs):
    """Product of all elements in ``xs``."""
    return functools.reduce(mul, xs)


class LatticeBondMap:
    """Helper for creating consistent lattice bond indices.

    Coordinates should be supplied without manually wrapping periodic
    boundaries. Any coordinate just outside the lattice is interpreted as a
    periodic bond, which keeps length-1 and length-2 periodic bonds distinct
    from ordinary in-lattice nearest-neighbor bonds.

    Call with ``return_seen=True`` to return ``(bond, seen)`` where ``seen``
    indicates whether the same lattice bond had already been requested. Useful
    if you only want to do something to one side of a bond.
    """

    def __init__(self, Lx, Ly, Lz=None):
        self.shape = (Lx, Ly) if Lz is None else (Lx, Ly, Lz)
        self.ndim = len(self.shape)
        self._ix = defaultdict(rand_uuid)

    def wrap(self, *coos):
        wrapped_coos = []
        for coo in coos:
            coo = tuple(coo)

            if len(coo) != self.ndim:
                raise ValueError(
                    "Coordinate must match the dimensionality of the lattice."
                )

            wrapped_coos.append(tuple(x % L for x, L in zip(coo, self.shape)))

        if len(wrapped_coos) == 1:
            return wrapped_coos[0]

        return tuple(wrapped_coos)

    def _key(self, cooa, coob):
        cooa = tuple(cooa)
        coob = tuple(coob)

        if (len(cooa) != self.ndim) or (len(coob) != self.ndim):
            raise ValueError(
                "Coordinates must match the dimensionality of the lattice."
            )

        periodic_axis = None
        cooa_wrapped = []
        for axis, (a, b, L) in enumerate(zip(cooa, coob, self.shape)):
            a_inbounds = 0 <= a < L
            b_inbounds = 0 <= b < L

            if not (a_inbounds and b_inbounds):
                if periodic_axis is not None:
                    raise ValueError(
                        "Only one periodic boundary crossing is supported."
                    )
                periodic_axis = axis

            cooa_wrapped.append(a % L)

        if periodic_axis is None:
            return frozenset((cooa, coob))

        key = list(cooa_wrapped)
        key[periodic_axis] = "PBC"
        return tuple(key)

    def __call__(self, cooa, coob, *, return_seen=False):
        key = self._key(cooa, coob)
        seen = key in self._ix
        bond = self._ix[key]

        if return_seen:
            return bond, seen

        return bond


def tensor_network_align(
    *tns: "TensorNetworkGen",
    ind_ids=None,
    trace=False,
    inplace=False,
):
    r"""Align an arbitrary number of tensor networks in a stack-like geometry::

        a-a-a-a-a-a-a-a-a-a-a-a-a-a-a-a-a-a
        | | | | | | | | | | | | | | | | | | <- ind_ids[0] (defaults to 1st id)
        b-b-b-b-b-b-b-b-b-b-b-b-b-b-b-b-b-b
        | | | | | | | | | | | | | | | | | | <- ind_ids[1]
                       ...
        | | | | | | | | | | | | | | | | | | <- ind_ids[-2]
        y-y-y-y-y-y-y-y-y-y-y-y-y-y-y-y-y-y
        | | | | | | | | | | | | | | | | | | <- ind_ids[-1]
        z-z-z-z-z-z-z-z-z-z-z-z-z-z-z-z-z-z

    Parameters
    ----------
    tns : sequence of TensorNetwork
        The TNs to align, should be structured and either effective 'vectors'
        (have a ``site_ind_id``) or 'operators' (have a ``up_ind_id`` and
        ``lower_ind_id``).
    ind_ids : None, or sequence of str
        String with format specifiers to id each level of sites with. Will be
        automatically generated like ``(tns[0].site_ind_id, "__ind_a{}__",
        "__ind_b{}__", ...)`` if not given.
    inplace : bool
        Whether to modify the input tensor networks inplace.

    Returns
    -------
    tns_aligned : sequence of TensorNetwork
    """
    if not inplace:
        tns = [tn.copy() for tn in tns]

    n = len(tns)
    coordinate_formatter = get_coordinate_formatter(tns[0]._NDIMS)

    if ind_ids is None:
        if hasattr(tns[0], "site_ind_id"):
            ind_ids = [tns[0].site_ind_id]
        else:
            ind_ids = [tns[0].lower_ind_id]
        ind_ids.extend(
            f"__ind_{get_symbol(i)}{coordinate_formatter}__"
            for i in range(n - 2)
        )
    else:
        ind_ids = tuple(ind_ids)

    for i, tn in enumerate(tns):
        if hasattr(tn, "site_ind_id"):
            if i == 0:
                tn.site_ind_id = ind_ids[i]
            elif i == n - 1:
                tn.site_ind_id = ind_ids[i - 1]
            else:
                raise ValueError(
                    "An TN 'vector' can only be aligned as the "
                    "first or last TN in a sequence."
                )

        elif hasattr(tn, "upper_ind_id") and hasattr(tn, "lower_ind_id"):
            if i != 0:
                tn.upper_ind_id = ind_ids[i - 1]
            if i != n - 1:
                tn.lower_ind_id = ind_ids[i]

        else:
            raise ValueError("Can only align vectors and operators currently.")

    if trace:
        tns[-1].lower_ind_id = tns[0].upper_ind_id

    return tns


def tensor_network_apply_op_vec(
    A: "TensorNetworkGenOperator",
    x: "TensorNetworkGenVector",
    which_A="lower",
    contract=False,
    fuse_multibonds=True,
    compress=False,
    inplace=False,
    inplace_A=False,
    **compress_opts,
):
    """Apply a general a general tensor network representing an operator (has
    ``upper_ind_id`` and ``lower_ind_id``) to a tensor network representing a
    vector (has ``site_ind_id``), by contracting each pair of tensors at each
    site then compressing the resulting tensor network. How the compression
    takes place is determined by the type of tensor network passed in. The
    returned tensor network has the same site indices as ``x``, and it is
    the ``lower_ind_id`` of ``A`` that is contracted.

    This is like performing ``A.to_dense() @ x.to_dense()``, or the transpose
    thereof, depending on the value of ``which_A``.

    Parameters
    ----------
    A : TensorNetworkGenOperator
        The tensor network representing the operator.
    x : TensorNetworkGenVector
        The tensor network representing the vector.
    which_A : {"lower", "upper"}, optional
        Whether to contract the lower or upper indices of ``A`` with the site
        indices of ``x``.
    contract : bool
        Whether to contract the tensors at each site after applying the
        operator, yielding a single tensor at each site.
    fuse_multibonds : bool
        If ``contract=True``, whether to fuse any multibonds after contracting
        the tensors at each site.
    compress : bool
        Whether to compress the resulting tensor network.
    inplace : bool
        Whether to modify ``x``, the input vector tensor network inplace.
    inplace_A : bool
        Whether to reindex the operator tensor network ``A`` inplace, a
        minor performance gain if you don't need to use ``A`` afterwards.
    compress_opts
        Options to pass to ``tn.compress``, where ``tn`` is the resulting
        tensor network, if ``compress=True``.

    Returns
    -------
    TensorNetworkGenVector
        The same type as ``x``.
    """
    x = x if inplace else x.copy()
    A = A if inplace_A else A.copy()

    coordinate_formatter = get_coordinate_formatter(A._NDIMS)
    inner_ind_id = rand_uuid() + f"{coordinate_formatter}"

    if which_A == "lower":
        # align the indices
        #
        #     |       <- upper_ind_id to be site_ind_id (outerid)
        #    -A- ...
        #     |       <- lower_ind_id to be innerid
        #     :
        #     |       <- site_ind_id to be innerid
        #    -x- ...
        #
        A.lower_ind_id = inner_ind_id
        A.upper_ind_id = x.site_ind_id
    elif which_A == "upper":
        # transposed application
        A.upper_ind_id = inner_ind_id
        A.lower_ind_id = x.site_ind_id
    else:
        raise ValueError(
            f"Invalid `which_A`: {which_A}, should be 'lower' or 'upper'."
        )

    # only want to reindex on sites that being acted on
    sites_present_in_A = tuple(A.gen_sites_present())
    x.reindex_sites_(inner_ind_id, where=sites_present_in_A)

    # combine the tensor networks
    x |= A

    if contract:
        # optionally contract all tensor at each site
        for site in sites_present_in_A:
            x ^= site

        if fuse_multibonds:
            x.fuse_multibonds_()

    # optionally compress
    if compress:
        x.compress(**compress_opts)

    return x


def tensor_network_apply_op_op(
    A: "TensorNetworkGenOperator",
    B: "TensorNetworkGenOperator",
    which_A="lower",
    which_B="upper",
    contract=False,
    fuse_multibonds=True,
    compress=False,
    inplace=False,
    inplace_A=False,
    **compress_opts,
):
    """Apply the operator (has upper and lower site inds) represented by tensor
    network ``A`` to the operator represented by tensor network ``B``. The
    resulting tensor network has the same upper and lower indices as ``B``.
    Optionally contract the tensors at each site, fuse any multibonds, and
    compress the resulting tensor network.

    This is like performing ``A.to_dense() @ B.to_dense()``, or various
    combinations of tranposes thereof, depending on the values of ``which_A``
    and ``which_B``.

    Parameters
    ----------
    A : TensorNetworkGenOperator
        The tensor network representing the operator to apply.
    B : TensorNetworkGenOperator
        The tensor network representing the target operator.
    which_A : {"lower", "upper"}, optional
        Whether to contract the lower or upper indices of ``A``.
    which_B : {"lower", "upper"}, optional
        Whether to contract the lower or upper indices of ``B``.
    contract : bool
        Whether to contract the tensors at each site after applying the
        operator, yielding a single tensor at each site.
    fuse_multibonds : bool
        If ``contract=True``, whether to fuse any multibonds after contracting
        the tensors at each site.
    compress : bool
        Whether to compress the resulting tensor network.
    inplace : bool
        Whether to modify ``B``, the target tensor network inplace.
    inplace_A : bool
        Whether to modify ``A``, the applied operator tensor network inplace.
    compress_opts
        Options to pass to ``tn.compress``, where ``tn`` is the resulting
        tensor network, if ``compress=True``.

    Returns
    -------
    TensorNetworkGenOperator
        The same type as ``B``.
    """
    B = B if inplace else B.copy()
    A = A if inplace_A else A.copy()

    coordinate_formatter = get_coordinate_formatter(A._NDIMS)
    inner_ind_id = rand_uuid() + f"{coordinate_formatter}"

    if (which_A, which_B) == ("lower", "upper"):
        # align the indices (by default lower of A joined with upper of B
        # which corresponds to matrix multiplication):
        #
        #     |       <- A upper_ind_id to be upper_ind_id
        #    -A- ...
        #     |       <- A lower_ind_id to be innerid
        #     :
        #     |       <- B upper_ind_id to be innerid
        #    -B- ...
        #     |       <- B lower_ind_id to be lower_ind_id
        #
        A.lower_ind_id = inner_ind_id
        A.upper_ind_id = B.upper_ind_id
        B.reindex_upper_sites_(inner_ind_id)
    elif (which_A, which_B) == ("lower", "lower"):
        # rest are just permutations of above ...
        A.lower_ind_id = inner_ind_id
        A.upper_ind_id = B.lower_ind_id
        B.reindex_lower_sites_(inner_ind_id)
    elif (which_A, which_B) == ("upper", "upper"):
        A.upper_ind_id = inner_ind_id
        A.lower_ind_id = B.upper_ind_id
        B.reindex_upper_sites_(inner_ind_id)
    elif (which_A, which_B) == ("upper", "lower"):
        A.upper_ind_id = inner_ind_id
        A.lower_ind_id = B.lower_ind_id
        B.reindex_lower_sites_(inner_ind_id)
    else:
        raise ValueError("Invalid `which_A` and `which_B` combination.")

    # combine the tensor networks
    B |= A

    if contract:
        # optionally contract all tensor at each site
        for site in B.gen_sites_present():
            B ^= site

        if fuse_multibonds:
            B.fuse_multibonds_()

    if compress:
        B.compress(**compress_opts)

    return B


def create_lazy_edge_map(tn: "TensorNetworkGen", site_tags=None):
    """Given a tensor network, where each tensor is in exactly one group or
    'site', compute which sites are connected to each other, without checking
    each pair.

    Parameters
    ----------
    tn : TensorNetwork
        The tensor network to analyze.
    site_tags : None or sequence of str, optional
        Which tags to consider as 'sites', by default uses ``tn.site_tags``.

    Returns
    -------
    edges : dict[tuple[str, str], list[str]]
        Each key is a sorted pair of tags, which are connected, and the value
        is a list of the indices connecting them.
    neighbors : dict[str, list[str]]
        For each site tag, the other site tags it is connected to.
    """
    if site_tags is None:
        site_tags = tn.site_tags

    edges = {}
    neighbors = {tag: [] for tag in site_tags if tag in tn.tag_map}

    if not isinstance(site_tags, (dict, set, oset)):
        # just need fast lookup
        site_tags = set(site_tags)

    for ix, tids in tn.ind_map.items():
        # for each tensor with this index, get all tags that are site tags
        ts = [tn.tensor_map[tid] for tid in tids]
        tags = {tag for t in ts for tag in t.tags if tag in site_tags}
        if len(tags) >= 2:
            # index spans multiple sites
            i, j = tuple(sorted(tags))

            if (i, j) not in edges:
                # record indices per edge
                edges[(i, j)] = [ix]

                # add to neighbor map
                neighbors[i].append(j)
                neighbors[j].append(i)
            else:
                # already processed this edge
                edges[(i, j)].append(ix)

    return edges, neighbors


def tensor_network_ag_sum(
    tna: "TensorNetworkGen",
    tnb: "TensorNetworkGen",
    site_tags=None,
    negate=False,
    compress=False,
    inplace=False,
    **compress_opts,
):
    """Add two tensor networks with arbitrary, but matching, geometries. They
    should have the same site tags, with a single tensor per site and sites
    connected by a single index only (but the name of this index can differ in
    the two TNs).

    Parameters
    ----------
    tna : TensorNetworkGen
        The first tensor network to add.
    tnb : TensorNetworkGen
        The second tensor network to add.
    site_tags : None or sequence of str, optional
        Which tags to consider as 'sites', by default uses ``tna.site_tags``.
    negate : bool, optional
        Whether to negate the second tensor network before adding.
    compress : bool, optional
        Whether to compress the resulting tensor network, by calling the
        ``compress`` method with the given options.
    inplace : bool, optional
        Whether to modify the first tensor network inplace.

    Returns
    -------
    TensorNetworkGen
        The resulting tensor network.
    """
    tna = tna if inplace else tna.copy()

    edges_a, neighbors_a = create_lazy_edge_map(tna, site_tags)
    edges_b, _ = create_lazy_edge_map(tnb, site_tags)

    reindex_map = {}
    for (si, sj), inds in edges_a.items():
        (ixa,) = inds
        (ixb,) = edges_b.pop((si, sj))
        reindex_map[ixb] = ixa

    if edges_b:
        raise ValueError("Not all edges matched.")

    for si in neighbors_a:
        ta, tb = tna[si], tnb[si]

        # the local outer indices
        sum_inds = [ix for ix in tb.inds if ix not in reindex_map]

        tb = tb.reindex(reindex_map)
        if negate:
            tb.negate_()
            # only need to negate a single tensor
            negate = False

        ta.direct_product_(tb, sum_inds)

    if compress:
        tna.compress(**compress_opts)

    return tna


def tensor_network_ag_gate(
    self: "TensorNetworkGenVector | TensorNetworkGenOperator",
    G,
    where,
    *,
    which=None,
    contract=False,
    dagger=False,
    transpose=False,
    tags=None,
    tags_upper=None,
    tags_lower=None,
    propagate_tags=False,
    info=None,
    inplace=False,
    **compress_opts,
):
    r"""Apply a gate to this vector tensor network at sites ``where``. This is
    essentially a wrapper around
    :meth:`~quimb.tensor.gating.tensor_network_gate_inds` or
    :meth:`~quimb.tensor.gating.tensor_network_gate_sandwich_inds` apart from
    ``where`` is specified as a list of sites, and tags can be optionally,
    intelligently propagated to the new gate tensor(s).

    For a 'vector' tensor network, this is like:

    .. math::

        | \psi \rangle \rightarrow G_\mathrm{where} | \psi \rangle


    For an 'operator' tensor network, the default sandwich mode is like:

    .. math::

        X \rightarrow G_\mathrm{where} X G_\mathrm{where}^\dagger

    Or if ``which`` is "upper" like:

    .. math::

        X \rightarrow G_\mathrm{where} X

    Or if ``which`` is "lower" like:

    .. math::

        X \rightarrow X G_\mathrm{where}^T

    In each case :math:`G` is replaced by :math:`G^\dagger` if ``dagger``, or
    by :math:`G^T` if ``transpose``. For example the default operator mode with
    ``dagger=True`` becomes
    :math:`X \rightarrow G^\dagger_\mathrm{where} X G_\mathrm{where}`, as
    required for Heisenberg evolution.


    Parameters
    ----------
    G : array_like
        The gate array to apply, should match or be factorable into the shape
        ``(*phys_dims, *phys_dims)``.
    where : node or sequence[node]
        The sites to apply the gate to.
    which : {None, 'sandwich', 'upper', 'lower'}, optional
        What indices to apply the gate to.

        - ``None``: apply to site indices if ``tn`` is a 'vector', else apply
          to both upper and lower indices ('sandwich') if ``tn`` is an
          'operator'.
        - ``"site"``: apply to the site indices, ``tn`` must be a 'vector'.
        - ``"sandwich"`` or "both": apply to both upper (ket-like) and lower
          (bra-like) indices like ``G @ A @ Gdag``, ``tn`` must be an
          'operator'.
        - ``"upper"``: apply to the upper (ket-like) indices like ``G @ A``,
          ``tn`` must be an 'operator'.
        - ``"lower"``: apply to the lower (bra-like) indices like ``A @ G.T``,
          ``tn`` must be an 'operator'.

    contract : {False, True, 'split', 'reduce-split', 'split-gate',
                'swap-split-gate', 'auto-split-gate'}, optional
        How to apply the gate, see
        :meth:`~quimb.tensor.gating.tensor_network_gate_inds`.
    dagger : bool, optional
        Whether to apply the conjugate transpose of the gate instead, e.g. for
        a sandwich this gives ``G† @ X @ G``.
    transpose : bool, optional
        Whether to apply the transpose of the gate instead, with no
        conjugation. Implied by ``dagger``.
    tags : str or sequence of str, optional
        Tags to add to the new gate tensor(s).
    tags_upper : str or sequence of str, optional
        If ``which`` is "sandwich" or "upper", tags to add to the upper gate
        tensor(s) only.
    tags_lower : str or sequence of str, optional
        If ``which`` is "sandwich" or "lower", tags to add to the lower gate
        tensor(s) only.
    propagate_tags : {False, True, 'register', 'sites'}, optional
        What tags to propagate from the target sites to the new gate tensor(s):

        - ``False``: no tags are propagated
        - ``True``: all tags are propagated
        - ``'register'``: if the gate itself is being split, for each part of
          the attached gate, only propagate the site tag of the site it is
          attached to / 'sits above'.
        - ``'sites'``: all site tags on the current sites are propagated,
          resulting in a 'lightcone' like tagging.

    info : None or dict, optional
        Used to store extra optional information such as the singular
        values if not absorbed.
    inplace : bool, optional
        Whether to perform the gate operation inplace on the tensor network
        or not.
    compress_opts
        Supplied to :func:`~quimb.tensor.tensor_core.tensor_split` for any
        ``contract`` methods that involve splitting. Ignored otherwise.

    Returns
    -------
    TensorNetworkGenVector or TensorNetworkGenOperator

    See Also
    --------
    TensorNetwork.gate_inds
    """
    check_opt("propagate_tags", propagate_tags, _VALID_GATE_PROPAGATE)

    tn = self if inplace else self.copy()

    if tn.has_site(where):
        where = (where,)

    tags = tags_to_oset(tags)

    if which is None:
        if isinstance(tn, TensorNetworkGenOperator):
            which = "sandwich"
        else:
            # assume vector supplied
            which = "site"
    elif which == "both":
        # shorter alias for sandwich
        which = "sandwich"

    if which == "sandwich":
        inds_upper = tuple(map(tn.upper_ind, where))
        inds_lower = tuple(map(tn.lower_ind, where))
        inds = inds_upper + inds_lower
        # need where to match inds for propagating tags below
        where = (*where, *where)
    else:
        inds_upper = inds_lower = None
        if which == "site":
            inds = tuple(map(tn.site_ind, where))
        elif which == "upper":
            inds = tuple(map(tn.upper_ind, where))
            tags.update(tags_to_oset(tags_upper))
        elif which == "lower":
            inds = tuple(map(tn.lower_ind, where))
            tags.update(tags_to_oset(tags_lower))
        else:
            raise ValueError("`which` should be None, 'upper' or 'lower'.")

    # potentially add tags from current tensors to the new ones,
    # only do this if we are lazily adding the gate tensor(s)
    if (contract in _LAZY_GATE_CONTRACT) and (
        propagate_tags in (True, "sites")
    ):
        old_tags = oset.union(*(t.tags for t in tn._inds_get(*inds)))
        if propagate_tags == "sites":
            old_tags = tn.filter_valid_site_tags(old_tags)

        tags.update(old_tags)

    # perform the actual gating
    if which == "sandwich":
        tn.gate_sandwich_inds_(
            G,
            inds_upper,
            inds_lower,
            contract=contract,
            dagger=dagger,
            transpose=transpose,
            tags=tags,
            tags_upper=tags_upper,
            tags_lower=tags_lower,
            info=info,
            **compress_opts,
        )
    else:
        tn.gate_inds_(
            G,
            inds,
            contract=contract,
            dagger=dagger,
            transpose=transpose,
            tags=tags,
            info=info,
            **compress_opts,
        )

    # possibly add tags based on where the gate was applied
    if propagate_tags == "register":
        for ix, site in zip(inds, where):
            (t,) = tn._inds_get(ix)
            t.add_tag(tn.site_tag(site))

    return tn


def tensor_network_ag_gate_simple(
    self: "TensorNetworkGenVector | TensorNetworkGenOperator",
    G,
    where,
    gauges,
    *,
    dagger=False,
    transpose=False,
    max_bond=None,
    cutoff=1e-10,
    renorm=True,
    smudge=1e-12,
    power=1.0,
    path=None,
    info=None,
    inplace=False,
    **gate_opts,
):
    """Apply a gate to this tensor network at sites ``where``, using
    simple update style gauging of the tensors first, as supplied in
    ``gauges``. After applying the gate, the new singular values for the bond
    are reinserted into ``gauges``, and the local tensors are ungauged.

    Parameters
    ----------
    G : array_like
        The gate array to apply, should match or be factorable into the shape
        ``(*phys_dims, *phys_dims)``.
    where : node or sequence[node]
        The sites to apply the gate to.
    gauges : dict[str, array_like]
        The store of gauge bonds, the keys being indices and the values
        being the vectors. Only keys present in this dictionary will be used.
    dagger : bool, optional
        Whether to apply the conjugate transpose of the gate instead, see
        :func:`tensor_network_ag_gate`.
    transpose : bool, optional
        Whether to apply the transpose of the gate instead, see
        :func:`tensor_network_ag_gate`.
    max_bond : int, optional
        The maximum bond dimension to keep when applying the gate.
    cutoff : float, optional
        The singular value cutoff to use when applying the gate.
    renorm : bool, optional
        Whether to renormalise the singular after the gate is applied,
        before reinserting them into ``gauges``.
    smudge : float, optional
        A small value, relative to the largest gauge value, to add before
        multiplying the gauges in and inverting them.
    power : float, optional
        The power to raise the singular values to before multiplying them
        in and inverting them.
    gate_opts
        Supplied to
        :meth:`~quimb.tensor.gating.tensor_network_gate_inds`.
    """
    if not inplace:
        warnings.warn(
            "Even with `inplace=False`, the supplied `gauges` dict is still "
            "modified in place - this is currently the only way to access the "
            "updated bond gauge."
        )

    tn = self if inplace else self.copy()

    if not isinstance(where, (tuple, list)):
        where = (where,)

    site_tags = tuple(map(tn.site_tag, where))
    tids = tn._get_tids_from_tags(site_tags, "any")
    nsites = len(tids)

    if nsites > 2:
        raise NotImplementedError(
            "Only gates acting on 1 or 2 sites are currently supported."
        )

    if nsites == 1:
        # gate acts on a single tensor
        return tensor_network_ag_gate(
            tn,
            G=G,
            where=where,
            contract=True,
            dagger=dagger,
            transpose=transpose,
            inplace=True,
        )

    tida, tidb = tids
    ta = tn.tensor_map[tida]
    tb = tn.tensor_map[tidb]
    if not ta.bonds(tb):
        # disconnected: assume long range gating
        return tensor_network_ag_gate_simple_long_range(
            tn,
            G=G,
            where=where,
            gauges=gauges,
            dagger=dagger,
            transpose=transpose,
            max_bond=max_bond,
            cutoff=cutoff,
            renorm=renorm,
            smudge=smudge,
            power=power,
            path=path,
            info=info,
            inplace=True,
            **gate_opts,
        )

    # else nearest neighbor two site gate
    gate_opts.setdefault("absorb", None)
    gate_opts.setdefault("contract", "reduce-split")
    tn_where = tn._select_tids(tids)

    with tn_where.gauge_simple_temp(
        gauges,
        smudge=smudge,
        power=power,
        ungauge_inner=False,
    ):
        if info is None:
            info = {}

        tensor_network_ag_gate(
            tn_where,
            G=G,
            where=where,
            dagger=dagger,
            transpose=transpose,
            info=info,
            inplace=True,
            max_bond=max_bond,
            cutoff=cutoff,
            **gate_opts,
        )

        # inner ungauging is performed by tracking the new singular values
        (((_, ix), s),) = info.items()
        if renorm:
            s = s / do("linalg.norm", s)
        gauges[ix] = s

    return tn


def tensor_network_ag_gate_simple_long_range(
    self,
    G,
    where,
    gauges,
    *,
    dagger=False,
    transpose=False,
    max_bond=None,
    cutoff=1e-10,
    renorm=True,
    smudge=1e-12,
    power=1.0,
    path=None,
    info=None,
    reduce_opts=None,
    compress_opts=None,
    inplace=False,
    **kwargs,
):
    """Apply a gate to this tensor network at sites ``where`` that are *not*
    nearest neighbors, using simple update style gauging. The gate is split
    into a matrix-product operator and applied along a path of sites connecting
    the two, which is then locally recompressed, with the new singular values
    reinserted into ``gauges``. This is the long range fallback for
    :func:`tensor_network_ag_gate_simple`.

    Parameters
    ----------
    G : array_like
        The gate array to apply, should match or be factorable into the shape
        ``(*phys_dims, *phys_dims)``.
    where : sequence[node]
        The two sites to apply the gate to.
    gauges : dict[str, array_like]
        The store of gauge bonds, the keys being indices and the values
        being the vectors. Only keys present in this dictionary will be used.
    dagger : bool, optional
        Whether to apply the conjugate transpose of the gate instead, see
        :func:`tensor_network_ag_gate`.
    transpose : bool, optional
        Whether to apply the transpose of the gate instead, see
        :func:`tensor_network_ag_gate`.
    max_bond : int, optional
        The maximum bond dimension to keep when applying the gate.
    cutoff : float, optional
        The singular value cutoff to use when applying the gate.
    renorm : bool, optional
        Whether to renormalise the singular values after the gate is applied,
        before reinserting them into ``gauges``.
    smudge : float, optional
        A small value to add to the gauges before multiplying them in and
        inverting them to avoid numerical issues.
    power : float, optional
        The power to raise the singular values to before multiplying them
        in and inverting them.
    path : None, "random", int, NetworkPath or sequence[node], optional
        The path of sites to route the gate along. ``None`` chooses an
        arbitrary shortest path, ``"random"`` a random shortest path, an
        ``int`` cyclically selects one of the shortest paths, and a sequence
        of sites uses that path explicitly.
    reduce_opts : dict, optional
        Supplied to the reduced factorization of each path tensor.
    compress_opts : dict, optional
        Supplied to the bond compressions along the path.

    Returns
    -------
    TensorNetworkGen
    """
    from ..gating import maybe_factor_gate

    if not inplace:
        warnings.warn(
            "Even with `inplace=False`, the supplied `gauges` dict is still "
            "modified in place - this is currently the only way to access the "
            "updated bond gauge."
        )

    tn = self if inplace else self.copy()

    reduce_opts = ensure_dict(reduce_opts)
    compress_opts = kwargs | ensure_dict(compress_opts)
    compress_opts.setdefault("max_bond", max_bond)
    compress_opts.setdefault("cutoff", cutoff)

    cooa, coob = where

    # first figure out path between the sites
    inda = tn.site_ind(cooa)
    indb = tn.site_ind(coob)
    (tida,) = tn._get_tids_from_inds(inda)
    (tidb,) = tn._get_tids_from_inds(indb)

    if path is None:
        # choose arbitrary shortest path
        path_tids = tn.get_path_between_tids(tida, tidb).tids
    elif isinstance(path, str) and path == "random":
        # randomly choose one of the shortest paths, if there are multiple
        paths = list(tn.gen_all_paths_between_tids(tida, tidb))
        path_tids = random.choice(paths).tids
    elif isinstance(path, int):
        # cyclically choose one of the shortest paths
        paths = list(tn.gen_all_paths_between_tids(tida, tidb))
        path_tids = paths[path % len(paths)].tids
    elif isinstance(path, NetworkPath):
        # use the supplied path
        path_tids = path.tids
    else:
        # assume path is sequence of sites
        path_tids = tuple(
            next(iter(tn._get_tids_from_tags(site))) for site in path
        )

    # outer inds for the MPO like string
    uix = [inda, indb]
    lix = [rand_uuid() for _ in uix]

    # temporary tags to use along the path
    tags = [f"__TMP{i}__" for i in range(len(path_tids))]

    # now factor gate array
    # ... first into a full Tensor
    #     uix
    #    │   │
    #    GGGGG
    #    │   │
    #     lix
    G = maybe_factor_gate(G, uix, tn=tn)
    if dagger:
        # G† = conjugate, then transpose
        G = do("conj", G)
        transpose = True
    gix = (*lix, *uix) if transpose else (*uix, *lix)
    tG = Tensor(G, inds=gix)

    # then split spatially
    #    uix[0] uix[1]
    #        │   │
    #        G───G
    #        │   │
    #    lix[0] lix[1]
    bond_G = rand_uuid()
    tG = tG.split(
        left_inds=[uix[0], lix[0]],
        right_inds=[uix[1], lix[1]],
        ltags=tags[0],
        rtags=tags[-1],
        bond_ind=bond_G,
    )

    tn_path = tn._select_tids(path_tids)

    # gauge
    outer, _ = tn_path.gauge_simple_insert(gauges, smudge=smudge, power=power)

    tngated = tn_path.copy()
    for tid, tag in zip(path_tids, tags):
        tngated.tensor_map[tid].add_tag(tag)

    # apply gate lazily to string
    #    │   bond_G  │
    #    G───────────G
    #    │           │
    #    │  │  │  │  │
    #   ─○──○──○──○──○─
    tngated.gate_inds_with_tn_([inda, indb], tG, lix, uix)

    # contract in
    #    │  │  │  │  │
    #   ─●──●──●──●──●─
    #    ╰───────────╯bond_G
    for tag in (tags[0], tags[-1]):
        tngated.contract_tags_(tag)

    # canonicalize right sweep
    #    │  │  │  │  │
    #   ─▷━━▷━━●──●──●─
    #          ╰─────╯bond_G
    for i in range(len(tags) - 1):
        ta = tngated[tags[i]]
        tb = tngated[tags[i + 1]]
        tensor_canonize_bond(
            ta,
            tb,
            # swap gate bond along until end
            swap_inds=None if i == len(tags) - 2 else bond_G,
            # since multibonds are fused, this specifies to keep
            # the names of the original state bond indices
            bond_ind=tn_path.ind_map,
        )

    # compression left sweep, storing and using gauges
    #    │   │   │   │   │
    #   ─●━•━◁━•━◁━•━◁━•━◁─
    #      s   s   s   s  ... singular value gauge weights
    gauges_string = {}
    for i in range(len(tags) - 1, 0, -1):
        ta = tngated[tags[i - 1]]
        tb = tngated[tags[i]]
        tensor_gauge_simple_bond(
            ta,
            tb,
            gauges=gauges_string,
            smudge=smudge,
            power=power,
            renorm=renorm,
            reduced="right",
            reduce_opts=reduce_opts,
            compress_opts=compress_opts,
            info=info,
        )

    # optionally record the new singular values for each string bond
    if info is not None:
        for ix, s in gauges_string.items():
            info["singular_values", ix] = s

    # update tensors in original network
    for tid, tag in zip(path_tids, tags):
        tnew = tngated[tag]
        told = tn_path.tensor_map[tid]
        tnew.transpose_like_(told)
        told.modify(data=tnew.data)

    # update new gauges along string
    gauges.update(gauges_string)

    # ungauge outer indices
    tn_path.gauge_simple_remove(outer)

    return tn


class TensorNetworkGen(TensorNetwork):
    """A tensor network which notionally has a single tensor per 'site',
    though these could be labelled arbitrarily could also be linked in an
    arbitrary geometry by bonds.
    """

    _NDIMS = 1
    _EXTRA_PROPS = (
        "_sites",
        "_site_tag_id",
    )

    def _compatible_arbgeom(self, other):
        """Check whether ``self`` and ``other`` represent the same set of
        sites and are tagged equivalently.
        """
        return isinstance(other, TensorNetworkGen) and all(
            getattr(self, e, 0) == getattr(other, e, 1)
            for e in TensorNetworkGen._EXTRA_PROPS
        )

    def combine(self, other, *, virtual=False, check_collisions=True):
        """Combine this tensor network with another, returning a new tensor
        network. If the two are compatible, cast the resulting tensor network
        to a :class:`TensorNetworkGen` instance.

        Parameters
        ----------
        other : TensorNetworkGen or TensorNetwork
            The other tensor network to combine with.
        virtual : bool, optional
            Whether the new tensor network should copy all the incoming tensors
            (``False``, the default), or view them as virtual (``True``).
        check_collisions : bool, optional
            Whether to check for index collisions between the two tensor
            networks before combining them. If ``True`` (the default), any
            inner indices that clash will be mangled.

        Returns
        -------
        TensorNetworkGen or TensorNetwork
        """
        new = super().combine(
            other, virtual=virtual, check_collisions=check_collisions
        )
        if self._compatible_arbgeom(other):
            new.view_as_(TensorNetworkGen, like=self)
        return new

    @property
    def nsites(self):
        """The total number of sites."""
        return len(self._sites)

    def gen_site_coos(self):
        """Generate the coordinates of all sites, same as ``self.sites``."""
        return self._sites

    @property
    def sites(self):
        """Tuple of the possible sites in this tensor network."""
        sites = getattr(self, "_sites", None)
        if sites is None:
            sites = tuple(self.gen_site_coos())
        return sites

    def _get_site_set(self):
        """The set of all sites."""
        if getattr(self, "_site_set", None) is None:
            self._site_set = set(self.sites)
        return self._site_set

    def has_site(self, site):
        """Whether ``site`` is a valid site of this tensor network. The generic
        implementation tests membership in the full site set; structured
        subclasses (1D, 2D, 3D) override this with a cheap bounds check.
        Unhashable inputs return ``False``.
        """
        try:
            return site in self._get_site_set()
        except TypeError:
            return False

    def gen_sites_present(self):
        """Generate the sites which are currently present (e.g. if a local view
        of a larger tensor network), based on whether their tags are present.

        Examples
        --------

            >>> tn = qtn.TN3D_rand(4, 4, 4, 2)
            >>> tn_sub = tn.select_local('I1,2,3', max_distance=1)
            >>> list(tn_sub.gen_sites_present())
            [(0, 2, 3), (1, 1, 3), (1, 2, 2), (1, 2, 3), (1, 3, 3), (2, 2, 3)]

        """
        return (
            site
            for site in self.gen_site_coos()
            if self.site_tag(site) in self.tag_map
        )

    @property
    def site_tag_id(self):
        """The string specifier for tagging each site of this tensor network."""
        return self._site_tag_id

    def site_tag(self, site):
        """The name of the tag specifiying the tensor at ``site``."""
        return self.site_tag_id.format(site)

    def retag_sites(self, new_id, where=None, inplace=False):
        """Modify the site tags for all or some tensors in this tensor network
        (without changing the ``site_tag_id``).

        Parameters
        ----------
        new_id : str
            A string with a format placeholder to accept a site, e.g. "S{}".
        where : None or sequence
            Which sites to update the index labels on. If ``None`` (default)
            all sites.
        inplace : bool
            Whether to retag in place.
        """
        if where is None:
            where = self.gen_sites_present()

        return self.retag(
            {self.site_tag(x): new_id.format(x) for x in where},
            inplace=inplace,
        )

    @property
    def site_tags(self):
        """All of the site tags."""
        if getattr(self, "_site_tags", None) is None:
            self._site_tags = tuple(map(self.site_tag, self.gen_site_coos()))
        return self._site_tags

    @property
    def site_tags_present(self):
        """All of the site tags still present in this tensor network."""
        return tuple(map(self.site_tag, self.gen_sites_present()))

    @site_tag_id.setter
    def site_tag_id(self, new_id):
        if self._site_tag_id != new_id:
            self.retag_sites(new_id, inplace=True)
            self._site_tag_id = new_id
            self._site_tags = None

    def retag_all(self, new_id, inplace=False):
        """Retag all sites and change the ``site_tag_id``."""
        tn = self if inplace else self.copy()
        tn.site_tag_id = new_id
        return tn

    retag_all_ = functools.partialmethod(retag_all, inplace=True)

    def _get_site_tag_set(self):
        """The oset of all site tags."""
        if getattr(self, "_site_tag_set", None) is None:
            self._site_tag_set = set(self.site_tags)
        return self._site_tag_set

    def filter_valid_site_tags(self, tags):
        """Get the valid site tags from ``tags``."""
        return oset(sorted(self._get_site_tag_set().intersection(tags)))

    def maybe_convert_coo(self, x):
        """Check if ``x`` is a valid site and convert to the corresponding site
        tag if so, else return ``x``.
        """
        try:
            if x in self._get_site_set():
                return self.site_tag(x)
        except TypeError:
            pass
        return x

    def gen_tags_from_coos(self, coos):
        """Generate the site tags corresponding to the given coordinates."""
        return map(self.site_tag, coos)

    def _get_tids_from_tags(self, tags, which="all"):
        """This is the function that lets coordinates such as ``site`` be
        used for many 'tag' based functions.
        """
        tags = self.maybe_convert_coo(tags)
        return super()._get_tids_from_tags(tags, which=which)

    def _get_tid_to_site_map(self):
        """Get a mapping from low level tensor id to the site it represents,
        assuming there is a single tensor per site.
        """
        tid2site = {}
        for site in self.sites:
            try:
                (tid,) = self._get_tids_from_tags(site)
                tid2site[tid] = site
            except KeyError:
                # site not present (e.g. we have called `select_sites`)
                pass
        return tid2site

    def select_sites(self, sites, virtual=True, with_exponent=False):
        """Select a sub-tensor network containing only the given sites. This is
        a simple wrapper that generates the relevant tags and calls
        ``self.select_any``.

        Parameters
        ----------
        sites : sequence[hashable]
            The sites to select.
        virtual : bool, optional
            Whether the returned tensor network views the same tensors (the
            default) or takes copies (``virtual=False``) from ``self``.
        with_exponent : bool, optional
            Whether to propagate the current exponent to the selected sub
            tensor network.

        Returns
        -------
        TensorNetworkGen
        """
        tags = tuple(map(self.site_tag, sites))
        return self.select_any(
            tags, virtual=virtual, with_exponent=with_exponent
        )

    def bond(self, coo1, coo2):
        """Get the name of the index defining the bond between sites at
        ``coo1`` and ``coo2``. This will error if there is not exactly one bond
        between the sites.

        Parameters
        ----------
        coo1 : hashable or str
            The first site, or site tag.
        coo2 : hashable or str
            The second site, or site tag.

        Returns
        -------
        str
        """
        (b_ix,) = self[coo1].bonds(self[coo2])
        return b_ix

    def bond_size(self, coo1, coo2):
        """Return the (combined) size of the bond(s) between sites at ``coo1``
        and ``coo2``.

        Parameters
        ----------
        coo1 : hashable or str
            The first site, or site tag.
        coo2 : hashable or str
            The second site, or site tag.

        Returns
        -------
        int
        """
        b_ix = self.bond(coo1, coo2)
        return self[coo1].ind_size(b_ix)

    def gen_bond_coos(self):
        """Generate the coordinates (pairs of sites) of all bonds."""
        tid2site = self._get_tid_to_site_map()
        seen = set()
        for tida in self.tensor_map:
            for tidb in self._get_neighbor_tids(tida):
                sitea, siteb = tid2site[tida], tid2site[tidb]
                if sitea > siteb:
                    sitea, siteb = siteb, sitea
                bond = (sitea, siteb)
                if bond not in seen:
                    yield bond
                    seen.add(bond)

    def get_site_neighbor_map(self):
        """Get a mapping from each site to its neighbors."""
        tid2site = self._get_tid_to_site_map()
        return {
            tid2site[tid]: tuple(
                tid2site[ntid] for ntid in self._get_neighbor_tids(tid)
            )
            for tid in self.tensor_map
        }

    def get_path_between_sites(self, sitea, siteb):
        """Get a path of sites between ``sitea`` and ``siteb``. This is a simple
        wrapper around :meth:`~quimb.tensor.networking.get_path_between_tids`
        that works with the sites rather than ``tids``.

        Parameters
        ----------
        sitea : hashable
            The first site.
        siteb : hashable
            The second site.

        Returns
        -------
        Path
            A path object containing the sites along the path.
        """
        tid2site = self._get_tid_to_site_map()
        (tida,) = self._get_tids_from_tags(self.site_tag(sitea))
        (tidb,) = self._get_tids_from_tags(self.site_tag(siteb))
        path = self.get_path_between_tids(tida, tidb)
        return tuple(tid2site[tid] for tid in path.tids)

    def gen_gloops_sites(
        self,
        max_size=None,
        sites=None,
        grow_from="all",
        num_joins=1,
        join_overlap=2,
        allow_dangling=False,
    ):
        """Generate sets of sites that represent 'generalized loops' where
        every node is connected to at least two other loop nodes. This is a
        simple wrapper around :meth:`~quimb.tensor.networking.gen_gloops`
        that works with the sites rather than ``tids``.

        Parameters
        ----------
        max_size : None, int or "min"
            The maximum number of tensors that can appear in a loop. If
            ``None``, grow the loops until every target site, i.e. ``sites``
            or every site, appears in at least one loop, then use that size.
            Targets that are not in a loop are ignored, with a warning if
            ``sites`` was given or the network is tree like. If ``"min"``, use
            the size of the first non-dangling loop found.
        sites : None or sequence[hashable]
            If supplied, only consider loops containing these sites.
        grow_from : {'all', 'any'}, optional
            Only if ``sites`` is specified, this determines how to filter
            loops. If 'all', only yield loops containing *all* of the sites
            in ``sites``, if 'any', yield loops containing *any* of the sites
            in ``sites``. ``'alldangle'`` and ``'anydangle'`` are old names
            for ``'all'`` and ``'any'`` that also set ``allow_dangling=True``.
        num_joins : int, optional
            If larger than 1, repeatedly generate larger loops by joining
            together the initial set (individually those with size up to
            ``max_size``) of generalized loops. Each join combines loops that
            overlap on at least ``join_overlap`` sites.
        join_overlap : {1, 2}, optional
            When joining loops together, the minimum number of overlapping
            sites they must share. 1 allows merging on a single site, 2
            requires sharing a bond, which leads to fewer but 'denser' loops.
        allow_dangling : bool, optional
            Whether target sites can have fewer than two internal bonds in
            yielded regions. An automatic size is still taken from
            non-dangling loops. If no target is in a loop, warn and return the
            target region only.

        Yields
        ------
        tuple[hashable]
        """
        if sites is not None:
            tags = tuple(map(self.site_tag, sites))
            tids = self._get_tids_from_tags(tags, "any")
        else:
            tids = None

        tid2site = self._get_tid_to_site_map()

        for gloop in self.gen_gloops(
            max_size=max_size,
            tids=tids,
            grow_from=grow_from,
            num_joins=num_joins,
            join_overlap=join_overlap,
            allow_dangling=allow_dangling,
        ):
            yield tuple(tid2site[tid] for tid in gloop)

    def reset_cached_properties(self):
        """Reset any cached properties, one should call this when changing the
        actual geometry of a TN inplace, for example.
        """
        self._site_set = None
        self._site_tag_set = None
        self._site_tags = None

    @functools.wraps(tensor_network_align)
    def align(self, *args, inplace=False, **kwargs):
        return tensor_network_align(self, *args, inplace=inplace, **kwargs)

    align_ = functools.partialmethod(align, inplace=True)

    def __add__(self, other):
        return tensor_network_ag_sum(self, other)

    def __sub__(self, other):
        return tensor_network_ag_sum(self, other, negate=True)

    def __iadd__(self, other):
        return tensor_network_ag_sum(self, other, inplace=True)

    def __isub__(self, other):
        return tensor_network_ag_sum(self, other, negate=True, inplace=True)

    def flatten(self, fuse_multibonds=True, inplace=False, **contract_opts):
        """Contract all tensors at each site together, yielding a single tensor
        per site. By default, any multibonds between flattened sites will also
        be fused together.

        Parameters
        ----------
        fuse_multibonds : bool, optional
            Whether to fuse any multibonds that are created by this process.
            Defaults to ``True``.
        inplace : bool, optional
            Whether to modify this tensor network inplace, or return a new
            one. Defaults to ``False``.

        Returns
        -------
        TensorNetworkGen
        """
        tn = self if inplace else self.copy()

        for site in tn.gen_sites_present():
            tn.contract_tags_(tn.site_tag(site), **contract_opts)

        if fuse_multibonds:
            tn.fuse_multibonds_()

        return tn

    flatten_ = functools.partialmethod(flatten, inplace=True)

    def normalize_simple(
        self,
        gauges,
        strip_exponent=False,
        **contract_opts,
    ):
        """Normalize this network using simple local gauges. After calling
        this, any tree-like sub network gauged with ``gauges`` will have
        2-norm 1. Inplace operation on both the tensor network and ``gauges``.

        Parameters
        ----------
        gauges : dict[str, array_like]
            The gauges to normalize with.
        strip_exponent : bool, optional
            If ``True``, return the exponent of the normalization factor,
            log10, as well as the mantissa (which is always 1.0 here).
            Useful for very large or small values.
        contract_opts
            Supplied to :meth:`~quimb.tensor.tensor_core.TensorNetwork.norm`.

        Returns
        -------
        nfactor : scalar or (scalar, float)
            The normalization factor stripped from the network, or if
            ``strip_exponent=True``, its mantissa and exponent separately.
        """
        # normalize gauges
        for ix, g in gauges.items():
            gauges[ix] = g / do("linalg.norm", g)

        # normalize sites
        exponent = 0.0
        for site in self.sites:
            tn_site = self.select(site)
            tn_site_gauged = tn_site.copy()
            tn_site_gauged.gauge_simple_insert(gauges)
            lnorm = tn_site_gauged.norm(**contract_opts)
            tn_site /= lnorm
            exponent += do("log10", lnorm)

        if strip_exponent:
            return 1.0, exponent

        return 10**exponent

    def get_local_sloops(
        self,
        *,
        where=None,
        sloops=None,
        num_joins=1,
        intersect=False,
        grow_from="all",
        strict_size=False,
        info=None,
    ):
        r"""Parse the ``sloops`` argument to get the relevant simple loops
        for the given ``where`` sites. If ``sloops`` is an integer, auto
        generate loops locally, otherwise filter the given loops to only
        include those relevant to ``where``. Simple loops are loops where
        each site is connected to exactly two other sites.
        """
        if isinstance(sloops, int):
            # auto generate sloops locally
            max_loop_length = sloops
            sloops = None
            if strict_size is True:
                # generate sloops up to size `max_loop_length`, but filter out
                # any which are larger once the target size are included
                strict_size = max_loop_length
        else:
            # filter out from set of manually supplied sloops
            max_loop_length = None
            if strict_size is True:
                warnings.warn(
                    "If manually supplying a set of sloops, `strict_size` "
                    "should be an integer, not a boolean - ignoring.",
                )
                strict_size = False

        if info is None:
            info = {}

        tags = tuple(map(self.site_tag, where))
        tids = self._get_tids_from_tags(tags, "any")

        # always include as base region target
        # sites + any bonds internal to those sites
        r0 = list(tids)
        r0_seen = set()
        for tid in tids:
            t = self.tensor_map[tid]
            for ix in t.inds:
                if ix in r0_seen:
                    # internal bond
                    r0.append(ix)
                else:
                    r0_seen.add(ix)
        r0 = frozenset(r0)

        if sloops is None:
            # find loops automatically
            # first find loop paths that pass through any of sites
            sloops = tuple(
                self.gen_sloops(
                    max_loop_length=max_loop_length,
                    num_joins=num_joins,
                    intersect=intersect,
                    tids=tids,
                )
            )

            if grow_from == "all":
                # further refine to loops that pass through all sites only
                sloops = tuple(
                    loop
                    for loop in sloops
                    if all(tid in loop.tids for tid in tids)
                )

        else:
            # have explicit loop specification, maybe as a larger set ->
            # need to select only the loops covering all or any  of `where`
            sloops = tuple(sloops)

            if "lookup" in info and hash(sloops) == info["lookup_hash"]:
                # want to share info across different expectations and also
                # different sets of loops -> but if the loop set has changed
                # then "lookup" specifically is probably incomplete
                lookup = info["lookup"]
            else:
                # build cache of which coordinates are in which loop to avoid
                # quadratic loop checking cost doing every time
                lookup = {}
                tid2site = self._get_tid_to_site_map()
                for loop in sloops:
                    for tid in loop.tids:
                        site = tid2site[tid]
                        lookup.setdefault(site, set()).add(loop)

                info["lookup"] = lookup
                info["lookup_hash"] = hash(sloops)

            if sloops:
                if grow_from == "all":
                    # get all loops which contain *all* sites in `where`
                    sloops = set.intersection(*(lookup[coo] for coo in where))
                elif grow_from == "any":
                    # get all loops which contain *any* site in `where`
                    sloops = set.union(*(lookup[coo] for coo in where))
                else:
                    raise ValueError(
                        f"Invalid `grow_from` value: {grow_from}."
                        "Should be 'all' or 'any'."
                    )

        if grow_from == "any":
            # loops only guaranteed to include any 1 site from `where`
            #     -> always include base sites as its own region
            #     -> make sure every loop includes base region
            clusters = (r0, *(r0.union(r) for r in sloops))
        else:
            # gloops guaranteed to include all sites from `where`, but might
            # not include the base region if its not a valid cluster on its own
            clusters = (r0, *map(frozenset, sloops))

        if strict_size:
            # only allow clusters below max_loop_length *including* base region
            clusters = (
                r0,
                *(
                    r
                    for r in clusters
                    if sum(isinstance(x, int) for x in r) <= strict_size
                ),
            )

        return clusters

    def get_local_gloops(
        self,
        *,
        tids=None,
        where=None,
        gloops=None,
        grow_from="all",
        num_joins=1,
        strict_size=False,
        info=None,
        allow_dangling=True,
    ):
        r"""Parse the ``gloops`` argument to get the relevant generalized
        loops for the given ``where`` sites. If ``gloops`` is an integer,
        auto generate loops locally, otherwise filter the given loops to only
        include those relevant to ``where``.

        An example loop with where=("A", "B"), for ``grow_from='all'``::

             |   |
            -o---o-
             |   |
            -A---B-
             |   |

        Setting ``grow_from='any'`` would also generate loops like::

             |   |
            -o---o-
             |   |   |
            -o---A---B-
             |   |   |

        where only site A is part of the generating loop, but both A and B
        appear in the returned cluster, which is treated as size 4. With
        ``grow_from='all'`` and ``allow_dangling=True``, the same cluster is
        generated with B dangling in the generating region, so its size is 5.

        Parameters
        ----------
        tids : sequence[int], optional
            The tensor ids to consider. Either this or ``where`` must be given.
        where : sequence[hashable], optional
            The sites to consider. Either this or ``tids`` must be supplied.
        info : dict
            A dictionary to store information across different calls.
        gloops : None, int, "min" or sequence of sequence of hashable, optional
            The gloops to consider. If an integer, generate gloops locally up
            to that size. If ``None`` or ``"min"``, generate them locally with
            the automatic size, see :meth:`gen_gloops_sites`. If a sequence of
            sequences, use those gloops.
        grow_from : {"all", "any"}, optional
            Whether to generate gloops that originally contain all or just
            any of the target sites in ``where``. ``"alldangle"`` and
            ``"anydangle"`` are old names that also set
            ``allow_dangling=True``. The base sites are always included in all
            returned gloops, even if they were not part of the supplied or
            auto-generated cluster.
        allow_dangling : bool, optional
            Whether target sites can have fewer than two internal bonds in
            yielded regions.

        Returns
        -------
        tuple[frozenset[hashable]]
        """
        if tids is None and where is None:
            raise ValueError("Either `tids` or `where` must be supplied.")

        if grow_from in ("alldangle", "anydangle"):
            grow_from = grow_from.removesuffix("dangle")
            allow_dangling = True
        check_opt("grow_from", grow_from, ("all", "any"))

        if isinstance(gloops, (int, str)):
            max_size = gloops
            gloops = None
        else:
            max_size = None

        if strict_size is True:
            # filter out clusters larger than `max_size` once the target
            # sites are included, only possible if it is known up front
            if isinstance(max_size, int):
                strict_size = max_size
            else:
                warnings.warn(
                    "`strict_size=True` requires an integer `gloops` size, "
                    "since the size is otherwise only known once the gloops "
                    "are generated - ignoring. Supply an integer "
                    "`strict_size` to filter by a specific size.",
                )
                strict_size = False

        if info is None:
            info = {}

        if gloops is None:
            # auto generate gloops locally
            if where is not None:
                # sites given as coordinates
                r0 = frozenset(where)
                gloops = tuple(
                    self.gen_gloops_sites(
                        max_size=max_size,
                        sites=where,
                        grow_from=grow_from,
                        num_joins=num_joins,
                        allow_dangling=allow_dangling,
                    )
                )
            else:
                # sites given as tensor ids
                r0 = frozenset(tids)
                gloops = tuple(
                    self.gen_gloops(
                        max_size=max_size,
                        tids=tids,
                        grow_from=grow_from,
                        num_joins=num_joins,
                        allow_dangling=allow_dangling,
                    )
                )
        else:
            if tids:
                raise NotImplementedError(
                    "Supplying `tids` and `gloops` is not yet supported."
                )

            r0 = frozenset(where)

            # gloops already given, get the ones relevant to `where`
            gloops = tuple(gloops)

            if not gloops:
                # always include base sites
                gloops = (tuple(where),)

            if "lookup" in info and hash(gloops) == info["lookup_hash"]:
                # want to share info across different expectations and also
                # different sets of gloops -> but if the cluster set has
                # changed then "lookup" specifically is probably incomplete
                lookup = info["lookup"]
            else:
                # build cache of which coordinates are in which cluster to
                # avoid quadratic cluster checking cost doing every time
                lookup = {}
                for cluster in gloops:
                    for site in cluster:
                        lookup.setdefault(site, set()).add(cluster)

                info["lookup"] = lookup
                info["lookup_hash"] = hash(gloops)

            if grow_from == "all":
                # get all gloops which contain *all* sites in `where`
                gloops = set.intersection(*(lookup[coo] for coo in where))
            else:  # "any"
                # get all gloops which contain *any* site in `where`
                gloops = set.union(*(lookup[coo] for coo in where))

        if grow_from == "any":
            # gloops only guaranteed to include any 1 site from `where`
            #     -> always include base sites as its own region
            #     -> make sure every cluster includes base region
            clusters = (r0, *(r0.union(r) for r in gloops))
        else:
            # gloops guaranteed to include all sites from `where`, but might
            # not include the base region if its not a valid cluster on its own
            clusters = (r0, *map(frozenset, gloops))

        # remove duplicates, dangling regions can already yield r0
        clusters = tuple(dict.fromkeys(clusters))

        if strict_size:
            # only allow clusters below max_size *including* base region,
            # which is kept regardless of its size
            clusters = (
                r0,
                *(
                    r
                    for r in clusters
                    if (r != r0) and (len(r) <= strict_size)
                ),
            )

        return clusters


def gauge_product_boundary_vector(
    tn,
    tags,
    which="all",
    max_bond=1,
    smudge=1e-6,
    canonize_distance=0,
    select_local_distance=None,
    select_local_opts=None,
    **contract_around_opts,
):
    tids = tn._get_tids_from_tags(tags, which)

    # form the double layer tensor network - this is the TN we will
    #     generate the actual gauges with
    if select_local_distance is None:
        # use the whole tensor network ...
        outer_inds = tn.outer_inds()
        dtn = tn.H & tn
    else:
        # ... or just a local patch
        select_local_opts = ensure_dict(select_local_opts)
        ltn = tn._select_local_tids(
            tids,
            max_distance=select_local_distance,
            virtual=False,
            **select_local_opts,
        )
        outer_inds = ltn.outer_inds()
        dtn = ltn.H | ltn

    # get all inds in the tagged region
    region_inds = set.union(*(set(tn.tensor_map[tid].inds) for tid in tids))

    # contract all 'physical' indices so that we have a single layer TN
    #     outside region and double layer sandwich inside region
    for ix in outer_inds:
        if (ix in region_inds) or (ix not in dtn.ind_map):
            # 1st condition - don't contract region sandwich
            # 2nd condition - if local selecting, will get multibonds so
            #     some indices already contracted
            continue
        dtn.contract_ind(ix)

    # form the single layer boundary of double layer tagged region
    dtids = dtn._get_tids_from_tags(tags, which)
    dtn._contract_around_tids(
        dtids,
        min_distance=1,
        max_bond=max_bond,
        canonize_distance=canonize_distance,
        **contract_around_opts,
    )

    # select this boundary and compress to ensure it is a product operator
    dtn = dtn._select_without_tids(dtids, virtual=True)
    dtn.compress_all_(max_bond=1)
    dtn.squeeze_()

    # each tensor in the boundary should now have exactly two inds
    #     connecting to the top and bottom of the tagged region double
    #     layer. Iterate over these, inserting the gauge into the original
    #     tensor network that would turn each of these boundary tensors
    #     into identities.
    for t in dtn:
        (ix,) = [i for i in t.inds if i in region_inds]
        _, s, VH = do("linalg.svd", t.data)
        s = s + smudge
        G = do("reshape", s**0.5, (-1, 1)) * VH
        Ginv = dag(VH) * do("reshape", s**-0.5, (1, -1))

        tid_l, tid_r = sorted(tn.ind_map[ix], key=lambda tid: tid in tids)
        tn.tensor_map[tid_l].gate_(Ginv.T, ix)
        tn.tensor_map[tid_r].gate_(G, ix)

    return tn


def gloop_remove_dangling(sites, neighbors, where=()):
    """Given cluster ``sites`` and edges given by the ``neighbors``
    mapping, remove all sites that are not connected to at least two other
    sites, reducing it in this way to a generalised loop.

    Parameters
    ----------
    sites : sequence[hashable]
        The sites in the original cluster.
    neighbors : dict[hashable, sequence[hashable]]
        The neighbors of each site.
    where : sequence[hashable], optional
        The sites to keep, even if they are dangling.

    Returns
    -------
    frozenset[hashable]
    """
    region = set(sites)
    # TODO: count bonds not neighbors, to match how a gloop is defined,
    # which differs for multibonds and hyper indices
    while True:
        for site in region:
            # can only reduce non target sites
            if site not in where:
                num_neighbs = sum(nsite in region for nsite in neighbors[site])
                if num_neighbs < 2:
                    # dangling -> remove and start again
                    region.discard(site)
                    break
        else:
            # checked all without finding anything
            break

    return frozenset(region)


def sloop_remove_dangling(path, neighbor_inds, where_tids):
    loop = set(path)
    while True:
        for x in loop:
            if isinstance(x, int) and (x not in where_tids):
                ninds = [ix for ix in neighbor_inds[x] if ix in loop]
                if len(ninds) <= 1:
                    # dangling tid and index -> remove
                    loop.remove(x)
                    loop.difference_update(ninds)
                    # go back to beginning
                    break
        else:
            # checked all without finding anything
            break
    return frozenset(loop)


_VALID_GATE_PROPAGATE = {"sites", "register", False, True}
_LAZY_GATE_CONTRACT = {
    False,
    "split-gate",
    "swap-split-gate",
    "auto-split-gate",
}


def get_bra_inds(tn, where, *, warn=False):
    """Name the bra indices for sites ``where``. Replace a leading ``k`` with
    ``b``, e.g. ``"k1,2"`` becomes ``"b1,2"``. Otherwise prepend ``b``. If any
    name already exists in ``tn``, use unique names for all bra indices.

    Parameters
    ----------
    tn : TensorNetworkGenVector
        The tensor network the sites belong to.
    where : sequence[node]
        The sites to get bra indices for.
    warn : bool, optional
        Whether to warn when falling back to unique names. Only needed when
        the names are returned to the caller.

    Returns
    -------
    tuple[str]
    """
    kix = map(tn.site_ind, where)
    bix = tuple("b" + ix.removeprefix("k") for ix in kix)
    if any(ix in tn.ind_map for ix in bix):
        if warn:
            warnings.warn(
                f"The bra indices {bix} already exist in the tensor network, "
                "so using rand_uuid unique names instead."
            )
        bix = tuple(rand_uuid() for _ in bix)
    return bix


def contract_reduced_density_matrix(
    tn, k_inds, b_inds, *, normalized=True, get="matrix", **contract_opts
):
    """Contract a reduced density matrix network. Keep ket indices ``k_inds``
    and bra indices ``b_inds`` open. Return the form specified by ``get``.

    Parameters
    ----------
    tn : TensorNetwork
        The reduced density matrix tensor network, for example from
        :meth:`TensorNetworkGenVector.make_reduced_density_matrix`.
    k_inds : sequence[str]
        The ket indices.
    b_inds : sequence[str]
        The bra indices, in the same site order as ``k_inds``.
    normalized : bool or "return", optional
        Whether to normalize the result to unit trace. If "return", return
        the trace separately, without dividing by it. Ignored if ``get="tn"``,
        which returns the unnormalized network without a separate trace.
    get : {'matrix', 'array', 'tensor', 'tn'}, optional
        How to return the reduced density matrix:

        - 'matrix': a dense matrix, with the ket sites fused into rows
          and the bra sites fused into columns.
        - 'array': the raw array, with one axis per ket site then one
          axis per bra site.
        - 'tensor': a :class:`~quimb.tensor.tensor_core.Tensor` with the
          ket and bra indices.
        - 'tn': the uncontracted tensor network.

    contract_opts
        Supplied to
        :meth:`~quimb.tensor.tensor_core.TensorNetwork.contract`.

    Returns
    -------
    array or Tensor or TensorNetwork or (array, float) or (Tensor, float)
    """
    if get == "tn":
        return tn
    if get not in ("matrix", "array", "tensor"):
        raise ValueError(
            f"Unrecognized get: {get}, should be one of: "
            "'matrix', 'array', 'tensor', 'tn'."
        )

    k_inds, b_inds = tuple(k_inds), tuple(b_inds)
    rho = tn.contract(output_inds=k_inds + b_inds, **contract_opts)

    if normalized:
        nfactor = rho.trace(k_inds, b_inds)
        if normalized is True:
            rho = rho / nfactor

    if get == "matrix":
        rho = rho.to_dense(k_inds, b_inds)
    elif get == "array":
        rho = rho.data

    if normalized == "return":
        return rho, nfactor
    return rho


def rho_expectation(rho, G):
    """Compute ``tr(rho G)``. Both arrays can be matrices or have one axis per
    ket site followed by one per bra site.

    Parameters
    ----------
    rho : array_like
        The reduced density matrix.
    G : array_like
        The local operator.

    Returns
    -------
    scalar
    """
    ndim = do("ndim", rho)
    if do("ndim", G) != ndim:
        # match the matrix or per-site shape of rho
        G = do("reshape", G, rho.shape)
    n = ndim // 2
    return do(
        "tensordot",
        rho,
        G,
        axes=(tuple(range(2 * n)), tuple(range(n, 2 * n)) + tuple(range(n))),
    )


def partial_traces_from_environment(
    tn,
    wheres,
    ket,
    bra,
    environment,
    *,
    normalized=True,
    get="matrix",
    **contract_opts,
):
    """Compute reduced density matrices with a shared environment.
    The local ``ket`` and ``bra`` must cover all requested sites. The
    ``environment`` represents the rest of the norm network.

    Parameters
    ----------
    tn : TensorNetworkGenVector
        The state, used for the site indices and to name the bra indices.
    wheres : sequence[node or sequence[node]]
        The site or sites to keep for each reduced density matrix.
    ket, bra : TensorNetwork
        The local ket and bra tensors, with shared physical indices.
    environment : TensorNetwork
        The environment of ``ket`` and ``bra`` in the norm network.
    normalized : bool or "return", optional
        Whether to normalize each result to unit trace. If "return", give each
        as ``(rho, trace)`` without dividing by the trace. Ignored if
        ``get="tn"``, which returns the unnormalized network without a separate
        trace.
    get : {'matrix', 'array', 'tensor', 'tn'}, optional
        How to return each reduced density matrix, see
        :func:`contract_reduced_density_matrix`.
    contract_opts
        Supplied to
        :meth:`~quimb.tensor.tensor_core.TensorNetwork.contract`.

    Returns
    -------
    dict[node or tuple[node], array or Tensor or TensorNetwork]
    """
    rhos = {}
    for where in wheres:
        sites = (where,) if tn.has_site(where) else tuple(where)
        # cut the ket-bra bonds of the kept sites
        k_inds = tuple(map(tn.site_ind, sites))
        b_inds = get_bra_inds(tn, sites, warn=get in ("tensor", "tn"))
        bra_cut = bra.reindex(dict(zip(k_inds, b_inds)))
        rhos[where] = contract_reduced_density_matrix(
            ket | bra_cut | environment,
            k_inds,
            b_inds,
            normalized=normalized,
            get=get,
            **contract_opts,
        )
    return rhos


def expectations_from_rhos(terms, rhos, *, normalized=True, return_all=False):
    """Compute ``tr(rho G)`` for each operator in ``terms``. Read its reduced
    density matrix from the matching key in ``rhos``.

    Parameters
    ----------
    terms : dict[node or tuple[node], array_like]
        The local operators.
    rhos : dict[node or tuple[node], array_like]
        The reduced density matrix for each key of ``terms``, or
        ``(rho, trace)`` pairs if ``normalized="return"``.
    normalized : bool or "return", optional
        How ``rhos`` were normalized. If "return" and ``return_all=True``,
        give each term as ``(expec, trace)``, else divide by the trace.
    return_all : bool, optional
        Whether to return each expectation separately, or sum them all
        together (the default).

    Returns
    -------
    scalar or dict
    """
    expecs = {}
    for where, G in terms.items():
        if normalized == "return":
            rho, nfactor = rhos[where]
            expecs[where] = rho_expectation(rho, G), nfactor
        else:
            expecs[where] = rho_expectation(rhos[where], G)

    if return_all:
        return expecs

    if normalized == "return":
        return functools.reduce(
            add, (expec / nfactor for expec, nfactor in expecs.values())
        )
    return functools.reduce(add, expecs.values())


class TensorNetworkGenVector(TensorNetworkGen):
    """A tensor network which notionally has a single tensor and outer index
    per 'site', though these could be labelled arbitrarily and could also be
    linked in an arbitrary geometry by bonds.
    """

    _EXTRA_PROPS = (
        "_sites",
        "_site_tag_id",
        "_site_ind_id",
    )

    @property
    def site_ind_id(self):
        """The string specifier for the physical indices."""
        return self._site_ind_id

    def site_ind(self, site):
        return self.site_ind_id.format(site)

    @property
    def site_inds(self):
        """Return a tuple of all site indices."""
        if getattr(self, "_site_inds", None) is None:
            self._site_inds = tuple(map(self.site_ind, self.gen_site_coos()))
        return self._site_inds

    @property
    def site_inds_present(self):
        """All of the site inds still present in this tensor network."""
        return tuple(map(self.site_ind, self.gen_sites_present()))

    def reset_cached_properties(self):
        """Reset any cached properties, one should call this when changing the
        actual geometry of a TN inplace, for example.
        """
        self._site_inds = None
        return super().reset_cached_properties()

    def reindex_sites(self, new_id, where=None, inplace=False):
        """Modify the site indices for all or some tensors in this vector
        tensor network (without changing the ``site_ind_id``).

        Parameters
        ----------
        new_id : str
            A string with a format placeholder to accept a site, e.g. "ket{}".
        where : None or sequence
            Which sites to update the index labels on. If ``None`` (default)
            all sites.
        inplace : bool
            Whether to reindex in place.
        """
        if where is None:
            where = self.gen_sites_present()

        return self.reindex(
            {self.site_ind(x): new_id.format(x) for x in where},
            inplace=inplace,
        )

    reindex_sites_ = functools.partialmethod(reindex_sites, inplace=True)

    @site_ind_id.setter
    def site_ind_id(self, new_id):
        if self._site_ind_id != new_id:
            self.reindex_sites_(new_id)
            self._site_ind_id = new_id
            self._site_inds = None

    def reindex_all(self, new_id, inplace=False):
        """Reindex all physical sites and change the ``site_ind_id``."""
        tn = self if inplace else self.copy()
        tn.site_ind_id = new_id
        return tn

    reindex_all_ = functools.partialmethod(reindex_all, inplace=True)

    def gen_inds_from_coos(self, coos):
        """Generate the site inds corresponding to the given coordinates."""
        return map(self.site_ind, coos)

    def phys_dim(self, site=None):
        """Get the physical dimension of ``site``, defaulting to the first site
        if not specified.
        """
        if site is None:
            site = next(iter(self.gen_sites_present()))
        return self.ind_size(self.site_ind(site))

    def to_dense(
        self, *inds_seq, to_qarray=False, to_ket=None, **contract_opts
    ):
        """Contract this tensor network 'vector' into a dense array. By
        default, turn into a 'ket' ``qarray``, i.e. column vector of shape
        ``(d, 1)``.

        Parameters
        ----------
        inds_seq : sequence of sequences of str
            How to group the site indices into the dense array. By default,
            use a single group ordered like ``sites``, but only containing
            those sites which are still present.
        to_qarray : bool
            Whether to turn the dense array into a ``qarray``, if the backend
            would otherwise be ``'numpy'``.
        to_ket : None or str
            Whether to reshape the dense array into a ket (shape ``(d, 1)``
            array). If ``None`` (default), do this only if the ``inds_seq`` is
            not supplied.
        contract_opts
            Options to pass to
            :meth:`~quimb.tensor.tensor_core.TensorNetwork.contract`.

        Returns
        -------
        array
        """
        if not inds_seq:
            inds_seq = (self.site_inds_present,)
            if to_ket is None:
                to_ket = True

        x = TensorNetwork.to_dense(
            self, *inds_seq, to_qarray=to_qarray, **contract_opts
        )

        if to_ket:
            x = do("reshape", x, (-1, 1))

        return x

    to_qarray = functools.partialmethod(to_dense, to_qarray=True)

    def gate_with_op_lazy(
        self,
        A,
        transpose=False,
        inplace=False,
        inplace_op=False,
        **kwargs,
    ):
        r"""Act lazily with the operator tensor network ``A``, which should
        have matching structure, on this vector/state tensor network, like
        ``A @ x``. The returned tensor network will have the same structure as
        this one, but with the operator gated in lazily, i.e. uncontracted.

        .. math::

            | x \rangle \rightarrow A | x \rangle

        or (if ``transpose=True``):

        .. math::

            | x \rangle \rightarrow A^T | x \rangle

        Parameters
        ----------
        A : TensorNetworkGenOperator
            The operator tensor network to gate with, or apply to this tensor
            network.
        transpose : bool, optional
            Whether to contract the lower or upper indices of ``A`` with the
            site indices of ``x``. If ``False`` (the default), the lower
            indices of ``A`` will be contracted with the site indices of ``x``,
            if ``True`` the upper indices of ``A`` will be contracted with
            the site indices of ``x``, which is like applying ``A.T @ x``.
        inplace : bool, optional
            Whether to perform the gate operation inplace on this tensor
            network.
        inplace_op : bool, optional
            Whether to reindex the operator tensor network ``A`` inplace, a
            minor performance gain if you don't need to use ``A`` afterwards.

        Returns
        -------
        TensorNetworkGenVector
        """
        return tensor_network_apply_op_vec(
            A=A,
            x=self,
            which_A="upper" if transpose else "lower",
            contract=False,
            inplace=inplace,
            inplace_A=inplace_op,
            **kwargs,
        )

    gate_with_op_lazy_ = functools.partialmethod(
        gate_with_op_lazy, inplace=True
    )

    gate = tensor_network_ag_gate
    gate_ = functools.partialmethod(tensor_network_ag_gate, inplace=True)
    gate_simple = tensor_network_ag_gate_simple
    gate_simple_ = functools.partialmethod(
        tensor_network_ag_gate_simple, inplace=True
    )

    def gate_fit_local_(
        self,
        G,
        where,
        max_distance=1,
        mode="graphdistance",
        fillin=False,
        gauges=None,
        connect_path=True,
        **fit_opts,
    ):
        """Apply gate ``G`` to sites ``where`` by directly fitting a local
        patch of tensors, optionally gauging the boudary of this local patch
        first.

        Parameters
        ----------
        G : array_like
            The gate to be applied.
        where : node or sequence[node]
            The sites to apply the gate to.
        max_distance : int, optional
            The maximum distance from ``where`` to select tensors up to.
        mode : {'graphdistance', 'loopunion'}, optional
            How to select the local tensors, either by graph distance or by
            selecting the union of all loopy regions containing ``where``, of
            size up to ``max_distance``, ensuring no dangling tensors.
        fillin : bool or int, optional
            Whether to fill in the local patch with additional tensors, or not.
            ``fillin`` tensors are those connected by two or more bonds to the
            original local patch, the process is repeated int(fillin) times.
        gauges : dict[str, array_like], optional
            The store of gauge bonds, the keys being indices and the values
            being the vectors. Only bonds present in this dictionary will be
            used.
        connect_path : bool, optional
            If the sites in ``where `` are a non-adjacent pair, whether to set
            the initial patch as a path that connects them.
        fit_opts
            Supplied to
            :meth:`~quimb.tensor.tensor_core.TensorNetwork.fit`.
        """

        # select a local neighborhood of tensors
        tags = tuple(map(self.site_tag, where))
        tids = self._get_tids_from_tags(tags, "any")

        if connect_path and (len(tids) == 2):
            tids = self.get_path_between_tids(*tids).tids

        k = self._select_local_tids(
            tids,
            max_distance=max_distance,
            mode=mode,
            fillin=fillin,
            virtual=True,
        )

        if gauges:
            outer, inner = k.gauge_simple_insert(gauges)

        # target TN with gate applied
        Gk = k.gate(G, where)

        # perform fit!
        k.fit_(Gk, **fit_opts)

        # ungauge
        if gauges:
            k.gauge_simple_remove(outer, inner)

        if gauges is not None:
            k.gauge_all_simple_(gauges=gauges, touched_tids=tids)

    def make_reduced_density_matrix(
        self,
        where,
        allow_dangling=True,
        bra_ind_id=None,
        mangle_append="*",
        layer_tags=("KET", "BRA"),
    ):
        """Build a reduced density matrix as a tensor network. Supports
        internal and output indices shared by more than two tensors.

        Parameters
        ----------
        where : node or sequence[node]
            The sites to keep.
        allow_dangling : bool, optional
            Whether to allow dangling indices in the resulting density matrix.
            These are non-physical indices, that usually result from having
            cut a region of the tensor network.
        bra_ind_id : None, str or sequence[str], optional
            How to name the bra indices of ``where``. By default derive ``b``
            names from the ket indices, see :func:`get_bra_inds`. Supply a
            format string to generate them, or a sequence of str to use them
            directly.
        mangle_append : str, optional
            The string to append to indices that are not traced out.
        layer_tags : None, bool, int or tuple[str, str], optional
            Tags for the ket and bra layers, in that order. Use ``True`` or
            ``1`` for ``("KET", "BRA")``, or ``False``, ``0`` or ``None`` for
            no layer tags.
        """
        layer_tags = parse_layer_tags(layer_tags, create=True)
        if self.has_site(where):
            where = (where,)
        where = tuple(where)

        if bra_ind_id is None:
            bra_inds = get_bra_inds(self, where, warn=True)
        elif not isinstance(bra_ind_id, str):
            bra_inds = tuple(bra_ind_id)
        elif bra_ind_id.count("{}") > 1:
            bra_inds = [bra_ind_id.format(*coo) for coo in where]
        else:
            bra_inds = [bra_ind_id.format(coo) for coo in where]
        bra_map = dict(zip(map(self.site_ind, where), bra_inds))

        reindex_map = {}
        phys_inds = set()

        for coo in self.gen_site_coos():
            kix = self.site_ind(coo)
            if kix in bra_map:
                reindex_map[kix] = bra_map[kix]
            phys_inds.add(kix)

        for ix, tids in self.ind_map.items():
            if ix in phys_inds:
                # traced out or handled above
                continue

            if (len(tids) == 1) and allow_dangling:
                # dangling indices appear most often in cluster methods
                continue

            reindex_map[ix] = ix + mangle_append

        ket = self.copy()
        bra = self.reindex(reindex_map).conj_()

        if layer_tags:
            ket.add_tag(layer_tags[0])
            bra.add_tag(layer_tags[1])

        # index collisions already handled above
        return ket.combine(bra, virtual=True, check_collisions=False)

    def partial_trace_exact(
        self,
        where,
        optimize="auto-hq",
        normalized=True,
        rehearse=False,
        get="matrix",
        **contract_opts,
    ):
        """Compute the reduced density matrix at sites ``where`` by exactly
        contracting the full overlap tensor network.

        Parameters
        ----------
        where : node or sequence[node]
            The site or sites to keep.
        optimize : str or PathOptimizer, optional
            The contraction path optimizer to use, when exactly contracting the
            full tensor network.
        normalized : bool or "return", optional
            Whether to normalize the result. If "return", return the norm
            separately. Ignored if ``get="tn"``, which returns the unnormalized
            network without a separate trace.
        rehearse : bool, optional
            Whether to perform the computation or not, if ``True`` return a
            rehearsal info dict.
        get : {'matrix', 'array', 'tensor', 'tn'}, optional
            How to return the reduced density matrix:

            - 'matrix': a dense matrix, with the ket sites fused into rows
              and the bra sites fused into columns.
            - 'array': the raw array, with one axis per ket site then one
              axis per bra site.
            - 'tensor': a :class:`~quimb.tensor.tensor_core.Tensor` with the
              ket and bra indices.
            - 'tn': the uncontracted tensor network.

        Returns
        -------
        array or Tensor or TensorNetwork or dict or (array, float) or
        (Tensor, float)
        """
        if self.has_site(where):
            where = (where,)

        k_inds = tuple(map(self.site_ind, where))
        b_inds = get_bra_inds(
            self, where, warn=bool(rehearse) or (get in ("tensor", "tn"))
        )
        tn = self.make_reduced_density_matrix(where, bra_ind_id=b_inds)

        if rehearse:
            return _handle_rehearse(
                rehearse, tn, optimize, output_inds=k_inds + b_inds
            )

        return contract_reduced_density_matrix(
            tn,
            k_inds,
            b_inds,
            normalized=normalized,
            get=get,
            optimize=optimize,
            **contract_opts,
        )

    def compute_partial_traces_exact(
        self,
        wheres,
        optimize="auto-hq",
        *,
        normalized=True,
        get="matrix",
        rehearse=False,
        executor=None,
        progbar=False,
        **contract_opts,
    ):
        """Compute reduced density matrices for several sets of sites. Contract
        the full overlap network separately for each with
        :meth:`partial_trace_exact`.

        Parameters
        ----------
        wheres : sequence[node or sequence[node]]
            The site or sites to keep for each reduced density matrix.
        optimize : str or PathOptimizer, optional
            The contraction path optimizer to use, when exactly contracting the
            full tensor network.
        normalized : bool or "return", optional
            Whether to normalize each result. If "return", give each as
            ``(rho, trace)`` without dividing by the trace. Ignored if
            ``get="tn"``, which returns the unnormalized network without a
            separate trace.
        get : {'matrix', 'array', 'tensor', 'tn'}, optional
            How to return each reduced density matrix, see
            :meth:`partial_trace_exact`.
        rehearse : bool, optional
            If ``True``, return contraction information for each set of sites
            without contracting.
        executor : Executor, optional
            Compute the reduced density matrices in parallel with this
            executor.
        progbar : bool, optional
            Whether to show a progress bar.
        contract_opts
            Supplied to
            :meth:`~quimb.tensor.tensor_core.TensorNetwork.contract`.

        Returns
        -------
        dict[node or tuple[node], array or Tensor or TensorNetwork]
        """
        return _compute_expecs_maybe_in_parallel(
            fn=_tn_partial_trace_exact,
            tn=self,
            terms=dict.fromkeys(wheres),
            return_all=True,
            executor=executor,
            progbar=progbar,
            optimize=optimize,
            normalized=normalized,
            get=get,
            rehearse=rehearse,
            **contract_opts,
        )

    def local_expectation_exact(
        self,
        G,
        where,
        optimize="auto-hq",
        normalized=True,
        rehearse=False,
        **contract_opts,
    ):
        """Compute the local expectation of operator ``G`` at sites ``where``
        by exactly contracting the full overlap tensor network.

        Parameters
        ----------
        G : array_like
            The operator to compute the expectation of.
        where : node or sequence[node]
            The site or sites to compute the expectation at.
        optimize : str or PathOptimizer, optional
            The contraction path optimizer to use, when exactly contracting the
            full tensor network.
        normalized : bool or "return", optional
            Whether to normalize the result. If "return", return the norm
            separately.
        rehearse : bool, optional
            Whether to perform the computation or not, if ``True`` return a
            rehearsal info dict.
        contract_opts
            Supplied to
            :meth:`~quimb.tensor.tensor_core.TensorNetwork.contract`.

        Returns
        -------
        float or (float, float)
        """
        rho = self.partial_trace_exact(
            where=where,
            optimize=optimize,
            rehearse=rehearse,
            normalized=normalized,
            get="array",
            **contract_opts,
        )

        if rehearse:
            # immediately return the info dict
            return rho

        if normalized == "return":
            # separate out the norm
            rho, nfactor = rho
            return rho_expectation(rho, G), nfactor

        return rho_expectation(rho, G)

    def compute_local_expectation_exact(
        self,
        terms,
        optimize="auto-hq",
        *,
        normalized=True,
        return_all=False,
        rehearse=False,
        executor=None,
        progbar=False,
        **contract_opts,
    ):
        """Compute the local expectations of many operators,
        by exactly contracting the full overlap tensor network.

        Parameters
        ----------
        terms : dict[node or (node, node), array_like]
            The terms to compute the expectation of, with keys being the sites
            and values being the local operators.
        optimize : str or PathOptimizer, optional
            The contraction path optimizer to use, when exactly contracting the
            full tensor network.
        normalized : bool or "return", optional
            Normalize each expectation by its trace. If "return", return
            ``(expec, trace)`` pairs with ``return_all=True``, or sum the
            normalized values with ``return_all=False``.
        return_all : bool, optional
            Whether to return all results, or just the summed expectation.
        rehearse : {False, 'tn', 'tree', True}, optional
            Whether to perform the computations or not:

            - ``False``: perform the computation.
            - ``'tn'``: return the tensor networks of each local expectation,
              without running the path optimizer.
            - ``'tree'``: run the path optimizer and return the
              ``cotengra.ContractonTree`` for each local expectation.
            - ``True``: run the path optimizer and return the ``PathInfo`` for
              each local expectation.

        executor : Executor, optional
            If supplied compute the terms in parallel using this executor.
        progbar : bool, optional
            Whether to show a progress bar.
        contract_opts
            Supplied to
            :meth:`~quimb.tensor.tensor_core.TensorNetwork.contract`.

        Returns
        -------
        expecs : float or dict[node or (node, node), float]
            If ``return_all==False``, return the summed expectation value of
            the given terms. Otherwise, return a dictionary mapping each term's
            location to the expectation value.
        """
        return _compute_expecs_maybe_in_parallel(
            fn=_tn_local_expectation_exact,
            tn=self,
            terms=terms,
            return_all=return_all,
            executor=executor,
            progbar=progbar,
            optimize=optimize,
            normalized=normalized,
            rehearse=rehearse,
            **contract_opts,
        )

    def get_cluster(
        self,
        where,
        gauges=None,
        max_distance=0,
        mode="graphdistance",
        fillin=0,
        grow_from="all",
        smudge=1e-12,
        power=1.0,
    ):
        """Get the wavefunction cluster tensor network for the sites
        surrounding ``where``, potentially gauging the region with the simple
        update style bond gauges in ``gauges``.

        Parameters
        ----------
        where : sequence[node]
            The sites around which to form the cluster.
        gauges : dict[str, array_like], optional
            The store of gauge bonds, the keys being indices and the values
            being the vectors. Only bonds present in this dictionary will be
            used.
        max_distance : int, optional
            The maximum graph distance to include tensors neighboring ``where``
            when computing the expectation. The default 0 means only the
            tensors at sites ``where`` are used, 1 includes their direct
            neighbors, etc.
        mode : {'graphdistance', 'loopunion'}, optional
            How to select the local tensors, either by graph distance or by
            selecting the union of all loopy regions containing ``where``, of
            size up to ``max_distance``, ensuring no dangling tensors.
        fillin : bool or int, optional
            When selecting the local tensors, whether and how many times to
            'fill-in' corner tensors attached multiple times to the local
            region. On a lattice this fills in the corners. See
            :meth:`~quimb.tensor.tensor_core.TensorNetwork.select_local`.
        grow_from : {"all", "any"}, optional
            If mode is 'loopunion', whether each loop should contain *all* of
            the initial tagged tensors, or just *any* of them (generating a
            larger region).
        smudge : float, optional
            A small value, relative to the largest gauge value, to add before
            multiplying the gauges in and inverting them.
        power : float, optional
            The power to raise the singular values to before multiplying them
            in and inverting them.

        Returns
        -------
        TensorNetworkGenVector
        """
        # select a local neighborhood of tensor tids
        tids = self._get_tids_from_tags(
            tuple(map(self.site_tag, where)), "any"
        )

        if len(tids) == 2:
            # connect the sites up
            tids = self.get_path_between_tids(*tids).tids

        # select the local patch!
        k = self._select_local_tids(
            tids,
            max_distance=max_distance,
            mode=mode,
            fillin=fillin,
            grow_from=grow_from,
            virtual=False,
        )

        if gauges is not None:
            # gauge the region with simple update style bond gauges
            k.gauge_simple_insert(gauges, smudge=smudge, power=power)

        return k

    def partial_trace_cluster(
        self,
        where,
        gauges=None,
        optimize="auto-hq",
        normalized=True,
        max_distance=0,
        mode="graphdistance",
        fillin=0,
        grow_from="all",
        smudge=1e-12,
        power=1.0,
        get="matrix",
        rehearse=False,
        **contract_opts,
    ):
        """Compute the approximate reduced density matrix at sites ``where`` by
        contracting a local cluster of tensors, potentially gauging the region
        with the simple update style bond gauges in ``gauges``.

        Parameters
        ----------
        where : node or sequence[node]
            The site or sites to keep.
        gauges : dict[str, array_like], optional
            The store of gauge bonds, the keys being indices and the values
            being the vectors. Only bonds present in this dictionary will be
            used.
        optimize : str or PathOptimizer, optional
            The contraction path optimizer to use, when exactly contracting the
            local tensors.
        normalized : bool or "return", optional
            Whether to normalize the result. If "return", return the norm
            separately. Ignored if ``get="tn"``, which returns the unnormalized
            network without a separate trace.
        max_distance : int, optional
            The maximum graph distance to include tensors neighboring ``where``
            when computing the expectation. The default 0 means only the
            tensors at sites ``where`` are used, 1 includes there direct
            neighbors, etc.
        mode : {'graphdistance', 'loopunion'}, optional
            How to select the local tensors, either by graph distance or by
            selecting the union of all loopy regions containing ``where``, of
            size up to ``max_distance``, ensuring no dangling tensors.
        fillin : bool or int, optional
            When selecting the local tensors, whether and how many times to
            'fill-in' corner tensors attached multiple times to the local
            region. On a lattice this fills in the corners. See
            :meth:`~quimb.tensor.tensor_core.TensorNetwork.select_local`.
        grow_from : {"all", "any"}, optional
            If mode is 'loopunion', whether each loop should contain *all* of
            the initial tagged tensors, or just *any* of them (generating a
            larger region).
        smudge : float, optional
            A small value, relative to the largest gauge value, to add before
            multiplying the gauges in and inverting them.
        power : float, optional
            The power to raise the singular values to before multiplying them
            in and inverting them.
        get : {'matrix', 'array', 'tensor', 'tn'}, optional
            How to return the reduced density matrix:

            - 'matrix': a dense matrix, with the ket sites fused into rows
              and the bra sites fused into columns.
            - 'array': the raw array, with one axis per ket site then one
              axis per bra site.
            - 'tensor': a :class:`~quimb.tensor.tensor_core.Tensor` with the
              ket and bra indices.
            - 'tn': the uncontracted tensor network.

        rehearse : bool, optional
            Whether to perform the computation or not, if ``True`` return a
            rehearsal info dict.
        contract_opts
            Supplied to
            :meth:`~quimb.tensor.tensor_core.TensorNetwork.contract`.
        """
        if self.has_site(where):
            where = (where,)

        k = self.get_cluster(
            where,
            gauges=gauges,
            max_distance=max_distance,
            mode=mode,
            fillin=fillin,
            grow_from=grow_from,
            smudge=smudge,
            power=power,
        )

        return k.partial_trace_exact(
            where=where,
            optimize=optimize,
            normalized=normalized,
            rehearse=rehearse,
            get=get,
            **contract_opts,
        )

    def compute_partial_traces_cluster(
        self,
        wheres,
        *,
        max_distance=0,
        mode="graphdistance",
        fillin=0,
        grow_from="all",
        normalized=True,
        get="matrix",
        gauges=None,
        smudge=1e-12,
        power=1.0,
        optimize="auto-hq",
        rehearse=False,
        executor=None,
        progbar=False,
        **contract_opts,
    ):
        """Compute approximate reduced density matrices for sets of sites.
        Contract a local cluster for each with :meth:`partial_trace_cluster`.
        Supply ``gauges`` to include bond weights on the cluster boundary.

        Parameters
        ----------
        wheres : sequence[node or sequence[node]]
            The site or sites to keep for each reduced density matrix.
        max_distance : int, optional
            The maximum graph distance to include tensors neighboring each
            ``where``, see :meth:`partial_trace_cluster`.
        mode : {'graphdistance', 'loopunion'}, optional
            How to select the local tensors, see
            :meth:`partial_trace_cluster`.
        fillin : bool or int, optional
            Whether and how many times to 'fill-in' corner tensors attached
            multiple times to the local region.
        grow_from : {"all", "any"}, optional
            If mode is 'loopunion', whether each loop should contain *all* of
            the initial tagged tensors, or just *any* of them.
        normalized : bool or "return", optional
            Whether to normalize each result. If "return", give each as
            ``(rho, trace)`` without dividing by the trace. Ignored if
            ``get="tn"``, which returns the unnormalized network without a
            separate trace.
        get : {'matrix', 'array', 'tensor', 'tn'}, optional
            How to return each reduced density matrix, see
            :meth:`partial_trace_exact`.
        gauges : dict[str, array_like], optional
            The store of gauge bonds, the keys being indices and the values
            being the vectors. Only bonds present in this dictionary will be
            used.
        smudge : float, optional
            A small value to add to the gauges before multiplying them in.
        power : float, optional
            The power to raise the gauges to before multiplying them in.
        optimize : str or PathOptimizer, optional
            The contraction path optimizer to use, when exactly contracting the
            local tensors.
        rehearse : bool, optional
            If ``True``, return contraction information for each set of sites
            without contracting.
        executor : Executor, optional
            Compute the reduced density matrices in parallel with this
            executor.
        progbar : bool, optional
            Whether to show a progress bar.
        contract_opts
            Supplied to
            :meth:`~quimb.tensor.tensor_core.TensorNetwork.contract`.

        Returns
        -------
        dict[node or tuple[node], array or Tensor or TensorNetwork]
        """
        return _compute_expecs_maybe_in_parallel(
            fn=_tn_partial_trace_cluster,
            tn=self,
            terms=dict.fromkeys(wheres),
            return_all=True,
            executor=executor,
            progbar=progbar,
            max_distance=max_distance,
            mode=mode,
            fillin=fillin,
            grow_from=grow_from,
            normalized=normalized,
            get=get,
            gauges=gauges,
            smudge=smudge,
            power=power,
            optimize=optimize,
            rehearse=rehearse,
            **contract_opts,
        )

    def local_expectation_cluster(
        self,
        G,
        where,
        normalized=True,
        max_distance=0,
        mode="graphdistance",
        fillin=False,
        grow_from="all",
        gauges=None,
        smudge=1e-12,
        power=1.0,
        optimize="auto-hq",
        max_bond=None,
        rehearse=False,
        **contract_opts,
    ):
        r"""Approximately compute a single local expectation value of the gate
        ``G`` at sites ``where``, either treating the environment beyond
        ``max_distance`` as the identity, or using simple update style bond
        gauges as supplied in ``gauges``.

        This selects a local neighbourhood of tensors up to distance
        ``max_distance`` away from ``where``, then traces over dangling bonds
        after potentially inserting the bond gauges, to form an approximate
        version of the reduced density matrix.

        .. math::

            \langle \psi | G | \psi \rangle
            \approx
            \frac{
            \mathrm{Tr} [ G \tilde{\rho}_\mathrm{where} ]
            }{
            \mathrm{Tr} [ \tilde{\rho}_\mathrm{where} ]
            }

        assuming ``normalized==True``.

        Parameters
        ----------
        G : array_like
            The gate to compute the expecation of.
        where : node or sequence[node]
            The sites to compute the expectation at.
        normalized : bool or "return", optional
            Normalize the expectation by its local trace. With
            ``max_bond=None``, also accept "return" to give ``(expec, trace)``
            without dividing by the trace.
        max_distance : int, optional
            The maximum graph distance to include tensors neighboring ``where``
            when computing the expectation. The default 0 means only the
            tensors at sites ``where`` are used, 1 includes there direct
            neighbors, etc.
        mode : {'graphdistance', 'loopunion'}, optional
            How to select the local tensors, either by graph distance or by
            selecting the union of all loopy regions containing ``where``, of
            size up to ``max_distance``, ensuring no dangling tensors.
        fillin : bool or int, optional
            When selecting the local tensors, whether and how many times to
            'fill-in' corner tensors attached multiple times to the local
            region. On a lattice this fills in the corners. See
            :meth:`~quimb.tensor.tensor_core.TensorNetwork.select_local`.
        grow_from : {"all", "any"}, optional
            If mode is 'loopunion', whether each loop should contain *all* of
            the initial tagged tensors, or just *any* of them (generating a
            larger region).
        gauges : dict[str, array_like], optional
            The store of gauge bonds, the keys being indices and the values
            being the vectors. Only bonds present in this dictionary will be
            used.
        smudge : float, optional
            A small value to add to the gauges before multiplying them in.
        power : float, optional
            The power to raise the gauges to before multiplying them in.
        optimize : str or PathOptimizer, optional
            The contraction path optimizer to use, when exactly contracting the
            local tensors.
        max_bond : None or int, optional
            If specified, use compressed contraction.
        rehearse : {False, 'tn', 'tree', True}, optional
            Whether to perform the computations or not:

            - ``False``: perform the computation.
            - ``'tn'``: return the tensor networks of each local expectation,
              without running the path optimizer.
            - ``'tree'``: run the path optimizer and return the
              ``cotengra.ContractonTree`` for each local expectation.
            - ``True``: run the path optimizer and return the ``PathInfo`` for
              each local expectation.

        Returns
        -------
        expectation : float
        """
        if self.has_site(where):
            where = (where,)

        k = self.get_cluster(
            where,
            gauges=gauges,
            max_distance=max_distance,
            mode=mode,
            fillin=fillin,
            grow_from=grow_from,
            smudge=smudge,
            power=power,
        )

        if max_bond is not None:
            # use the generic contraction algorithm
            return TensorNetworkGenVector.local_expectation(
                k,
                G=G,
                where=where,
                max_bond=max_bond,
                optimize=optimize,
                normalized=normalized,
                rehearse=rehearse,
                **contract_opts,
            )

        return k.local_expectation_exact(
            G=G,
            where=where,
            optimize=optimize,
            normalized=normalized,
            rehearse=rehearse,
            **contract_opts,
        )

    local_expectation_simple = deprecated(
        local_expectation_cluster,
        "local_expectation_simple",
        "local_expectation_cluster",
    )

    def compute_local_expectation_cluster(
        self,
        terms,
        *,
        max_distance=0,
        mode="graphdistance",
        fillin=False,
        grow_from="all",
        normalized=True,
        gauges=None,
        smudge=1e-12,
        power=1.0,
        optimize="auto-hq",
        max_bond=None,
        return_all=False,
        rehearse=False,
        executor=None,
        progbar=False,
        **contract_opts,
    ):
        r"""Compute all local expectations of the given terms, either treating
        the environment beyond ``max_distance`` as the identity, or using
        simple update style bond gauges as supplied in ``gauges``.

        This selects a local neighbourhood of tensors up to distance
        ``max_distance`` away from each term's sites, then traces over
        dangling bonds after potentially inserting the bond gauges, to form
        an approximate version of the reduced density matrix.

        .. math::

            \sum_\mathrm{i}
            \langle \psi | G_\mathrm{i} | \psi \rangle
            \approx
            \sum_\mathrm{i}
            \frac{
            \mathrm{Tr} [ G_\mathrm{i} \tilde{\rho}_\mathrm{i} ]
            }{
            \mathrm{Tr} [ \tilde{\rho}_\mathrm{i} ]
            }

        assuming ``normalized==True``.

        Parameters
        ----------
        terms : dict[node or (node, node), array_like]
            The terms to compute the expectation of, with keys being the sites
            and values being the local operators.
        max_distance : int, optional
            The maximum graph distance to include tensors neighboring ``where``
            when computing the expectation. The default 0 means only the
            tensors at sites ``where`` are used, 1 includes there direct
            neighbors, etc.
        mode : {'graphdistance', 'loopunion'}, optional
            How to select the local tensors, either by graph distance or by
            selecting the union of all loopy regions containing ``where``, of
            size up to ``max_distance``, ensuring no dangling tensors.
        fillin : bool or int, optional
            When selecting the local tensors, whether and how many times to
            'fill-in' corner tensors attached multiple times to the local
            region. On a lattice this fills in the corners. See
            :meth:`~quimb.tensor.tensor_core.TensorNetwork.select_local`.
        grow_from : {"all", "any"}, optional
            If mode is 'loopunion', whether each loop should contain *all* of
            the initial tagged tensors, or just *any* of them (generating a
            larger region).
        normalized : bool or "return", optional
            Normalize each expectation by its local trace. With
            ``max_bond=None``, also accept "return": return ``(expec, trace)``
            pairs if ``return_all=True``, otherwise sum the normalized values.
        gauges : dict[str, array_like], optional
            The store of gauge bonds, the keys being indices and the values
            being the vectors. Only bonds present in this dictionary will be
            used.
        smudge : float, optional
            A small value to add to the gauges before multiplying them in.
        power : float, optional
            The power to raise the gauges to before multiplying them in.
        optimize : str or PathOptimizer, optional
            The contraction path optimizer to use, when exactly contracting the
            local tensors.
        max_bond : None or int, optional
            If specified, use compressed contraction.
        return_all : bool, optional
            Whether to return all results, or just the summed expectation.
        rehearse : {False, 'tn', 'tree', True}, optional
            Whether to perform the computations or not:

            - ``False``: perform the computation.
            - ``'tn'``: return the tensor networks of each local expectation,
              without running the path optimizer.
            - ``'tree'``: run the path optimizer and return the
              ``cotengra.ContractonTree`` for each local expectation.
            - ``True``: run the path optimizer and return the ``PathInfo`` for
              each local expectation.

        executor : Executor, optional
            If supplied compute the terms in parallel using this executor.
        progbar : bool, optional
            Whether to show a progress bar.
        contract_opts
            Supplied to
            :meth:`~quimb.tensor.tensor_core.TensorNetwork.contract`.

        Returns
        -------
        expecs : float or dict[node or (node, node), float]
            If ``return_all==False``, return the summed expectation value of
            the given terms. Otherwise, return a dictionary mapping each term's
            location to the expectation value.
        """
        return _compute_expecs_maybe_in_parallel(
            fn=_tn_local_expectation_cluster,
            tn=self,
            terms=terms,
            return_all=return_all,
            executor=executor,
            progbar=progbar,
            normalized=normalized,
            max_distance=max_distance,
            mode=mode,
            fillin=fillin,
            grow_from=grow_from,
            gauges=gauges,
            smudge=smudge,
            power=power,
            optimize=optimize,
            rehearse=rehearse,
            max_bond=max_bond,
            **contract_opts,
        )

    compute_local_expectation_simple = deprecated(
        compute_local_expectation_cluster,
        "compute_local_expectation_simple",
        "compute_local_expectation_cluster",
    )

    def local_expectation_sloop_expand(
        self,
        G,
        where,
        sloops=None,
        *,
        gauges,
        num_joins=1,
        grow_from="all",
        strict_size=False,
        intersect=False,
        autocomplete=True,
        autoreduce=True,
        combine="prod",
        normalized=True,
        info=None,
        optimize="auto",
        tn_cache_maxsize=512,
        progbar=False,
        **contract_opts,
    ):
        """Compute the expectation of operator ``G`` at site(s) ``where`` by
        expanding the expectation in terms of loops of tensors.

        Parameters
        ----------
        G : array_like
            The operator to compute the expectation of.
        where : node or sequence[node]
            The sites to compute the expectation at.
        sloops : None or sequence[NetworkPath], optional
            The loops to use. If an integer, all loops up to and including that
            length will be used if the loop passes through all sites in
            ``where``. If ``None`` the maximum loop length is set as the
            shortest loop found. If an explicit set of loops is given, only
            these loops are considered, but only if they pass through all sites
            in ``where``, and ``intersect`` is ignored.
        gauges : dict[str, array_like]
            The store of gauge bonds, the keys being indices and the values
            being the vectors. Only bonds present in this dictionary will be
            gauged. The expansion assumes these are converged.
        intersect : bool, optional
            If ``loops`` is not an explicit set of loops, whether to consider
            self intersecting loops in the search for loops passing through
            ``where``.
        normalized : bool or "local", optional
            Whether to normalize the result. If "local" each loop term is
            normalized separately. If ``True`` each term is normalized using
            a loop expansion estimate of the norm. If ``False`` no
            normalization is performed.
        optimize : str or PathOptimizer, optional
            The contraction path optimizer to use.
        info : dict, optional
            A dictionary to store intermediate results in to avoid recomputing
            them. This is useful when computing various expectations with
            different sets of loops. This should only be reused when both the
            tensor network and gauges remain the same.
        tn_cache_maxsize : int, optional
            The maximum size of the cache for the locally gauged tensor
            networks used in computing the local expectations.
        contract_opts
            Supplied to
            :meth:`~quimb.tensor.tensor_core.TensorNetwork.contract`.

        Returns
        -------
        expec : scalar
        """
        from quimb.tensor.belief_propagation import gen_region_counts

        info = info if info is not None else {}
        info.setdefault("tns", LRU(tn_cache_maxsize))
        info.setdefault("expecs", {})

        sloops = self.get_local_sloops(
            where=where,
            sloops=sloops,
            num_joins=num_joins,
            intersect=intersect,
            grow_from=grow_from,
            strict_size=strict_size,
            info=info,
        )

        if autoreduce:
            where_tags = tuple(map(self.site_tag, where))
            where_tids = self._get_tids_from_tags(where_tags, "any")
            try:
                neighbor_inds = info["neighbor_inds"]
            except KeyError:
                neighbor_inds = info["neighbor_inds"] = {
                    tid: t.inds for tid, t in self.tensor_map.items()
                }
        else:
            neighbor_inds = where_tids = None

        expecs = []
        norms = []
        counts = []

        loop_counts = gen_region_counts(sloops, autocomplete=autocomplete)
        if progbar:
            loop_counts = Progbar(loop_counts)

        for loop, C in loop_counts:
            if autoreduce:
                # check if we can map loop to a smaller cluster
                # this is only valid at a BP fixed point
                loop = sloop_remove_dangling(loop, neighbor_inds, where_tids)

            try:
                # have already computed this term in a different expectation
                # e.g. with different set of loops
                expec_loop, norm_loop = info["expecs"][loop, where]
            except KeyError:
                # get the gauged loop tn
                try:
                    tnl = info["tns"][loop]
                except KeyError:
                    tnl = self.select_path(loop, gauges=gauges)
                    info["tns"][loop] = tnl

                # compute the expectation with exact contraction
                expec_loop, norm_loop = tnl.local_expectation_exact(
                    G,
                    where,
                    normalized="return",
                    optimize=optimize,
                    **contract_opts,
                )
                # store for efficient calls with multiply loop sets
                info["expecs"][loop, where] = expec_loop, norm_loop

            expecs.append(expec_loop)
            norms.append(norm_loop)
            counts.append(C)

        return _combine_expansion_expectations(
            expecs, counts, norms, combine=combine, normalized=normalized
        )

    def compute_local_expectation_sloop_expand(
        self,
        terms,
        sloops=None,
        *,
        gauges,
        num_joins=1,
        grow_from="all",
        strict_size=False,
        intersect=False,
        autocomplete=True,
        autoreduce=True,
        combine="prod",
        normalized=True,
        info=None,
        return_all=False,
        optimize="auto",
        executor=None,
        progbar=False,
        **contract_opts,
    ):
        info = info if info is not None else {}

        if (sloops is None) or isinstance(sloops, int):
            sloops = tuple(
                self.gen_sloops(
                    sloops,
                    num_joins=num_joins,
                    intersect=intersect,
                )
            )

        return _compute_expecs_maybe_in_parallel(
            fn=_tn_local_expectation_sloop_expand,
            tn=self,
            terms=terms,
            sloops=sloops,
            gauges=gauges,
            grow_from=grow_from,
            strict_size=strict_size,
            autocomplete=autocomplete,
            autoreduce=autoreduce,
            combine=combine,
            normalized=normalized,
            info=info,
            return_all=return_all,
            optimize=optimize,
            executor=executor,
            progbar=progbar,
            **contract_opts,
        )

    def local_expectation_gloop_expand(
        self,
        G,
        where,
        gloops=None,
        *,
        gauges,
        combine="prod",
        normalized=True,
        autocomplete=True,
        autoreduce=True,
        grow_from="all",
        num_joins=1,
        strict_size=False,
        optimize="auto",
        info=None,
        tn_cache_maxsize=512,
        progbar=False,
        allow_dangling=True,
        **contract_opts,
    ):
        """Compute the expectation of operator ``G`` at site(s) ``where`` by
        expanding the expectation in terms of generalized loops of tensors.

        Parameters
        ----------
        G : array_like
            The operator to compute the expectation of.
        where : node or sequence[node]
            The sites to compute the expectation at.
        gloops : None, int, "min" or sequence[sequence[node]], optional
            The generalized loops to use. If an integer, generate loops up to
            and including this size. If ``None``, grow them until every site
            appears in at least one loop and use that size, or if ``"min"``,
            until the first valid loop is found. If an explicit set of loops
            is given, use only those.
        gauges : dict[str, array_like]
            The store of gauge bonds, the keys being indices and the values
            being the vectors. Only bonds present in this dictionary will be
            gauged. The expansion assumes these are converged.
        combine : {"prod", "sum"}, optional
            How to combine the local expectations of each cluster.
        normalized : bool, "prod", "local" or "separate", "global", optional
            Whether and how to normalize the result.

            - True: uses "prod" if combine="prod", "local" if combine="sum".
            - "prod": shorthand for ``combine="prod"`` and ``normalized=True``.
            - "local": each cluster within a term is normalized separately.
            - "separate": the expectation and normalization are computed
              separately and then combined for each term.

        autocomplete : bool, optional
            Whether to automatically complete the local region graph by adding
            all required intersecting regions automatically.
        autoreduce : bool, optional
            Whether to reduce any clusters with dangling bonds (which can
            still be generated as intersecting regions of loops) to generalized
            loops with dangling bonds removed. Should only be used at a BP
            fixed point.
        grow_from : {"all", "any"}, optional
            If auto generating loops, whether generate only those which contain
            *all* sites in the term, or just *any*. The loops generated by
            "any" are a superset of those generated by "all", giving a more
            accurate estimate.
        allow_dangling : bool, optional
            Whether target sites can have fewer than two internal bonds in
            yielded regions. An automatic size is still taken from
            non-dangling loops.
        optimize : str or PathOptimizer, optional
            The contraction path optimizer to use.
        info : dict, optional
            A dictionary to store intermediate results in to avoid recomputing
            them. This is useful when computing various expectations with
            different sets of loops. This should only be reused when both the
            tensor network and gauges remain the same.
        tn_cache_maxsize : int, optional
            The maximum size of the cache for the locally gauged tensor
            networks used in computing the local expectations.
        contract_opts
            Supplied to
            :meth:`~quimb.tensor.tensor_core.TensorNetwork.contract`.

        Returns
        -------
        expec : scalar
        """
        from quimb.tensor.belief_propagation import gen_region_counts

        info = info if info is not None else {}
        info.setdefault("tns", LRU(tn_cache_maxsize))
        info.setdefault("expecs", {})

        gloops = self.get_local_gloops(
            where=where,
            gloops=gloops,
            grow_from=grow_from,
            num_joins=num_joins,
            strict_size=strict_size,
            info=info,
            allow_dangling=allow_dangling,
        )

        if autoreduce:
            try:
                neighbors = info["neighbors"]
            except KeyError:
                neighbors = info["neighbors"] = self.get_site_neighbor_map()
        else:
            neighbors = None

        expecs = []
        norms = []
        counts = []

        region_counts = gen_region_counts(gloops, autocomplete=autocomplete)
        if progbar:
            region_counts = Progbar(region_counts)

        for r, C in region_counts:
            if autoreduce:
                # check if we can map cluster to a smaller generalized loop
                # this is only valid at a BP fixed point
                r = gloop_remove_dangling(r, neighbors, where)

            try:
                # have already computed this term in a different expectation
                # e.g. with different set of gloops
                expec_r, norm_r = info["expecs"][r, where]
            except KeyError:
                # get the gauged cluster tn
                try:
                    tnr = info["tns"][r]
                except KeyError:
                    tags = tuple(map(self.site_tag, r))
                    # take copy as inserting gauges
                    tnr = self.select_any(tags, virtual=False)
                    tnr.gauge_simple_insert(gauges)
                    info["tns"][r] = tnr

                # compute the expectation with exact contraction
                expec_r, norm_r = tnr.local_expectation_exact(
                    G,
                    where,
                    normalized="return",
                    optimize=optimize,
                    **contract_opts,
                )
                # store for efficient calls with multiple cluster sets
                info["expecs"][r, where] = expec_r, norm_r

            expecs.append(expec_r)
            norms.append(norm_r)
            counts.append(C)

        return _combine_expansion_expectations(
            expecs, counts, norms, combine=combine, normalized=normalized
        )

    def norm_gloop_expand(
        self,
        gloops=None,
        *,
        gauges,
        autocomplete=False,
        autoreduce=True,
        strip_exponent=False,
        optimize="auto",
        info=None,
        progbar=False,
        **contract_opts,
    ):
        """Compute the norm of this tensor network by expanding it in terms of
        generalized loop clusters of tensors. A converged set of simple update
        style `gauges` should be supplied for this to be a good approximation.

        Parameters
        ----------
        gloops : None, int, "min" or sequence[sequence[node]], optional
            The generalized loops to use. If an integer, generate loops up to
            and including this size. If ``None``, grow them until every site
            appears in at least one loop and use that size, or if ``"min"``,
            until the first valid loop is found. If an explicit set of loops
            is given, use only those.
        gauges : dict[str, array_like]
            The store of gauge bonds, the keys being indices and the values
            being the vectors. Only bonds present in this dictionary will be
            gauged. These are required here, but not modified.
        autocomplete : bool, optional
            Whether to automatically complete the local region graph by adding
            all required intersecting regions automatically.
        autoreduce : bool, optional
            Whether to reduce any clusters with dangling bonds (which can
            still be generated as intersecting regions of loops) to
            generalized loops with dangling bonds removed. Should only be used
            at a BP fixed point.
        strip_exponent : bool, optional
            If ``True``, return the exponent of the result, log10, as well as
            the rescaled 'mantissa'. Useful for very large or small values.
        optimize : str or PathOptimizer, optional
            The contraction path optimizer to use.
        info : dict, optional
            A cache for the cluster contractions and the site neighbor map,
            which makes repeated calls with different sets of loops much
            cheaper. Reuse it only while the tensor network and gauges remain
            the same.
        progbar : bool, optional
            Whether to show a progress bar.
        contract_opts
            Supplied to
            :meth:`~quimb.tensor.tensor_core.TensorNetwork.contract`.

        Returns
        -------
        norm : scalar or (scalar, float)
            The norm, or if ``strip_exponent=True``, the mantissa and
            exponent separately.
        """
        from quimb.tensor.belief_propagation import (
            combine_local_contractions,
            gen_region_counts,
        )

        if isinstance(gloops, (int, str)):
            max_size = gloops
            gloops = None
        else:
            max_size = None

        if gloops is None:
            gloops = tuple(self.gen_gloops_sites(max_size=max_size))
        else:
            gloops = tuple(gloops)

        psi = self.copy()
        # the normalization step acts inplace so take a copy from here
        gauges = gauges.copy()

        # make all tree like norms 1.0 -> region intersections
        # which are tree like can thus be ignored
        _, exponent = psi.normalize_simple(gauges, strip_exponent=True)

        info = info if info is not None else {}
        contractions = info.setdefault("contractions", {})

        if autoreduce:
            try:
                neighbors = info["neighbors"]
            except KeyError:
                neighbors = info["neighbors"] = self.get_site_neighbor_map()
        else:
            neighbors = None

        region_counts = gen_region_counts(
            itertools.chain(gloops, ((site,) for site in psi.sites)),
            autocomplete=autocomplete,
        )

        if progbar:
            region_counts = Progbar(region_counts)

        zvals = []
        for region, C in region_counts:
            if autoreduce:
                # check if we can map cluster to a smaller generalized loop
                region = gloop_remove_dangling(region, neighbors)

                if not region:
                    # region is tree like -> contributes 1.0
                    continue

            try:
                # have already computed this cluster, e.g. with other gloops
                lni = contractions[region]
            except KeyError:
                tags = tuple(map(psi.site_tag, region))
                # take copy as inserting gauges
                kr = psi.select(tags, which="any", virtual=False)
                kr.gauge_simple_insert(gauges)
                lni = contractions[region] = (kr.H | kr).contract(
                    optimize=optimize, **contract_opts
                )

            zvals.append((lni, C))

        return combine_local_contractions(
            zvals,
            exponent=(psi.exponent + exponent) * 2,
            power=0.5,
            check_zero=False,
            strip_exponent=strip_exponent,
        )

    def compute_local_expectation_gloop_expand(
        self,
        terms,
        gloops=None,
        *,
        gauges,
        combine="prod",
        normalized=True,
        autocomplete=True,
        autoreduce=True,
        grow_from="all",
        strict_size=False,
        optimize="auto",
        info=None,
        return_all=False,
        executor=None,
        progbar=False,
        allow_dangling=True,
        **contract_opts,
    ):
        """Contract many local expectations using generalized loop expansion.

        Parameters
        ----------
        terms : dict[node or tuple[node], array_like]
            The terms to compute the expectation of, with keys being the
            site(s) and values being the local operators as plain arrays.
        gloops : None, int, "min" or sequence[sequence[node]], optional
            The generalized loops to use. If an integer, generate loops up to
            and including this size. If ``None``, grow them until every site
            appears in at least one loop and use that size, or if ``"min"``,
            until the first valid loop is found. If an explicit set of loops
            is given, use only those.
        gauges : dict[str, array_like]
            The store of gauge bonds, the keys being indices and the values
            being the vectors. Only bonds present in this dictionary will be
            used. The expansion assumes these are converged.
        combine : {"prod", "sum"}, optional
            How to combine the local expectations of each cluster.
        normalized : bool, "prod", "local" or "separate", "global", optional
            Whether and how to normalize the result.

            - True: uses "prod" if combine="prod", "local" if combine="sum".
            - "prod": shorthand for ``combine="prod"`` and ``normalized=True``.
            - "local": each cluster within a term is normalized separately.
            - "separate": the expectation and normalization are computed
              separately and then combined for each term.
            - "global": a single normalization factor is computed and used for
              all terms.

        autocomplete : bool, optional
            Whether to automatically complete the local region graph by adding
            all required intersecting regions automatically.
        autoreduce : bool, optional
            Whether to reduce any clusters with dangling bonds (which can
            still be generated as intersecting regions of loops) to generalized
            loops with dangling bonds removed. Should only be used at a BP
            fixed point.
        grow_from : {"all", "any"}, optional
            If auto generating loops, whether generate only those which contain
            *all* sites in the term, or just *any*. The loops generated by
            "any" are a superset of those generated by "all", giving a more
            accurate estimate.
        allow_dangling : bool, optional
            Whether target sites can have fewer than two internal bonds in
            yielded regions. An automatic size is still taken from
            non-dangling loops.
        optimize : str or PathOptimizer, optional
            The contraction path optimizer to use.
        info : dict, optional
            A dictionary to store intermediate results in to avoid recomputing
            them. This is useful when computing various expectations with
            different sets of loops. This should only be reused when both the
            tensor network and gauges remain the same.
        return_all : bool, optional
            Whether to return all results, or just the summed expectation.
        executor : Executor, optional
            If supplied compute the terms in parallel using this executor.
        progbar : bool, optional
            Whether to show a progress bar.
        contract_opts
            Supplied to
            :meth:`~quimb.tensor.tensor_core.TensorNetwork.contract`.

        Returns
        -------
        expecs : float or dict[node or tuple[node], float]
            If ``return_all==False``, return the summed expectation value of
            the given terms. Otherwise, return a dictionary mapping each term's
            location to the expectation value.
        """
        if info is None:
            info = {}

        if normalized == "global":
            nfactor = self.norm_gloop_expand(
                gloops=gloops,
                autocomplete=autocomplete,
                autoreduce=autoreduce,
                gauges=gauges,
                optimize=optimize,
                info=info,
                **contract_opts,
            )
            tn = self / nfactor
            # local contracts ignore exponent, so multiply it in here
            tn.distribute_exponent()
            normalized = False
        else:
            tn = self

        return _compute_expecs_maybe_in_parallel(
            fn=_tn_local_expectation_gloop_expand,
            tn=tn,
            terms=terms,
            gloops=gloops,
            combine=combine,
            normalized=normalized,
            gauges=gauges,
            autocomplete=autocomplete,
            autoreduce=autoreduce,
            grow_from=grow_from,
            strict_size=strict_size,
            optimize=optimize,
            info=info,
            return_all=return_all,
            executor=executor,
            progbar=progbar,
            allow_dangling=allow_dangling,
            **contract_opts,
        )

    def partial_trace(
        self,
        keep,
        max_bond,
        optimize,
        flatten=True,
        reduce=False,
        normalized=True,
        symmetrized="auto",
        rehearse=False,
        method="contract_compressed",
        **contract_compressed_opts,
    ):
        """Partially trace this tensor network state, keeping only the sites in
        ``keep``, using compressed contraction.

        Parameters
        ----------
        keep : node or sequence[node]
            The site or sites to keep.
        max_bond : int
            The maximum bond dimensions to use while compressed contracting.
        optimize : str or PathOptimizer, optional
            The contraction path optimizer to use, should specifically generate
            contractions paths designed for compressed contraction.
        flatten : {False, True, 'all'}, optional
            Whether to force 'flattening' (contracting all physical indices) of
            the tensor network before  contraction, whilst this makes the TN
            generally more complex to contract, the accuracy is usually
            improved. If ``'all'`` also flatten the tensors in ``keep``.
        reduce : bool, optional
            Whether to first 'pull' the physical indices off their respective
            tensors using QR reduction. Experimental.
        normalized : bool, optional
            Whether to normalize the reduced density matrix at the end.
        symmetrized : {'auto', True, False}, optional
            Whether to symmetrize the reduced density matrix at the end. This
            should be unecessary if ``flatten`` is set to ``True``.
        rehearse : {False, 'tn', 'tree', True}, optional
            Whether to perform the computation or not:

            - ``False``: perform the computation.
            - ``'tn'``: return the tensor network without running the path
              optimizer.
            - ``'tree'``: run the path optimizer and return the
              ``cotengra.ContractonTree``..
            - ``True``: run the path optimizer and return the ``PathInfo``.

        contract_compressed_opts : dict, optional
            Additional keyword arguments to pass to
            :meth:`~quimb.tensor.tensor_core.TensorNetwork.contract_compressed`.

        Returns
        -------
        rho : array_like
            The reduce density matrix of sites in ``keep``.
        """
        if self.has_site(keep):
            keep = (keep,)

        if symmetrized == "auto":
            symmetrized = not flatten

        # form the partial trace
        k_inds = tuple(map(self.site_ind, keep))

        k = self.copy()
        if reduce:
            k.reduce_inds_onto_bond(*k_inds, tags="__BOND__", drop_tags=True)

        # b = k.conj().reindex_(dict(zip(k_inds, b_inds)))
        # tn = (b | k)
        b_inds = get_bra_inds(self, keep, warn=bool(rehearse))
        tn = k.make_reduced_density_matrix(keep, bra_ind_id=b_inds)
        output_inds = k_inds + b_inds

        if flatten:
            for site in self.gen_site_coos():
                if (site not in keep) or (flatten == "all"):
                    # check if site exists still to permit e.g. local methods
                    # to use this same logic
                    tag = tn.site_tag(site)
                    if tag in tn.tag_map:
                        tn ^= tag

        tn.fuse_multibonds_()

        if method == "contract_compressed":
            if reduce:
                output_inds = None
                tn, tn_reduced = tn.partition("__BOND__", inplace=True)

            if rehearse:
                return _handle_rehearse(
                    rehearse, tn, optimize, output_inds=output_inds
                )

            t_rho = tn.contract_compressed(
                optimize,
                max_bond=max_bond,
                output_inds=output_inds,
                **contract_compressed_opts,
            )

            if reduce:
                t_rho |= tn_reduced

            rho = t_rho.to_dense(k_inds, b_inds)

        elif method == "contract_around":
            tn.contract_around_(
                tuple(map(self.site_tag, keep)),
                "any",
                max_bond=max_bond,
                **contract_compressed_opts,
            )

            if rehearse:
                return _handle_rehearse(
                    rehearse, tn, optimize, output_inds=output_inds
                )

            rho = tn.to_dense(
                k_inds,
                b_inds,
                optimize=optimize,
            )

        else:
            raise ValueError(f"Unknown method: {method}.")

        if symmetrized:
            rho = (rho + dag(rho)) / 2

        if normalized:
            rho = rho / do("trace", rho)

        return rho

    def local_expectation(
        self,
        G,
        where,
        max_bond,
        optimize,
        flatten=True,
        normalized=True,
        symmetrized="auto",
        reduce=False,
        rehearse=False,
        **contract_compressed_opts,
    ):
        """Compute the local expectation of operator ``G`` at site(s) ``where``
        by approximately contracting the full overlap tensor network.

        Parameters
        ----------
        G : array_like
            The local operator to compute the expectation of.
        where : node or sequence[node]
            The site or sites to compute the expectation for.
        max_bond : int
            The maximum bond dimensions to use while compressed contracting.
        optimize : str or PathOptimizer, optional
            The contraction path optimizer to use, should specifically generate
            contractions paths designed for compressed contraction.
        method : {'rho', 'rho-reduced'}, optional
            The method to use to compute the expectation value.
        flatten : bool, optional
            Whether to force 'flattening' (contracting all physical indices) of
            the tensor network before  contraction, whilst this makes the TN
            generally more complex to contract, the accuracy is usually much
            improved.
        normalized : bool, optional
            If computing via ``partial_trace``, whether to normalize the
            reduced density matrix at the end.
        symmetrized : {'auto', True, False}, optional
            If computing via ``partial_trace``, whether to symmetrize the
            reduced density matrix at the end. This should be unecessary if
            ``flatten`` is set to ``True``.
        rehearse : {False, 'tn', 'tree', True}, optional
            Whether to perform the computation or not:

            - ``False``: perform the computation.
            - ``'tn'``: return the tensor network without running the path
              optimizer.
            - ``'tree'``: run the path optimizer and return the
              ``cotengra.ContractonTree``..
            - ``True``: run the path optimizer and return the ``PathInfo``.

        contract_compressed_opts : dict, optional
            Additional keyword arguments to pass to
            :meth:`~quimb.tensor.tensor_core.TensorNetwork.contract_compressed`.

        Returns
        -------
        expec : float
        """
        # use the generic contraction algorithm
        rho = TensorNetworkGenVector.partial_trace(
            self,
            keep=where,
            max_bond=max_bond,
            optimize=optimize,
            flatten=flatten,
            reduce=reduce,
            normalized=normalized,
            symmetrized=symmetrized,
            rehearse=rehearse,
            **contract_compressed_opts,
        )
        if rehearse:
            return rho

        return rho_expectation(rho, G)

    def compute_local_expectation(
        self,
        terms,
        max_bond,
        optimize,
        *,
        flatten=True,
        normalized=True,
        symmetrized="auto",
        reduce=False,
        return_all=False,
        rehearse=False,
        executor=None,
        progbar=False,
        **contract_compressed_opts,
    ):
        """Compute the local expectations of many local operators, by
        approximately contracting the full overlap tensor network.

        Parameters
        ----------
        terms : dict[node or (node, node), array_like]
            The terms to compute the expectation of, with keys being the sites
            and values being the local operators.
        max_bond : int
            The maximum bond dimension to use during contraction.
        optimize : str or PathOptimizer
            The compressed contraction path optimizer to use.
        method : {'rho', 'rho-reduced'}, optional
            The method to use to compute the expectation value.

            - 'rho': compute the expectation value via the reduced density
              matrix.
            - 'rho-reduced': compute the expectation value via the reduced
              density matrix, having reduced the physical indices onto the
              bonds first.

        flatten : bool, optional
            Whether to force 'flattening' (contracting all physical indices) of
            the tensor network before  contraction, whilst this makes the TN
            generally more complex to contract, the accuracy can often be much
            improved.
        normalized : bool, optional
            Whether to locally normalize the result.
        symmetrized : {'auto', True, False}, optional
            Whether to symmetrize the reduced density matrix at the end. This
            should be unecessary if ``flatten`` is set to ``True``.
        return_all : bool, optional
            Whether to return all results, or just the summed expectation. If
            ``rehease is not False``, this is ignored and a dict is always
            returned.
        rehearse : {False, 'tn', 'tree', True}, optional
            Whether to perform the computations or not:

            - ``False``: perform the computation.
            - ``'tn'``: return the tensor networks of each local expectation,
              without running the path optimizer.
            - ``'tree'``: run the path optimizer and return the
              ``cotengra.ContractonTree`` for each local expectation.
            - ``True``: run the path optimizer and return the ``PathInfo`` for
              each local expectation.

        executor : Executor, optional
            If supplied compute the terms in parallel using this executor.
        progbar : bool, optional
            Whether to show a progress bar.
        contract_compressed_opts
            Supplied to
            :meth:`~quimb.tensor.tensor_core.TensorNetwork.contract_compressed`.

        Returns
        -------
        expecs : float or dict[node or (node, node), float]
            If ``return_all==False``, return the summed expectation value of
            the given terms. Otherwise, return a dictionary mapping each term's
            location to the expectation value.
        """
        return _compute_expecs_maybe_in_parallel(
            fn=_tn_local_expectation,
            tn=self,
            terms=terms,
            return_all=return_all,
            executor=executor,
            progbar=progbar,
            max_bond=max_bond,
            optimize=optimize,
            normalized=normalized,
            symmetrized=symmetrized,
            reduce=reduce,
            flatten=flatten,
            rehearse=rehearse,
            **contract_compressed_opts,
        )

    compute_local_expectation_rehearse = functools.partialmethod(
        compute_local_expectation, rehearse=True
    )

    compute_local_expectation_tn = functools.partialmethod(
        compute_local_expectation, rehearse="tn"
    )

    def sample_configuration_cluster(
        self,
        gauges=None,
        max_distance=0,
        fillin=0,
        max_iterations=100,
        tol=5e-6,
        optimize="auto-hq",
        seed=None,
    ):
        """Sample a configuration for this state using the simple update or
        cluster style environement approximation. The algorithms proceeds as
        a decimation:

        1. Compute every remaining site's local density matrix.
        2. The site with the largest bias is sampled.
        3. The site is projected into this sampled local config.
        4. The state is regauged given the projection.
        5. Repeat until all sites are sampled.

        Parameters
        ----------
        gauges : dict[str, array_like], optional
            The store of gauge bonds, the keys being indices and the values
            being the vectors. Only bonds present in this dictionary will be
            gauged.
        max_distance : int, optional
            The maximum distance to consider when computing the local density
            matrix for each site. Zero meaning on the site itself, 1 meaning
            the site and its immediate neighbors, etc.
        fillin : bool or int, optional
            When selecting the local tensors, whether and how many times to
            'fill-in' corner tensors attached multiple times to the local
            region. On a lattice this fills in the corners. See
            :meth:`~quimb.tensor.tensor_core.TensorNetwork.select_local`.
        max_iterations : int, optional
            The maximum number of iterations to perform when gauging the state.
        tol : float, optional
            The tolerance to converge to when gauging the state.
        optimize : str or PathOptimizer, optional
            The contraction path optimizer to use.
        seed : None, int or np.random.Generator, optional
            A random seed or random number generator to use.

        Returns
        -------
        config : dict[Node, int]
            The sampled configuration.
        omega : float
            The probability of the sampled configuration in terms of the
            approximate distribution induced by the cluster scheme.
        """
        import numpy as np

        rng = np.random.default_rng(seed)

        psi = self.copy()
        gauges = gauges.copy() if gauges is not None else {}

        # do an initial equilibration of the bond gauges
        psi.gauge_all_simple_(
            max_iterations=max_iterations,
            tol=tol,
            gauges=gauges,
        )

        config = {}
        omega = 1.0
        remaining = set(psi.sites)

        while remaining:
            probs = {}

            for i in remaining:
                # get the approx local density matrix for each remaining site
                rhoi = psi.partial_trace_cluster(
                    where=(i,),
                    gauges=gauges,
                    max_distance=max_distance,
                    fillin=fillin,
                    optimize=optimize,
                    normalized=False,
                )
                # extract the diagonal
                rhoi = do("to_numpy", rhoi)
                pi = np.diag(rhoi).real
                # normalize and store
                probs[i] = pi / pi.sum()

            # choose site with maximum bias to sample enxt
            i = max(probs, key=lambda i: np.max(probs[i]))
            remaining.remove(i)
            # get the local prob distribution at that site
            pmax = probs[i]
            # sample a local config according to the distribution
            xi = rng.choice(pmax.size, p=pmax)
            config[i] = xi
            # track local probability
            omega *= pmax[xi]
            # project the site into the sampled state
            psi.isel_({psi.site_ind(i): xi})
            # get the local tid, to efficiently restart the gauging
            tids = psi._get_tids_from_tags(i)
            # regauge, given the projected site
            psi.gauge_all_simple_(
                max_iterations=max_iterations,
                tol=tol,
                gauges=gauges,
                touched_tids=tids,
            )

        return config, omega


class TensorNetworkGenOperator(TensorNetworkGen):
    """A tensor network which notionally has a single tensor and two outer
    indices per 'site', though these could be labelled arbitrarily and could
    also be linked in an arbitrary geometry by bonds. By convention, if
    converted to a dense matrix, the 'upper' indices would be on the left
    (ket-like) and the 'lower' indices on the right (bra-like).
    """

    _EXTRA_PROPS = (
        "_sites",
        "_site_tag_id",
        "_upper_ind_id",
        "_lower_ind_id",
    )

    @property
    def upper_ind_id(self):
        """The string specifier for the upper phyiscal indices."""
        return self._upper_ind_id

    def upper_ind(self, site):
        """Get the upper physical index name of ``site``. By convention these
        are the 'ket-like' indices that would appear on the left of a dense
        matrix representation.
        """
        return self.upper_ind_id.format(site)

    def reindex_upper_sites(self, new_id, where=None, inplace=False):
        """Modify the upper site indices for all or some tensors in this
        operator tensor network (without changing the ``upper_ind_id``).

        Parameters
        ----------
        new_id : str
            A string with a format placeholder to accept a site, e.g. "up{}".
        where : None or sequence
            Which sites to update the index labels on. If ``None`` (default)
            all sites.
        inplace : bool
            Whether to reindex in place.
        """
        if where is None:
            where = self.gen_sites_present()

        return self.reindex(
            {self.upper_ind(x): new_id.format(x) for x in where},
            inplace=inplace,
        )

    reindex_upper_sites_ = functools.partialmethod(
        reindex_upper_sites, inplace=True
    )

    @upper_ind_id.setter
    def upper_ind_id(self, new_id):
        if new_id == self._lower_ind_id:
            raise ValueError(
                "Setting the same upper and upper index ids will"
                " make the two ambiguous."
            )

        if self._upper_ind_id != new_id:
            self.reindex_upper_sites_(new_id)
            self._upper_ind_id = new_id
            self._upper_inds = None

    @property
    def upper_inds(self):
        """Return a tuple of all upper indices. By convention these are the
        'ket-like' indices that would appear on the left of a dense matrix
        representation.
        """
        if getattr(self, "_upper_inds", None) is None:
            self._upper_inds = tuple(map(self.upper_ind, self.gen_site_coos()))
        return self._upper_inds

    @property
    def upper_inds_present(self):
        """Return a tuple of all upper indices still present in the tensor
        network.
        """
        return tuple(map(self.upper_ind, self.gen_sites_present()))

    @property
    def lower_ind_id(self):
        """The string specifier for the lower phyiscal indices."""
        return self._lower_ind_id

    def lower_ind(self, site):
        """Get the lower physical index name of ``site``. By convention these
        are the 'bra-like' indices that would appear on the right of a dense
        matrix representation.
        """
        return self.lower_ind_id.format(site)

    def reindex_lower_sites(self, new_id, where=None, inplace=False):
        """Modify the lower site indices for all or some tensors in this
        operator tensor network (without changing the ``lower_ind_id``).

        Parameters
        ----------
        new_id : str
            A string with a format placeholder to accept a site, e.g. "up{}".
        where : None or sequence
            Which sites to update the index labels on. If ``None`` (default)
            all sites.
        inplace : bool
            Whether to reindex in place.
        """
        if where is None:
            where = self.gen_sites_present()

        return self.reindex(
            {self.lower_ind(x): new_id.format(x) for x in where},
            inplace=inplace,
        )

    reindex_lower_sites_ = functools.partialmethod(
        reindex_lower_sites, inplace=True
    )

    @lower_ind_id.setter
    def lower_ind_id(self, new_id):
        if new_id == self._upper_ind_id:
            raise ValueError(
                "Setting the same upper and lower index ids will"
                " make the two ambiguous."
            )

        if self._lower_ind_id != new_id:
            self.reindex_lower_sites_(new_id)
            self._lower_ind_id = new_id
            self._lower_inds = None

    @property
    def lower_inds(self):
        """Return a tuple of all lower indices. By convention these are the
        'bra-like' indices that would appear on the right of a dense matrix
        representation.
        """
        if getattr(self, "_lower_inds", None) is None:
            self._lower_inds = tuple(map(self.lower_ind, self.gen_site_coos()))
        return self._lower_inds

    @property
    def lower_inds_present(self):
        """Return a tuple of all lower indices still present in the tensor
        network.
        """
        return tuple(map(self.lower_ind, self.gen_sites_present()))

    def to_dense(self, *inds_seq, to_qarray=False, **contract_opts):
        """Contract this tensor network 'operator' into a dense array.

        Parameters
        ----------
        inds_seq : sequence of sequences of str
            How to group the site indices into the dense array. By default,
            use a single group ordered like ``sites``, but only containing
            those sites which are still present.
        to_qarray : bool
            Whether to turn the dense array into a ``qarray``, if the backend
            would otherwise be ``'numpy'``.
        contract_opts
            Options to pass to
            :meth:`~quimb.tensor.tensor_core.TensorNetwork.contract`.

        Returns
        -------
        array
        """
        if not inds_seq:
            inds_seq = (self.upper_inds_present, self.lower_inds_present)

        return TensorNetwork.to_dense(
            self, *inds_seq, to_qarray=to_qarray, **contract_opts
        )

    to_qarray = functools.partialmethod(to_dense, to_qarray=True)

    def phys_dim(self, site=None, which="upper"):
        """Get the physical dimension of ``site``."""
        if site is None:
            site = next(iter(self.gen_sites_present()))

        if which == "upper":
            return self[site].ind_size(self.upper_ind(site))

        if which == "lower":
            return self[site].ind_size(self.lower_ind(site))

    gate = tensor_network_ag_gate
    gate_ = functools.partialmethod(tensor_network_ag_gate, inplace=True)
    gate_sandwich = functools.partialmethod(
        tensor_network_ag_gate, which="sandwich"
    )
    gate_sandwich_ = functools.partialmethod(
        tensor_network_ag_gate, which="sandwich", inplace=True
    )
    gate_upper = functools.partialmethod(tensor_network_ag_gate, which="upper")
    gate_upper_ = functools.partialmethod(
        tensor_network_ag_gate, which="upper", inplace=True
    )
    gate_lower = functools.partialmethod(tensor_network_ag_gate, which="lower")
    gate_lower_ = functools.partialmethod(
        tensor_network_ag_gate, which="lower", inplace=True
    )
    gate_simple = tensor_network_ag_gate_simple
    gate_simple_ = functools.partialmethod(
        tensor_network_ag_gate_simple, inplace=True
    )

    def gate_upper_with_op_lazy(
        self,
        A,
        transpose=False,
        inplace=False,
    ):
        r"""Act lazily with the operator tensor network ``A``, which should
        have matching structure, on this operator tensor network (``B``), like
        ``A @ B``. The returned tensor network will have the same structure as
        this one, but with the operator gated in lazily, i.e. uncontracted.

        .. math::

            B \rightarrow A B

        or (if ``transpose=True``):

        .. math::

            B \rightarrow A^T B

        Parameters
        ----------
        A : TensorNetworkGenOperator
            The operator tensor network to gate with, or apply to this tensor
            network.
        transpose : bool, optional
            Whether to contract the lower or upper indices of ``A`` with the
            upper indices of ``B``. If ``False`` (the default), the lower
            indices of ``A`` will be contracted with the upper indices of
            ``B``, if ``True`` the upper indices of ``A`` will be
            contracted with the upper indices of ``B``, which is like applying
            the transpose first.
        inplace : bool, optional
            Whether to perform the gate operation inplace on this tensor
            network.

        Returns
        -------
        TensorNetworkGenOperator
        """
        return tensor_network_apply_op_op(
            A=A,
            B=self,
            which_A="upper" if transpose else "lower",
            which_B="upper",
            contract=False,
            inplace=inplace,
        )

    gate_upper_with_op_lazy_ = functools.partialmethod(
        gate_upper_with_op_lazy, inplace=True
    )

    def gate_lower_with_op_lazy(
        self,
        A,
        transpose=False,
        inplace=False,
    ):
        r"""Act lazily 'from the right' with the operator tensor network ``A``,
        which should have matching structure, on this operator tensor network
        (``B``), like ``B @ A``. The returned tensor network will have the same
        structure as this one, but with the operator gated in lazily, i.e.
        uncontracted.

        .. math::

            B \rightarrow B A

        or (if ``transpose=True``):

        .. math::

            B \rightarrow B A^T

        Parameters
        ----------
        A : TensorNetworkGenOperator
            The operator tensor network to gate with, or apply to this tensor
            network.
        transpose : bool, optional
            Whether to contract the upper or lower indices of ``A`` with the
            lower indices of this TN. If ``False`` (the default), the upper
            indices of ``A`` will be contracted with the lower indices of
            ``B``, if ``True`` the lower indices of ``A`` will be contracted
            with the lower indices of this TN, which is like applying the
            transpose first.
        inplace : bool, optional
            Whether to perform the gate operation inplace on this tensor
            network.

        Returns
        -------
        TensorNetworkGenOperator
        """
        return tensor_network_apply_op_op(
            B=self,
            A=A,
            which_A="lower" if transpose else "upper",
            which_B="lower",
            contract=False,
            inplace=inplace,
        )

    gate_lower_with_op_lazy_ = functools.partialmethod(
        gate_lower_with_op_lazy, inplace=True
    )

    def gate_sandwich_with_op_lazy(
        self,
        A,
        dagger=False,
        inplace=False,
    ):
        r"""Act lazily with the operator tensor network ``A``, which should
        have matching structure, on this operator tensor network (``B``), like
        :math:`B \rightarrow A B A^\dagger`, or if ``dagger=True`` like
        :math:`B \rightarrow A^\dagger B A`. The returned tensor network will
        have the same structure as this one, but with the operator gated in
        lazily, i.e. uncontracted.

        Parameters
        ----------
        A : TensorNetworkGenOperator
            The operator tensor network to gate with, or apply to this tensor
            network.
        dagger : bool, optional
            Whether to apply the reversed sandwich :math:`A^\dagger B A`
            instead, e.g. for Heisenberg evolution.
        inplace : bool, optional
            Whether to perform the gate operation inplace on this tensor

        Returns
        -------
        TensorNetworkGenOperator
        """
        B = self if inplace else self.copy()
        if dagger:
            B.gate_upper_with_op_lazy_(A.conj(), transpose=True)
            B.gate_lower_with_op_lazy_(A)
        else:
            B.gate_upper_with_op_lazy_(A)
            B.gate_lower_with_op_lazy_(A.conj(), transpose=True)
        return B

    gate_sandwich_with_op_lazy_ = functools.partialmethod(
        gate_sandwich_with_op_lazy, inplace=True
    )

    def apply(
        self,
        other,
        compress=False,
        contract=True,
        inplace=False,
        **compress_opts,
    ):
        r"""Act with this operator tensor network on another operator or
        vector tensor network (``other``), returning a new tensor network with
        the same structure/outer indices as ``other``.

        For a vector (``TensorNetworkGenVector``)::

                   | | | | | | | | | | | | | | | | | |
             self: A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A
                   | | | | | | | | | | | | | | | | | |
            other: x-x-x-x-x-x-x-x-x-x-x-x-x-x-x-x-x-x

                                   -->

                   | | | | | | | | | | | | | | | | | |   <- other.site_ind_id
              out: y=y=y=y=y=y=y=y=y=y=y=y=y=y=y=y=y=y

        For an operator (``TensorNetworkGenOperator``)::

                   | | | | | | | | | | | | | | | | | |
             self: A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A-A
                   | | | | | | | | | | | | | | | | | |
            other: B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B-B
                   | | | | | | | | | | | | | | | | | |

                                   -->

                   | | | | | | | | | | | | | | | | | |   <- other.upper_ind_id
              out: C=C=C=C=C=C=C=C=C=C=C=C=C=C=C=C=C=C
                   | | | | | | | | | | | | | | | | | |   <- other.lower_ind_id

        Parameters
        ----------
        other : TensorNetworkGenOperator or TensorNetworkGenVector
            The tensor network to act on.
        compress : bool, optional
            Whether to compress the resulting tensor network.
        contract : bool, optional
            Whether to contract the tensors at each site after applying.
        inplace : bool, optional
            Whether to act in place *on this operator* (``self``, the one
            that is acting) rather than on ``other`` (the one being acted
            on). The returned tensor network always has the same outer
            structure as ``other``; with ``inplace=True`` the tensors and
            indices of ``self`` are consumed (reused without copying) into
            the result, so ``self`` should not be used afterwards. ``other``
            is always left untouched.
        compress_opts
            Supplied to the ``compress`` method of the resulting tensor network.

        Returns
        -------
        TensorNetworkGenOperator or TensorNetworkGenVector
            Same type as ``other``.
        """
        if isinstance(other, TensorNetworkGenOperator):
            return tensor_network_apply_op_op(
                A=self,
                B=other,
                compress=compress,
                contract=contract,
                inplace_A=inplace,
                **compress_opts,
            )
        if isinstance(other, TensorNetworkGenVector):
            return tensor_network_apply_op_vec(
                A=self,
                x=other,
                compress=compress,
                contract=contract,
                inplace_A=inplace,
                **compress_opts,
            )
        raise TypeError(
            "Can only apply a TensorNetworkGenOperator to a "
            "TensorNetworkGenOperator or TensorNetworkGenVector, got "
            f"{type(other)}."
        )

    apply_ = functools.partialmethod(apply, inplace=True)
    dot = apply

    def trace(self, left_inds=None, right_inds=None, **contract_opts):
        """Take the trace of this operator tensor network by contracting
        the upper and lower physical indices on each currently present site.

        Parameters
        ----------
        left_inds : sequence of str, optional
            The 'left' (upper / ket-like) indices to trace over. If not given,
            defaults to the upper index at each present site.
        right_inds : sequence of str, optional
            The 'right' (lower / bra-like) indices to trace over. If not given,
            defaults to the lower index at each present site.
        contract_opts
            Supplied to
            :meth:`~quimb.tensor.tensor_core.TensorNetwork.contract_tags`.
        """
        if left_inds is None:
            left_inds = tuple(map(self.upper_ind, self.gen_sites_present()))
        if right_inds is None:
            right_inds = tuple(map(self.lower_ind, self.gen_sites_present()))
        return super().trace(left_inds, right_inds, **contract_opts)

    def partial_transpose(self, sysa, inplace=False):
        """Perform a partial transpose on this operator tensor network, by
        swapping the upper and lower physical indices on the sites in
        ``sysa``.

        Since sites here may be arbitrary hashable objects (e.g. ``int``,
        ``(i, j)`` tuples, strings, ...), ``sysa`` is treated as a single
        site if it is itself a valid site of this tensor network, and as an
        iterable of sites otherwise.

        Parameters
        ----------
        sysa : site or sequence of sites
            The site(s) to transpose the physical indices on. A single hashable
            site is auto-wrapped; anything else is treated as an iterable of
            sites.
        inplace : bool, optional
            Whether to perform the partial transposition inplace.

        Returns
        -------
        TensorNetworkGenOperator
        """
        tn = self if inplace else self.copy()

        if tn.has_site(sysa):
            sysa = (sysa,)
        else:
            # ensure we can iterate multiple times
            sysa = tuple(sysa)

        # unique temporary index per site - works for arbitrary hashable sites
        tmp_ids = {s: rand_uuid() for s in sysa}
        tn.reindex_({tn.upper_ind(s): tmp_ids[s] for s in sysa})
        tn.reindex_({tn.lower_ind(s): tn.upper_ind(s) for s in sysa})
        tn.reindex_({tmp_ids[s]: tn.lower_ind(s) for s in sysa})
        return tn

    partial_transpose_ = functools.partialmethod(
        partial_transpose, inplace=True
    )


def _handle_rehearse(
    rehearse,
    tn: TensorNetwork,
    optimize,
    **kwargs,
):
    if rehearse is True:
        tree = tn.contraction_tree(optimize, **kwargs)
        return {
            "tn": tn,
            "tree": tree,
            "W": tree.contraction_width(log=2),
            "C": tree.contraction_cost(log=10),
        }
    if rehearse == "tn":
        return tn
    if rehearse == "tree":
        return tn.contraction_tree(optimize, **kwargs)
    if rehearse == "info":
        return tn.contraction_info(optimize, **kwargs)


def _compute_expecs_maybe_in_parallel(
    fn,
    tn,
    terms,
    return_all=False,
    executor=None,
    progbar=False,
    **kwargs,
):
    """Unified helper function for the various methods that compute many
    expectations, possibly in parallel, possibly with a progress bar.
    """
    if not isinstance(terms, dict):
        terms = dict(terms.items())

    if executor is None:
        results = (fn(tn, G, where, **kwargs) for where, G in terms.items())
    else:
        if hasattr(executor, "scatter"):
            tn = executor.scatter(tn)

        futures = [
            executor.submit(fn, tn, G, where, **kwargs)
            for where, G in terms.items()
        ]
        results = (future.result() for future in futures)

    if progbar:
        results = Progbar(results, total=len(terms))

    # exhaust the progress iterator so it closes
    expecs = dict(zip(terms.keys(), results, strict=True))

    if return_all or kwargs.get("rehearse", False):
        return expecs

    if kwargs.get("normalized") == "return":
        return functools.reduce(
            add, (expec / trace for expec, trace in expecs.values())
        )
    return functools.reduce(add, expecs.values())


def _tn_local_expectation(tn: TensorNetworkGenVector, *args, **kwargs):
    """Define as function for pickleability."""
    # use the generic contraction algorithm
    return TensorNetworkGenVector.local_expectation(tn, *args, **kwargs)


def _tn_local_expectation_cluster(tn: TensorNetworkGenVector, *args, **kwargs):
    """Define as function for pickleability."""
    return tn.local_expectation_cluster(*args, **kwargs)


def _tn_partial_trace_exact(tn: TensorNetworkGenVector, _, where, **kwargs):
    """Module-level wrapper for pickling. The operator argument is unused."""
    return tn.partial_trace_exact(where, **kwargs)


def _tn_partial_trace_cluster(tn: TensorNetworkGenVector, _, where, **kwargs):
    """Module-level wrapper for pickling. The operator argument is unused."""
    return tn.partial_trace_cluster(where, **kwargs)


def _tn_local_expectation_exact(tn: TensorNetworkGenVector, *args, **kwargs):
    """Define as function for pickleability."""
    return tn.local_expectation_exact(*args, **kwargs)


def _tn_local_expectation_sloop_expand(
    tn: TensorNetworkGenVector, *args, **kwargs
):
    """Define as function for pickleability."""
    return tn.local_expectation_sloop_expand(*args, **kwargs)


def _tn_local_expectation_gloop_expand(
    tn: TensorNetworkGenVector, *args, **kwargs
):
    """Define as function for pickleability."""
    return tn.local_expectation_gloop_expand(*args, **kwargs)


def _combine_expansion_expectations(
    expecs, counts, norms, combine="prod", normalized=True
):
    # now we combine the local expectations and normalizations
    if normalized == "prod":
        # allow this as legacy shorthand for combine="prod"
        combine = "prod"
        normalized = True

    if combine == "prod":
        from ..belief_propagation import combine_local_contractions

        vals = [(e, C) for e, C in zip(expecs, counts)]
        if normalized:
            # local and separate normalization are equivalent for prod
            vals.extend((n, -C) for n, C in zip(norms, counts))

        expec = combine_local_contractions(vals)

    elif combine == "sum":
        if normalized is True:
            # default to "local" normalization
            normalized = "local"

        if normalized == "local":
            expec = sum(C * e / n for C, e, n in zip(counts, expecs, norms))
        elif normalized == "separate":
            expec = sum(C * e for C, e in zip(counts, expecs))
            norm = sum(C * n for C, n in zip(counts, norms))
            expec = expec / norm
        elif not normalized:
            expec = sum(C * e for C, e in zip(counts, expecs))
        else:
            raise ValueError(
                f"normalized={normalized} should be one of "
                "{True, False, 'local', 'separate'} "
                " when combine='sum'."
            )
    else:
        raise ValueError(f"combine={combine} should be 'prod' or 'sum'.")

    return expec
