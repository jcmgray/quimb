"""Core tensor network tools."""

import collections
import contextlib
import copy
import functools
import itertools
import math
import operator
import os
import string
import uuid
import warnings
import weakref
from numbers import Integral

import numpy as np
import scipy.sparse.linalg as spla
from autoray import (
    astype,
    conj,
    dag,
    do,
    get_dtype_name,
    get_namespace,
    infer_backend,
    shape,
    size,
)

try:
    from autoray import get_common_dtype
except ImportError:
    from ..core import common_type as get_common_dtype

from ..core import make_immutable, prod, qarray, realify_scalar, vdot
from ..gen.rand import rand_matrix, rand_uni, randn, seed_rand
from ..utils import (
    check_opt,
    concat,
    deprecated,
    ensure_dict,
    frequencies,
    gen_bipartitions,
    oset,
    tree_map,
    unique,
    valmap,
)
from .array_ops import (
    PArray,
    asarray,
    find_antidiag_axes,
    find_columns,
    find_diag_axes,
    isblocksparse,
    iscomplex,
    isfermionic,
    norm_fro,
    unfuse,
)
from .contraction import (
    array_contract,
    array_contract_expression,
    array_contract_path,
    array_contract_pathinfo,
    array_contract_tree,
    get_contract_backend,
    get_symbol,
    get_tensor_linop_backend,
    inds_to_eq,
    inds_to_symbols,
)
from .decomp import (
    _qr_stabilized_numba,
    array_split,
    array_svals,
    compute_oblique_projectors,
    isometrize,
    parse_split_left_right_isom,
    similarity_compress,
    squared_op_to_reduced_factor,
)
from .drawing import (
    auto_color_html,
    draw_tn,
    visualize_tensor,
    visualize_tensors,
)
from .fitting import (
    tensor_network_distance,
    tensor_network_fit_als,
    tensor_network_fit_autodiff,
    tensor_network_fit_tree,
)
from .networking import (
    SweepScheduler,
    compute_centralities,
    compute_hierarchical_grouping,
    compute_hierarchical_linkage,
    compute_hierarchical_ordering,
    compute_hierarchical_ssa_path,
    compute_shortest_distances,
    compute_sweep_ranks,
    connected_bipartitions,
    gen_all_paths_between_tids,
    gen_gloops,
    gen_gloops_edge_induced,
    gen_inds_connected,
    gen_loops,
    gen_patches,
    gen_paths_loops,
    gen_sloops,
    get_local_patch,
    get_loop_union,
    get_path_between_tids,
    get_tree_span,
    isconnected,
    istree,
    least_central_tid,
    most_central_tid,
    subgraphs,
    tids_are_connected,
)

_inds_to_eq = deprecated(inds_to_eq, "_inds_to_eq", "inds_to_eq")
get_symbol = deprecated(
    get_symbol, "tensor_core.get_symbol", "contraction.get_symbol"
)

# --------------------------------------------------------------------------- #
#                                Tensor Funcs                                 #
# --------------------------------------------------------------------------- #


def oset_union(xs):
    """Non-variadic ordered set union taking any sequence of iterables."""
    return oset(concat(xs))


def oset_intersection(xs):
    x0, *xs = xs
    return x0.intersection(*xs)


def tags_to_oset(tags):
    """Parse a ``tags`` argument into an ordered set."""
    if tags is None:
        obj = object.__new__(oset)
        obj._d = {}
        return obj
    t = type(tags)
    if t is oset:
        obj = object.__new__(oset)
        obj._d = tags._d.copy()
        return obj
    if t is str or t is int:
        obj = object.__new__(oset)
        obj._d = {tags: None}
        return obj
    if isinstance(tags, (str, int)):
        return oset((tags,))
    if isinstance(tags, oset):
        return tags.copy()
    return oset(tags)


def parse_layer_tags(layer_tags, *, create=False):
    """Resolve a ``layer_tags`` option. With ``create=True``, for methods that
    build the ket and bra layers, map ``True`` or ``1`` to ``("KET", "BRA")``
    and ``False`` or ``0`` to ``None``. Otherwise, for methods taking an
    existing network, raise ``TypeError`` for these, since the tags must
    already be present. Return any other value unchanged.
    """
    if isinstance(layer_tags, (Integral, np.bool_)) and layer_tags in (0, 1):
        if not create:
            raise TypeError(
                f"layer_tags={layer_tags} cannot choose tags for an existing "
                "tensor network. Use None to contract layers together, or "
                "supply the layer tag names explicitly."
            )
        return ("KET", "BRA") if layer_tags else None
    return layer_tags


def parse_site_tag_groups(tn, site_tags, tag_id="__GST{}__"):
    """Turn possible groups of tags specifying sites into single temporary
    tags. The tensor network is tagged inplace with any needed temporary tags,
    and the new sequence of single site tags is returned. A callable is also
    returned that removes the temporary tags from the network it is called on.

    Parameters
    ----------
    tn : TensorNetwork or sequence of TensorNetwork
        The tensor network(s) to tag inplace. Each tensor should belong to
        exactly one site given by the tags below.
    site_tags : None or sequence
        Tags that identify and order sites. Each element can be a single tag
        or a group. Within a group, each element can be a single tag, matching
        any tensors with that tag, or a nested sequence of tags, matching
        tensors with *all* of them only. ``None`` is returned unchanged.
    tag_id : str, optional
        Format string for temporary tags.

    Returns
    -------
    site_tags : None or tuple[str]
        One tag per site. A temporary tag replaces each group.
    untag_groups : callable
        Removes temporary tags from the given networks and all tensors tagged
        by this function. This includes tensors since removed from a network.

    Examples
    --------

        >>> site_tags = [
        ...     "I0",                   # tag I0
        ...     ("I1", "I2"),           # tag I1 or I2
        ...     ("I3", ("I4", "KET")),  # tag I3, or tags I4 and KET
        ... ]

    """
    if site_tags is None:
        return None, lambda *tns: None

    if all(isinstance(st, str) for st in site_tags):
        return tuple(site_tags), lambda *tns: None

    if isinstance(tn, TensorNetwork):
        tns = (tn,)
    else:
        tns = tuple(tn)

    new_site_tags = []
    temp_tags = []
    # algorithms can drop tagged initial tensors, so we record them as well
    tagged_tensors = {}

    for i, group in enumerate(site_tags):
        if isinstance(group, str):
            new_site_tags.append(group)
            continue

        group = tuple(group)
        if (len(group) == 1) and isinstance(group[0], str):
            new_site_tags.append(group[0])
            continue

        # is a group
        site_tag = tag_id.format(i)
        new_site_tags.append(site_tag)
        temp_tags.append(site_tag)
        for where in group:
            # "all" accepts one tag or a sequence of tags
            for tni in tns:
                tni.add_tag(
                    site_tag, where=where, which="all", record=tagged_tensors
                )

    def untag_groups(*tns):
        for tni in tns:
            tni.drop_tags(temp_tags)
        while tagged_tensors:
            tensor, tensor_temp_tags = tagged_tensors.popitem()
            tensor.drop_tags(tensor_temp_tags)

    return tuple(new_site_tags), untag_groups


def sortedtuple(x):
    return tuple(sorted(x))


def _gen_output_inds(all_inds):
    """Generate the output, i.e. unique, indices from the set ``inds``. Raise
    if any index found more than twice.
    """
    for ind, freq in frequencies(all_inds).items():
        if freq > 2:
            raise ValueError(
                f"The index {ind} appears more than twice! If this is "
                "intentionally a 'hyper' tensor network you will need to "
                "explicitly supply `output_inds` when contracting for example."
            )
        elif freq == 1:
            yield ind


_VALID_CONTRACT_GET = {"expression", "tree", "path", "symbol-map", "path-info"}


def _tensor_contract_get_other(
    arrays, inds, inds_out, shapes, get, **contract_opts
):
    check_opt("get", get, _VALID_CONTRACT_GET)

    if get == "expression":
        # account for possible constant tensors
        constants = contract_opts.pop("constants", None)
        if constants is not None:
            constants = {c: arrays[c] for c in constants}
        return array_contract_expression(
            inputs=inds,
            output=inds_out,
            shapes=shapes,
            constants=constants,
            **contract_opts,
        )

    if get == "tree":
        return array_contract_tree(
            inputs=inds, output=inds_out, shapes=shapes, **contract_opts
        )

    if get == "path":
        return array_contract_path(
            inputs=inds, output=inds_out, shapes=shapes, **contract_opts
        )

    if get == "symbol-map":
        return inds_to_symbols(inds)

    if get == "path-info":
        pathinfo = array_contract_pathinfo(
            inputs=inds, output=inds_out, shapes=shapes, **contract_opts
        )
        pathinfo.quimb_symbol_map = inds_to_symbols(inds)
        return pathinfo


def maybe_realify_scalar(data):
    """If ``data`` is a numpy array, check if its complex with small imaginary
    part, and if so return only the real part, otherwise do nothing.
    """
    if isinstance(data, np.ndarray):
        data = realify_scalar(data.item())
    return data


def tensor_contract(
    *tensors: "Tensor",
    output_inds=None,
    optimize=None,
    get=None,
    backend=None,
    preserve_tensor=False,
    drop_tags=False,
    strip_exponent=False,
    exponent=None,
    check_zero=False,
    **contract_opts,
):
    """Contract a collection of tensors into a scalar or tensor, automatically
    aligning their indices and computing an optimized contraction path.
    The output tensor will have the union of tags from the input tensors.

    Parameters
    ----------
    tensors : sequence of Tensor
        The tensors to contract.
    output_inds : sequence of str
        The output indices. These can be inferred if the contraction has no
        'hyper' indices, in which case the output indices are those that appear
        only once in the input indices, and ordered as they appear in the
        inputs. For hyper indices or a specific ordering, these must be
        supplied.
    optimize : str, PathOptimizer, ContractionTree or path_like, optional
        The contraction path optimization strategy to use.

        - ``None``: use the default strategy,
        - ``str``: use the preset strategy with the given name,
        - ``cotengra.HyperOptimizer``: find the contraction using this
          optimizer, supports slicing,
        - ``opt_einsum.PathOptimizer``: find the path using this optimizer.
        - ``cotengra.ContractionTree``: use this exact tree, supports slicing,
        - ``path_like``: use this exact path.

        Contraction with ``cotengra`` might be a bit more efficient but the
        main reason would be to handle sliced contraction automatically, as
        well as the fact that it uses ``autoray`` internally.
    get : str, optional
        What to return. If:

        - ``None`` (the default) - return the resulting scalar or Tensor.
        - ``'expression'`` - return a callbable expression that performs the
          contraction and operates on the raw arrays.
        - ``'tree'`` - return the ``cotengra.ContractionTree`` describing the
          contraction.
        - ``'path'`` - return the raw 'path' as a list of tuples.
        - ``'symbol-map'`` - return the dict mapping indices to 'symbols'
          (single unicode letters) used internally by ``cotengra``
        - ``'path-info'`` - return the ``opt_einsum.PathInfo`` path object
          with detailed information such as flop cost. The symbol-map is also
          added to the ``quimb_symbol_map`` attribute.

    backend : {'auto', 'numpy', 'jax', 'cupy', 'tensorflow', ...}, optional
        Which backend to use to perform the contraction. Supplied to
        `cotengra`.
    preserve_tensor : bool, optional
        Whether to return a tensor regardless of whether the output object
        is a scalar (has no indices) or not.
    drop_tags : bool, optional
        Whether to drop all tags from the output tensor. By default the output
        tensor will keep the union of all tags from the input tensors.
    strip_exponent : bool, optional
        If `True`, return the exponent of the result, log10, as well as the
        rescaled 'mantissa'. Useful for very large or small values.
    exponent : float, optional
        If supplied, an overall base exponent to scale the result by.
    check_zero : bool, optional
        If ``True``, when ``strip_exponent=True``, check for exactly zero
        intermediates and result, which are returned as a zero mantissa with
        exponent ``0.0`` rather than ``nan``. Off by default to avoid data
        dependent branching when tracing and computing gradients etc.
    contract_opts
        Passed to ``cotengra.array_contract``.

    Returns
    -------
    scalar or Tensor
    """
    # Fast path for contracting 2 dense numpy tensors (bypasses cotengra + autoray)
    if (
        len(tensors) == 2
        and get is None
        and not strip_exponent
        and exponent is None
        and not contract_opts
        and (backend is None or backend == "numpy")
    ):
        t1, t2 = tensors
        a1 = t1._data
        a2 = t2._data
        if type(a1) is np.ndarray and type(a2) is np.ndarray:
            i1 = t1._inds
            i2 = t2._inds
            # Ensure no repeated indices within either tensor (trace / diagonal)
            s1 = set(i1)
            s2 = set(i2)
            if len(s1) == len(i1) and len(s2) == len(i2):
                shared = s1 & s2
                if output_inds is None:
                    ax1 = []
                    ax2 = []
                    rem1 = []
                    i2_pos = {ix: j for j, ix in enumerate(i2)}
                    for j, ix in enumerate(i1):
                        if ix in shared:
                            ax1.append(j)
                            ax2.append(i2_pos[ix])
                        else:
                            rem1.append(ix)
                    rem_inds = tuple(rem1) + tuple(ix for ix in i2 if ix not in shared)
                    out = np.tensordot(a1, a2, axes=(ax1, ax2))
                    if not rem_inds and not preserve_tensor:
                        return maybe_realify_scalar(out)
                    tags = oset() if drop_tags else (t1._tags | t2._tags)
                    return Tensor(data=out, inds=rem_inds, tags=tags)
                else:
                    inds_out = tuple(output_inds)
                    rem_set = (s1 ^ s2)
                    if len(inds_out) == len(rem_set) and set(inds_out) == rem_set:
                        ax1 = []
                        ax2 = []
                        rem1 = []
                        i2_pos = {ix: j for j, ix in enumerate(i2)}
                        for j, ix in enumerate(i1):
                            if ix in shared:
                                ax1.append(j)
                                ax2.append(i2_pos[ix])
                            else:
                                rem1.append(ix)
                        rem_inds = tuple(rem1) + tuple(ix for ix in i2 if ix not in shared)
                        out = np.tensordot(a1, a2, axes=(ax1, ax2))
                        if rem_inds != inds_out:
                            pos_map = {ix: j for j, ix in enumerate(rem_inds)}
                            out = out.transpose(tuple(pos_map[ix] for ix in inds_out))
                        if not inds_out and not preserve_tensor:
                            return maybe_realify_scalar(out)
                        tags = oset() if drop_tags else (t1._tags | t2._tags)
                        return Tensor(data=out, inds=inds_out, tags=tags)

    inds, shapes, arrays = zip(*((t.inds, t.shape, t.data) for t in tensors))

    if output_inds is None:
        # sort output indices by input order for efficiency and consistency
        inds_out = tuple(_gen_output_inds(concat(inds)))
    else:
        inds_out = tuple(output_inds)

    if get is not None:
        return _tensor_contract_get_other(
            arrays=arrays,
            inds=inds,
            inds_out=inds_out,
            shapes=shapes,
            get=get,
            optimize=optimize,
            **contract_opts,
        )

    # perform the contraction!
    data_out = array_contract(
        arrays,
        inds,
        inds_out,
        optimize=optimize,
        strip_exponent=strip_exponent,
        check_zero=check_zero,
        backend=backend,
        **contract_opts,
    )

    if strip_exponent:
        # mantissa and exponent returned separately
        data_out, result_exponent = data_out

        if exponent is not None and not (
            check_zero and do("max", do("abs", data_out)) == 0.0
        ):
            # custom base exponent supplied
            result_exponent = result_exponent + exponent

    elif exponent is not None:
        # custom exponent but not stripping, so we need to scale the result
        data_out = data_out * 10**exponent

    if not inds_out and not preserve_tensor:
        # return a scalar, possibly casting to real
        # but only if numpy with v. small imag part
        result = maybe_realify_scalar(data_out)
    else:
        if drop_tags:
            tags_out = None
        else:
            # union of all tags
            tags_out = oset_union(t.tags for t in tensors)

        result = Tensor(data=data_out, inds=inds_out, tags=tags_out)

    if strip_exponent:
        return result, result_exponent

    return result


# generate a random base to avoid collisions on difference processes ...
_RAND_PREFIX = str(uuid.uuid4())[:6]
# but then make the list orderable to help contraction caching
_RAND_ALPHABET = string.ascii_uppercase + string.ascii_lowercase
RAND_UUIDS = map(
    "".join,
    itertools.chain.from_iterable(
        itertools.product(_RAND_ALPHABET, repeat=repeat)
        for repeat in itertools.count(5)
    ),
)


def rand_uuid(base=""):
    """Return a guaranteed unique, shortish identifier, optional appended
    to ``base``.

    Examples
    --------
    >>> rand_uuid()
    '_2e1dae1b'

    >>> rand_uuid('virt-bond')
    'virt-bond_bf342e68'
    """
    return f"{base}_{_RAND_PREFIX}{next(RAND_UUIDS)}"


_VALID_SPLIT_GET = {None, "arrays", "tensors", "values"}


def tensor_split(
    T: "Tensor",
    left_inds,
    *,
    method="auto",
    absorb="auto",
    max_bond=None,
    cutoff="auto",
    cutoff_mode="rel",
    renorm=None,
    get=None,
    ltags=None,
    rtags=None,
    stags=None,
    bond_ind=None,
    right_inds=None,
    matrix_svals=False,
    info=None,
    **kwargs,
):
    """Decompose a tensor into two tensors (and possibly singular values) by
    fusing its indices into left and right sets, and performing a matrix
    decomposition. Truncation is controlled by ``max_bond`` and ``cutoff``.

    The key parameter ``absorb`` specifies the *desired form* of the returned
    factors (i.e. where the singular values are effectively 'absorbed'), and
    ``method`` specifies the underlying method used to compute that form.

    Parameters
    ----------
    T : Tensor or TNLinearOperator
        The tensor (network) to split.
    left_inds : str or sequence of str
        The index or sequence of inds, which ``T`` should already have, to
        split to the 'left'. You can supply ``None`` here if you supply
        ``right_inds`` instead.
    method : str, optional
        The decomposition method to use:

        - ``'auto'``: use the default method based on ``absorb`` and whether
          truncation is requested via ``max_bond`` and/or ``cutoff``.

        The five main methods are:

        - ``'svd'``: full SVD, allowing all truncation options.
        - ``'svd:eig'``: full SVD via eigendecomposition, allowing all
          truncation options. This can be faster than the standard SVD, but
          entails some loss of precision.
        - ``'svd:rand'``: low-rank SVD via randomized projection, allowing
          static and non-cumulative dynamic truncation.
        - ``'qr'``: QR decomposition, by default left factor is isometric.
        - ``'qr:cholesky'``: QR decomposition via Cholesky factorization, by
          default left factor is isometric. This can be faster than the
          standard QR, but entails some loss of precision.

        All of these can return different forms (and take various shortucts)
        based on ``absorb``. Other methods are:

        - ``'lq'``: LQ decomposition, right factor is isometric. This is simply
          an alias for ``method='qr'`` with ``absorb='left'``.
        - ``'eigh'``: full eigen-decomposition, array must be hermitian.
        - ``'eigsh'``: iterative eigen-decomposition, array must be hermitian.
        - ``'svds'``: iterative SVD, allows truncation.
        - ``'isvd'``: iterative SVD using interpolative methods, allows
          truncation (see :mod:`scipy.linalg.interpolative`).
        - ``'rsvd'``: randomized iterative SVD with truncation (alternative
          implementation).
        - ``'lu'``: full LU decomposition, allows truncation. Favors sparsity
          but is not rank optimal.
        - ``'polar_right'``: polar decomposition as ``A = U @ P``.
        - ``'polar_left'``: polar decomposition as ``A = P @ U``.
        - ``'cholesky'``: cholesky decomposition, array must be positive
          definite.

    absorb : str or None, optional
        Desired form the decomposition / where to absorb the singular- or
        eigen- values. Common options are:

        - ``'auto'``: use the method's default absorb mode.
        - ``'both'`` / ``'Usq,sqVH'``: absorb ``sqrt(s)`` into both factors.
        - ``'left'`` / ``'Us,VH'``: absorb ``s`` into the left factor,
          leaving the right factor isometric (LQ-like).
        - ``'right'`` / ``'U,sVH'``: absorb ``s`` into the right factor,
          leaving the left factor isometric (QR-like).
        - ``None`` / ``'U,s,VH'``: do not absorb ``s`` — it is returned as its
          own tensor. If ``get=None`` the tensor network will have a hyperedge
          connecting three tensors on the new bond index. If ``get='tensors'``
          or ``get='arrays'`` a tuple ``(left, s, right)`` is returned.

        Additional options for returning partial results (e.g. only one
        factor, in which case the unrequested factor is returned as ``None``):

        - ``'lorthog'`` / ``'U'``: return only the left isometric factor.
        - ``'rorthog'`` / ``'VH'``: return only the right isometric factor.
        - ``'lfactor'`` / ``'Us'``: return only the left factor with ``s``
          absorbed (the L in an LQ decomposition).
        - ``'rfactor'`` / ``'sVH'``: return only the right factor with ``s``
          absorbed (the R in a QR decomposition).

        Only some ``absorb`` options are valid for some ``method`` options.
    max_bond : None or int
        If integer, the maximum number of singular values to keep, regardless
        of ``cutoff``.
    cutoff : float or "auto", optional
        The threshold below which to discard singular values, only applies to
        rank revealing methods (not QR, LQ, or cholesky etc.). With
        ``"auto"``, use ``1e-10`` for exact methods and no cutoff for
        randomized SVD.
    cutoff_mode : {"rel", "rsum2", "rsum1", "abs", "sum2", "sum1"}, optional
        How to interpret ``cutoff`` when discarding singular values:

        - ``'rel'``: values less than ``cutoff * s[0]`` discarded.
        - ``'rsum2'``: sum squared of values discarded must be less than
          ``cutoff`` times the total sum of squared values.
        - ``'rsum1'``: sum of values discarded must be less than ``cutoff``
          times the total sum of values.
        - ``'abs'``: values less than ``cutoff`` discarded.
        - ``'sum2'``: sum squared of values discarded must be ``< cutoff``.
        - ``'sum1'``: sum values discarded must be ``< cutoff``.

    renorm : int or bool, optional
        Whether to renormalize the kept singular values to maintain the
        Frobenius or nuclear norm. ``0`` or ``False`` means no renormalization.
        ``True`` uses power 1 for ``sum1``/``rsum1`` and power 2 otherwise.
    ltags : sequence of str, optional
        Add these new tags to the left tensor.
    rtags : sequence of str, optional
        Add these new tags to the right tensor.
    stags : sequence of str, optional
        Add these new tags to the singular value tensor.
    bond_ind : str, optional
        Explicitly name the new bond, else a random one will be generated.
        If ``matrix_svals=True`` then this should be a tuple of two indices,
        one for the left and right bond respectively.
    right_inds : sequence of str, optional
        Explicitly give the right indices, otherwise they will be worked out.
        This is a minor performance feature.
    matrix_svals : bool, optional
        If ``True``, return the singular values as a diagonal 2D array or
        Tensor, otherwise return them as a 1D array. This is only relevant if
        returning the singular value in some form.
    info : dict or None, optional
        If a dict is passed, store truncation info in the dict. Currently only
        supports the key 'error' for the truncation error, which is only
        computed if ``method in {"svd", "svd:eig"}``.

    Returns
    -------
    TensorNetwork or tuple[Tensor] or tuple[array] or 1D-array
        Depending on if ``get`` is ``None``, ``'tensors'``, ``'arrays'``, or
        ``'values'``. In the first three cases, if ``absorb`` is set, then the
        returned objects correspond to ``(left, right)`` whereas if
        ``absorb=None`` the returned objects correspond to
        ``(left, singular_values, right)``.

    See Also
    --------
    array_split
    """
    check_opt("get", get, _VALID_SPLIT_GET)

    t_inds = T.inds
    if left_inds is None:
        r_set = (
            {right_inds}
            if isinstance(right_inds, (str, int))
            else set(right_inds)
        )
        left_inds = tuple(i for i in t_inds if i not in r_set)
    elif isinstance(left_inds, (str, int)):
        left_inds = (left_inds,)
    elif type(left_inds) is not tuple:
        left_inds = tuple(dict.fromkeys(left_inds))

    if right_inds is None:
        l_set = set(left_inds)
        right_inds = tuple(i for i in t_inds if i not in l_set)
    elif isinstance(right_inds, (str, int)):
        right_inds = (right_inds,)
    elif type(right_inds) is not tuple:
        right_inds = tuple(dict.fromkeys(right_inds))

    nleft = len(left_inds)
    nright = len(right_inds)

    if isinstance(T, spla.LinearOperator):
        left_dims = T.ldims
        right_dims = T.rdims
        array = T
    else:
        target_inds = left_inds + right_inds
        data = T._data
        if t_inds != target_inds:
            ind_pos = {ind: i for i, ind in enumerate(t_inds)}
            if len(ind_pos) != len(target_inds) or any(
                i not in ind_pos for i in target_inds
            ):
                raise ValueError(
                    "'output_inds' must be permutation of the current"
                    f" tensor indices, but {set(t_inds)} != {set(target_inds)}"
                )
            perm = tuple(ind_pos[i] for i in target_inds)
            data = (
                data.transpose(perm)
                if type(data) is np.ndarray
                else do("transpose", data, perm)
            )
        shape = data.shape
        left_dims = shape[:nleft]
        right_dims = shape[nleft:]

        if (nleft, nright) != (1, 1):
            if type(data) is np.ndarray:
                dl = 1
                for d in left_dims:
                    dl *= d
                dr = 1
                for d in right_dims:
                    dr *= d
                array = data.reshape((dl, dr))
            else:
                array = do(
                    "fuse", data, range(nleft), range(nleft, nleft + nright)
                )
        else:
            array = data

    if get == "values":
        s = array_svals(array, method=method, **kwargs)
        if matrix_svals:
            s = do("diag", s)
        return s

    # do the matrix decomposition!
    left, s, right = array_split(
        array,
        method=method,
        absorb=absorb,
        max_bond=max_bond,
        cutoff=cutoff,
        cutoff_mode=cutoff_mode,
        renorm=renorm,
        info=info,
        **kwargs,
    )
    # note `s` itself will be None unless `absorb=None` is specified

    if nleft != 1 and left is not None:
        if type(left) is np.ndarray:
            left = left.reshape((*left_dims, left.shape[1]))
        else:
            left = unfuse(left, axis=0, axis_dims=left_dims)

    if nright != 1 and right is not None:
        if type(right) is np.ndarray:
            right = right.reshape((right.shape[0], *right_dims))
        else:
            right = unfuse(right, axis=1, axis_dims=right_dims)

    if get == "arrays":
        if absorb is None:
            if matrix_svals:
                s = do("diag", s)
            return left, s, right
        return left, right

    if matrix_svals:
        # need two bonds on either side of the singular value matrix
        if bond_ind is None:
            bond_ind_l = rand_uuid()
            bond_ind_r = rand_uuid()
        else:
            bond_ind_l, bond_ind_r = bond_ind
    else:
        # only need one bond
        if bond_ind is None:
            bond_ind = rand_uuid()
        bond_ind_l = bond_ind_r = bond_ind

    # check if we have created left and/or right isometric tensors
    left_isom, right_isom = parse_split_left_right_isom(method, absorb)

    t_tags = T._tags
    if left is not None:
        Tl = Tensor(
            data=left,
            inds=(*left_inds, bond_ind_l),
            tags=t_tags if ltags is None else (t_tags | tags_to_oset(ltags)),
            left_inds=left_inds if left_isom else None,
        )
    else:
        Tl = None

    if right is not None:
        Tr = Tensor(
            data=right,
            inds=(bond_ind_r, *right_inds),
            tags=t_tags if rtags is None else (t_tags | tags_to_oset(rtags)),
            left_inds=right_inds if right_isom else None,
        )
    else:
        Tr = None

    if absorb is None:
        # need to also wrap the singular values as a tensor
        stags = T.tags | tags_to_oset(stags)
        if matrix_svals:
            s = do("diag", s)
            Ts = Tensor(data=s, inds=(bond_ind_l, bond_ind_r), tags=stags)
        else:
            Ts = Tensor(data=s, inds=(bond_ind,), tags=stags)

        tensors = (Tl, Ts, Tr)
    else:
        tensors = (Tl, Tr)

    if get == "tensors":
        return tensors

    return TensorNetwork(tensors, virtual=True)


def tensor_canonize_bond(
    ta: "Tensor",
    tb: "Tensor",
    absorb="right",
    gauges=None,
    gauge_smudge=1e-6,
    create_bond=False,
    swap_inds=None,
    bond_ind=None,
    **split_opts,
):
    r"""Inplace 'canonization' of two tensors. This gauges the bond between
    the two such that ``ta`` is isometric::

          |   |          |   |          |   |
        --1---2--  =>  -->~R-2--  =>  -->~~~O--
          |   |          |   |          |   |
          .                ...
         <QR>              contract

    Parameters
    ----------
    ta : Tensor
        The tensor to be isometrized.
    tb : Tensor
        The tensor to absorb the R-factor into.
    absorb : {'right', 'left', 'both', None}, optional
        Which tensor to effectively absorb the singular values into.
    gauges : None or dict, optional
        If supplied, a dict of bond gauges to perform the canonization with
        respect to.
    gauge_smudge : float, optional
        If gauges are supplied, the smudge to use when gauging, relative to
        the largest gauge value.
    create_bond : bool, optional
        If ``True``, and there is no bond between the two tensors, create a
        new bond with size 1 before canonizing. Else raise an error.
    swap_inds : str or sequence[str], optional
        In the process of canonizing, swap this or these indices from the
        current tensor to the other. This is useful for example for 'moving' a
        physical index.
    bond_ind : str or set, optional
        If creating a new bond or fusing multiple bonds, use this as the name
        of the new bond. If a set is supplied, prefer any existing index in it.
    split_opts
        Supplied to :func:`~quimb.tensor.tensor_core.tensor_split`, with
        modified defaults of ``method=='qr'`` and ``absorb='right'``.
    """
    check_opt("absorb", absorb, ("left", "both", "right"))
    split_opts.setdefault("cutoff", 0.0)

    if absorb == "both":
        # same as doing reduced compression with no truncation
        return tensor_compress_bond(
            ta,
            tb,
            gauges=gauges,
            gauge_smudge=gauge_smudge,
            create_bond=create_bond,
            swap_inds=swap_inds,
            bond_ind=bond_ind,
            **split_opts,
        )

    split_opts.setdefault("absorb", "right")
    if absorb == "left":
        ta, tb = tb, ta

    lix, bond_ind, rix = tensor_make_single_bond(
        ta,
        tb,
        gauges=gauges,
        create_bond=create_bond,
        bond_ind=bond_ind,
    )

    if not bond_ind:
        raise ValueError(
            "The tensors specified don't share an bond. "
            "To create one automatically, set `create_bond=True`."
        )

    if swap_inds is not None:
        if isinstance(swap_inds, str):
            swap_inds = {swap_inds}
        else:
            swap_inds = set(swap_inds)

        new_lix = []
        bix = [bond_ind]
        for ind in lix:
            if ind in swap_inds:
                bix.append(ind)
                swap_inds.remove(ind)
            else:
                new_lix.append(ind)

        if swap_inds:
            raise NotImplementedError(
                "Can currently only swap indices from isometric to reduced."
            )

        lix = tuple(new_lix)
        bix = tuple(bix)
    else:
        # just splitting off the single shared index
        bix = (bond_ind,)

    # XXX: only check if gauges is None?
    if (
        (swap_inds is None)
        and (ta.left_inds is not None)
        and (set(ta.left_inds) == set(lix))
    ):
        # tensor is already isometric with respect to shared bonds
        # (only valid as a shortcut when we aren't also moving an index)
        return

    if gauges is not None:
        # gauge outer and inner but only revert outer
        absorb = None
        tn = ta | tb
        outer, _ = tn.gauge_simple_insert(gauges, smudge=gauge_smudge)
        gauges.pop(bond_ind, None)

    # Fast path for dense numpy bond canonization (no swap_inds, no gauges,
    # standard QR absorb='right' with cutoff=0.0): avoids allocating 3 intermediate
    # Tensor objects, cotengra contraction, and transpose_like_.
    if (
        swap_inds is None
        and gauges is None
        and type(ta._data) is np.ndarray
        and type(tb._data) is np.ndarray
        and split_opts.get("absorb") == "right"
        and split_opts.get("cutoff", 0.0) == 0.0
        and split_opts.get("method", "qr") == "qr"
        and len(split_opts) <= 3
        and set(split_opts).issubset({"absorb", "cutoff", "method"})
    ):
        ta_data = ta._data
        tb_data = tb._data
        ta_inds = ta._inds
        tb_inds = tb._inds
        pos_a = ta_inds.index(bond_ind)
        pos_b = tb_inds.index(bond_ind)
        ndim_a = ta_data.ndim
        ndim_b = tb_data.ndim

        if pos_a != ndim_a - 1:
            perm_a = tuple(i for i in range(ndim_a) if i != pos_a) + (pos_a,)
            ta_moved = ta_data.transpose(perm_a)
        else:
            ta_moved = ta_data
        shape_a = ta_moved.shape
        d_b = shape_a[-1]
        mat = ta_moved.reshape(-1, d_b)
        if mat.dtype.kind in ("f", "c"):
            Q, _, R = _qr_stabilized_numba(np.ascontiguousarray(mat))
        else:
            Q, _, R = array_split(mat, method="qr", cutoff=0.0, absorb="right")
        new_d = Q.shape[1]
        Q = Q.reshape(shape_a[:-1] + (new_d,))
        if pos_a != ndim_a - 1:
            inv_perm_a = tuple(range(pos_a)) + (ndim_a - 1,) + tuple(range(pos_a, ndim_a - 1))
            Q = Q.transpose(inv_perm_a)

        shape_b = tb_data.shape
        if pos_b == 0:
            tb_new_data = (R @ tb_data.reshape(d_b, -1)).reshape((new_d,) + shape_b[1:])
        elif pos_b == ndim_b - 1:
            tb_new_data = (tb_data.reshape(-1, d_b) @ R.T).reshape(shape_b[:-1] + (new_d,))
        else:
            perm_b = (pos_b,) + tuple(i for i in range(ndim_b) if i != pos_b)
            tb_m = tb_data.transpose(perm_b)
            tb_new_data = (R @ tb_m.reshape(d_b, -1)).reshape((new_d,) + tb_m.shape[1:])
            inv_perm_b = tuple(range(1, pos_b + 1)) + (0,) + tuple(range(pos_b + 1, ndim_b))
            tb_new_data = tb_new_data.transpose(inv_perm_b)

        ta._data = Q
        ta._left_inds = lix
        tb._data = tb_new_data
        tb._left_inds = None
        return

    tmp_bnd = rand_uuid()

    ta_Q, ta_R = tensor_split(
        ta,
        left_inds=lix,
        right_inds=bix,
        get="tensors",
        bond_ind=tmp_bnd,
        **split_opts,
    )
    tb_new = ta_R @ tb

    if swap_inds is None:
        # want to update tensors inplace, keeping original index order
        ta_Q.transpose_like_(ta)
        tb_new.transpose_like_(tb)
        ta.modify(data=ta_Q.data, left_inds=lix)
        tb.modify(data=tb_new.data)
    else:
        # can't keep index order if we're moving an index
        # but at least retain name of bond connecting tensors
        inds_a = (*lix, bond_ind)
        inds_b = (*bix, *rix)

        ta.modify(data=ta_Q.data, inds=inds_a, left_inds=lix)
        tb.modify(data=tb_new.data, inds=inds_b)

    if gauges is not None:
        tn.gauge_simple_remove(outer=outer)


def choose_local_compress_gauge_settings(
    canonize=True,
    tree_gauge_distance=None,
    canonize_distance=None,
    canonize_after_distance=None,
    mode="auto",
):
    """Choose default gauge settings for arbitrary geometry local compression."""
    if tree_gauge_distance is None:
        if canonize:
            # default to r=3 gauge
            tree_gauge_distance = 3
        else:
            tree_gauge_distance = 0

    if mode == "auto":
        if tree_gauge_distance == 0:
            # equivalent to basic mode anyway
            mode = "basic"
        else:
            mode = "virtual-tree"

    if canonize_distance is None:
        # default to the tree gauge distance
        canonize_distance = tree_gauge_distance

    if canonize_after_distance is None:
        if mode == "virtual-tree":
            # can avoid resetting the tree gauge
            canonize_after_distance = 0
        elif mode == "basic":
            # do an eager tree guage and reset
            canonize_after_distance = tree_gauge_distance

    return canonize_distance, canonize_after_distance, mode


def tensor_compress_bond(
    ta: "Tensor",
    tb: "Tensor",
    *,
    reduced=True,
    absorb="both",
    gauges=None,
    gauge_smudge=1e-6,
    create_bond=False,
    swap_inds=None,
    bond_ind=None,
    inds=None,
    info=None,
    reduce_opts=None,
    compress_opts=None,
    **kwargs,
):
    r"""Inplace compress between the two single tensors. It follows the
    following steps (by default) to minimize the size of SVD performed::

        a)│   │        b)│        │        c)│       │
        ━━●━━━●━━  ->  ━━>━━○━━○━━<━━  ->  ━━>━━━M━━━<━━
          │   │          │  ....  │          │       │
         <*> <*>          contract              <*>
         QR   LQ            -><-                SVD

                  d)│            │        e)│   │
              ->  ━━>━━━ML──MR━━━<━━  ->  ━━●───●━━
                    │....    ....│          │   │
                  contract  contract          ^compressed bond
                    -><-      -><-

    Parameters
    ----------
    ta : Tensor
        The left tensor.
    tb : Tensor
        The right tensor.
    max_bond : int or None, optional
        The maxmimum bond dimension.
    cutoff : float, optional
        The singular value cutoff to use.
    reduced : {True, False, "left", "right"}, optional
        Whether to perform the QR reduction as above or not. If False, contract
        both tensors together and perform a single SVD. If 'left' or 'right'
        then just perform the svd on the left or right tensor respectively.
        This can still be optimal if the other tensor is already isometric,
        i.e. the pair are right or left canonical respectively.
    absorb : {'both', 'left', 'right', None}, optional
        Where to absorb the singular values after decomposition.
    gauges : None or dict, optional
        If supplied, a dict of bond gauges to perform the compression with
        respect to.
    gauge_smudge : float, optional
        If gauges are supplied, the smudge to use when gauging, relative to
        the largest gauge value.
    create_bond : bool, optional
        If ``True``, and there is no bond between the two tensors, create a
        new bond with size 1 before compressing. Else raise an error.
    swap_inds : str or sequence[str], optional
        In the process of compressing, swap this or these indices from the
        current tensor to the other. This is useful for example for 'moving' a
        physical index.
    bond_ind : str or set, optional
        If creating a new bond or fusing multiple bonds, use this as the name
        of the new bond. If a set is supplied, prefer any existing index in it.
    inds : None or tuple[sequence[str], str, sequence[str]], optional
        Optionally specify the left, bond, and right indices to use for the
        compression. By default these are worked out automatically, but this
        can be supplied to exclude for example shared indices.
    info : None or dict, optional
        A dict for returning extra information such as the singular values.
    reduce_opts : dict, optional
        Supplied to :func:`~quimb.tensor.tensor_core.tensor_split` for the
        reduction step. Values set here take precedence over any defaults.
    compress_opts : dict, optional
        Supplied to :func:`~quimb.tensor.tensor_core.tensor_split`. Values set
        here take precedence over any defaults.
    kwargs
        Extra keyword arguments are combined into `compress_opts`, though
        existing items in `compress_opts` take precedence over `kwargs`.
    """
    reduce_opts = ensure_dict(reduce_opts)
    reduce_opts.setdefault("get", "tensors")
    reduce_opts.setdefault("cutoff", 0.0)

    compress_opts = kwargs | ensure_dict(compress_opts)
    compress_opts.setdefault("get", "tensors")

    if inds is None:
        lix, bond_ind, rix = tensor_make_single_bond(
            ta,
            tb,
            gauges=gauges,
            create_bond=create_bond,
            bond_ind=bond_ind,
        )
    else:
        lix, bond_ind, rix = inds

    if not bond_ind:
        raise ValueError(
            "The tensors specified don't share an bond. "
            "To create one automatically, set `create_bond=True`."
        )

    if swap_inds is not None:
        raise NotImplementedError(
            "Swapping indices during compression is not yet implemented."
        )

    if gauges is not None:
        absorb = None
        tn = ta | tb
        outer, _ = tn.gauge_simple_insert(gauges, smudge=gauge_smudge)

    if reduced is True:
        # a) -> b) : decompose both into isometric and reduced factors
        tmp_bix_1 = rand_uuid()
        ta_Q, ta_R = ta.split(
            left_inds=lix,
            right_inds=bond_ind,
            bond_ind=tmp_bix_1,
            absorb="right",
            **reduce_opts,
        )
        tmp_bix_2 = rand_uuid()
        tb_R, tb_Q = tb.split(
            left_inds=bond_ind,
            right_inds=rix,
            bond_ind=tmp_bix_2,
            absorb="left",
            **reduce_opts,
        )

        # b) -> c) : form the reduced core
        tc = ta_R @ tb_R

        # c) -> d) : split the reduced core
        tc_left, *s, tc_right = tc.split(
            left_inds=[tmp_bix_1],
            right_inds=[tmp_bix_2],
            bond_ind=bond_ind,
            absorb=absorb,
            **compress_opts,
        )

        # d) -> e) : combine core factors with isometric factors
        ta_compressed = ta_Q.contract(tc_left, output_inds=ta.inds)
        tb_compressed = tc_right.contract(tb_Q, output_inds=tb.inds)

    elif reduced == "right":
        # if left canonical, just do svd on right tensor
        tc, *s, tb_compressed = tb.split(
            left_inds=bond_ind,
            right_inds=rix,
            absorb=absorb,
            **compress_opts,
        )
        ta_compressed = ta @ tc
        ta_compressed.transpose_like_(ta)
        tb_compressed.transpose_like_(tb)

        if absorb == "right":
            # can't mark left tensor as isometric if absorbed into right tensor
            absorb = "both"

    elif reduced == "left":
        # if right canonical, just do svd on left tensor
        ta_compressed, *s, tc = ta.split(
            left_inds=lix,
            right_inds=bond_ind,
            absorb=absorb,
            **compress_opts,
        )
        tb_compressed = tc @ tb
        ta_compressed.transpose_like_(ta)
        tb_compressed.transpose_like_(tb)

        if absorb == "left":
            # can't mark right tensor as isometric if absorbed into left tensor
            absorb = "both"

    elif reduced == "lazy":
        compress_opts.setdefault("method", "isvd")
        tc = TNLinearOperator((ta, tb), lix, rix)
        ta_compressed, *s, tb_compressed = tc.split(
            absorb=absorb,
            **compress_opts,
        )
        ta_compressed.transpose_like_(ta)
        tb_compressed.transpose_like_(tb)

    elif reduced is False:
        tc = ta @ tb
        ta_compressed, *s, tb_compressed = tc.split(
            left_inds=lix,
            absorb=absorb,
            **compress_opts,
        )
        ta_compressed.transpose_like_(ta)
        tb_compressed.transpose_like_(tb)

    else:
        raise ValueError(
            f"Unrecognized value for `reduced` argument: {reduced}."
            "Valid options are {True, False, 'left', 'right', 'lazy'}."
        )

    # update with the new compressed data
    ta.modify(data=ta_compressed.data)
    tb.modify(data=tb_compressed.data)

    if absorb == "right":
        ta.modify(left_inds=lix)
    elif absorb == "left":
        tb.modify(left_inds=rix)
    # XXX: could also set both sides if absorb=None?

    if s and info is not None:
        info["singular_values"] = s[0].data

    if gauges is not None:
        tn.gauge_simple_remove(outer=outer)
        g = s[0].data
        fact = do("linalg.norm", g)
        g = g / fact
        gauges[bond_ind] = g
        fact_1_2 = fact**0.5
        ta *= fact_1_2
        tb *= fact_1_2


def tensor_balance_bond(t1: "Tensor", t2: "Tensor", smudge=1e-6):
    """Gauge the bond between two tensors such that the norm of the 'columns'
    of the tensors on each side is the same for each index of the bond.

    Parameters
    ----------
    t1 : Tensor
        The first tensor, should share a single index with ``t2``.
    t2 : Tensor
        The second tensor, should share a single index with ``t1``.
    smudge : float, optional
        Avoid numerical issues by 'smudging' the correctional factor by this
        much - the gauging introduced is still exact.
    """
    (ix,) = bonds(t1, t2)
    x = tensor_contract(t1.H, t1, output_inds=[ix]).data
    y = tensor_contract(t2.H, t2, output_inds=[ix]).data
    s = (x + smudge) / (y + smudge)
    t1.multiply_index_diagonal_(ix, s**-0.25)
    t2.multiply_index_diagonal_(ix, s**+0.25)


def tensor_multifuse(
    ts,
    inds,
    gauges=None,
    bond_ind=None,
):
    """For tensors ``ts`` which should all have indices ``inds``, fuse the
    those bonds together, optionally updating ``gauges`` if present. Inplace
    operation.

    Parameters
    ----------
    ts : sequence of Tensor
        The tensors to fuse the indices on.
    inds : sequence of str
        The indices to fuse together.
    gauges : None or dict, optional
        If supplied, a dict of bond gauges to perform the fusion with respect
        to. The gauges will be updated in place to reflect the fusion, and any
        gauges corresponding to the fused indices will be removed.
    bond_ind : str, optional
        The name of the new fused bond. If not supplied, the first index in
        ``inds`` is used as the new bond index.
    """
    if bond_ind is None:
        bond_ind = inds[0]

    if (gauges is not None) and any(ix in gauges for ix in inds):
        # gauge fusing
        gs = [
            gauges.pop(ix)
            if ix in gauges
            # if not present, ones is the identity gauge
            else do("ones", ts[0].ind_size(ix), like=ts[0].data)
            for ix in inds
        ]
        # contract into a single gauge
        gauges[bond_ind] = functools.reduce(lambda x, y: do("kron", x, y), gs)

    if ts[0].isblocksparse():
        # need to drop unaligned sectors pre-fusing
        arrays = [t.data for t in ts]
        axes = [tuple(map(t.inds.index, inds)) for t in ts]
        arrays = do("align_axes", *arrays, axes)
        for t, a in zip(ts, arrays):
            t.modify(data=a)

    # index fusing
    for t in ts:
        t.fuse_({bond_ind: inds})


def tensor_make_single_bond(
    t1: "Tensor",
    t2: "Tensor",
    gauges=None,
    create_bond=False,
    bond_ind=None,
):
    """If two tensors share multibonds, fuse them together and return the left
    indices, bond if it exists, and right indices. Handles simple ``gauges``.
    Inplace operation.

    Parameters
    ----------
    t1 : Tensor
        The first tensor.
    t2 : Tensor
        The second tensor.
    gauges : dict, optional
        A dictionary of gauge tensors, which will be updated in place.
    create : bool, optional
        If ``True``, create a new bond if none exists.
    bond_ind : str or set, optional
        If creating a new bond or fusing multiple bonds, use this as the name
        of the new bond. If a set is supplied, prefer any existing index in it.

    Returns
    -------
    left : list of str
        Indices appearing only on the left tensor.
    bond_ind : str or None
        The bond index of the tensors, or None if they don't share one and
        ``create=False``.
    right : list of str
        Indices appearing only on the right tensor.
    """
    left, shared, right = group_inds(t1, t2)
    nshared = len(shared)

    if nshared == 0:
        if create_bond:
            # create a new bond between the tensors
            if not isinstance(bond_ind, str):
                # None or set-like, just generate a random name
                bond_ind = rand_uuid()
            new_bond(t1, t2, name=bond_ind)
        else:
            bond_ind = None
    else:
        if bond_ind is None:
            bond_ind = shared[0]
        elif not isinstance(bond_ind, str):
            # set-like, prefer any shared index that appears in the set
            for ix in shared:
                if ix in bond_ind:
                    bond_ind = ix
                    break
            else:
                bond_ind = shared[0]

        if nshared > 1:
            tensor_multifuse(
                (t1, t2),
                shared,
                gauges=gauges,
                bond_ind=bond_ind,
            )

    return left, bond_ind, right


def tensor_fuse_squeeze(
    t1: "Tensor",
    t2: "Tensor",
    squeeze=True,
    gauges=None,
    bond_ind=None,
):
    """If ``t1`` and ``t2`` share more than one bond fuse it, and if the size
    of the shared dimenion(s) is 1, squeeze it. Inplace operation.
    """
    _, bond_ind, _ = tensor_make_single_bond(
        t1,
        t2,
        gauges=gauges,
        bond_ind=bond_ind,
    )

    if squeeze and t1.ind_size(bond_ind) == 1:
        t1.squeeze_(include=(bond_ind,))
        t2.squeeze_(include=(bond_ind,))

        if gauges is not None:
            s0_1_2 = gauges.pop(bond_ind).item() ** 0.5
            t1 *= s0_1_2
            t2 *= s0_1_2


@functools.lru_cache(maxsize=128)
def _get_gauge_conditioner(power=1.0, smudge=1e-12):
    """Get a function closed over `power` and `smudge` for conditioning simple
    update style gauges. The smudge is relative to the largest gauge value."""
    if power == 1.0:
        if smudge == 0.0:

            def conditioner(g):
                return g

        else:

            def conditioner(g):
                return g + smudge * do("max", g)

    else:
        if smudge == 0.0:

            def conditioner(g):
                return g**power

        else:

            def conditioner(g):
                return (g + smudge * do("max", g)) ** power

    return conditioner


def tensor_gauge_simple_bond(
    ta: "Tensor",
    tb: "Tensor",
    gauges: dict,
    smudge=1e-12,
    power=1.0,
    damping=0.0,
    fuse_multibonds=True,
    create_bond=False,
    bond_ind=None,
    renorm=False,
    info=None,
    reduced=True,
    reduce_opts=None,
    compress_opts=None,
    have_conditioned=None,
    gauges_conditioned=None,
):
    """Perform a single step of the simple update style gauging procedure for
    two tensors sharing a bond or bonds. This is an inplace operation that
    updates both tensors as well as the `bond_ind` gauge in `gauges`.

    Parameters
    ----------
    ta : Tensor
        The first tensor.
    tb : Tensor
        The second tensor.
    gauges : dict
        The gauge bond weights, if any, to insert around and between the
        tensors. The outer bonds are then ungauged, and the inner bond is
        updated to be the new gauge. This is modified in place. Unless
        ``renorm=True``, the new gauge is stored *unnormalized* (the raw
        singular values).
    smudge : float, optional
        A small value, relative to the largest singular value, to add to the
        singular values when gauging.
    power : float, optional
        A power to raise the singular values to when gauging.
    damping : float, optional
        If > 0, the new gauge is a damped update of the old gauge,
        i.e. ``new_gauge = damping * old_gauge + (1 - damping) * new_gauge``.
        Only relevant if `gauges_conditioned` is supplied.
    fuse_multibonds : bool, optional
        If the tensors share more than one bond, whether to fuse them together
        for the gauging and compression step. If False, only `bond_ind` is
        treated as the connecting bond, and is chosen as the first shared index
        if not specified.
    create_bond : bool, optional
        If ``True``, and there is no bond between the two tensors, create a new
        bond with size 1 before gauging. Else raise an error.
    bond_ind : str or set, optional
        If creating a new bond or fusing multiple bonds, use this as the name
        of the new bond. If a set is supplied, prefer any existing index in it.
    renorm : bool, optional
        If ``True``, normalize the new gauge to unit norm before storing it in
        `gauges`, which keeps the gauge weights bounded across repeated calls.
        The discarded ``log10`` scale is accrued into ``info["exponent"]`` if
        an ``"exponent"`` key is present in `info`.
    info : dict or None, optional
        If supplied, used to track extra information across calls, modified in
        place. Tracking for a given quantity is enabled by seeding its key:

        - if an ``"exponent"`` key is present, the ``log10`` of the norm
          stripped by ``renorm`` is added to it, allowing the overall scale to
          be tracked externally;
        - if a ``"max_sdiff"`` key is present, the norm of the difference
          between the old and new gauge is stored in ``info["sdiff"]`` and, if
          larger than the current value, in ``info["max_sdiff"]``.

    reduced : {True, False, "left", "right", "lazy"}, optional
        Supplied to
        :func:`~quimb.tensor.tensor_core.tensor_compress_bond`, controlling how
        the bond is decomposed. If the two tensors are already canonical with
        respect to the bond, ``"left"`` or ``"right"`` can be used to avoid the
        redundant reduction step.
    reduce_opts : dict, optional
        Supplied to
        :func:`~quimb.tensor.tensor_core.tensor_compress_bond` for the
        reduction step. Values set here take precedence over any defaults.
    compress_opts : dict, optional
        Supplied to
        :func:`~quimb.tensor.tensor_core.tensor_compress_bond`. Values set
        here take precedence over any defaults.
    have_conditioned : set or None, optional
        If supplied, a set of indices which have already been conditioned this
        'sweep', to avoid recomputing the same conditioned gauge multiple times
        when updating multiple indices around a tensor. This is modified
        inplace.
    gauges_conditioned : dict or None, optional
        If supplied, a dict of the already conditioned gauges for this sweep,
        to avoid recomputing the same conditioned gauge multiple times when
        when updating multiple indices around a tensor. This is modified in
        place.
    """

    if bond_ind is None:
        # default to first shared index, or None if there is no shared bond
        # (in which case ``create_bond`` should be set to make one)
        bond_ind = next((ix for ix in ta.inds if ix in tb.inds), None)

    conditioner = _get_gauge_conditioner(power=power, smudge=smudge)

    if have_conditioned is None:
        have_conditioned = set()
    if gauges_conditioned is None:
        gauges_conditioned = {}

    if fuse_multibonds:
        lix, bond_ind, rix = tensor_make_single_bond(
            ta,
            tb,
            gauges=gauges,
            create_bond=create_bond,
            bond_ind=bond_ind,
        )
    else:
        lix = tuple(jx for jx in ta.inds if jx != bond_ind)
        rix = tuple(jx for jx in tb.inds if jx != bond_ind)

    # the old inner gauge, also kept to measure the change below
    old_gauge = gauges.get(bond_ind, None)

    # absorb 'outer' gauges into tensors, and any inner gauge into ta
    inv_gauges = []
    for t, ixs in ((ta, lix), (tb, rix)):
        inds, ss = [], []
        for ix in ixs:
            if ix not in gauges:
                # gauge is missing -> just skip
                continue

            # following logic is to avoid recomputing the conditioned gauge
            # multiple times when updating e.g. each index around a tensor
            if ix not in have_conditioned:
                s = conditioner(gauges[ix])
                if ix in gauges_conditioned and damping > 0.0:
                    # damped update w/ prev, combine old and new
                    s = damping * gauges_conditioned[ix] + (1 - damping) * s
                gauges_conditioned[ix] = s
                # mark as computed
                have_conditioned.add(ix)
            else:
                # have already computed s this sweep
                s = gauges_conditioned[ix]

            inds.append(ix)
            ss.append(s)

        # keep track of how to invert the outer gauges
        if inds:
            inv_gauges.append((t, tuple(inds), [1 / s for s in ss]))

        if (t is ta) and (old_gauge is not None):
            inds.append(bond_ind)
            ss.append(old_gauge)

        if inds:
            # apply all gauges in one call
            t.multiply_index_diagonals_(inds, ss)

    # for retrieving singular values
    sub_info = {}
    # perform SVD to get new bond gauge
    tensor_compress_bond(
        ta,
        tb,
        reduced=reduced,
        absorb=None,
        info=sub_info,
        cutoff=0.0,
        reduce_opts=reduce_opts,
        compress_opts=compress_opts,
        inds=(lix, bond_ind, rix),
    )

    new_gauge = sub_info["singular_values"]

    if renorm:
        # keep the gauge weights bounded, tracking the scale externally
        gnorm = do("linalg.norm", new_gauge)
        new_gauge = new_gauge / gnorm
        if (info is not None) and ("exponent" in info):
            info["exponent"] = info["exponent"] + do("log10", gnorm)

    # optionally measure how much the (normalized) gauge changed - store this
    # bond's value in `info["sdiff"]` and update the running maximum
    if (info is not None) and ("max_sdiff" in info):
        if (old_gauge is None) or (size(old_gauge) != size(new_gauge)):
            # no previous gauge, or the bond changed size, so we can't compare
            # the singular values directly
            old_gauge = 1.0
        sdiff = do("linalg.norm", old_gauge - new_gauge)
        info["sdiff"] = sdiff
        info["max_sdiff"] = max(info["max_sdiff"], sdiff)

    # update inner gauge and undo outer gauges
    gauges[bond_ind] = new_gauge
    for t, inds, inv_ss in inv_gauges:
        t.multiply_index_diagonals_(inds, inv_ss)


def new_bond(
    T1: "Tensor",
    T2: "Tensor",
    size=1,
    name=None,
    axis1=0,
    axis2=0,
):
    """Inplace addition of a new bond between tensors ``T1`` and ``T2``. The
    size of the new bond can be specified, in which case the new array parts
    will be filled with zeros.

    Parameters
    ----------
    T1 : Tensor
        First tensor to modify.
    T2 : Tensor
        Second tensor to modify.
    size : int, optional
        Size of the new dimension.
    name : str, optional
        Name for the new index.
    axis1 : int, optional
        Position on the first tensor for the new dimension.
    axis2 : int, optional
        Position on the second tensor for the new dimension.
    """
    if name is None:
        name = rand_uuid()

    T1.new_ind(name, size=size, axis=axis1)
    T2.new_ind(name, size=size, axis=axis2)


def rand_padder(vector, pad_width, iaxis, kwargs):
    """Helper function for padding tensor with random entries."""
    rand_strength = kwargs.get("rand_strength")
    if pad_width[0]:
        vector[: pad_width[0]] = rand_strength * randn(
            pad_width[0], dtype="float32"
        )
    if pad_width[1]:
        vector[-pad_width[1] :] = rand_strength * randn(
            pad_width[1], dtype="float32"
        )
    return vector


def array_direct_product(X, Y, sum_axes=()):
    """Direct product of two arrays.

    Parameters
    ----------
    X : numpy.ndarray
        First tensor.
    Y : numpy.ndarray
        Second tensor, same shape as ``X``.
    sum_axes : sequence of int
        Axes to sum over rather than direct product, e.g. physical indices when
        adding tensor networks.

    Returns
    -------
    Z : numpy.ndarray
        Same shape as ``X`` and ``Y``, but with every dimension the sum of the
        two respective dimensions, unless it is included in ``sum_axes``.
    """

    if isinstance(sum_axes, Integral):
        sum_axes = (sum_axes,)

    padX = []
    padY = []
    for i, (d1, d2) in enumerate(zip(X.shape, Y.shape)):
        if i not in sum_axes:
            padX.append((0, d2))
            padY.append((d1, 0))
        else:
            if d1 != d2:
                raise ValueError(
                    "Can only add sum tensor indices of the same size."
                )
            padX.append((0, 0))
            padY.append((0, 0))

    pX = do("pad", X, padX, mode="constant")
    pY = do("pad", Y, padY, mode="constant")

    return pX + pY


def tensor_direct_product(
    T1: "Tensor",
    T2: "Tensor",
    sum_inds=(),
    inplace=False,
):
    """Direct product of two Tensors. Any axes included in ``sum_inds`` must be
    the same size and will be summed over rather than concatenated. Summing
    over contractions of TensorNetworks equates to contracting a TensorNetwork
    made of direct products of each set of tensors. I.e. (a1 @ b1) + (a2 @ b2)
    == (a1 (+) a2) @ (b1 (+) b2).

    Parameters
    ----------
    T1 : Tensor
        The first tensor.
    T2 : Tensor
        The second tensor, with matching indices and dimensions to ``T1``.
    sum_inds : sequence of str, optional
        Axes to sum over rather than combine, e.g. physical indices when
        adding tensor networks.
    inplace : bool, optional
        Whether to modify ``T1`` inplace.

    Returns
    -------
    Tensor
        Like ``T1``, but with each dimension doubled in size if not
        in ``sum_inds``.
    """
    if isinstance(sum_inds, (str, Integral)):
        sum_inds = (sum_inds,)

    if T2.inds != T1.inds:
        T2 = T2.transpose(*T1.inds)

    sum_axes = tuple(T1.inds.index(ind) for ind in sum_inds)

    if inplace:
        new_T = T1
    else:
        new_T = T1.copy()

    new_data = array_direct_product(T1.data, T2.data, sum_axes=sum_axes)
    new_T.modify(data=new_data)

    return new_T


def tensor_network_sum(
    tnA: "TensorNetwork",
    tnB: "TensorNetwork",
    inplace=False,
):
    """Sum of two tensor networks, whose indices should match exactly, using
    direct products.

    Parameters
    ----------
    tnA : TensorNetwork
        The first tensor network.
    tnB : TensorNetwork
        The second tensor network.

    Returns
    -------
    TensorNetwork
        The sum of ``tnA`` and ``tnB``, with increased bond dimensions.
    """
    tnAB = tnA if inplace else tnA.copy()

    oix = tnAB.outer_inds()

    for tid, t in tnAB.tensor_map.items():
        ta = tnA.tensor_map[tid]
        tb = tnB.tensor_map[tid]

        if set(ta.inds) != set(tb.inds):
            raise ValueError(
                "This function can only sum TNs with exactly matching indices."
                " See `tensor_network_ag_sum` if the two TNs have matching "
                "`site_tags` structure and outer indices but different bond "
                "names."
            )

        sum_inds = [ix for ix in ta.inds if ix in oix]
        tab = tensor_direct_product(ta, tb, sum_inds)
        t.modify(data=tab.data)

    return tnAB


def bonds(
    t1: "Tensor | TensorNetwork",
    t2: "Tensor | TensorNetwork",
):
    """Get any indices shared between the Tensor(s) or TensorNetwork(s) ``t1``
    and ``t2``.

    Parameters
    ----------
    t1 : Tensor or TensorNetwork
        The first tensor or tensor network.
    t2 : Tensor or TensorNetwork
        The second tensor or tensor network.

    Returns
    -------
    bonds : oset[str]
        The indices shared between ``t1`` and ``t2``.
    """
    if isinstance(t1, Tensor):
        ix1 = oset(t1.inds)
    else:
        ix1 = oset_union(t.inds for t in t1)

    if isinstance(t2, Tensor):
        ix2 = oset(t2.inds)
    else:
        ix2 = oset_union(t.inds for t in t2)

    return ix1 & ix2


def bonds_size(
    t1: "Tensor",
    t2: "Tensor",
):
    """Get the size of the bonds linking tensors or tensor networks ``t1`` and
    ``t2``.
    """
    return t1.inds_size(bonds(t1, t2))


def group_inds(
    t1: "Tensor | TensorNetwork",
    t2: "Tensor | TensorNetwork",
):
    """Group bonds into left only, shared, and right only. If ``t1`` or ``t2``
    are ``TensorNetwork`` objects, then only outer indices are considered.

    Parameters
    ----------
    t1 : Tensor or TensorNetwork
        The first tensor or tensor network.
    t2 : Tensor or TensorNetwork
        The second tensor or tensor network.

    Returns
    -------
    left_inds : list[str]
        Indices only in ``t1``.
    shared_inds : list[str]
        Indices in both ``t1`` and ``t2``.
    right_inds : list[str]
        Indices only in ``t2``.
    """
    left_inds, shared_inds, right_inds = [], [], []

    inds1 = (
        t1._inds
        if type(t1) is Tensor
        else (t1._outer_inds if isinstance(t1, TensorNetwork) else t1.inds)
    )
    inds2 = (
        t2._inds
        if type(t2) is Tensor
        else (t2._outer_inds if isinstance(t2, TensorNetwork) else t2.inds)
    )

    for ix in inds1:
        if ix in inds2:
            shared_inds.append(ix)
        else:
            left_inds.append(ix)
    for ix in inds2:
        if ix not in shared_inds:
            right_inds.append(ix)

    return left_inds, shared_inds, right_inds


def connect(
    t1: "Tensor",
    t2: "Tensor",
    ax1,
    ax2,
):
    """Connect two tensors by setting a shared index for the specified
    dimensions. This is an inplace operation that will also affect any tensor
    networks viewing these tensors.

    Parameters
    ----------
    t1 : Tensor
        The first tensor.
    t2 :
        The second tensor.
    ax1 : int
        The dimension (axis) to connect on the first tensor.
    ax2 : int
        The dimension (axis) to connect on the second tensor.

    Examples
    --------

        >>> X = rand_tensor([2, 3], inds=['a', 'b'])
        >>> Y = rand_tensor([3, 4], inds=['c', 'd'])

        >>> tn = (X | Y)  # is *view* of tensors (``&`` would copy them)
        >>> print(tn)
        TensorNetwork([
            Tensor(shape=(2, 3), inds=('a', 'b'), tags=()),
            Tensor(shape=(3, 4), inds=('c', 'd'), tags=()),
        ])

        >>> connect(X, Y, 1, 0)  # modifies tensors *and* viewing TN
        >>> print(tn)
        TensorNetwork([
            Tensor(shape=(2, 3), inds=('a', '_e9021e0000002'), tags=()),
            Tensor(shape=(3, 4), inds=('_e9021e0000002', 'd'), tags=()),
        ])

        >>>  tn ^ all
        Tensor(shape=(2, 4), inds=('a', 'd'), tags=())

    """
    d1, d2 = t1.shape[ax1], t2.shape[ax2]
    if d1 != d2:
        raise ValueError(f"Index sizes don't match: {d1} != {d2}.")

    new_ind = rand_uuid()

    ind1 = t1.inds[ax1]
    ind2 = t2.inds[ax2]
    t1.reindex_({ind1: new_ind})
    t2.reindex_({ind2: new_ind})


def get_tags(ts):
    """Return all the tags in found in ``ts``.

    Parameters
    ----------
    ts :  Tensor, TensorNetwork or sequence of either
        The objects to combine tags from.
    """
    if isinstance(ts, (TensorNetwork, Tensor)):
        ts = (ts,)

    return oset_union(t.tags for t in ts)


def maybe_unwrap(
    t,
    preserve_tensor_network=False,
    preserve_tensor=False,
    strip_exponent=False,
    equalize_norms=False,
    output_inds=None,
    check_zero=False,
):
    """Maybe unwrap a ``TensorNetwork`` or ``Tensor`` into a ``Tensor`` or
    scalar, depending on how many tensors and indices it has, optionally
    handling accrued exponent normalization and output index ordering (if a
    tensor).

    Parameters
    ----------
    t : Tensor or TensorNetwork
        The tensor or tensor network to unwrap.
    preserve_tensor_network : bool, optional
        If ``True``, then don't unwrap a ``TensorNetwork`` to a ``Tensor`` even
        if it has only one tensor.
    preserve_tensor : bool, optional
        If ``True``, then don't unwrap a ``Tensor`` to a scalar even if it has
        no indices.
    strip_exponent : bool, optional
        If ``True``, then return the overall exponent of the contraction, in
        log10, as well as the 'mantissa' tensor or scalar.
    equalize_norms : bool, optional
        If ``True``, then equalize the norms of all tensors in the tensor
        network before unwrapping.
    output_inds : sequence of str, optional
        If unwrapping a tensor, then transpose it to the specified indices.
    check_zero : bool, optional
        If ``True``, check for zero norm tensors when equalizing norms or
        stripping the exponent. An exactly zero result is returned with
        exponent ``0.0``, rather than ``nan``.

    Returns
    -------
    TensorNetwork, Tensor or scalar
    """
    if isinstance(t, TensorNetwork):
        if equalize_norms is True:
            if strip_exponent:
                # accumulate into the exponent
                t.equalize_norms_(1.0, check_zero=check_zero)
            else:
                # this also redistributes the any collected norm exponent
                t.equalize_norms_(check_zero=check_zero)

        if preserve_tensor_network or (t.num_tensors != 1):
            return t

        # else get the single tensor, first extracting exponent
        exponent = t.exponent
        (t,) = t.tensor_map.values()
    else:
        exponent = 0.0

    # now we have Tensor
    if output_inds is not None and t.inds != output_inds:
        t.transpose_(*output_inds)

    if strip_exponent:
        tnorm = t.norm()
        if check_zero and tnorm == 0.0:
            # exact zero, any accumulated exponent is meaningless
            exponent = 0.0
        else:
            t /= tnorm
            exponent += do("log10", tnorm)

    if preserve_tensor or t.ndim != 0:
        # return as a tensor
        result = t
    else:
        # else return as a scalar, maybe dropping imaginary part
        result = maybe_realify_scalar(t.data)

    if strip_exponent:
        # return mantissa and exponent separately
        return result, exponent

    if not isinstance(exponent, float) or exponent != 0.0:
        # avoid branching for backend array exponents
        result = result * (10.0**exponent)

    return result


def get_inner_dummy_labels(tensors):
    """Get the labels of the fermionic dummy modes that are paired within
    ``tensors``. These are 'inner bonds', and thus not phased like dual outer
    legs.

    Parameters
    ----------
    tensors : TensorNetwork or sequence of Tensor
        The tensors to check.

    Returns
    -------
    set
    """
    counts = collections.Counter(
        m.label for t in tensors if t.isfermionic() for m in t.data.dummy_modes
    )
    return {label for label, count in counts.items() if count > 1}


# --------------------------------------------------------------------------- #
#                                Tensor Class                                 #
# --------------------------------------------------------------------------- #


class Tensor:
    """A labelled, tagged n-dimensional array. The index labels are used
    instead of axis numbers to identify dimensions, and are preserved through
    operations. The tags are used to identify the tensor within networks, and
    are combined when tensors are contracted together.

    Parameters
    ----------
    data : numpy.ndarray
        The n-dimensional data.
    inds : sequence of str
        The index labels for each dimension. Must match the number of
        dimensions of ``data``.
    tags : sequence of str, optional
        Tags with which to identify and group this tensor. These will
        be converted into a ``oset``.
    left_inds : sequence of str, optional
        Which, if any, indices to group as 'left' indices of an effective
        matrix. This can be useful, for example, when automatically applying
        unitary constraints to impose a certain flow on a tensor network but at
        the atomistic (Tensor) level.

    Examples
    --------

    Basic construction:

        >>> from quimb import randn
        >>> from quimb.tensor import Tensor
        >>> X = Tensor(randn((2, 3, 4)), inds=['a', 'b', 'c'], tags={'X'})
        >>> Y = Tensor(randn((3, 4, 5)), inds=['b', 'c', 'd'], tags={'Y'})

    Indices are automatically aligned, and tags combined, when contracting:

        >>> X @ Y
        Tensor(shape=(2, 5), inds=('a', 'd'), tags={'Y', 'X'})

    """

    __slots__ = (
        "_data",
        "_inds",
        "_left_inds",
        "_owners",
        "_tags",
    )

    def __init__(self, data=1.0, inds=(), tags=None, left_inds=None):
        # a new or copied Tensor always has no owners
        self._owners = {}

        # short circuit for copying / casting Tensor instances
        if isinstance(data, Tensor):
            self._set_data(data.data)
            self._set_inds(data.inds)
            self._set_tags(data.tags)
            self._set_left_inds(data.left_inds)
            return

        self._set_data(data)
        self._set_inds(inds)
        self._set_tags(tags)
        self._set_left_inds(left_inds)

        ndim = self._data.ndim if type(self._data) is np.ndarray else do("ndim", self._data)
        if ndim != len(self._inds):
            raise ValueError(
                f"Wrong number of inds, {self.inds}, supplied for array"
                f" of shape {self._data.shape}."
            )
        if self._left_inds and any(i not in self._inds for i in self._left_inds):
            raise ValueError(
                f"The 'left' indices {self._left_inds} are not "
                f"found in {self._inds}."
            )

    def _set_data(self, data):
        self._data = data if type(data) is np.ndarray else asarray(data)

    def _set_inds(self, inds):
        self._inds = tuple(inds)

    def _set_tags(self, tags):
        self._tags = tags_to_oset(tags)

    def _set_left_inds(self, left_inds):
        if left_inds is None:
            self._left_inds = None
        else:
            self._left_inds = tuple(left_inds)

    def get_params(self):
        """A simple function that returns the 'parameters' of the underlying
        data array. This is mainly for providing an interface for 'structured'
        arrays e.g. with block sparsity to interact with optimization.
        """
        if hasattr(self.data, "get_params"):
            params = self.data.get_params()
        elif hasattr(self.data, "params"):
            params = self.data.params
        else:
            params = self.data

        if isinstance(params, qarray):
            # some optimizers don't like ndarray subclasses such as qarray
            params = params.toarray()

        return params

    def set_params(self, params):
        """A simple function that sets the 'parameters' of the underlying
        data array. This is mainly for providing an interface for 'structured'
        arrays e.g. with block sparsity to interact with optimization.
        """
        data = self.data
        if hasattr(data, "set_params"):
            # Tensor don't modify their data inplace
            data = data.copy()
            data.set_params(params)
        elif hasattr(data, "params"):
            # Tensor don't modify their data inplace
            data = data.copy()
            data.params = params
        else:
            data = params

        self._set_data(data)

    def copy(self, deep=False, virtual=False):
        """Copy this tensor.

        .. note::

            By default (``deep=False``), the underlying array will *not* be
            copied.

        Parameters
        ----------
        deep : bool, optional
            Whether to copy the underlying data as well.
        virtual : bool, optional
            To conveniently mimic the behaviour of taking a virtual copy of
            tensor network, this simply returns ``self``.
        """
        if not (deep or virtual):
            return self.__class__(self, None)

        if deep and virtual:
            raise ValueError("Copy can't be both deep and virtual.")

        if virtual:
            return self

        if deep:
            return copy.deepcopy(self)

    __copy__ = copy

    @property
    def data(self):
        return self._data

    @property
    def inds(self):
        return self._inds

    @property
    def tags(self):
        return self._tags

    @property
    def left_inds(self):
        return self._left_inds

    @left_inds.setter
    def left_inds(self, left_inds):
        self._left_inds = tuple(left_inds) if left_inds is not None else None

    def check(self):
        """Do some basic diagnostics on this tensor, raising errors if
        something is wrong."""
        if do("ndim", self.data) != len(self.inds):
            raise ValueError(
                f"Wrong number of inds, {self.inds}, supplied for array"
                f" of shape {self.data.shape}."
            )
        if not do("all", do("isfinite", self.data)):
            raise ValueError(
                f"Tensor data contains non-finite values: {self.data}."
            )

        if hasattr(self.data, "check"):
            self.data.check()

    @property
    def owners(self):
        return self._owners

    def add_owner(self, tn, tid):
        """Add ``tn`` as owner of this Tensor - it's tag and ind maps will
        be updated whenever this tensor is retagged or reindexed.
        """
        self._owners[hash(tn)] = (weakref.ref(tn), tid)

    def remove_owner(self, tn):
        """Remove TensorNetwork ``tn`` as an owner of this Tensor."""
        self._owners.pop(hash(tn), None)

    def check_owners(self):
        """Check if this tensor is 'owned' by any alive TensorNetworks. Also
        trim any weakrefs to dead TensorNetworks.
        """
        # first parse out dead owners
        for k in tuple(self._owners):
            if not self._owners[k][0]():
                del self._owners[k]

        return len(self._owners) > 0

    def _apply_function(self, fn):
        self._set_data(fn(self.data))

    def modify(self, **kwargs):
        """Overwrite the data of this tensor in place.

        Parameters
        ----------
        data : array, optional
            New data.
        apply : callable, optional
            A function to apply to the current data. If `data` is also given
            this is applied subsequently.
        inds : sequence of str, optional
            New tuple of indices.
        tags : sequence of str, optional
            New tags.
        left_inds : sequence of str, optional
            New grouping of indices to be 'on the left'.
        """
        if "data" in kwargs:
            self._set_data(kwargs.pop("data"))
            self._left_inds = None

        if "apply" in kwargs:
            self._apply_function(kwargs.pop("apply"))
            self._left_inds = None

        if "inds" in kwargs:
            inds = kwargs.pop("inds")
            if type(inds) is not tuple:
                inds = tuple(inds)
            # if this tensor has owners, update their ``ind_map``, but only if
            #     the indices are actually being changed not just permuted
            if self._owners and inds != self._inds:
                old_set = set(self._inds)
                new_set = set(inds)
                if (old_set != new_set) and self.check_owners():
                    old_inds = oset(self._inds)
                    new_inds = oset(inds)
                    for ref, tid in self._owners.values():
                        ref()._modify_tensor_inds(old_inds, new_inds, tid)

            self._inds = inds
            self._left_inds = None

        if "tags" in kwargs:
            tags = tags_to_oset(kwargs.pop("tags"))
            # if this tensor has owners, update their ``tag_map``.
            if self._owners and self.check_owners():
                for ref, tid in self._owners.values():
                    ref()._modify_tensor_tags(self._tags, tags, tid)

            self._tags = tags

        if "left_inds" in kwargs:
            self.left_inds = kwargs.pop("left_inds")

        if kwargs:
            raise ValueError(f"Option(s) {kwargs} not valid.")

        ndim = self._data.ndim if type(self._data) is np.ndarray else do("ndim", self._data)
        if len(self._inds) != ndim:
            raise ValueError(
                "Mismatch between number of data dimensions and "
                "number of indices supplied."
            )

        if self._left_inds and any(i not in self._inds for i in self._left_inds):
            raise ValueError(
                f"The 'left' indices {self.left_inds} are "
                f"not found in {self.inds}."
            )

    def apply_to_arrays(self, fn):
        """Apply the function ``fn`` to the underlying data array(s). This
        is meant for changing how the raw arrays are backed (e.g. converting
        between dtypes or libraries) but not their 'numerical meaning'.
        """
        self.set_params(tree_map(fn, self.get_params()))

    def to(
        self,
        like=None,
        *,
        backend=None,
        dtype=None,
        device=None,
        inplace=False,
    ) -> "Tensor":
        """Convert the backend arrays of this tensor to a target backend, dtype
        and/or device. All three can be specified together in a single string
        such as ``"torch-float32-cuda:0"``, in any order, or explicitly via the
        keyword arguments, which take precedence. Unspecified properties are
        left unchanged, and non-array leaves are passed through untouched. Note
        that, matching ``torch.nn.Module.to`` semantics, only floating point
        and complex arrays are cast when a ``dtype`` is given, so that e.g.
        integer index arrays are preserved.

        Parameters
        ----------
        like : str or array, optional
            The conversion target. If a string, a dash separated specifier like
            ``"backend-dtype-device"``, with each part optional. If an array,
            the backend, dtype and device to target are inferred from it.
        backend : str, optional
            Explicit target backend, taking precedence over ``like``.
        dtype : str or dtype, optional
            Explicit target dtype, taking precedence over ``like``. Only
            applied to floating point and complex arrays.
        device : str or device-like, optional
            Explicit target device, taking precedence over ``like``.
        inplace : bool, optional
            Whether to modify the arrays inplace on this Tensor or not.

        Returns
        -------
        Tensor
        """
        from autoray import to

        t = self if inplace else self.copy()
        params = t.get_params()
        params = to(params, like, backend=backend, device=device, dtype=dtype)
        t.set_params(params)
        return t

    to_ = functools.partialmethod(to, inplace=True)

    def isel(self, selectors, inplace=False):
        """Select specific values for some dimensions/indices of this tensor,
        thereby removing them. Analogous to __getitem__ syntax like
        ``X[:, :, 3, :, 4:7]`` with arrays. The indices to select from can be
        specified either by integer, in which case the correspoding index is
        removed, or by a slice.

        Parameters
        ----------
        selectors : dict[str, int or slice or "r"]
            Mapping of index(es) to which value to take. The values can be:

            - int: select a specific value for that index.
            - slice: select a range of values for that index.
            - "r": contract a random vector in.

            The mapping can contain indices that don't appear on this tensor,
            in which case they are ignored.
        inplace : bool, optional
            Whether to select inplace or not.

        Returns
        -------
        Tensor

        Examples
        --------
        >>> T = rand_tensor((2, 3, 4), inds=('a', 'b', 'c'))
        >>> T.isel({'b': -1})
        Tensor(shape=(2, 4), inds=('a', 'c'), tags=())

        See Also
        --------
        TensorNetwork.isel, Tensor.rand_reduce
        """
        new = self if inplace else self.copy()

        new_inds = []
        ax_to_sel = {}
        num_reduced = 0

        for ax, ix in enumerate(new.inds):
            if ix not in selectors:
                # index kept as is
                new_inds.append(ix)
            else:
                sel = selectors[ix]

                if isinstance(sel, str):
                    if sel == "r":
                        # eagerly remove any 'random' selections
                        new.rand_reduce_(ix)
                        num_reduced += 1
                        continue
                    else:
                        # assume single int
                        sel = int(sel)

                if isinstance(sel, slice):
                    # index will still be kept (but partial slice of entries)
                    # XXX: handle iterable as well?
                    new_inds.append(ix)

                ax_to_sel[ax - num_reduced] = sel

        if len(ax_to_sel) == 1 and not any(
            isinstance(s, slice) for s in ax_to_sel.values()
        ):
            # single selection, for maximum compatibility
            # (e.g. with torch.vmap) use `take`
            ((axis, sel),) = ax_to_sel.items()
            new.modify(
                apply=lambda x: do("take", x, sel, axis=axis),
                inds=new_inds,
                left_inds=None,
            )

        elif ax_to_sel:
            # multiple axes selections, or slice supplied
            data_loc = tuple(
                ax_to_sel.get(ax, slice(None)) for ax in range(new.ndim)
            )
            new.modify(
                apply=lambda x: x[data_loc],
                inds=new_inds,
                left_inds=None,
            )

        return new

    isel_ = functools.partialmethod(isel, inplace=True)

    def add_tag(self, tag):
        """Add a tag or multiple tags to this tensor. Unlike naively calling
        `self.tags.add` this also updates the tag maps of all `TensorNetwork`
        objects viewing this `Tensor`. Inplace operation.

        Parameters
        ----------
        tag : str or sequence of str
            The tag(s) to add to this tensor.
        """
        if isinstance(tag, str):
            tags = (tag,)
        else:
            tags = tag
        # TODO: make this more efficient with inplace |= ?
        self.modify(tags=itertools.chain(self.tags, tags))

    def expand_ind(
        self,
        ind,
        size,
        mode=None,
        rand_strength=None,
        rand_dist="normal",
    ):
        """Inplace increase the size of the dimension of ``ind``, the new array
        entries will be filled with zeros by default.

        Parameters
        ----------
        name : str
            Name of the index to expand.
        size : int, optional
            Size of the expanded index.
        mode : {None, 'zeros', 'repeat', 'random'}, optional
            How to fill any new array entries. If ``'zeros'`` then fill with
            zeros, if ``'repeat'`` then repeatedly tile the existing entries.
            If ``'random'`` then fill with random entries drawn from
            ``rand_dist``, multiplied by ``rand_strength``. If ``None`` then
            select from zeros or random depening on non-zero ``rand_strength``.
        rand_strength : float, optional
            If ``mode='random'``, a multiplicative scale for the random
            entries, defaulting to 1.0. If ``mode is None`` then supplying a
            non-zero value here triggers ``mode='random'``.
        rand_dist : {'normal', 'uniform', 'exp'}, optional
            If ``mode='random'``, the distribution to draw the random entries
            from.
        """
        if ind not in self.inds:
            raise ValueError(f"Tensor has no index '{ind}'.")

        size_current = self.ind_size(ind)
        if size_current >= size:
            # nothing to do
            return

        # auto select mode
        if mode is None:
            if (rand_strength is not None) and (rand_strength != 0.0):
                mode = "random"
            else:
                mode = "zeros"

        if mode == "zeros":
            pads = [
                (0, size - size_current) if i == ind else (0, 0)
                for i in self.inds
            ]
            new_data = do("pad", self.data, pads, mode="constant")

        elif mode == "repeat":
            num_repeats = size // size_current
            if size % size_current != 0:
                raise ValueError(
                    f"Cannot expand index '{ind}' to size {size} by repeating "
                    f"the existing entries as this is not an integer multiple "
                    f"of the current size {size_current}."
                )
            axis = self.inds.index(ind)
            new_data = do("concatenate", (self.data,) * num_repeats, axis=axis)

        elif mode == "random":
            if rand_strength is None:
                # assume if "random" mode selected then want non-zero strength
                rand_strength = 1.0

            axis = self.inds.index(ind)
            rand_shape = list(self.shape)
            rand_shape[axis] = size - size_current
            rand_data = randn(
                shape=tuple(rand_shape),
                dtype=self.dtype,
                dist=rand_dist,
                scale=rand_strength,
            )
            new_data = do("concatenate", (self.data, rand_data), axis=axis)

        else:
            raise ValueError(f"Invalid mode '{mode}'.")

        self.modify(data=new_data)

    def new_ind(
        self,
        name,
        size=1,
        axis=0,
        mode=None,
        rand_strength=None,
        rand_dist="normal",
    ):
        """Inplace add a new index - a named dimension. If ``size`` is
        specified to be greater than one then the new array entries will be
        filled with zeros.

        Parameters
        ----------
        name : str
            Name of the new index.
        size : int, optional
            Size of the new index.
        axis : int, optional
            Position of the new index.
        mode : {None, 'zeros', 'repeat', 'random'}, optional
            How to fill any new array entries. If ``'zeros'`` then fill with
            zeros, if ``'repeat'`` then repeatedly tile the existing entries.
            If ``'random'`` then fill with random entries drawn from
            ``rand_dist``, multiplied by ``rand_strength``. If ``None`` then
            select from zeros or random depening on non-zero ``rand_strength``.
        rand_strength : float, optional
            If ``mode='random'``, a multiplicative scale for the random
            entries, defaulting to 1.0. If ``mode is None`` then supplying a
            non-zero value here triggers ``mode='random'``.
        rand_dist : {'normal', 'uniform', 'exp'}, optional
            If ``mode='random'``, the distribution to draw the random entries
            from.

        See Also
        --------
        Tensor.expand_ind, new_bond
        """
        new_inds = list(self.inds)

        # list.insert has different behavior to expand_dims for -ve. axis
        if axis < 0:
            axis = len(new_inds) + axis + 1

        # initially create size-1 index / dimension
        new_inds.insert(axis, name)
        new_data = do("expand_dims", self.data, axis=axis)
        self.modify(data=new_data, inds=new_inds)

        if size > 1:
            # tile or pad it to the desired size
            self.expand_ind(
                ind=name,
                size=size,
                mode=mode,
                rand_strength=rand_strength,
                rand_dist=rand_dist,
            )

    new_bond = new_bond

    def new_ind_with_identity(self, name, left_inds, right_inds, axis=0):
        """Inplace add a new index, where the newly stacked array entries form
        the identity from ``left_inds`` to ``right_inds``. Selecting 0 or 1 for
        the new index ``name`` thus is like 'turning off' this tensor if viewed
        as an operator.

        Parameters
        ----------
        name : str
            Name of the new index.
        left_inds : tuple[str]
            Names of the indices forming the left hand side of the operator.
        right_inds : tuple[str]
            Names of the indices forming the right hand side of the operator.
            The dimensions of these must match those of ``left_inds``.
        axis : int, optional
            Position of the new index.
        """
        ldims = tuple(map(self.ind_size, left_inds))
        x_id = do("eye", prod(ldims), dtype=self.dtype, like=self.data)
        x_id = do("reshape", x_id, ldims + ldims)
        t_id = Tensor(x_id, inds=left_inds + right_inds)
        t_id.transpose_(*self.inds)
        new_data = do("stack", (self.data, t_id.data), axis=axis)
        new_inds = list(self.inds)
        new_inds.insert(axis, name)
        self.modify(data=new_data, inds=new_inds)

    def new_ind_pair_with_identity(
        self,
        new_left_ind,
        new_right_ind,
        d,
        inplace=False,
    ):
        """Expand this tensor with two new indices of size ``d``, by taking an
        (outer) tensor product with the identity operator. The two new indices
        are added as axes at the start of the tensor.

        Parameters
        ----------
        new_left_ind : str
            Name of the new left index.
        new_right_ind : str
            Name of the new right index.
        d : int
            Size of the new indices.
        inplace : bool, optional
            Whether to perform the expansion inplace.

        Returns
        -------
        Tensor
        """
        t = self if inplace else self.copy()

        # tensor product identity in
        x_id = do("eye", d, dtype=t.dtype, like=t.data)
        output = tuple(range(t.ndim + 2))
        new_data = array_contract(
            arrays=(x_id, t.data),
            inputs=(output[:2], output[2:]),
            output=output,
        )
        # update indices
        new_inds = (new_left_ind, new_right_ind, *t.inds)
        t.modify(data=new_data, inds=new_inds)
        return t

    new_ind_pair_with_identity_ = functools.partialmethod(
        new_ind_pair_with_identity, inplace=True
    )

    def new_ind_pair_diag(
        self, ind, new_left_ind, new_right_ind, inplace=False
    ):
        """Expand an existing index ``ind`` of this tensor into a new pair of
        indices ``(new_left_ind, new_right_ind)`` each of matching size, such
        that the old tensor is the diagonal of the new tensor. The new indices
        are inserted at the position of ``ind``.

        Parameters
        ----------
        ind : str
            Name of the index to expand.
        new_left_ind : str
            Name of the new left index.
        new_right_ind : str
            Name of the new right index.
        inplace : bool, optional
            Whether to perform the expansion inplace.

        Returns
        -------
        Tensor

        Examples
        --------
        Expand the middle dimension of a 3-dimensional tensor::

            t = qtn.rand_tensor((2, 3, 4), ('a', 'b', 'c'))
            t.new_ind_pair_diag_('b', 'x', 'y')
            # Tensor(shape=(2, 3, 3, 4), inds=('a', 'x', 'y', 'c'), tags=oset([]))
        """
        t = self if inplace else self.copy()

        data = t.data
        shape = t.shape
        ax = t.inds.index(ind)

        d = shape[ax]
        shp_before = shape[:ax]
        shp_after = shape[ax + 1 :]
        new_shp = shp_before + (d, d) + shp_after
        new_data = do("zeros", new_shp, like=data)

        drange = do("arange", d, like=data)
        selector = (
            tuple(slice(None) for _ in shp_before)
            + (drange, drange)
            + tuple(slice(None) for _ in shp_after)
        )
        new_data[selector] = data

        new_inds = (
            t.inds[:ax] + (new_left_ind, new_right_ind) + t.inds[ax + 1 :]
        )

        t.modify(data=new_data, inds=new_inds)
        return t

    new_ind_pair_diag_ = functools.partialmethod(
        new_ind_pair_diag, inplace=True
    )

    def conj(self, inplace=False, output_inds=None, inner_dummy_labels=()):
        """Conjugate this tensor's data without changing its indices.

        Parameters
        ----------
        inplace : bool, optional
            Whether to conjugate this tensor in place.
        output_inds : sequence of str, optional
            Only matters if this tensor is fermionic. If so, which indices to
            consider as 'outer' indices of a global network, if any of those
            are dual, the corresponding axes are phase-flipped to give the
            correct local fermionic signs. Unlike `TensorNetwork.conj`, no
            indices are automatically inferred. If given, even if empty, the
            dummy modes of odd parity fermionic arrays are also treated as
            outer legs, and phased in the same way, unless listed in
            ``inner_dummy_labels``.
        inner_dummy_labels : collection, optional
            Only matters if this tensor is fermionic. Labels of dummy modes
            whose conjugate partner is elsewhere in the network, see
            :func:`get_inner_dummy_labels`. Like inner bonds, these get no
            phase. They are relabelled, so that the conjugate network can be
            combined with the original.

        Returns
        -------
        Tensor
        """
        t = self if inplace else self.copy()

        if not t.isfermionic():
            t.modify(apply=conj, left_inds=t.left_inds)
            return t

        if output_inds is None:
            phase_dual = False
        else:
            phase_dual = tuple(
                ax for ax, ix in enumerate(t.inds) if ix in output_inds
            )

        t.modify(
            data=t.data.conj(
                phase_dual=phase_dual,
                inner_dummy_labels=inner_dummy_labels,
            ),
            left_inds=t.left_inds,
        )
        return t

    conj_ = functools.partialmethod(conj, inplace=True)

    @property
    def H(self):
        """Conjugate this tensor's data without changing its indices."""
        return self.conj()

    @property
    def shape(self):
        """The size of each dimension."""
        return shape(self._data)

    @property
    def ndim(self):
        """The number of dimensions."""
        return len(self._inds)

    @property
    def size(self):
        """The total number of array elements."""
        # more robust than calling _data.size (e.g. for torch) - consider
        # adding do('size', x) to autoray?
        return prod(self.shape)

    @property
    def dtype(self):
        """The data type of the array elements."""
        return getattr(self._data, "dtype", None)

    @property
    def dtype_name(self):
        """The name of the data type of the array elements."""
        return get_dtype_name(self._data)

    @property
    def backend(self):
        """The backend inferred from the data."""
        return infer_backend(self._data)

    def get_namespace(self):
        """Get the namespace of the underlying data array."""
        return get_namespace(self._data)

    def iscomplex(self):
        """Check if the underlying data array of this tensor has complex dtype."""
        return iscomplex(self._data)

    def isblocksparse(self):
        """Check if the underlying data array of this tensor is block sparse."""
        return isblocksparse(self._data)

    def isfermionic(self):
        """Check if the underlying data array of this tensor is fermionic."""
        return isfermionic(self._data)

    def astype(self, dtype, inplace=False):
        """Change the type of this tensor to ``dtype``."""
        T = self if inplace else self.copy()
        if T.dtype != dtype:
            T.modify(apply=lambda data: astype(data, dtype))
        return T

    astype_ = functools.partialmethod(astype, inplace=True)

    def max_dim(self):
        """Return the maximum size of any dimension, or 1 if scalar."""
        if self.ndim == 0:
            return 1
        return max(self.shape)

    def ind_size(self, ind):
        """Return the size of dimension corresponding to ``ind``."""
        return int(self.shape[self.inds.index(ind)])

    def inds_size(self, inds):
        """Return the total size of dimensions corresponding to ``inds``."""
        return prod(map(self.ind_size, inds))

    def shared_bond_size(self, other):
        """Get the total size of the shared index(es) with ``other``."""
        return bonds_size(self, other)

    def inner_inds(self):
        """Get all indices that appear on two or more tensors."""
        return tuple(self._inner_inds)

    def transpose(self, *output_inds, inplace=False):
        """Transpose this tensor - permuting the order of both the data *and*
        the indices. This operation is mainly for ensuring a certain data
        layout since for most operations the specific order of indices doesn't
        matter.

        Note to compute the tranditional 'transpose' of an operator within a
        contraction for example, you would just use reindexing not this.

        Parameters
        ----------
        output_inds : sequence of str
            The desired output sequence of indices.
        inplace : bool, optional
            Perform the tranposition inplace.

        Returns
        -------
        tt : Tensor
            The transposed tensor.

        See Also
        --------
        transpose_like, reindex
        """
        t = self if inplace else self.copy()

        output_inds = tuple(output_inds)  # need to re-use this.
        if t.inds == output_inds:
            # no need to do anything
            return t

        if set(t.inds) != set(output_inds):
            raise ValueError(
                "'output_inds' must be permutation of the current"
                f" tensor indices, but {set(t.inds)} != {set(output_inds)}"
            )

        current_ind_map = {ind: i for i, ind in enumerate(t._inds)}
        perm = tuple(current_ind_map[i] for i in output_inds)
        data = t._data
        t._data = (
            data.transpose(perm)
            if type(data) is np.ndarray
            else do("transpose", data, perm)
        )
        t._inds = output_inds
        t._left_inds = None
        return t

    transpose_ = functools.partialmethod(transpose, inplace=True)

    def transpose_like(self, other, inplace=False):
        """Transpose this tensor to match the indices of ``other``, allowing
        for one index to be different. E.g. if
        ``self.inds = ('a', 'b', 'c', 'x')`` and
        ``other.inds = ('b', 'a', 'd', 'c')`` then 'x' will be aligned with 'd'
        and the output inds will be ``('b', 'a', 'x', 'c')``

        Parameters
        ----------
        other : Tensor
            The tensor to match.
        inplace : bool, optional
            Perform the tranposition inplace.

        Returns
        -------
        tt : Tensor
            The transposed tensor.

        See Also
        --------
        transpose
        """
        t = self if inplace else self.copy()
        if t._inds == other._inds:
            return t
        diff_ix = set(t._inds) - set(other._inds)

        if len(diff_ix) > 1:
            raise ValueError(
                "More than one index don't match, the transpose "
                "is therefore not well-defined."
            )

        # if their indices match, just plain transpose
        if not diff_ix:
            t.transpose_(*other.inds)

        else:
            (di,) = diff_ix
            new_ix = (i if i in t.inds else di for i in other.inds)
            t.transpose_(*new_ix)

        return t

    transpose_like_ = functools.partialmethod(transpose_like, inplace=True)

    def moveindex(self, ind, axis, inplace=False):
        """Move the index ``ind`` to position ``axis``. Like ``transpose``,
        this permutes the order of both the data *and* the indices and is
        mainly for ensuring a certain data layout since for most operations the
        specific order of indices doesn't matter.

        Parameters
        ----------
        ind : str
            The index to move.
        axis : int
            The new position to move ``ind`` to. Can be negative.
        inplace : bool, optional
            Whether to perform the move inplace or not.

        Returns
        -------
        Tensor
        """
        new_inds = [ix for ix in self.inds if ix != ind]

        if axis < 0:
            # list.insert has different convention for negative axis
            axis += self.ndim + 1

        new_inds.insert(axis, ind)
        return self.transpose(*new_inds, inplace=inplace)

    moveindex_ = functools.partialmethod(moveindex, inplace=True)

    def item(self):
        """Return the scalar value of this tensor, if it has a single element."""
        return self.data.item()

    def trace(
        self, left_inds, right_inds, preserve_tensor=False, inplace=False
    ):
        """Trace index or indices ``left_inds`` with ``right_inds``, removing
        them.

        Parameters
        ----------
        left_inds : str or sequence of str
            The left indices to trace, order matching ``right_inds``.
        right_inds : str or sequence of str
            The right indices to trace, order matching ``left_inds``.
        preserve_tensor : bool, optional
            If ``True``, a tensor will be returned even if no indices remain.
        inplace : bool, optional
            Perform the trace inplace.

        Returns
        -------
        z : Tensor or scalar
        """
        t = self if inplace else self.copy()

        if isinstance(left_inds, str):
            left_inds = (left_inds,)
        if isinstance(right_inds, str):
            right_inds = (right_inds,)

        if len(left_inds) != len(right_inds):
            raise ValueError(f"Can't trace {left_inds} with {right_inds}.")

        remap = {}
        for lix, rix in zip(left_inds, right_inds):
            remap[lix] = lix
            remap[rix] = lix

        old_inds, new_inds = [], []
        for ix in t.inds:
            nix = remap.pop(ix, None)
            if nix is not None:
                old_inds.append(nix)
            else:
                old_inds.append(ix)
                new_inds.append(ix)

        if remap:
            raise ValueError(f"Indices {tuple(remap)} not found.")

        expr = array_contract_expression(
            inputs=[old_inds],
            output=new_inds,
            shapes=[t.shape],
        )
        t.modify(apply=expr, inds=new_inds, left_inds=None)

        if not preserve_tensor and not new_inds:
            data_out = t.data
            if isinstance(data_out, np.ndarray):
                data_out = realify_scalar(data_out.item())
            return data_out

        return t

    def sum_reduce(self, ind, inplace=False):
        """Sum over index ``ind``, removing it from this tensor.

        Parameters
        ----------
        ind : str
            The index to sum over.
        inplace : bool, optional
            Whether to perform the reduction inplace.

        Returns
        -------
        Tensor
        """
        t = self if inplace else self.copy()
        axis = t.inds.index(ind)
        new_inds = t.inds[:axis] + t.inds[axis + 1 :]
        t.modify(apply=lambda x: do("sum", x, axis=axis), inds=new_inds)
        return t

    sum_reduce_ = functools.partialmethod(sum_reduce, inplace=True)

    def vector_reduce(self, ind, v, inplace=False):
        """Contract the vector ``v`` with the index ``ind`` of this tensor,
        removing it.

        Parameters
        ----------
        ind : str
            The index to contract.
        v : array_like
            The vector to contract with.
        inplace : bool, optional
            Whether to perform the reduction inplace.

        Returns
        -------
        Tensor
        """
        t = self if inplace else self.copy()
        axis = t.inds.index(ind)

        expr = array_contract_expression(
            shapes=(self.shape, shape(v)),
            inputs=(tuple(range(self.ndim)), (axis,)),
            constants={1: v},
        )

        new_inds = t.inds[:axis] + t.inds[axis + 1 :]
        t.modify(apply=expr, inds=new_inds)
        return t

    vector_reduce_ = functools.partialmethod(vector_reduce, inplace=True)

    def rand_reduce(self, ind, dtype=None, inplace=False, **kwargs):
        """Contract the index ``ind`` of this tensor with a random vector,
        removing it.

        Parameters
        ----------
        ind : str
            The index to contract with a random vector.
        dtype : str
            The data type of the random vector.
        inplace : bool, optional
            Whether to perform the reduction inplace.
        kwargs
            Passed to `quimb.randn`.
        """
        if dtype is None:
            dtype = self.dtype

        v = randn(self.ind_size(ind), dtype=dtype, **kwargs)

        return self.vector_reduce(ind, v, inplace=inplace)

    rand_reduce_ = functools.partialmethod(rand_reduce, inplace=True)

    def collapse_repeated(self, inplace=False):
        """Take the diagonals of any repeated indices, such that each index
        only appears once.
        """
        t = self if inplace else self.copy()

        old_inds = t.inds
        new_inds = tuple(unique(old_inds))
        if len(old_inds) == len(new_inds):
            return t

        expr = array_contract_expression(
            inputs=[old_inds],
            output=new_inds,
            shapes=[t.shape],
        )
        t.modify(apply=expr, inds=new_inds, left_inds=None)

        return t

    collapse_repeated_ = functools.partialmethod(
        collapse_repeated, inplace=True
    )

    @functools.wraps(tensor_contract)
    def contract(self, *others, output_inds=None, **opts):
        return tensor_contract(self, *others, output_inds=output_inds, **opts)

    @functools.wraps(tensor_direct_product)
    def direct_product(self, other, sum_inds=(), inplace=False):
        return tensor_direct_product(
            self, other, sum_inds=sum_inds, inplace=inplace
        )

    direct_product_ = functools.partialmethod(direct_product, inplace=True)

    @functools.wraps(tensor_split)
    def split(self, *args, **kwargs):
        return tensor_split(self, *args, **kwargs)

    def compute_reduced_factor(
        self,
        side,
        left_inds,
        right_inds,
        **split_opts,
    ):
        check_opt("side", side, ("left", "right"))

        split_opts["left_inds"] = left_inds
        split_opts["right_inds"] = right_inds
        split_opts["get"] = "arrays"
        split_opts["cutoff"] = 0.0
        if side == "right":
            which = 1
            split_opts["absorb"] = "rfactor"
        else:  # side == "left"
            which = 0
            split_opts["absorb"] = "lfactor"

        return tensor_split(self, **split_opts)[which]

    @functools.wraps(tensor_network_distance)
    def distance(self, other, **contract_opts):
        return tensor_network_distance(self, other, **contract_opts)

    distance_normalized = functools.partialmethod(distance, normalized=True)

    def gate(
        self,
        G,
        ind,
        preserve_inds=True,
        transpose=False,
        inplace=False,
        transposed=None,
    ):
        r"""Gate this tensor - contract a matrix into one of its indices without
        changing its indices. Unlike ``contract``, ``G`` is a raw array and the
        tensor remains with the same set of indices. This is like applying:

        .. math::

            x \leftarrow G x

        or if ``transpose=True``:

        .. math::

            x \leftarrow x G

        Parameters
        ----------
        G : 2D array_like
            The matrix to gate the tensor index with.
        ind : str
            Which index to apply the gate to.
        preserve_inds : bool, optional
            If ``True``, the order of the indices is preserved, otherwise the
            gated index will be left at the first axis, avoiding a transpose.
        transpose : bool, optional
            If ``True``, the gate is effectively transposed and applied, or
            equivalently, contracted to its left rather than right.
        transposed : bool, optional
            Deprecated alias for ``transpose``.

        Returns
        -------
        Tensor

        Examples
        --------

        Create a random tensor of 4 qubits:

            >>> t = qtn.rand_tensor(
            ...    shape=[2, 2, 2, 2],
            ...    inds=['k0', 'k1', 'k2', 'k3'],
            ... )

        Create another tensor with an X gate applied to qubit 2:

            >>> Gt = t.gate(qu.pauli('X'), 'k2')

        The contraction of these two tensors is now the expectation of that
        operator:

            >>> t.H @ Gt
            -4.108910576149794

        """
        if transposed is not None:
            warnings.warn(
                "`transposed` has been renamed to `transpose`, for "
                "consistency with the other gating methods.",
                FutureWarning,
            )
            transpose = transposed

        t = self if inplace else self.copy()

        ax = t.inds.index(ind)

        if transpose:
            new_data = do("tensordot", G, t.data, ((0,), (ax,)))
        else:
            new_data = do("tensordot", G, t.data, ((1,), (ax,)))

        if preserve_inds:
            # gated index is now first axis, so move it to the correct position
            perm = (*range(1, ax + 1), 0, *range(ax + 1, t.ndim))
            new_data = do("transpose", new_data, perm)
            t.modify(data=new_data)
        else:
            # simply update index labels
            new_inds = (ind, *t.inds[:ax], *t.inds[ax + 1 :])
            t.modify(data=new_data, inds=new_inds)

        return t

    gate_ = functools.partialmethod(gate, inplace=True)

    def singular_values(self, left_inds, method="svd"):
        """Return the singular values associated with splitting this tensor
        according to ``left_inds``.

        Parameters
        ----------
        left_inds : sequence of str
            A subset of this tensors indices that defines 'left'.
        method : {'svd', 'eig'}
            Whether to use the SVD or eigenvalue decomposition to get the
            singular values.

        Returns
        -------
        1d-array
            The singular values.
        """
        return self.split(left_inds=left_inds, method=method, get="values")

    def entropy(self, left_inds, method="svd"):
        """Return the entropy associated with splitting this tensor
        according to ``left_inds``.

        Parameters
        ----------
        left_inds : sequence of str
            A subset of this tensors indices that defines 'left'.
        method : {'svd', 'eig'}
            Whether to use the SVD or eigenvalue decomposition to get the
            singular values.

        Returns
        -------
        float
        """
        el = self.singular_values(left_inds=left_inds, method=method) ** 2
        el = el[el > 0.0]
        return do("sum", -el * do("log2", el))

    def retag(self, retag_map, inplace=False):
        """Rename the tags of this tensor, optionally, in-place.

        Parameters
        ----------
        retag_map : dict-like
            Mapping of pairs ``{old_tag: new_tag, ...}``.
        inplace : bool, optional
            If ``False`` (the default), a copy of this tensor with the changed
            tags will be returned.
        """
        new = self if inplace else self.copy()
        new.modify(tags=(retag_map.get(tag, tag) for tag in new.tags))
        return new

    retag_ = functools.partialmethod(retag, inplace=True)

    def reindex(self, index_map, inplace=False):
        """Rename the indices of this tensor, optionally in-place.

        Parameters
        ----------
        index_map : dict-like
            Mapping of pairs ``{old_ind: new_ind, ...}``.
        inplace : bool, optional
            If ``False`` (the default), a copy of this tensor with the changed
            inds will be returned.
        """
        new = self if inplace else self.copy()

        new_inds = tuple(index_map.get(ind, ind) for ind in new.inds)

        if self.left_inds:
            new_left_inds = (index_map.get(ind, ind) for ind in self.left_inds)
        else:
            new_left_inds = self.left_inds

        new.modify(inds=new_inds, left_inds=new_left_inds)

        return new

    reindex_ = functools.partialmethod(reindex, inplace=True)

    def fuse(self, fuse_map, inplace=False):
        """Combine groups of indices into single indices.

        Parameters
        ----------
        fuse_map : dict_like or sequence of tuples.
            Mapping like: ``{new_ind: sequence of existing inds, ...}`` or an
            ordered mapping like ``[(new_ind_1, old_inds_1), ...]`` in which
            case the output tensor's fused inds will be ordered. In both cases
            the new indices are created at the minimum axis of any of the
            indices that will be fused.

        Returns
        -------
        Tensor
            The transposed, reshaped and re-labeled tensor.
        """
        t = self if inplace else self.copy()

        if isinstance(fuse_map, dict):
            new_fused_inds, fused_inds = zip(*fuse_map.items())
        else:
            new_fused_inds, fused_inds = zip(*fuse_map)

        # compute numerical axes groups to supply to the array function fuse
        ind2ax = {ind: ax for ax, ind in enumerate(t.inds)}
        axes_groups = []
        gax0 = float("inf")
        for fused_ind_group in fused_inds:
            group = []
            for ind in fused_ind_group:
                gax = ind2ax.pop(ind)
                gax0 = min(gax0, gax)
                group.append(gax)
            axes_groups.append(group)

        # modify new tensor with new + remaining indices
        #     + drop 'left' marked indices since they might be fused
        t.modify(
            data=do("fuse", t.data, *axes_groups),
            inds=(
                *t.inds[:gax0],  # by defn these are not fused
                *new_fused_inds,
                *(ix for ix in t.inds[gax0:] if ix in ind2ax),
            ),
        )
        return t

    fuse_ = functools.partialmethod(fuse, inplace=True)

    def unfuse(self, unfuse_map, shape_map, inplace=False):
        """Reshape single indices into groups of multiple indices

        Parameters
        ----------
        unfuse_map : dict_like or sequence of tuples.
            Mapping like: ``{existing_ind: sequence of new inds, ...}`` or an
            ordered mapping like ``[(old_ind_1, new_inds_1), ...]`` in which
            case the output tensor's new inds will be ordered. In both cases
            the new indices are created at the old index's position of the
            tensor's shape
        shape_map : dict_like or sequence of tuples
            Mapping like: ``{old_ind: new_ind_sizes, ...}`` or an
            ordered mapping like ``[(old_ind_1, new_ind_sizes_1), ...]``.

        Returns
        -------
        Tensor
            The transposed, reshaped and re-labeled tensor
        """
        t = self if inplace else self.copy()

        if isinstance(unfuse_map, dict):
            old_inds, new_unfused_inds = zip(*unfuse_map.items())
        else:
            old_inds, new_unfused_inds = zip(*unfuse_map)

        # for each set of fused dims, group into product, then add remaining
        new_inds = [[i] for i in t.inds]
        new_dims = [[i] for i in t.shape]
        for ix in range(len(old_inds)):
            ind_pos = t.inds.index(old_inds[ix])
            new_inds[ind_pos] = new_unfused_inds[ix]
            new_dims[ind_pos] = shape_map[old_inds[ix]]

        # flatten new_inds, new_dims
        new_inds = tuple(itertools.chain(*new_inds))
        new_dims = tuple(itertools.chain(*new_dims))

        try:
            new_left_inds = []
            for ix in t.left_inds:
                try:
                    new_left_inds.extend(unfuse_map[ix])
                except KeyError:
                    new_left_inds.append(ix)
        except TypeError:
            new_left_inds = None

        # create new tensor with new + remaining indices
        #     + updated 'left' marked indices assuming all unfused left inds
        #       remain 'left' marked
        t.modify(
            data=do("reshape", t.data, new_dims),
            inds=new_inds,
            left_inds=new_left_inds,
        )

        return t

    unfuse_ = functools.partialmethod(unfuse, inplace=True)

    def to_dense(self, *inds_seq, to_qarray=False):
        """Convert this Tensor into an dense array, with a single dimension
        for each of inds in ``inds_seqs``. E.g. to convert several sites
        into a density matrix: ``T.to_dense(('k0', 'k1'), ('b0', 'b1'))``.
        """
        fuse_map = [(f"__d{i}__", ix) for i, ix in enumerate(inds_seq)]
        x = self.fuse(fuse_map).data
        if to_qarray and (infer_backend(x) == "numpy"):
            return qarray(x)
        return x

    to_qarray = functools.partialmethod(to_dense, to_qarray=True)

    def squeeze(
        self,
        include=None,
        exclude=None,
        inplace=False,
    ):
        """Drop any singlet dimensions from this tensor.

        Parameters
        ----------
        inplace : bool, optional
            Whether modify the original or return a new tensor.
        include : sequence of str, optional
            Only squeeze dimensions with indices in this list.
        exclude : sequence of str, optional
            Squeeze all dimensions except those with indices in this list.
        inplace : bool, optional
            Whether to perform the squeeze inplace or not.

        Returns
        -------
        Tensor
        """
        t = self if inplace else self.copy()

        # handles case of scalar as well
        if 1 not in t.shape:
            return t

        new_inds = []
        new_shape = []
        any_squeezed = False
        for ix, d in zip(t.inds, t.shape):
            keep = (
                # not squeezable
                (d > 1)
                or
                # is not in the list of allowed indices
                (include is not None and ix not in include)
                or
                # is in the list of not allowed indices
                (exclude is not None and ix in exclude)
            )
            if keep:
                new_inds.append(ix)
                new_shape.append(d)
            else:
                any_squeezed = True

        if not any_squeezed:
            return t

        new_data = do("reshape", t.data, tuple(new_shape))

        # we can propagate 'left' marked indices through squeezing
        new_left_inds = (
            None
            if self.left_inds is None
            else (i for i in self.left_inds if i in new_inds)
        )
        t.modify(data=new_data, inds=new_inds, left_inds=new_left_inds)

        return t

    squeeze_ = functools.partialmethod(squeeze, inplace=True)

    def largest_element(self):
        r"""Return the largest element, in terms of absolute magnitude, of this
        tensor.
        """
        return do("max", do("abs", self.data))

    def idxmin(self, f=None):
        """Get the index configuration of the minimum element of this tensor,
        optionally applying ``f`` first.

        Parameters
        ----------
        f : callable or str, optional
            If a callable, apply this function to the tensor data before
            finding the minimum element. If a string, apply
            ``autoray.do(f, data)``.

        Returns
        -------
        dict[str, int]
            Mapping of index names to their values at the minimum element.
        """
        if f is None:
            data = self.data
        elif isinstance(f, str):
            data = do(f, self.data)
        else:
            data = f(self.data)

        flat_idx = do("argmin", data)
        idx = np.unravel_index(flat_idx, self.shape)
        return dict(zip(self.inds, idx))

    def idxmax(self, f=None):
        """Get the index configuration of the maximum element of this tensor,
        optionally applying ``f`` first.

        Parameters
        ----------
        f : callable or str, optional
            If a callable, apply this function to the tensor data before
            finding the maximum element. If a string, apply
            ``autoray.do(f, data)``.

        Returns
        -------
        dict[str, int]
            Mapping of index names to their values at the maximum element.
        """
        if f is None:
            data = self.data
        elif isinstance(f, str):
            data = do(f, self.data)
        else:
            data = f(self.data)

        flat_idx = do("argmax", data)
        idx = np.unravel_index(flat_idx, self.shape)
        return dict(zip(self.inds, idx))

    def norm(self, squared=False, **contract_opts):
        r"""Frobenius norm of this tensor:

        .. math::

            \|t\|_F = \sqrt{\mathrm{Tr} \left(t^{\dagger} t\right)}

        where the trace is taken over all indices. Equivalent to the square
        root of the sum of squared singular values across any partition.
        """
        # NOTE: for compatibility with TN.norm, we accept contract_opts
        norm = norm_fro(self.data)
        if squared:
            return norm**2
        return norm

    def overlap(self, other, **contract_opts):
        r"""Overlap of this tensor with another tensor:

        .. math::

            \langle o | t \rangle = \mathrm{Tr} \left(o^{\dagger} t\right)

        where the trace is taken over all indices.

        Parameters
        ----------
        other : Tensor or TensorNetwork
            The other tensor or network to overlap with. This tensor will be
            conjugated.

        Returns
        -------
        scalar
        """
        if isinstance(other, Tensor):
            return other.conj() @ self
        else:
            return conj(other.overlap(self, **contract_opts))

    def normalize(self, inplace=False) -> "Tensor":
        """Normalize this tensor by its Frobenius norm.

        Parameters
        ----------
        inplace : bool, optional
            Whether to perform the normalization inplace.

        Returns
        -------
        Tensor
        """
        T = self if inplace else self.copy()
        T.modify(data=T.data / T.norm(), left_inds=T.left_inds)
        return T

    normalize_ = functools.partialmethod(normalize, inplace=True)

    def symmetrize(self, ind1, ind2, inplace=False):
        """Hermitian symmetrize this tensor for indices ``ind1`` and ``ind2``.
        I.e. ``T = (T + T.conj().T) / 2``, where the transpose is taken only
        over the specified indices.
        """
        T = self if inplace else self.copy()
        Hinds = [{ind1: ind2, ind2: ind1}.get(i, i) for i in self.inds]
        TH = T.conj().transpose(*Hinds)
        T.modify(data=(T.data + TH.data) / 2)
        return T

    symmetrize_ = functools.partialmethod(symmetrize, inplace=True)

    def isometrize(self, left_inds=None, method="qr", inplace=False):
        r"""Make this tensor unitary (or isometric) with respect to
        ``left_inds``. The underlying method is set by ``method``.

        Parameters
        ----------
        left_inds : sequence of str
            The indices to group together and treat as the left hand side of a
            matrix.
        method : str, optional
            The method used to generate the isometry. The options are:

            - "qr": use the Q factor of the QR decomposition of ``x`` with the
              constraint that the diagonal of ``R`` is positive.
            - "svd": uses ``U @ VH`` of the SVD decomposition of ``x``. This is
              useful for finding the 'closest' isometric matrix to ``x``, such
              as when it has been expanded with noise etc. But is less stable
              for differentiation / optimization.
            - "exp": use the matrix exponential of ``x - dag(x)``, first
              completing ``x`` with zeros if it is rectangular. This is a good
              parametrization for optimization, but more expensive for
              non-square ``x``.
            - "cayley": use the Cayley transform of ``x - dag(x)``, first
              completing ``x`` with zeros if it is rectangular. This is a good
              parametrization for optimization (one the few compatible with
              `HIPS/autograd` e.g.), but more expensive for non-square ``x``.
            - "householder": use the Householder reflection method directly.
              This requires that the backend implements
              "linalg.householder_product".
            - "torch_householder": use the Householder reflection method
              directly, using the ``torch_householder`` package. This requires
              that the package is installed and that the backend is
              ``"torch"``. This is generally the best parametrizing method for
              "torch" if available.
            - "mgs": use a python implementation of the modified Gram Schmidt
              method directly. This is slow if not compiled but a useful
              reference.

            Not all backends support all methods or differentiating through all
            methods.
        inplace : bool, optional
            Whether to perform the unitization inplace.

        Returns
        -------
        Tensor
        """
        if left_inds is None:
            if self.left_inds is None:
                raise ValueError(
                    "You must specify `left_inds` since this tensor does not "
                    "have any indices marked automatically as such in the "
                    "attribute `left_inds`."
                )
            else:
                left_inds = self.left_inds

        # partition indices into left and right
        L_inds = list(left_inds)
        R_inds = [ix for ix in self.inds if ix not in L_inds]

        # if the tensor is an effective vector, we can just normalize
        if (len(L_inds) == 0) or (len(R_inds) == 0):
            return self.normalize(inplace=inplace)

        LR_inds = L_inds + R_inds

        # fuse this tensor into a matrix and 'isometrize' it
        x = self.to_dense(L_inds, R_inds)
        x = isometrize(x, method=method)

        # turn the array back into a tensor
        x = do("reshape", x, [self.ind_size(ix) for ix in LR_inds])
        Tu = self.__class__(
            x, inds=LR_inds, tags=self.tags, left_inds=left_inds
        )

        if inplace:
            # XXX: do self.transpose_like_(Tu) or Tu.transpose_like_(self)?
            self.modify(data=Tu.data, inds=Tu.inds, left_inds=Tu.left_inds)
            Tu = self

        return Tu

    isometrize_ = functools.partialmethod(isometrize, inplace=True)
    unitize = deprecated(isometrize, "unitize", "isometrize")
    unitize_ = deprecated(isometrize_, "unitize_", "isometrize_")

    def randomize(self, dtype=None, inplace=False, **randn_opts):
        """Randomize the entries of this tensor.

        Parameters
        ----------
        dtype : {None, str}, optional
            The data type of the random entries. If left as the default
            ``None``, then the data type of the current array will be used.
        inplace : bool, optional
            Whether to perform the randomization inplace, by default ``False``.
        randn_opts
            Supplied to :func:`~quimb.gen.rand.randn`.

        Returns
        -------
        Tensor
        """
        t = self if inplace else self.copy()

        if dtype is None:
            dtype = t.dtype

        t.modify(data=randn(t.shape, dtype=dtype, **randn_opts))
        return t

    randomize_ = functools.partialmethod(randomize, inplace=True)

    def flip(self, ind, inplace=False):
        """Reverse the axis on this tensor corresponding to ``ind``. Like
        performing e.g. ``X[:, :, ::-1, :]``.
        """
        if ind not in self.inds:
            raise ValueError(f"Can't find index {ind} on this tensor.")

        t = self if inplace else self.copy()
        ax = t.inds.index(ind)
        t.modify(apply=lambda x: do("flip", x, ax))
        return t

    flip_ = functools.partialmethod(flip, inplace=True)

    def multiply_index_diagonal(self, ind, x, inplace=False):
        """Multiply this tensor by 1D array ``x`` as if it were a diagonal
        tensor being contracted into index ``ind``.
        """
        t = self if inplace else self.copy()
        ax = t.inds.index(ind)
        t.modify(data=do("multiply_diagonal", t.data, x, axis=ax))
        return t

    multiply_index_diagonal_ = functools.partialmethod(
        multiply_index_diagonal, inplace=True
    )

    def multiply_index_diagonals(self, inds, xs, inplace=False):
        """Multiply this tensor by each 1D array in ``xs`` as if it were a
        diagonal tensor being contracted into the matching index in ``inds``.

        Use this over several `multiply_index_diagonal` calls, as backends
        can do it in one pass.
        """
        t = self if inplace else self.copy()
        axes = tuple(map(t.inds.index, inds))
        t.modify(data=do("multiply_diagonals", t.data, tuple(xs), axes=axes))
        return t

    multiply_index_diagonals_ = functools.partialmethod(
        multiply_index_diagonals, inplace=True
    )

    def almost_equals(self, other, **kwargs):
        """Check if this tensor is almost the same as another."""
        same_inds = set(self.inds) == set(other.inds)
        if not same_inds:
            return False
        otherT = other.transpose(*self.inds)
        return do("allclose", self.data, otherT.data, **kwargs)

    def drop_tags(self, tags=None):
        """Drop certain tags, defaulting to all, from this tensor."""
        if tags is None:
            self.modify(tags=oset())
        else:
            self.modify(tags=self.tags - tags_to_oset(tags))

    def bonds(self, other):
        """Return a tuple of the shared indices between this tensor
        and ``other``.
        """
        return bonds(self, other)

    def bonds_size(self, other):
        """Return the size of the shared indices between this tensor and
        ``other``.
        """
        return bonds_size(self, other)

    def filter_bonds(self, other):
        """Sort this tensor's indices into a list of those that it shares and
        doesn't share with another tensor.

        Parameters
        ----------
        other : Tensor
            The other tensor.

        Returns
        -------
        shared, unshared : (tuple[str], tuple[str])
            The shared and unshared indices.
        """
        shared = []
        unshared = []
        for i in self.inds:
            if i in other.inds:
                shared.append(i)
            else:
                unshared.append(i)
        return shared, unshared

    def __imul__(self, other):
        self.modify(apply=lambda x: x * other)
        return self

    def __itruediv__(self, other):
        self.modify(apply=lambda x: x / other)
        return self

    def __and__(self, other):
        """Combine with another ``Tensor`` or ``TensorNetwork`` into a new
        ``TensorNetwork``.
        """
        return TensorNetwork((self, other))

    def __or__(self, other):
        """Combine virtually (no copies made) with another ``Tensor`` or
        ``TensorNetwork`` into a new ``TensorNetwork``.
        """
        return TensorNetwork((self, other), virtual=True)

    def __matmul__(self, other):
        """Explicitly contract with another tensor. Avoids some slight overhead
        of calling the full :func:`~quimb.tensor.tensor_core.tensor_contract`.
        """
        lix, bix, rix = group_inds(self, other)
        ax1 = tuple(self.inds.index(b) for b in bix)
        ax2 = tuple(other.inds.index(b) for b in bix)
        data_out = do(
            "tensordot",
            self.data,
            other.data,
            axes=(ax1, ax2),
            like=get_contract_backend(),
        )
        new_inds = lix + rix
        if not new_inds:
            # scalar
            if isinstance(data_out, np.ndarray):
                # turn into python scalar
                data_out = realify_scalar(data_out.item())
            return data_out
        new_tags = self.tags | other.tags
        return self.__class__(data_out, inds=new_inds, tags=new_tags)

    def negate(self, inplace=False):
        """Negate this tensor."""
        t = self if inplace else self.copy()
        t.modify(apply=lambda x: -x)
        return t

    negate_ = functools.partialmethod(negate, inplace=True)

    def __neg__(self):
        """Negate this tensor."""
        return self.negate()

    def as_network(self, virtual=True):
        """Return a ``TensorNetwork`` with only this tensor."""
        return TensorNetwork((self,), virtual=virtual)

    @functools.wraps(draw_tn)
    def draw(self, *args, **kwargs):
        """Plot a graph of this tensor and its indices."""
        return draw_tn(self.as_network(), *args, **kwargs)

    graph = draw
    visualize = visualize_tensor

    def __getstate__(self):
        # This allows pickling, since the copy has no weakrefs.
        return (self._data, self._inds, self._tags, self._left_inds)

    def __setstate__(self, state):
        self._data, self._inds, tags, self._left_inds = state
        self._tags = tags.copy()
        self._owners = {}

    def _repr_info(self):
        """General info to show in various reprs. Sublasses can add more
        relevant info to this dict.
        """
        info = {
            "shape": self.shape,
            "inds": self.inds,
            "tags": self.tags,
        }
        if self._left_inds is not None:
            info["left_inds"] = self._left_inds
        return info

    def _repr_info_extra(self):
        """General detailed info to show in various reprs. Sublasses can add
        more relevant info to this dict.
        """
        try:
            dtype = get_dtype_name(self.data)
        except ImportError:
            dtype = "unknown"

        return {
            "backend": self.backend,
            "dtype": dtype,
        }

    def _repr_info_str(self, normal=True, extra=False):
        """Render the general info as a string."""
        info = {}
        if normal:
            info.update(self._repr_info())
        if extra:
            info.update(self._repr_info_extra())
        return ", ".join(
            "{}={}".format(k, f"'{v}'" if isinstance(v, str) else v)
            for k, v in info.items()
        )

    def _repr_html_(self):
        """Render this Tensor as HTML, for Jupyter notebooks."""
        s = "<samp style='font-size: 12px;'>"
        s += "<details>"
        s += "<summary>"
        shape_repr = ", ".join(auto_color_html(d) for d in self.shape)
        inds_repr = ", ".join(auto_color_html(ix) for ix in self.inds)
        tags_repr = ", ".join(auto_color_html(tag) for tag in self.tags)
        s += (
            f"{auto_color_html(self.__class__.__name__)}("
            f"shape=({shape_repr}), inds=[{inds_repr}], tags={{{tags_repr}}}"
            "),"
        )
        s += "</summary>"
        s += f"backend={auto_color_html(self.backend)}, "
        s += f"dtype={auto_color_html(self.dtype)}, "
        if self.size > 100:
            s += "data=..."
        else:
            s += f"data={self.data!r}"
        s += "</details>"
        s += "</samp>"
        return s

    def __str__(self):
        return f"{self.__class__.__name__}({self._repr_info_str(extra=True)})"

    def __repr__(self):
        return f"{self.__class__.__name__}({self._repr_info_str()})"


@functools.lru_cache(128)
def _make_copy_ndarray(d, ndim, dtype=float):
    c = np.zeros([d] * ndim, dtype=dtype)
    for i in range(d):
        c[(i,) * ndim] = 1
    make_immutable(c)
    return c


def COPY_tensor(d, inds, tags=None, dtype=float):
    """Get the tensor representing the COPY operation with dimension size
    ``d`` and number of dimensions ``len(inds)``, with exterior indices
    ``inds``.

    Parameters
    ----------
    d : int
        The size of each dimension.
    inds : sequence of str
        The exterior index names for each dimension.
    tags : None or sequence of str, optional
        Tag the tensor with these.
    dtype : str, optional
        Data type to create the underlying numpy array with.

    Returns
    -------
    Tensor
        The tensor describing the MPS, of size ``d**len(inds)``.
    """
    ndim = len(inds)
    return Tensor(_make_copy_ndarray(d, ndim, dtype), inds, tags)


def COPY_mps_tensors(d, inds, tags=None, dtype=float):
    """Get the set of MPS tensors representing the COPY tensor with dimension
    size ``d`` and number of dimensions ``len(inds)``, with exterior indices
    ``inds``.

    Parameters
    ----------
    d : int
        The size of each dimension.
    inds : sequence of str
        The exterior index names for each dimension.
    tags : None or sequence of str, optional
        Tag the tensors with these.
    dtype : str, optional
        Data type to create the underlying numpy array with.

    Returns
    -------
    List[Tensor]
        The ``len(inds)`` tensors describing the MPS, with physical legs
        ordered as supplied in ``inds``.
    """
    ndim = len(inds)
    if ndim <= 3:
        # no saving from dense to MPS -> ([d, d], [d, d, d], [d, d])
        return [COPY_tensor(d, inds, tags, dtype)]

    bonds = collections.defaultdict(rand_uuid)

    sub_inds = (inds[0], bonds[0, 1])
    ts = [COPY_tensor(d, sub_inds, tags, dtype)]
    for i in range(1, ndim - 1):
        sub_inds = (bonds[i - 1, i], bonds[i, i + 1], inds[i])
        ts.append(COPY_tensor(d, inds=sub_inds, tags=tags, dtype=dtype))
    sub_inds = (bonds[ndim - 2, ndim - 1], inds[-1])
    ts.append(COPY_tensor(d, inds=sub_inds, tags=tags, dtype=dtype))

    return ts


def COPY_tree_tensors(d, inds, tags=None, dtype=float, ssa_path=None):
    """Get the set of tree tensors representing the COPY tensor with dimension
    size ``d`` and number of dimensions ``len(inds)``, with exterior indices
    ``inds``. The tree is generated by cycling through pairs.

    Parameters
    ----------
    d : int
        The size of each dimension.
    inds : sequence of str
        The exterior index names for each dimension.
    tags : None or sequence of str, optional
        Tag the tensors with these.
    dtype : str, optional
        Data type to create the underlying numpy array with.

    Returns
    -------
    List[Tensor]
        The ``len(inds) - 2`` tensors describing the TTN, with physical legs
        ordered as supplied in ``inds``.
    """
    if ssa_path is None:
        ssa_path = ((2 * i, 2 * i + 1) for i in itertools.count())
    else:
        ssa_path = iter(ssa_path)

    ts = []
    remaining = set(inds)
    ssa_leaves = list(inds)

    while len(remaining) > 3:
        k1, k2 = next(ssa_path)
        ix1 = ssa_leaves[k1]
        ix2 = ssa_leaves[k2]
        ix12 = rand_uuid()
        ssa_leaves.append(ix12)
        ts.append(COPY_tensor(d, (ix1, ix2, ix12), tags, dtype))
        remaining.symmetric_difference_update((ix1, ix2, ix12))

    ts.append(COPY_tensor(d, sorted(remaining), tags, dtype))
    return ts


# ------------------------- Add ufunc like methods -------------------------- #


def _make_promote_array_func(op, meth_name):
    @functools.wraps(getattr(np.ndarray, meth_name))
    def _promote_array_func(self, other):
        """Use standard array func, but auto match up indices."""
        if isinstance(other, Tensor):
            # auto match up indices - i.e. broadcast dimensions
            left_expand = []
            right_expand = []

            for ix in self.inds:
                if ix not in other.inds:
                    right_expand.append(ix)
            for ix in other.inds:
                if ix not in self.inds:
                    left_expand.append(ix)

            # new_ind is an inplace operation -> track if we need to copy
            copied = False
            for ix in left_expand:
                if not copied:
                    self = self.copy()
                    copied = True
                self.new_ind(ix, axis=-1)

            copied = False
            for ix in right_expand:
                if not copied:
                    other = other.copy()
                    copied = True
                other.new_ind(ix)

            otherT = other.transpose(*self.inds, inplace=copied)

            return Tensor(
                data=op(self.data, otherT.data),
                inds=self.inds,
                tags=self.tags | other.tags,
            )
        else:
            return Tensor(
                data=op(self.data, other), inds=self.inds, tags=self.tags
            )

    return _promote_array_func


for meth_name, op in [
    ("__add__", operator.__add__),
    ("__sub__", operator.__sub__),
    ("__mul__", operator.__mul__),
    ("__pow__", operator.__pow__),
    ("__truediv__", operator.__truediv__),
]:
    setattr(Tensor, meth_name, _make_promote_array_func(op, meth_name))


def _make_rhand_array_promote_func(op, meth_name):
    @functools.wraps(getattr(np.ndarray, meth_name))
    def _rhand_array_promote_func(self, other):
        """Right hand operations -- no need to check ind equality first."""
        return Tensor(
            data=op(other, self.data), inds=self.inds, tags=self.tags
        )

    return _rhand_array_promote_func


for meth_name, op in [
    ("__radd__", operator.__add__),
    ("__rsub__", operator.__sub__),
    ("__rmul__", operator.__mul__),
    ("__rpow__", operator.__pow__),
    ("__rtruediv__", operator.__truediv__),
]:
    setattr(Tensor, meth_name, _make_rhand_array_promote_func(op, meth_name))


# --------------------------------------------------------------------------- #
#                            Tensor Network Class                             #
# --------------------------------------------------------------------------- #


class TensorNetwork:
    r"""A collection of (as yet uncontracted) Tensors.

    Parameters
    ----------
    ts : sequence of Tensor or TensorNetwork
        The objects to combine. The new network will copy these (but not the
        underlying data) by default. For a *view* set ``virtual=True``.
    virtual : bool, optional
        Whether the TensorNetwork should be a *view* onto the tensors it is
        given, or a copy of them. E.g. if a virtual TN is constructed, any
        changes to a Tensor's indices or tags will propagate to all TNs viewing
        that Tensor.
    check_collisions : bool, optional
        If True, the default, then ``TensorNetwork`` instances with bonds which
        match another ``TensorNetwork`` instances bonds will have those
        indices' names mangled. Can be explicitly turned off when it is known
        that no collisions will take place, or one wants to explicitly allow
        them.

    Attributes
    ----------
    tensor_map : dict[int, Tensor]
        Mapping of unique ids to tensors, like``{tensor_id: tensor, ...}``.
        I.e. this is where the tensors are 'stored' by the network.
    tag_map : dict[str, oset[int]]
        Mapping of each tag to the ordered set of tensor ids which have that
        tag, i.e. ``{tag: {tid0, tid1, ...}}``. One can thus select those with:
        ``[tn.tensor_map[tid] for tid in tn.tag_map[tag]]``.
    ind_map : dict[str, oset[int]]
        Mapping of each index to the ordered set of tensor ids which have that
        index, i.e. ``{ind: {tid0, tid1, ...}}``. One can thus select those
        with: ``[tn.tensor_map[tid] for tid in tn.ind_map[ind]]``.
    exponent : float
        A scalar prefactor for the tensor network, stored in base 10 like
        ``10**exponent``. This is mostly for conditioning purposes and will be
        ``0.0`` unless you use use ``equalize_norms(value)`` or
        ``tn.strip_exponent(tid_or_tensor)``.
    """

    _EXTRA_PROPS = ()
    _CONTRACT_STRUCTURED = False

    def __init__(self, ts=(), *, virtual=False, check_collisions=True):
        # short-circuit for copying or casting as TensorNetwork
        if isinstance(ts, TensorNetwork):
            self.tag_map = valmap(lambda tids: tids.copy(), ts.tag_map)
            self.ind_map = valmap(lambda tids: tids.copy(), ts.ind_map)
            self.tensor_map = {}
            for tid, t in ts.tensor_map.items():
                self.tensor_map[tid] = t if virtual else t.copy()
                self.tensor_map[tid].add_owner(self, tid)
            self._inner_inds = ts._inner_inds.copy()
            self._outer_inds = ts._outer_inds.copy()
            self._tid_counter = ts._tid_counter
            self.exponent = ts.exponent
            for ep in ts.__class__._EXTRA_PROPS:
                setattr(self, ep, getattr(ts, ep))
            return

        # internal structure
        self._tid_counter = 0
        self.tensor_map = {}
        self.tag_map = {}
        self.ind_map = {}
        self._inner_inds = oset()
        self._outer_inds = oset()
        self.exponent = 0.0
        for t in ts:
            self.add(t, virtual=virtual, check_collisions=check_collisions)

    def combine(self, other, *, virtual=False, check_collisions=True):
        """Combine this tensor network with another, returning a new tensor
        network. This can be overriden by subclasses to check for a compatible
        structured type.

        Parameters
        ----------
        other : TensorNetwork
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
        TensorNetwork
        """
        return TensorNetwork(
            (self, other),
            virtual=virtual,
            check_collisions=check_collisions,
        )

    def __and__(self, other):
        """Combine this tensor network with more tensors, without contracting.
        Copies the tensors.
        """
        return self.combine(other, virtual=False, check_collisions=True)

    def __or__(self, other):
        """Combine this tensor network with more tensors, without contracting.
        Views the constituent tensors.
        """
        return self.combine(other, virtual=True, check_collisions=True)

    def _update_properties(self, cls, like=None, current=None, **kwargs):
        for prop in cls._EXTRA_PROPS:
            # equate real and private property name
            prop_name = prop.lstrip("_")

            # get value from kwargs
            if prop_name in kwargs:
                setattr(self, prop, kwargs.pop(prop_name))

            # get value from another manually specified TN
            elif (like is not None) and hasattr(like, prop_name):
                setattr(self, prop, getattr(like, prop_name))

            # get value directly from TN
            elif (current is not None) and hasattr(current, prop_name):
                setattr(self, prop, getattr(current, prop_name))

            else:
                raise ValueError(
                    f"You need to specify '{prop_name}' for the tensor network"
                    f" class {cls}, and ensure that it correctly corresponds "
                    f"to the structure of the tensor network supplied, since "
                    f"it cannot be found as an attribute on the TN: {current}."
                )

        if kwargs:
            raise ValueError(
                f"Options {kwargs} are invalid for the class {cls}."
            )

    @classmethod
    def new(cls, like=None, **kwargs):
        """Create a new tensor network, without any tensors, of type ``cls``,
        with all the requisite properties specified by ``kwargs`` or inherited
        from ``like``.
        """
        tn = cls.__new__(cls)
        TensorNetwork.__init__(tn)
        tn._update_properties(cls, like=like, current=None, **kwargs)
        return tn

    @classmethod
    def from_TN(cls, tn, like=None, inplace=False, **kwargs):
        """Construct a specific tensor network subclass (i.e. one with some
        promise about structure/geometry and tags/inds such as an MPS) from
        a generic tensor network which should have that structure already.

        Parameters
        ----------
        cls : class
            The TensorNetwork subclass to convert ``tn`` to.
        tn : TensorNetwork
            The TensorNetwork to convert.
        like : TensorNetwork, optional
            If specified, try and retrieve the neccesary attribute values from
            this tensor network.
        inplace : bool, optional
            Whether to perform the conversion inplace or not.
        kwargs
            Extra properties of the TN subclass that should be specified.
        """
        new_tn = tn if inplace else tn.copy()
        new_tn._update_properties(cls, like=like, current=tn, **kwargs)
        new_tn.__class__ = cls
        return new_tn

    def view_as(self, cls, inplace=False, **kwargs):
        """View this tensor network as subclass ``cls``."""
        return cls.from_TN(self, inplace=inplace, **kwargs)

    view_as_ = functools.partialmethod(view_as, inplace=True)

    def view_like(self, like, inplace=False, **kwargs):
        """View this tensor network as the same subclass ``cls`` as ``like``
        inheriting its extra properties as well.
        """
        return self.view_as(
            like.__class__, like=like, inplace=inplace, **kwargs
        )

    view_like_ = functools.partialmethod(view_like, inplace=True)

    # ------------------------------- Methods ------------------------------- #

    def copy(self, virtual=False, deep=False):
        """Copy this ``TensorNetwork``. If ``deep=False``, (the default), then
        everything but the actual numeric data will be copied.
        """
        if deep:
            return copy.deepcopy(self)
        return self.__class__(self, virtual=virtual)

    __copy__ = copy

    def get_params(self):
        """Get a pytree of the 'parameters', i.e. all underlying data arrays."""
        return {tid: t.get_params() for tid, t in self.tensor_map.items()}

    def set_params(self, params):
        """Take a pytree of the 'parameters', i.e. all underlying data arrays,
        as returned by ``get_params`` and set them.
        """
        for tid, t_params in params.items():
            self.tensor_map[tid].set_params(t_params)

    def _link_tags(self, tags, tid):
        """Link ``tid`` to each of ``tags``."""
        for tag in tags:
            if tag in self.tag_map:
                self.tag_map[tag].add(tid)
            else:
                self.tag_map[tag] = oset((tid,))

    def _unlink_tags(self, tags, tid):
        """ "Unlink ``tid`` from each of ``tags``."""
        for tag in tags:
            try:
                tids = self.tag_map[tag]
                tids.discard(tid)
                if not tids:
                    # tid was last tensor -> delete entry
                    del self.tag_map[tag]
            except KeyError:
                # tid already removed from x entry - e.g. repeated index
                pass

    def _link_inds(self, inds, tid):
        """Link ``tid`` to each of ``inds``."""
        for ind in inds:
            if ind in self.ind_map:
                self.ind_map[ind].add(tid)
                self._outer_inds.discard(ind)
                self._inner_inds.add(ind)
            else:
                self.ind_map[ind] = oset((tid,))
                self._outer_inds.add(ind)

    def _unlink_inds(self, inds, tid):
        """ "Unlink ``tid`` from each of ``inds``."""
        for ind in inds:
            try:
                tids = self.ind_map[ind]
                tids.discard(tid)
                occurences = len(tids)
                if occurences == 0:
                    # tid was last tensor -> delete entry
                    del self.ind_map[ind]
                    self._outer_inds.discard(ind)
                elif occurences == 1:
                    self._inner_inds.discard(ind)
                    self._outer_inds.add(ind)
            except KeyError:
                # tid already removed from x entry - e.g. repeated index
                pass

    def _reset_inner_outer(self, inds):
        for ind in inds:
            occurences = len(self.ind_map[ind])
            if occurences == 1:
                self._inner_inds.discard(ind)
                self._outer_inds.add(ind)
            else:
                self._inner_inds.add(ind)
                self._outer_inds.discard(ind)

    def _next_tid(self):
        # N.B. safer? previous behavior -> return rand_uuid('_T')
        while self._tid_counter in self.tensor_map:
            self._tid_counter = self._tid_counter + 1
        return self._tid_counter

    def add_tensor(self, tensor, tid=None, virtual=False):
        """Add a single tensor to this network - mangle its tid if neccessary."""
        # check for tid conflict
        if (tid is None) or (tid in self.tensor_map):
            tid = self._next_tid()

        # add tensor to the main index
        T = tensor if virtual else tensor.copy()
        self.tensor_map[tid] = T
        T.add_owner(self, tid)

        # add its tid to the relevant tag and inds maps, or create new entries
        self._link_tags(T.tags, tid)
        self._link_inds(T.inds, tid)

    def add_tensor_network(self, tn, virtual=False, check_collisions=True):
        """Add a tensor network into this one, possibly mangling its internal
        indices.
        """
        if check_collisions:  # add tensors individually
            # check for matching inner_indices -> need to re-index
            clash_ix = self._inner_inds & tn._inner_inds
            reind = {ix: rand_uuid() for ix in clash_ix}
        else:
            clash_ix = False
            reind = None

        # add tensors, reindexing if necessary
        for tid, tsr in tn.tensor_map.items():
            if clash_ix and any(i in reind for i in tsr.inds):
                tsr = tsr.reindex(reind, inplace=virtual)
            self.add_tensor(tsr, virtual=virtual, tid=tid)

        self.exponent = self.exponent + tn.exponent

    def add(self, t, virtual=False, check_collisions=True):
        """Add Tensor, TensorNetwork or sequence thereof to self."""
        if isinstance(t, (tuple, list)):
            for each_t in t:
                self.add(
                    each_t, virtual=virtual, check_collisions=check_collisions
                )
            return

        istensor = isinstance(t, Tensor)
        istensornetwork = isinstance(t, TensorNetwork)

        if not (istensor or istensornetwork):
            raise TypeError(
                "TensorNetwork should be called as "
                "`TensorNetwork(ts, ...)`, where each "
                "object in 'ts' is a Tensor or "
                "TensorNetwork."
            )

        if istensor:
            self.add_tensor(t, virtual=virtual)
        else:
            self.add_tensor_network(
                t, virtual=virtual, check_collisions=check_collisions
            )

    def make_tids_consecutive(self, tid0=0):
        """Reset the `tids` - node identifies - to be consecutive integers."""
        tids = tuple(self.tensor_map.keys())
        ts = tuple(map(self.pop_tensor, tids))
        self._tid_counter = tid0
        self.add(ts, virtual=True)

    def __iand__(self, tensor):
        """Inplace, but non-virtual, addition of a Tensor or TensorNetwork to
        this network. It should not have any conflicting indices.
        """
        self.add(tensor, virtual=False)
        return self

    def __ior__(self, tensor):
        """Inplace, virtual, addition of a Tensor or TensorNetwork to this
        network. It should not have any conflicting indices.
        """
        self.add(tensor, virtual=True)
        return self

    def _modify_tensor_tags(self, old, new, tid):
        # XXX: change to generators here?
        self._unlink_tags(old - new, tid)
        self._link_tags(new - old, tid)

    def _modify_tensor_inds(self, old, new, tid):
        self._unlink_inds(old - new, tid)
        self._link_inds(new - old, tid)

    @property
    def num_tensors(self) -> int:
        """The total number of tensors in the tensor network."""
        return len(self.tensor_map)

    @property
    def num_indices(self) -> int:
        """The total number of indices in the tensor network."""
        return len(self.ind_map)

    @property
    def num_bonds(self) -> int:
        """The total number of inner indices. 'Inner' here is simply defined as
        any index which appear on more than one tensor.
        """
        return len(self._inner_inds)

    def pop_tensor(self, tid_or_tags, which="all") -> Tensor:
        """Remove a tensor from this network, and return it.

        Parameters
        ----------
        tid_or_tags : int or str or sequence of str
            The tensor id or tag(s) to match.
        which : {'all', 'any'}, optional
            If supplying tags, whether to match all or any of the tags.
            Default is 'all'.

        Returns
        -------
        Tensor
            The tensor that was removed.
        """
        # pop the tensor itself

        if isinstance(tid_or_tags, int):
            tid = tid_or_tags
        else:
            # get the tensor ids from the tags
            (tid,) = self._get_tids_from_tags(tid_or_tags, which=which)

        t = self.tensor_map.pop(tid)

        # remove the tid from the tag and ind maps
        self._unlink_tags(t.tags, tid)
        self._unlink_inds(t.inds, tid)

        # remove this tensornetwork as an owner
        t.remove_owner(self)

        return t

    def remove_all_tensors(self):
        """Remove all tensors from this network."""
        for t in self.tensor_map.values():
            t.remove_owner(self)
        self.tensor_map.clear()
        self.tag_map.clear()
        self.ind_map.clear()
        self._inner_inds.clear()
        self._outer_inds.clear()
        self._tid_counter = 0

    _pop_tensor = deprecated(
        pop_tensor,
        "_pop_tensor",
        "pop_tensor",
    )

    def delete(self, tags, which="all"):
        """Delete any tensors which match all or any of ``tags``.

        Parameters
        ----------
        tags : str or sequence of str
            The tags to match.
        which : {'all', 'any'}, optional
            Whether to match all or any of the tags.
        """
        tids = self._get_tids_from_tags(tags, which=which)
        for tid in tuple(tids):
            self.pop_tensor(tid)

    def check(self):
        """Check some basic diagnostics of the tensor network."""
        for tid, t in self.tensor_map.items():
            t.check()

            if not t.check_owners():
                raise ValueError(
                    f"Tensor {tid} doesn't have any owners, but should have "
                    "this tensor network as one."
                )
            if not any(
                (tid == ref_tid and (ref() is self))
                for ref, ref_tid in t._owners.values()
            ):
                raise ValueError(
                    f"Tensor {tid} does not have this tensor network as an "
                    "owner."
                )

            # check indices correctly registered
            for ix in t.inds:
                ix_tids = self.ind_map.get(ix, None)
                if ix_tids is None:
                    raise ValueError(
                        f"Index {ix} of tensor {tid} not in index map."
                    )
                if tid not in ix_tids:
                    raise ValueError(
                        f"Tensor {tid} not registered under index {ix}."
                    )

            # check tags correctly registered
            for tag in t.tags:
                tag_tids = self.tag_map.get(tag, None)
                if tag_tids is None:
                    raise ValueError(
                        f"Tag {tag} of tensor {tid} not in tag map."
                    )
                if tid not in tag_tids:
                    raise ValueError(
                        f"Tensor {tid} not registered under tag {tag}."
                    )

        # check that all index dimensions match across incident tensors
        for ix, tids in self.ind_map.items():
            ts = tuple(self._tids_get(*tids))
            dims = {t.ind_size(ix) for t in ts}
            if len(dims) != 1:
                raise ValueError(
                    "Mismatched index dimension for index "
                    f"'{ix}' in tensors {ts}."
                )
            if len(ts) == 2 and hasattr(ts[0].data, "check_with"):
                axa = ts[0].inds.index(ix)
                axb = ts[1].inds.index(ix)
                ts[0].data.check_with(ts[1].data, [axa], [axb])

    def _add_tag_to_tids(self, tag, tids, record=None):
        """Add a tag to the tensors with ids in ``tids``."""
        for tid in tids:
            t = self.tensor_map[tid]
            t.add_tag(tag)

            if record is not None:
                if isinstance(tag, str):
                    record.setdefault(t, set()).add(tag)
                else:
                    # sequence of tags
                    record.setdefault(t, set()).update(tag)

    def add_tag(self, tag, where=None, which="all", record=None):
        """Add tag(s) to every tensor in this network, or if ``where`` is
        specified, the tensors matching those tags -- i.e. adds the tag to
        all tensors in ``self.select_tensors(where, which=which)``. Inplace
        operation.

        Parameters
        ----------
        tag : str or sequence of str
            The tag or tags to add.
        where : str or sequence of str, optional
            The existing tags to match for selection.
        which : {'all', 'any', '!all', '!any'}, optional
            How to match the ``where`` tags. Default is 'all', meaning a tensor
            must have *all* of the specified tags to be selected.
        record : None or dict, optional
            A dictionary to record the tags added to each tensor. Useful for
            untagging later at the Tensor level. The keys will be the
            tensors themselves, and the values will be sets of tags that were
            added. If ``None`` (the default), no record is kept.
        """
        tids = self._get_tids_from_tags(where, which=which)
        self._add_tag_to_tids(tag, tids, record=record)

    def drop_tags(self, tags=None):
        """Remove a tag or tags from this tensor network, defaulting to all.
        This is an inplace operation.

        Parameters
        ----------
        tags : str or sequence of str or None, optional
            The tag or tags to drop. If ``None``, drop all tags.
        """
        if tags is not None:
            tags = tags_to_oset(tags)
            tids = self._get_tids_from_tags(tags, which="any")
        else:
            tids = self.tensor_map.keys()

        for t in self._tids_get(*tids):
            t.drop_tags(tags)

    def retag(self, tag_map, inplace=False):
        """Rename tags for all tensors in this network, optionally in-place.

        Parameters
        ----------
        tag_map : dict-like
            Mapping of pairs ``{old_tag: new_tag, ...}``.
        inplace : bool, optional
            Perform operation inplace or return copy (default).
        """
        tn = self if inplace else self.copy()

        # get ids of tensors which have any of the tags
        tids = tn._get_tids_from_tags(tag_map.keys(), which="any")

        for tid in tids:
            t = tn.tensor_map[tid]
            t.retag_(tag_map)

        return tn

    retag_ = functools.partialmethod(retag, inplace=True)

    def reindex(self, index_map, inplace=False):
        """Rename indices for all tensors in this network, optionally in-place.

        Parameters
        ----------
        index_map : dict-like
            Mapping of pairs ``{old_ind: new_ind, ...}``.
        """
        tn = self if inplace else self.copy()

        tids = oset_union(tn.ind_map.get(ix, oset()) for ix in index_map)

        for tid in tids:
            T = tn.tensor_map[tid]
            T.reindex_(index_map)

        return tn

    reindex_ = functools.partialmethod(reindex, inplace=True)

    def mangle_inner_(self, append=None, which=None):
        """Generate new index names for internal bonds, meaning that when this
        tensor network is combined with another, there should be no collisions.

        Parameters
        ----------
        append : None or str, optional
            Whether and what to append to the indices to perform the mangling.
            If ``None`` a whole new random UUID will be generated.
        which : sequence of str, optional
            Which indices to rename, if ``None`` (the default), all inner
            indices.
        """
        if which is None:
            which = self.inner_inds()

        if append is None:
            reindex_map = {ix: rand_uuid() for ix in which}
        else:
            reindex_map = {ix: ix + append for ix in which}

        self.reindex_(reindex_map)
        return self

    def conj(
        self,
        mangle_inner=False,
        output_inds=None,
        phase_dual=True,
        inplace=False,
    ):
        """Conjugate all the tensors in this network (leave all outer indices).

        Parameters
        ----------
        mangle_inner : {bool, str, None}, optional
            Whether to mangle the inner indices of the network. If a string is
            given, it will be appended to the index names.
        output_inds : sequence of str, optional
            Which indices to treat as 'outer', which matters for fermionic
            conjugation as well as index mangling. Computed as every index
            that appears exactly once if not given (which may be incorrect if
            A) hyper-indices are present or B) you are viewing a sub-network).
            For fermionic networks, outer indices are phase flipped based on
            their dualness. For hyper tensor networks, outer indices are
            not mangled, even if they appear twice or more.
        phase_dual : bool, optional
            If the tensor data is fermionic, whether to phase flip any dual
            outer indices, to ensure the correct behavior when forming local
            cluster states. By default ``True``. See `output_inds` for which
            indices are considered outer. Dummy modes of odd parity arrays are
            treated as outer legs too, unless their conjugate partner is in
            this network. Such paired dummy modes are always relabelled, so
            that the conjugate network can be combined with the original.
        inplace : bool, optional
            Whether to perform the conjugation inplace or not.

        Returns
        -------
        TensorNetwork
        """
        tn = self if inplace else self.copy()

        if phase_dual and tn.isfermionic():
            # select indices eligible for fermionic conjugation phases
            if output_inds is None:
                phase_inds = oset(tn.outer_inds())
            else:
                phase_inds = tags_to_oset(output_inds)
        else:
            phase_inds = None

        if tn.isfermionic():
            inner_dummy_labels = get_inner_dummy_labels(tn)
        else:
            inner_dummy_labels = ()

        for t in tn:
            t.conj_(
                output_inds=phase_inds,
                inner_dummy_labels=inner_dummy_labels,
            )

        if mangle_inner:
            append = None if mangle_inner is True else str(mangle_inner)

            # allow explicitly setting which indices to mangle
            if output_inds is None:
                which = None
            else:
                which = oset(tn.ind_map) - tags_to_oset(output_inds)

            tn.mangle_inner_(append=append, which=which)

        return tn

    conj_ = functools.partialmethod(conj, inplace=True)

    @property
    def H(self):
        """Conjugate all the tensors in this network (leaves all indices)."""
        return self.conj()

    def item(self):
        """Return the scalar value of this tensor network, if it is a scalar."""
        (t,) = self.tensor_map.values()
        return t.item()

    def largest_element(self):
        """Return the 'largest element', in terms of absolute magnitude, of
        this tensor network. This is defined as the product of the largest
        elements of each tensor in the network, which would be the largest
        single term occuring if the TN was summed explicitly.
        """
        return prod(t.largest_element() for t in self)

    def make_norm(
        self,
        mangle_append="*",
        layer_tags=("KET", "BRA"),
        output_inds=None,
        return_all=False,
    ):
        """Make the norm (squared) tensor network of this tensor network
        ``tn.H & tn``. This deterministally mangles the inner indices of the
        bra to avoid clashes with the ket, and also adds tags to the top and
        bottom layers. If the tensor network has hyper outer indices, you may
        need to specify the output indices. This allows 'hyper' norms.

        Parameters
        ----------
        mangle_append : {str, False or None}, optional
            How to mangle the inner indices of the bra.
        layer_tags : None, bool, int or tuple[str, str], optional
            Tags for the ket and bra layers, in that order. Use ``True`` or
            ``1`` for ``("KET", "BRA")``, or ``False``, ``0`` or ``None`` for
            no layer tags.
        output_inds : sequence of str, optional
            If given, the indices to mangle will be restricted to those not in
            this list. This is only needed for (hyper) tensor networks where
            output indices are not given simply by those that appear once.
        return_all : bool, optional
            Return the norm, the ket and the bra. These are virtual, i.e. are
            views of the same tensors.

        Returns
        -------
        tn_norm : TensorNetwork
        """
        layer_tags = parse_layer_tags(layer_tags, create=True)
        ket = self.copy()

        if layer_tags:
            ket.add_tag(layer_tags[0])

        bra = ket.conj(
            mangle_inner=mangle_append,
            output_inds=output_inds,
        )
        if layer_tags:
            bra.retag_({layer_tags[0]: layer_tags[1]})

        norm = ket.combine(
            bra,
            # both are already copies
            virtual=True,
            # mangling already avoids clashes
            check_collisions=not mangle_append,
        )

        if return_all:
            return norm, ket, bra
        return norm

    def norm(
        self,
        output_inds=None,
        squared=False,
        strip_exponent=False,
        **contract_opts,
    ):
        r"""Frobenius norm of this tensor network. Computed by exactly
        contracting the TN with its conjugate:

        .. math::

            \|T\|_F = \sqrt{\mathrm{Tr} \left(T^{\dagger} T\right)}

        where the trace is taken over all indices. Equivalent to the square
        root of the sum of squared singular values across any partition.

        Parameters
        ----------
        output_inds : sequence of str, optional
            If given, the indices of this tensor network to treat as output.
            This is only needed for (hyper) tensor networks where the output
            indices are not given simply by those that appear once.
        squared : bool, optional
            If ``True``, return the squared norm, avoiding the square root.
        strip_exponent : bool, optional
            If ``True``, return the exponent of the result, log10, as well as
            the rescaled 'mantissa'. Useful for very large or small values.
        contract_opts
            Supplied to
            :meth:`~quimb.tensor.tensor_core.TensorNetwork.contract`.

        Returns
        -------
        norm : scalar or (scalar, float)
            The norm, or if ``strip_exponent=True``, the mantissa and
            exponent separately.
        """
        tn_norm = self.make_norm(output_inds=output_inds, layer_tags=None)
        norm2 = tn_norm.contract(
            output_inds=(), strip_exponent=strip_exponent, **contract_opts
        )
        if squared:
            return norm2

        if strip_exponent:
            mantissa, exponent = norm2
            return mantissa**0.5, exponent * 0.5
        else:
            return norm2**0.5

    def make_overlap(
        self,
        other,
        layer_tags=("KET", "BRA"),
        output_inds=None,
        return_all=False,
    ):
        """Make the overlap tensor network of this tensor network with another
        tensor network `other.H & self`. This deterministally mangles the inner
        indices of the bra to avoid clashes with the ket, and also adds tags to
        the top and bottom layers. If the tensor network has hyper outer
        indices, you may need to specify the output indices. This allows
        'hyper' overlaps.

        Parameters
        ----------
        other : TensorNetwork
            The other tensor network to overlap with, it should have the same
            outer indices as this tensor network, all other indices will be
            explicitly mangled in the copy taken, allowing 'hyper' overlaps.
            This tensor network will be conjugated in the overlap.
        layer_tags : None, bool, int or tuple[str, str], optional
            Tags for the ket and bra layers, in that order. Use ``True`` or
            ``1`` for ``("KET", "BRA")``, or ``False``, ``0`` or ``None`` for
            no layer tags.
        output_inds : sequence of str, optional
            If given, the indices to mangle will be restricted to those not in
            this list. This is only needed for (hyper) tensor networks where
            output indices are not given simply by those that appear once.
        return_all : bool, optional
            Return the overlap, the ket and the bra. These are virtual, i.e.
            are views of the same tensors.

        Returns
        -------
        tn_overlap : TensorNetwork
        """
        layer_tags = parse_layer_tags(layer_tags, create=True)
        ket = self.copy()
        if layer_tags:
            ket.add_tag(layer_tags[0])

        if output_inds is None:
            output_inds = ket.outer_inds()

        bra = other.as_network().conj(
            mangle_inner=True,
            output_inds=output_inds,
        )
        if layer_tags:
            bra.add_tag(layer_tags[1])

        overlap = ket.combine(
            bra,
            # both are already copies
            virtual=True,
            # mangling already avoids clashes
            check_collisions=False,
        )

        if return_all:
            return overlap, ket, bra

        return overlap

    def overlap(self, other, output_inds=None, **contract_opts):
        r"""Overlap of this tensor network with another tensor network. Computed
        by exactly contracting the TN with the conjugate of the other TN:

        .. math::

            \langle O, T \rangle = \mathrm{Tr} \left(O^{\dagger} T\right)

        where the trace is taken over all indices. This supports 'hyper'
        tensor networks, where the output indices are not simply those that
        appear once.

        Parameters
        ----------
        other : TensorNetwork
            The other tensor network to overlap with, it should have the same
            outer indices as this tensor network, all other indices will be
            explicitly mangled in the copy taken, allowing 'hyper' overlaps.
            This tensor network will be conjugated in the overlap.
        output_inds : sequence of str, optional
            If given, the indices to mangle will be restricted to those not in
            this list. This is only needed for (hyper) tensor networks where
            output indices are not given simply by those that appear once.
        contract_opts
            Supplied to :meth:`~quimb.tensor.tensor_contract` for the
            contraction.

        Returns
        -------
        scalar
        """
        tn_overlap = self.make_overlap(
            other, output_inds=output_inds, layer_tags=None
        )
        return tn_overlap.contract(output_inds=(), **contract_opts)

    def multiply(self, x, inplace=False, spread_over=8):
        """Scalar multiplication of this tensor network with ``x``.

        Parameters
        ----------
        x : scalar
            The number to multiply this tensor network by.
        inplace : bool, optional
            Whether to perform the multiplication inplace.
        spread_over : int, optional
            How many tensors to try and spread the multiplication over, in
            order that the effect of multiplying by a very large or small
            scalar is not concentrated.
        """
        multiplied = self if inplace else self.copy()

        if spread_over == "all":
            spread_over = self.num_tensors
        else:
            spread_over = min(self.num_tensors, spread_over)

        if spread_over == 1:
            x_sign = 1.0
            x_spread = x
        else:
            if iscomplex(x):
                x_sign = 1.0
                x_abs = x
            else:
                # take care of sign of real scalars so as to keep real
                x_abs = abs(x)
                x_sign = x / x_abs

            x_spread = x_abs ** (1 / spread_over)

        tensors = iter(multiplied)
        for i in range(spread_over):
            tensor = next(tensors)

            # take into account a negative factor with single minus sign
            if i == 0:
                tensor.modify(apply=lambda data: data * (x_sign * x_spread))
            else:
                tensor.modify(apply=lambda data: data * x_spread)

        return multiplied

    multiply_ = functools.partialmethod(multiply, inplace=True)

    def multiply_each(self, x, inplace=False):
        """Scalar multiplication of each tensor in this
        tensor network with ``x``. If trying to spread a
        multiplicative factor ``fac`` uniformly over all tensors in the
        network and the number of tensors is large, then calling
        ``multiply(fac)`` can be inaccurate due to precision loss.
        If one has a routine that can precisely compute the ``x``
        to be applied to each tensor, then this function avoids
        the potential inaccuracies in ``multiply()``.

        Parameters
        ----------
        x : scalar
            The number that multiplies each tensor in the network
        inplace : bool, optional
            Whether to perform the multiplication inplace.
        """
        multiplied = self if inplace else self.copy()

        for t in multiplied.tensors:
            t.modify(apply=lambda data: data * x)

        return multiplied

    multiply_each_ = functools.partialmethod(multiply_each, inplace=True)

    def negate(self, inplace=False):
        """Negate this tensor network."""
        negated = self if inplace else self.copy()
        t = next(iter(negated))
        t.negate_()
        return negated

    negate_ = functools.partialmethod(negate, inplace=True)

    def __mul__(self, other):
        """Scalar multiplication."""
        return self.multiply(other)

    def __rmul__(self, other):
        """Right side scalar multiplication."""
        return self.multiply(other)

    def __imul__(self, other):
        """Inplace scalar multiplication."""
        return self.multiply_(other)

    def __truediv__(self, other):
        """Scalar division."""
        return self.multiply(other**-1)

    def __itruediv__(self, other):
        """Inplace scalar division."""
        return self.multiply_(other**-1)

    def __neg__(self):
        """Negate this tensor network."""
        return self.negate()

    def __iter__(self):
        return iter(self.tensor_map.values())

    @property
    def tensors(self):
        """Get the tuple of tensors in this tensor network."""
        return tuple(self.tensor_map.values())

    @property
    def arrays(self):
        """Get the tuple of raw arrays containing all the tensor network data."""
        return tuple(t.data for t in self)

    def get_symbol_map(self):
        """Get the mapping of the current indices to ``einsum`` style single
        unicode characters. The symbols are generated in the order they appear
        on the tensors.

        See Also
        --------
        get_equation, get_inputs_output_size_dict
        """
        return inds_to_symbols(t.inds for t in self)

    def get_equation(self, output_inds=None):
        """Get the 'equation' describing this tensor network, in ``einsum``
        style with a single unicode letter per index. The symbols are generated
        in the order they appear on the tensors.

        Parameters
        ----------
        output_inds : None or sequence of str, optional
            Manually specify which are the output indices.

        Returns
        -------
        eq : str

        Examples
        --------

            >>> tn = qtn.TN_rand_reg(10, 3, 2)
            >>> tn.get_equation()
            'abc,dec,fgb,hia,jke,lfk,mnj,ing,omd,ohl->'

        See Also
        --------
        get_symbol_map, get_inputs_output_size_dict
        """
        if output_inds is None:
            output_inds = self.outer_inds()
        inputs_inds = tuple(t.inds for t in self)
        return inds_to_eq(inputs_inds, output_inds)

    def get_inputs_output_size_dict(self, output_inds=None):
        """Get a tuple of ``inputs``, ``output`` and ``size_dict`` suitable for
        e.g. passing to path optimizers. The symbols are generated in the order
        they appear on the tensors.

        Parameters
        ----------
        output_inds : None or sequence of str, optional
            Manually specify which are the output indices.

        Returns
        -------
        inputs : tuple[str]
        output : str
        size_dict : dict[str, ix]

        See Also
        --------
        get_symbol_map, get_equation
        """
        eq = self.get_equation(output_inds=output_inds)
        lhs, output = eq.split("->")
        inputs = lhs.split(",")
        size_dict = {}
        for term, t in zip(inputs, self):
            for k, d in zip(term, t.shape):
                size_dict[k] = int(d)
        return inputs, output, size_dict

    def geometry_hash(self, output_inds=None, strict_index_order=False):
        """A hash of this tensor network's shapes & geometry. A useful check
        for determinism. Moreover, if this matches for two tensor networks then
        they can be contracted using the same tree for the same cost. Order of
        tensors matters for this - two isomorphic tensor networks with shuffled
        tensor order will not have the same hash value. Permuting the indices
        of individual of tensors or the output does not matter unless you set
        ``strict_index_order=True``.

        Parameters
        ----------
        output_inds : None or sequence of str, optional
            Manually specify which indices are output indices and their order,
            otherwise assumed to be all indices that appear once.
        strict_index_order : bool, optional
            If ``False``, then the permutation of the indices of each tensor
            and the output does not matter.

        Returns
        -------
        str

        Examples
        --------

        If we transpose some indices, then only the strict hash changes:

            >>> tn = qtn.TN_rand_reg(100, 3, 2, seed=0)
            >>> tn.geometry_hash()
            '18c702b2d026dccb1a69d640b79d22f3e706b6ad'

            >>> tn.geometry_hash(strict_index_order=True)
            'c109fdb43c5c788c0aef7b8df7bb83853cf67ca1'

            >>> t = tn['I0']
            >>> t.transpose_(t.inds[2], t.inds[1], t.inds[0])
            >>> tn.geometry_hash()
            '18c702b2d026dccb1a69d640b79d22f3e706b6ad'

            >>> tn.geometry_hash(strict_index_order=True)
            '52c32c1d4f349373f02d512f536b1651dfe25893'


        """
        import hashlib
        import pickle

        inputs, output, size_dict = self.get_inputs_output_size_dict(
            output_inds=output_inds,
        )

        if strict_index_order:
            return hashlib.sha1(
                pickle.dumps(
                    (
                        tuple(map(tuple, inputs)),
                        tuple(output),
                        sortedtuple(size_dict.items()),
                    )
                )
            ).hexdigest()

        edges = collections.defaultdict(list)
        for ix in output:
            edges[ix].append(-1)
        for i, term in enumerate(inputs):
            for ix in term:
                edges[ix].append(i)

        # then sort edges by each's incidence nodes
        canonical_edges = sortedtuple(map(sortedtuple, edges.values()))

        return hashlib.sha1(
            pickle.dumps((canonical_edges, sortedtuple(size_dict.items())))
        ).hexdigest()

    def tensors_sorted(self):
        """Return a tuple of tensors sorted by their respective tags, such that
        the tensors of two networks with the same tag structure can be
        iterated over pairwise.
        """
        ts_and_sorted_tags = [(t, sorted(t.tags)) for t in self]
        ts_and_sorted_tags.sort(key=lambda x: x[1])
        return tuple(x[0] for x in ts_and_sorted_tags)

    def apply_to_arrays(self, fn):
        """Modify every tensor's array inplace by applying ``fn`` to it. This
        is meant for changing how the raw arrays are backed (e.g. converting
        between dtypes or libraries) but not their 'numerical meaning'.
        """
        for t in self:
            t.apply_to_arrays(fn)

    def to(
        self,
        like=None,
        *,
        backend=None,
        dtype=None,
        device=None,
        inplace=False,
    ) -> "TensorNetwork":
        """Convert the backend arrays of this tensor network to a target
        backend, dtype and/or device. All three can be specified together in a
        single string such as ``"torch-float32-cuda:0"``, in any order, or
        explicitly via the keyword arguments, which take precedence.
        Unspecified properties are left unchanged, and non-array leaves are
        passed through untouched. Note that, matching ``torch.nn.Module.to``
        semantics, only floating point and complex arrays are cast when a
        ``dtype`` is given, so that e.g. integer index arrays are preserved.

        Parameters
        ----------
        like : str or array, optional
            The conversion target. If a string, a dash separated specifier like
            ``"backend-dtype-device"``, with each part optional. If an array,
            the backend, dtype and device to target are inferred from it.
        backend : str, optional
            Explicit target backend, taking precedence over ``like``.
        dtype : str or dtype, optional
            Explicit target dtype, taking precedence over ``like``. Only
            applied to floating point and complex arrays.
        device : str or device-like, optional
            Explicit target device, taking precedence over ``like``.
        inplace : bool, optional
            Whether to modify the arrays inplace on this Tensor or not.

        Returns
        -------
        TensorNetwork
        """
        from autoray import to

        tn = self if inplace else self.copy()
        params = tn.get_params()
        params = to(params, like, backend=backend, device=device, dtype=dtype)
        tn.set_params(params)
        return tn

    to_ = functools.partialmethod(to, inplace=True)

    # ----------------- selecting and splitting the network ----------------- #

    def _get_tids_from(self, xmap, xs, which):
        inverse = which[0] == "!"
        if inverse:
            which = which[1:]

        combine = {
            "all": oset_intersection,
            "any": oset_union,
        }[which]

        tid_sets = tuple(xmap[x] for x in xs)
        if not tid_sets:
            tids = oset()
        else:
            tids = combine(tid_sets)

        if inverse:
            return oset(self.tensor_map) - tids

        return tids

    def _get_tids_from_tags(self, tags, which="all"):
        """Return the set of tensor ids that match ``tags``.

        Parameters
        ----------
        tags : seq or str, str, None, ..., int, slice
            Tag specifier(s).
        which : {'all', 'any', '!all', '!any'}
            How to select based on the tags, if:

            - 'all': get ids of tensors matching all tags
            - 'any': get ids of tensors matching any tags
            - '!all': get ids of tensors *not* matching all tags
            - '!any': get ids of tensors *not* matching any tags

        Returns
        -------
        set[str]
        """
        if type(tags) is str and (which == "all" or which == "any"):
            tids = self.tag_map.get(tags)
            if tids is not None:
                return tids.copy()
            return oset()
        if tags in (None, ..., all):
            return tuple(self.tensor_map)
        else:
            tags = tags_to_oset(tags)

        return self._get_tids_from(self.tag_map, tags, which)

    def _get_tids_from_inds(self, inds, which="all"):
        """Like ``_get_tids_from_tags`` but specify inds instead."""
        if type(inds) is str and (which == "all" or which == "any"):
            tids = self.ind_map.get(inds)
            if tids is not None:
                return tids.copy()
            return oset()
        inds = tags_to_oset(inds)
        return self._get_tids_from(self.ind_map, inds, which)

    def _tids_get(self, *tids):
        """Convenience function that generates unique tensors from tids."""
        seen = set()
        sadd = seen.add
        tmap = self.tensor_map
        for tid in tids:
            if tid not in seen:
                yield tmap[tid]
                sadd(tid)

    def _inds_get(self, *inds):
        """Convenience function that generates unique tensors from inds."""
        seen = set()
        sadd = seen.add
        tmap = self.tensor_map
        imap = self.ind_map
        for ind in inds:
            for tid in imap.get(ind, ()):
                if tid not in seen:
                    yield tmap[tid]
                    sadd(tid)

    def _tags_get(self, *tags):
        """Convenience function that generates unique tensors from tags."""
        seen = set()
        sadd = seen.add
        tmap = self.tensor_map
        gmap = self.tag_map
        for tag in tags:
            for tid in gmap.get(tag, ()):
                if tid not in seen:
                    yield tmap[tid]
                    sadd(tid)

    def select_tensors(self, tags, which="all"):
        """Return the sequence of tensors that match ``tags``. If
        ``which='all'``, each tensor must contain every tag. If
        ``which='any'``, each tensor can contain any of the tags.

        Parameters
        ----------
        tags : str or sequence of str
            The tag or tag sequence.
        which : {'all', 'any'}
            Whether to require matching all or any of the tags.

        Returns
        -------
        tagged_tensors : tuple of Tensor
            The tagged tensors.

        See Also
        --------
        select, select_neighbors, partition, partition_tensors
        """
        tids = self._get_tids_from_tags(tags, which=which)
        return tuple(self.tensor_map[n] for n in tids)

    def _select_tids(self, tids, virtual=True, with_exponent=False):
        """Get a copy or a virtual copy (doesn't copy the tensors) of this
        ``TensorNetwork``, only with the tensors corresponding to ``tids``.
        """
        tn = self.new(like=self)
        for tid in tids:
            tn.add_tensor(self.tensor_map[tid], tid=tid, virtual=virtual)
        if with_exponent:
            tn.exponent = self.exponent
        return tn

    def _select_without_tids(self, tids, virtual=True):
        """Get a copy or a virtual copy (doesn't copy the tensors) of this
        ``TensorNetwork``, without the tensors corresponding to ``tids``.
        """
        tn = self.copy(virtual=virtual)
        for tid in tids:
            tn.pop_tensor(tid)
        return tn

    def select(self, tags, which="all", virtual=True, with_exponent=False):
        """Get a TensorNetwork comprising tensors that match all or any of
        ``tags``, inherit the network properties/structure from ``self``.
        This returns a view of the tensors not a copy.

        Parameters
        ----------
        tags : str or sequence of str
            The tag or tag sequence.
        which : {'all', 'any'}
            Whether to require matching all or any of the tags.
        virtual : bool, optional
            Whether the returned tensor network views the same tensors (the
            default) or takes copies (``virtual=False``) from ``self``.
        with_exponent : bool, optional
            Whether to propagate the current exponent to the selected sub
            tensor network.

        Returns
        -------
        tagged_tn : TensorNetwork
            A tensor network containing the tagged tensors.

        See Also
        --------
        select_tensors, select_neighbors, partition, partition_tensors
        """
        tagged_tids = self._get_tids_from_tags(tags, which=which)
        return self._select_tids(
            tagged_tids, virtual=virtual, with_exponent=with_exponent
        )

    select_any = functools.partialmethod(select, which="any")
    select_all = functools.partialmethod(select, which="all")

    def select_neighbors(self, tags, which="any"):
        """Select any neighbouring tensors to those specified by ``tags``.self

        Parameters
        ----------
        tags : sequence of str, int
            Tags specifying tensors.
        which : {'any', 'all'}, optional
            How to select tensors based on ``tags``.

        Returns
        -------
        tuple[Tensor]
            The neighbouring tensors.

        See Also
        --------
        select_tensors, partition_tensors
        """

        # find all the inds in the tagged portion
        tagged_tids = self._get_tids_from_tags(tags, which)
        tagged_ts = (self.tensor_map[tid] for tid in tagged_tids)
        inds = oset_union(t.inds for t in tagged_ts)

        # find all tensors with those inds, and remove the initial tensors
        inds_tids = oset_union(self.ind_map[i] for i in inds)
        neighbour_tids = inds_tids - tagged_tids

        return tuple(self.tensor_map[tid] for tid in neighbour_tids)

    def _select_local_tids(
        self,
        tids,
        max_distance=1,
        mode="graphdistance",
        fillin=False,
        grow_from="all",
        reduce_outer=None,
        virtual=True,
        include=None,
        exclude=None,
    ):
        """Select a local region of tensors, based on graph distance or union
        of loops, from an initial set of tensor ids.

        Parameters
        ----------
        tids : sequence of str
            The initial tensor ids.
        max_distance : int, optional
            The maximum distance to the initial tagged region, or if using
            'loopunion' mode, the maximum size of any loop.
        mode : {'graphdistance', 'loopunion'}, optional
            How to select the local tensors, either by graph distance or by
            selecting the union of all loopy regions containing ``tids``.
        fillin : bool or int, optional
            Whether to fill in the local patch with additional tensors, or not.
            `fillin` tensors are those connected by two or more bonds to the
            original local patch, the process is repeated int(fillin) times.
        grow_from : {"all", "any"}, optional
            If mode is 'loopunion', whether each loop should contain *all* of
            the initial tids, or just *any* of them (generating a larger
            region).
        reduce_outer : {'sum', 'svd', 'svd-sum', 'reflect'}, optional
            Whether and how to reduce any outer indices of the selected region.
        virtual : bool, optional
            Whether the returned tensor network should be a view of the tensors
            or a copy.
        include : None or sequence of int, optional
            If given, only include tensor from this set of tids.
        exclude : None or sequence of int, optional
            If given, always exclude tensors from this set of tids.

        Returns
        -------
        TensorNetwork
        """
        if mode == "graphdistance":
            # get all tids up to max_distance graph distance away
            local_tids = self.get_local_patch(
                tids,
                max_distance=max_distance,
                include=include,
                exclude=exclude,
            )
        elif mode == "loopunion":
            if include is not None or exclude is not None:
                raise ValueError(
                    "`include` and `exclude` not "
                    "supported for `loopunion` mode yet."
                )
            local_tids = self.get_loop_union(
                tids,
                max_size=max_distance,
                grow_from=grow_from,
            )
        else:
            raise ValueError("`mode` must be `graphdistance` or `loopunion`.")

        for _ in range(int(fillin)):
            # find any tids that are connected to the local region by two or
            # more bonds and include them, repeat process `fillin` times

            if not isinstance(local_tids, oset):
                local_tids = oset(local_tids)

            connectivity = frequencies(
                tid_n
                for tid in local_tids
                for tid_n in self._get_neighbor_tids(tid)
                if tid_n not in local_tids
            )
            for tid_n, cnt in connectivity.items():
                if cnt >= 2:
                    local_tids.add(tid_n)

        tn_sl = self._select_tids(local_tids, virtual=virtual)

        # optionally remove/reduce outer indices that appear outside `tag`
        if reduce_outer == "sum":
            for ix in tn_sl.outer_inds():
                (tid_edge,) = tn_sl.ind_map[ix]
                if tid_edge in tids:
                    continue
                tn_sl.tensor_map[tid_edge].sum_reduce_(ix)

        elif reduce_outer == "svd":
            for ix in tn_sl.outer_inds():
                # get the tids that stretch across the border
                tid_out, tid_in = sorted(
                    self.ind_map[ix], key=tn_sl.tensor_map.__contains__
                )

                # rank-1 decompose the outer tensor
                _, r = self.tensor_map[tid_out].split(
                    left_inds=None,
                    right_inds=[ix],
                    max_bond=1,
                    get="arrays",
                    absorb="left",
                )

                # absorb the factor into the inner tensor to remove that ind
                tn_sl.tensor_map[tid_in].gate_(r, ix).squeeze_(include=[ix])

        elif reduce_outer == "svd-sum":
            for ix in tn_sl.outer_inds():
                # get the tids that stretch across the border
                tid_out, tid_in = sorted(
                    self.ind_map[ix], key=tn_sl.tensor_map.__contains__
                )

                # full-rank decompose the outer tensor
                _, r = self.tensor_map[tid_out].split(
                    left_inds=None,
                    right_inds=[ix],
                    max_bond=None,
                    get="arrays",
                    absorb="left",
                )

                # absorb the factor into the inner tensor then sum over it
                tn_sl.tensor_map[tid_in].gate_(r, ix).sum_reduce_(ix)

        elif reduce_outer == "reflect":
            tn_sl |= tn_sl.H

        return tn_sl

    def select_local(
        self,
        tags,
        which="all",
        max_distance=1,
        mode="graphdistance",
        fillin=False,
        grow_from="all",
        reduce_outer=None,
        virtual=True,
        include=None,
        exclude=None,
    ):
        r"""Select a local region of tensors, based on graph distance
        ``max_distance`` to any tagged tensors.

        Parameters
        ----------
        tags : str or sequence of str
            The tag or tag sequence defining the initial region.
        which : {'all', 'any', '!all', '!any'}, optional
            Whether to require matching all or any of the tags.
        max_distance : int, optional
            The maximum distance to the initial tagged region, or if using
            'loopunion' mode, the maximum size of any loop.
        mode : {'graphdistance', 'loopunion'}, optional
            How to select the local tensors, either by graph distance or by
            selecting the union of all loopy regions containing ``where``, of
            size up to ``max_distance``, ensuring no dangling tensors.
        fillin : bool or int, optional
            Once the local region has been selected based on graph distance,
            whether and how many times to 'fill-in' corners by adding tensors
            connected multiple times. For example, if ``R`` is an initially
            tagged tensor and ``x`` are locally selected tensors::

                  fillin=0       fillin=1       fillin=2

                 | | | | |      | | | | |      | | | | |
                -o-o-X-o-o-    -o-X-X-X-o-    -X-X-X-X-X-
                 | | | | |      | | | | |      | | | | |
                -o-X-X-X-o-    -X-X-X-X-X-    -X-X-X-X-X-
                 | | | | |      | | | | |      | | | | |
                -X-X-R-X-X-    -X-X-R-X-X-    -X-X-R-X-X-

        grow_from : {"all", "any"}, optional
            If mode is 'loopunion', whether each loop should contain *all* of
            the initial tagged tensors, or just *any* of them (generating a
            larger region).
        reduce_outer : {'sum', 'svd', 'svd-sum', 'reflect'}, optional
            Whether and how to reduce any outer indices of the selected region.
        virtual : bool, optional
            Whether the returned tensor network should be a view of the tensors
            or a copy (``virtual=False``).
        include : sequence of int, optional
            Only include tensor with these ``tids``.
        exclude : sequence of int, optional
            Only include tensor without these ``tids``.

        Returns
        -------
        TensorNetwork
        """
        check_opt(
            "reduce_outer",
            reduce_outer,
            (None, "sum", "svd", "svd-sum", "reflect"),
        )

        return self._select_local_tids(
            tids=self._get_tids_from_tags(tags, which),
            max_distance=max_distance,
            mode=mode,
            fillin=fillin,
            grow_from=grow_from,
            reduce_outer=reduce_outer,
            virtual=virtual,
            include=include,
            exclude=exclude,
        )

    def select_path(self, loop, gauges=None):
        """Select a sub tensor network corresponding to a single (possibly
        closed AKA loop like) path. Indices that are not part of the loop
        but do connect tids within it are cut, making this different to other
        select methods.

        Parameters
        ----------
        loop : NetworkPath or sequence of str or int
            A collection of tids and inds to select.
        gauges : dict[str, array_like], optional
            A dictionary of gauge tensors to insert at dangling (including cut)
            indices.

        Returns
        -------
        TensorNetwork
        """

        # get the tensor ids of the loop
        tids = []
        inds = set()
        for x in loop:
            if isinstance(x, str):
                inds.add(x)
            else:
                # int
                tids.append(x)

        # take copies as we will be cutting bonds and renaming inds
        tnl = self._select_tids(tids, virtual=False)
        if gauges is not None:
            gauges = gauges.copy()

        # cut any inner non-loop indices
        for ix in tnl.inner_inds():
            if ix not in inds:
                lix = rand_uuid()
                rix = rand_uuid()
                tnl.cut_bond(ix, lix, rix)

                if gauges is not None:
                    # duplicate gauge to new cut inds
                    gauges[lix] = gauges[rix] = gauges.pop(ix)

        if gauges is not None:
            # gauge the loop tn
            tnl.gauge_simple_insert(gauges)

        return tnl

    def __getitem__(self, tags):
        """Get the tensor(s) associated with ``tags``.

        Parameters
        ----------
        tags : str or sequence of str
            The tags used to select the tensor(s).

        Returns
        -------
        Tensor or sequence of Tensors
        """
        if type(tags) is str:
            tids = self.tag_map.get(tags)
            if not tids:
                raise KeyError(f"Couldn't find any tensors matching {tags}.")
            tmap = self.tensor_map
            if len(tids) == 1:
                return tmap[next(iter(tids))]
            return tuple(tmap[n] for n in tids)

        if isinstance(tags, slice):
            return self.select_any(self.maybe_convert_coo(tags))

        tensors = self.select_tensors(tags, which="all")

        if len(tensors) == 0:
            raise KeyError(f"Couldn't find any tensors matching {tags}.")

        if len(tensors) == 1:
            return tensors[0]

        return tensors

    def __setitem__(self, tags, tensor):
        """Set the single tensor uniquely associated with ``tags``."""
        tids = self._get_tids_from_tags(tags, which="all")
        if len(tids) != 1:
            raise KeyError(
                "'TensorNetwork.__setitem__' is meant for a single existing "
                f"tensor only - found {len(tids)} with tag(s) '{tags}'."
            )

        if not isinstance(tensor, Tensor):
            raise TypeError("Can only set value with a new 'Tensor'.")

        (tid,) = tids
        self.pop_tensor(tid)
        self.add_tensor(tensor, tid=tid, virtual=True)

    def __delitem__(self, tags):
        """Delete any tensors which have all of ``tags``."""
        tids = self._get_tids_from_tags(tags, which="all")
        for tid in tuple(tids):
            self.pop_tensor(tid)

    def partition_tensors(self, tags, inplace=False, which="any"):
        """Split this TN into a list of tensors containing any or all of
        ``tags`` and a ``TensorNetwork`` of the the rest.

        Parameters
        ----------
        tags : sequence of str
            The list of tags to filter the tensors by. Use ``...``
            (``Ellipsis``) to filter all.
        inplace : bool, optional
            If true, remove tagged tensors from self, else create a new network
            with the tensors removed.
        which : {'all', 'any'}
            Whether to require matching all or any of the tags.

        Returns
        -------
        (u_tn, t_ts) : (TensorNetwork, tuple of Tensors)
            The untagged tensor network, and the sequence of tagged Tensors.

        See Also
        --------
        partition, select, select_tensors
        """
        tagged_tids = self._get_tids_from_tags(tags, which=which)

        # Copy untagged to new network, and pop tagged tensors from this
        untagged_tn = self if inplace else self.copy()
        tagged_ts = tuple(map(untagged_tn.pop_tensor, sorted(tagged_tids)))

        return untagged_tn, tagged_ts

    def partition(self, tags, which="any", inplace=False):
        """Split this TN into two, based on which tensors have any or all of
        ``tags``. Unlike ``partition_tensors``, both results are TNs which
        inherit the structure of the initial TN.

        Parameters
        ----------
        tags : sequence of str
            The tags to split the network with.
        which : {'any', 'all'}
            Whether to split based on matching any or all of the tags.
        inplace : bool
            If True, actually remove the tagged tensors from self.

        Returns
        -------
        untagged_tn, tagged_tn : (TensorNetwork, TensorNetwork)
            The untagged and tagged tensor networs.

        See Also
        --------
        partition_tensors, select, select_tensors
        """
        tagged_tids = self._get_tids_from_tags(tags, which=which)

        kws = {"check_collisions": False}

        if inplace:
            t1 = self
            t2s = [t1.pop_tensor(tid) for tid in tagged_tids]
            t2 = TensorNetwork(t2s, **kws)
            t2.view_like_(self)

        else:  # rebuild both -> quicker
            t1s, t2s = [], []
            for tid, tensor in self.tensor_map.items():
                (t2s if tid in tagged_tids else t1s).append(tensor)

            t1, t2 = TensorNetwork(t1s, **kws), TensorNetwork(t2s, **kws)
            t1.view_like_(self)
            t2.view_like_(self)

        return t1, t2

    def _split_tensor_tid(self, tid, left_inds, **split_opts):
        t = self.pop_tensor(tid)
        ts = t.split(left_inds=left_inds, get="tensors", **split_opts)
        for t in ts:
            self.add_tensor(t, virtual=True)
        return self

    def split_tensor(
        self,
        tags,
        left_inds,
        **split_opts,
    ):
        """Split the single tensor uniquely identified by ``tags``, adding the
        resulting tensors from the decomposition back into the network. Inplace
        operation.

        Parameters
        ----------
        tags : str or sequence of str
            The tags uniquely identifying the tensor to split. There should be
            a single tensor that has all of these tags.
        left_inds : ind or sequence of inds
            The indices to group together on the left hand side of the
            decomposition.
        **split_opts : dict
            Additional options for the split operation. See
            :func:`~quimb.tensor.tensor_core.tensor_split` for options.
        """
        (tid,) = self._get_tids_from_tags(tags, which="all")
        self._split_tensor_tid(tid, left_inds, **split_opts)

    def replace_with_identity(self, where, which="any", inplace=False):
        r"""Replace all tensors marked by ``where`` with an
        identity. E.g. if ``X`` denote ``where`` tensors::


            ---1  X--X--2---         ---1---2---
               |  |  |  |      ==>          |
               X--X--X  |                   |

        Parameters
        ----------
        where : tag or seq of tags
            Tags specifying the tensors to replace.
        which : {'any', 'all'}
            Whether to replace tensors matching any or all the tags ``where``.
        inplace : bool
            Perform operation in place.

        Returns
        -------
        TensorNetwork
            The TN, with section replaced with identity.

        See Also
        --------
        replace_with_svd
        """
        tn = self if inplace else self.copy()

        if not where:
            return tn

        (dl, il), (dr, ir) = TensorNetwork(
            self.select_tensors(where, which=which)
        ).outer_dims_inds()

        if dl != dr:
            raise ValueError(
                "Can only replace_with_identity when the remaining indices "
                f"have matching dimensions, but {dl} != {dr}."
            )

        tn.delete(where, which=which)

        tn.reindex_({il: ir})
        return tn

    def replace_with_svd(
        self,
        where,
        left_inds,
        eps,
        *,
        which="any",
        right_inds=None,
        method="isvd",
        max_bond=None,
        absorb="both",
        cutoff_mode="rel",
        renorm=None,
        ltags=None,
        rtags=None,
        keep_tags=True,
        start=None,
        stop=None,
        inplace=False,
    ):
        r"""Replace all tensors marked by ``where`` with an iteratively
        constructed SVD. E.g. if ``X`` denote ``where`` tensors::

                                    :__       ___:
            ---X  X--X  X---        :  \     /   :
               |  |  |  |      ==>  :   U~s~VH---:
            ---X--X--X--X---        :__/     \   :
                  |     +---        :         \__:
                  X              left_inds       :
                                             right_inds

        Parameters
        ----------
        where : tag or seq of tags
            Tags specifying the tensors to replace.
        left_inds : ind or sequence of inds
            The indices defining the left hand side of the SVD.
        eps : float
            The tolerance to perform the SVD with, affects the number of
            singular values kept. See
            :func:`quimb.linalg.rand_linalg.estimate_rank`.
        which : {'any', 'all', '!any', '!all'}, optional
            Whether to replace tensors matching any or all the tags ``where``,
            prefix with '!' to invert the selection.
        right_inds : ind or sequence of inds, optional
            The indices defining the right hand side of the SVD, these can be
            automatically worked out, but for hermitian decompositions the
            order is important and thus can be given here explicitly.
        method : str, optional
            How to perform the decomposition, if not an iterative method
            the subnetwork dense tensor will be formed first, see
            :func:`~quimb.tensor.tensor_core.tensor_split` for options.
        max_bond : int, optional
            The maximum bond to keep, defaults to no maximum (-1).
        ltags : sequence of str, optional
            Tags to add to the left tensor.
        rtags : sequence of str, optional
            Tags to add to the right tensor.
        keep_tags : bool, optional
            Whether to propagate tags found in the subnetwork to both new
            tensors or drop them, defaults to ``True``.
        start : int, optional
            If given, assume can use ``TNLinearOperator1D``.
        stop :  int, optional
            If given, assume can use ``TNLinearOperator1D``.
        inplace : bool, optional
            Perform operation in place.

        Returns
        -------
        TensorNetwork

        See Also
        --------
        replace_with_identity
        """
        leave, svd_section = self.partition(
            where, which=which, inplace=inplace
        )

        tags = svd_section.tags if keep_tags else oset()
        ltags = tags_to_oset(ltags)
        rtags = tags_to_oset(rtags)

        if right_inds is None:
            # compute
            right_inds = tuple(
                i for i in svd_section.outer_inds() if i not in left_inds
            )

        if (start is None) and (stop is None):
            A = svd_section.aslinearoperator(
                left_inds=left_inds, right_inds=right_inds
            )
        else:
            from .tn1d.core import TNLinearOperator1D

            # check if need to invert start stop as well
            if "!" in which:
                start, stop = stop, start + self.L
                left_inds, right_inds = right_inds, left_inds
                ltags, rtags = rtags, ltags

            A = TNLinearOperator1D(
                svd_section,
                start=start,
                stop=stop,
                left_inds=left_inds,
                right_inds=right_inds,
            )

        ltags = tags | ltags
        rtags = tags | rtags

        TL, TR = tensor_split(
            A,
            left_inds=left_inds,
            right_inds=right_inds,
            method=method,
            cutoff=eps,
            absorb=absorb,
            max_bond=max_bond,
            cutoff_mode=cutoff_mode,
            renorm=renorm,
            ltags=ltags,
            rtags=rtags,
        )

        leave |= TL
        leave |= TR

        return leave

    replace_with_svd_ = functools.partialmethod(replace_with_svd, inplace=True)

    def replace_section_with_svd(
        self, start, stop, eps, **replace_with_svd_opts
    ):
        """Take a 1D tensor network, and replace a section with a SVD.
        See :meth:`~quimb.tensor.tensor_core.TensorNetwork.replace_with_svd`.

        Parameters
        ----------
        start : int
            Section start index.
        stop : int
            Section stop index, not included itself.
        eps : float
            Precision of SVD.
        replace_with_svd_opts
            Supplied to
            :meth:`~quimb.tensor.tensor_core.TensorNetwork.replace_with_svd`.

        Returns
        -------
        TensorNetwork
        """
        return self.replace_with_svd(
            where=slice(start, stop),
            start=start,
            stop=stop,
            left_inds=bonds(self[start - 1], self[start]),
            eps=eps,
            **replace_with_svd_opts,
        )

    def convert_to_zero(self):
        """Inplace conversion of this network to an all zero tensor network."""
        outer_inds = self.outer_inds()

        for T in self:
            new_shape = tuple(
                d if i in outer_inds else 1 for d, i in zip(T.shape, T.inds)
            )
            T.modify(data=do("zeros", new_shape, dtype=T.dtype, like=T.data))

    def _contract_between_tids(
        self,
        tid1,
        tid2,
        equalize_norms=False,
        gauges=None,
        output_inds=None,
        **contract_opts,
    ):
        # allow no-op for same tensor specified twice ('already contracted')
        if tid1 == tid2:
            return

        local_output_inds = self.compute_contracted_inds(
            tid1, tid2, output_inds=output_inds
        )
        t1 = self.pop_tensor(tid1)
        t2 = self.pop_tensor(tid2)

        if gauges is not None:
            for ix in bonds(t1, t2):
                # about to contract so don't need to balance gauge on both
                g = gauges.pop(ix, None)
                if g is not None:
                    t1.multiply_index_diagonal_(ix, g)

        t12 = tensor_contract(
            t1,
            t2,
            output_inds=local_output_inds,
            preserve_tensor=True,
            **contract_opts,
        )
        self.add_tensor(t12, tid=tid2, virtual=True)

        # maybe control norm blow-up by stripping the new tensor exponent
        if equalize_norms:
            self.strip_exponent(tid2, equalize_norms)

    def contract_between(self, tags1, tags2, **contract_opts):
        """Contract the two tensors specified by ``tags1`` and ``tags2``
        respectively. This is an inplace operation. No-op if the tensor
        specified by ``tags1`` and ``tags2`` is the same tensor.

        Parameters
        ----------
        tags1 :
            Tags uniquely identifying the first tensor.
        tags2 : str or sequence of str
            Tags uniquely identifying the second tensor.
        contract_opts
            Supplied to :func:`~quimb.tensor.tensor_core.tensor_contract`.
        """
        (tid1,) = self._get_tids_from_tags(tags1, which="all")
        (tid2,) = self._get_tids_from_tags(tags2, which="all")
        self._contract_between_tids(tid1, tid2, **contract_opts)

    def contract_ind(self, ind, output_inds=None, **contract_opts):
        """Contract tensors connected by ``ind``. This is an inplace operation.

        Parameters
        ----------
        ind : str
            The index to contract over. All tensors connected by this index
            will be contracted into a single tensor. Note that if `ind` is in
            `output_inds` then it will still be retained on this tensor.
        output_inds : str or sequence of str, optional
            The output indices for the local contraction. If not given, they
            will be calculated from the default outer indices of the full
            tensor network.
        contract_opts
            Supplied to :func:`~quimb.tensor.tensor_core.tensor_contract`.
        """
        tids = tuple(self._get_tids_from_inds(ind))
        output_inds = self.compute_contracted_inds(
            *tids, output_inds=output_inds
        )
        tnew = tensor_contract(
            *map(self.pop_tensor, tids),
            output_inds=output_inds,
            preserve_tensor=True,
            **contract_opts,
        )
        self.add_tensor(tnew, tid=tids[0], virtual=True)

    def gate_inds_with_tn(
        self,
        inds,
        gate,
        gate_inds_inner,
        gate_inds_outer,
        inplace=False,
    ):
        r"""Gate some indices of this tensor network with another tensor
        network. That is, rewire and then combine them such that the new tensor
        network has the same outer indices as before, but now includes gate::

            gate_inds_outer
             :
             :         gate_inds_inner
             :         :
             :         :   inds               inds
             :  ┌────┐ :   : ┌────┬───       :  ┌────┐  ┌────┬───
             ───┤    ├──  a──┤    │          a──┤    ├──┤    │
                │    │       │    ├───          │    │  │    ├───
             ───┤gate├──  b──┤self│     -->  b──┤    ├──┤    │
                │    │       │    ├───          │    │  │    ├───
             ───┤    ├──  c──┤    │          c──┤    ├──┤    │
                └────┘       └────┴───          └────┘  └────┴───

        Where there can be arbitrary structure of tensors within both ``self``
        and ``gate``.

        The case where some of target ``inds`` are not present is handled as
        so (here 'c' is missing so 'x' and 'y' are kept)::

            gate_inds_outer
             :
             :         gate_inds_inner
             :         :
             :         :   inds               inds
             :  ┌────┐ :   : ┌────┬───        :  ┌────┐  ┌────┬───
             ───┤    ├──  a──┤    │          a───┤    ├──┤    │
                │    │       │    ├───           │    │  │    ├───
             ───┤gate├──  b──┤self│     -->  b───┤    ├──┤    │
                │    │       │    ├───           │    │  │    ├───
            x───┤    ├──y    └────┘          x───┤    │  └────┘
                └────┘                           └────┴───y

        Which enables convinient construction of various tensor networks, for
        example propagators, from scratch.

        Parameters
        ----------
        inds : str or sequence of str
            The current indices to gate. If an index is not present on the
            target tensor network, it is ignored and instead the resulting
            tensor network will have both the corresponding inner and outer
            index of the gate tensor network.
        gate : Tensor or TensorNetwork
            The tensor network to gate with.
        gate_inds_inner : sequence of str
            The indices of ``gate`` to join to the old ``inds``, must be the
            same length as ``inds``.
        gate_inds_outer : sequence of str
            The indices of ``gate`` to make the new outer ``inds``, must be the
            same length as ``inds``.

        Returns
        -------
        tn_gated : TensorNetwork

        See Also
        --------
        TensorNetwork.gate_inds
        """
        if isinstance(inds, str):
            inds = (inds,)
        if isinstance(gate_inds_inner, str):
            gate_inds_inner = (gate_inds_inner,)
        if isinstance(gate_inds_outer, str):
            gate_inds_outer = (gate_inds_outer,)

        if (len(inds) != len(gate_inds_inner)) or (
            len(inds) != len(gate_inds_outer)
        ):
            raise ValueError(
                "``inds``, ``gate_inds_inner``, and "
                "``gate_inds_outer`` must be the same length."
            )

        # the new tensor network
        tn_target = self if inplace else self.copy()

        tixmap = {}
        gixmap = {}
        for tix, iix, oix in zip(inds, gate_inds_inner, gate_inds_outer):
            if tix in tn_target.ind_map:
                tixmap[tix] = gixmap[iix] = rand_uuid()
                gixmap[oix] = tix
            # we allow the case where the index is not present in the TN, as
            # this enables building a TN operator from scratch with gates

        # rewire and combine
        tn_target.reindex_(tixmap)
        tn_target |= gate.reindex(gixmap)

        return tn_target

    gate_inds_with_tn_ = functools.partialmethod(
        gate_inds_with_tn, inplace=True
    )

    def _compute_tree_gauges(self, tree, outputs):
        """Given a ``tree`` of connected tensors, absorb the gauges from
        outside inwards, finally outputing the gauges associated with the
        ``outputs``.

        Parameters
        ----------
        tree : sequence of (tid_outer, tid_inner, distance)
            The tree of connected tensors, see :meth:`get_tree_span`.
        outputs : sequence of (tid, ind)
            Each output is specified by a tensor id and an index, such that
            having absorbed all gauges in the tree, the effective reduced
            factor of the tensor with respect to the index is returned.

        Returns
        -------
        Gouts : sequence of array
            The effective reduced factors of the tensor index pairs specified
            in ``outputs``, each a matrix.
        """
        Gs = {}

        for tid_outer, tid_inner, _ in tree:
            t_outer = self.tensor_map[tid_outer]
            t_inner = self.tensor_map[tid_inner]

            # group indices and ensure single connecting bond
            outer_ix, inner_ix, _ = tensor_make_single_bond(
                t_outer,
                t_inner,
            )

            # absorb any present gauges into the outer tensor
            for ix in outer_ix:
                if ix in Gs:
                    t_outer = t_outer.gate(Gs.pop(ix), ix)

            # compute the reduced factor to accumulated inwards
            new_G = t_outer.compute_reduced_factor("right", outer_ix, inner_ix)

            # store the normalized gauge associated with the tree bond
            Gs[inner_ix] = new_G / do("linalg.norm", new_G)

        # compute the final output gauges
        Gouts = []
        for tid, ind in outputs:
            t_outer = self.tensor_map[tid]

            # absorb any present gauges into the output tensor
            outer_ix = tuple(ix for ix in t_outer.inds if ix != ind)
            for ix in outer_ix:
                if ix in Gs:
                    t_outer = t_outer.gate(Gs.pop(ix), ix)

            # compute the final reduced factor
            Gout = t_outer.compute_reduced_factor("right", outer_ix, ind)
            Gouts.append(Gout)

        return Gouts

    def _compress_between_virtual_tree_tids(
        self,
        tidl,
        tidr,
        max_bond,
        cutoff,
        r,
        absorb="both",
        include=None,
        exclude=None,
        span_opts=None,
        **compress_opts,
    ):
        check_opt("absorb", absorb, ("both",))

        span_opts = ensure_dict(span_opts)
        span_opts["max_distance"] = r
        span_opts["include"] = include
        span_opts["exclude"] = exclude

        compress_opts["max_bond"] = max_bond
        compress_opts["cutoff"] = cutoff

        tl = self.tensor_map[tidl]
        tr = self.tensor_map[tidr]
        _, bix, _ = tensor_make_single_bond(tl, tr)

        # build a single tree spanning out from both tensors
        tree = self.get_tree_span([tidl, tidr], **span_opts)

        # compute the output gauges associated with the tree
        Rl, Rr = self._compute_tree_gauges(tree, [(tidl, bix), (tidr, bix)])

        # compute the oblique projectors from the reduced factors
        Pl, Pr = compute_oblique_projectors(Rl, Rr.T, **compress_opts)

        # absorb the projectors into the tensors to perform the compression
        tl.gate_(Pl.T, bix)
        tr.gate_(Pr, bix)

    def _compute_bond_env(
        self,
        tid1,
        tid2,
        select_local_distance=None,
        select_local_opts=None,
        max_bond=None,
        cutoff=None,
        method="contract_around",
        contract_around_opts=None,
        contract_compressed_opts=None,
        optimize="auto-hq",
        include=None,
        exclude=None,
    ):
        """Compute the local tensor environment of the bond(s), if cut,
        between two tensors.
        """
        # the TN we will start with
        if select_local_distance is include is exclude is None:
            # ... either the full TN
            tn_env = self.copy()
        else:
            # ... or just a local patch of the TN (with dangling bonds removed)
            select_local_opts = ensure_dict(select_local_opts)
            select_local_opts.setdefault("reduce_outer", "svd")

            tn_env = self._select_local_tids(
                (tid1, tid2),
                max_distance=select_local_distance,
                virtual=False,
                include=include,
                exclude=exclude,
                **select_local_opts,
            )

            # not propagated by _select_local_tids
            tn_env.exponent = self.exponent

        # cut the bond between the two target tensors in the local TN
        t1 = tn_env.tensor_map[tid1]
        t2 = tn_env.tensor_map[tid2]
        (bond,) = t1.bonds(t2)
        lcut = rand_uuid()
        rcut = rand_uuid()
        t1.reindex_({bond: lcut})
        t2.reindex_({bond: rcut})

        if max_bond is not None:
            if method == "contract_around":
                tn_env._contract_around_tids(
                    (tid1, tid2),
                    max_bond=max_bond,
                    cutoff=cutoff,
                    **ensure_dict(contract_around_opts),
                )

            elif method == "contract_compressed":
                tn_env.contract_compressed_(
                    max_bond=max_bond,
                    cutoff=cutoff,
                    **ensure_dict(contract_compressed_opts),
                )

            else:
                raise ValueError(f"Unknown method: {method}")

        return tn_env.to_dense([lcut], [rcut], optimize=optimize)

    def _compress_between_full_bond_tids(
        self,
        tid1,
        tid2,
        max_bond,
        cutoff=0.0,
        absorb="both",
        renorm=False,
        method="eigh",
        select_local_distance=None,
        select_local_opts=None,
        env_max_bond="max_bond",
        env_cutoff="cutoff",
        env_method="contract_around",
        contract_around_opts=None,
        contract_compressed_opts=None,
        env_optimize="auto-hq",
        include=None,
        exclude=None,
    ):
        if env_max_bond == "max_bond":
            env_max_bond = max_bond
        if env_cutoff == "cutoff":
            env_cutoff = cutoff

        ta = self.tensor_map[tid1]
        tb = self.tensor_map[tid2]

        # handle multibonds and no shared bonds
        _, bond, _ = tensor_make_single_bond(ta, tb)
        if not bond:
            return

        E = self._compute_bond_env(
            tid1,
            tid2,
            select_local_distance=select_local_distance,
            select_local_opts=select_local_opts,
            max_bond=env_max_bond,
            cutoff=env_cutoff,
            method=env_method,
            contract_around_opts=contract_around_opts,
            contract_compressed_opts=contract_compressed_opts,
            optimize=env_optimize,
            include=include,
            exclude=exclude,
        )

        Cl, Cr = similarity_compress(E, max_bond, method=method, renorm=renorm)

        # absorb them into the tensors to compress this bond
        ta.gate_(Cr, bond)
        tb.gate_(Cl.T, bond)

        if absorb != "both":
            tensor_canonize_bond(ta, tb, absorb=absorb)

    def _compress_between_local_fit(
        self,
        tid1,
        tid2,
        max_bond,
        cutoff=0.0,
        absorb="both",
        method="als",
        select_local_distance=1,
        select_local_opts=None,
        include=None,
        exclude=None,
        **fit_opts,
    ):
        if cutoff != 0.0:
            warnings.warn("Non-zero cutoff ignored by local fit compress.")

        select_local_opts = ensure_dict(select_local_opts)
        tn_loc_target = self._select_local_tids(
            (tid1, tid2),
            max_distance=select_local_distance,
            virtual=False,
            include=include,
            exclude=exclude,
            **select_local_opts,
        )

        tn_loc_compress = tn_loc_target.copy()
        tn_loc_compress._compress_between_tids(
            tid1, tid2, max_bond=max_bond, cutoff=0.0
        )

        tn_loc_opt = tn_loc_compress.fit_(
            tn_loc_target, method=method, **fit_opts
        )

        for tid, t in tn_loc_opt.tensor_map.items():
            self.tensor_map[tid].modify(data=t.data)

        if absorb != "both":
            self._canonize_between_tids(tid1, tid2, absorb=absorb)

    def _compress_between_tids(
        self,
        tid1,
        tid2,
        max_bond=None,
        cutoff=1e-10,
        absorb="both",
        canonize_distance=None,
        canonize_opts=None,
        canonize_after_distance=None,
        canonize_after_opts=None,
        mode="basic",
        equalize_norms=False,
        gauges=None,
        gauge_smudge=1e-6,
        callback=None,
        **compress_opts,
    ):
        ta = self.tensor_map[tid1]
        tb = self.tensor_map[tid2]

        lix, bix, rix = tensor_make_single_bond(ta, tb, gauges=gauges)
        if not bix:
            return

        if (max_bond is not None) and (cutoff == 0.0):
            lsize = self.inds_size(lix)
            rsize = self.inds_size(rix)
            if (lsize <= max_bond) or (rsize <= max_bond):
                # special case - fixing any orthonormal basis for the left or
                # right tensor (whichever has smallest outer dimensions) will
                # produce the required compression without any SVD
                compress_absorb = "right" if lsize <= rsize else "left"
                tensor_canonize_bond(
                    ta,
                    tb,
                    absorb=compress_absorb,
                    gauges=gauges,
                    gauge_smudge=gauge_smudge,
                )

                if absorb != compress_absorb:
                    tensor_canonize_bond(
                        ta,
                        tb,
                        absorb=absorb,
                        gauges=gauges,
                        gauge_smudge=gauge_smudge,
                    )

                if equalize_norms:
                    self.strip_exponent(tid1, equalize_norms)
                    self.strip_exponent(tid2, equalize_norms)

                return

        compress_opts["max_bond"] = max_bond
        compress_opts["cutoff"] = cutoff
        compress_opts["absorb"] = absorb
        if gauges is not None:
            compress_opts["gauges"] = gauges
            compress_opts["gauge_smudge"] = gauge_smudge

        if isinstance(mode, str) and "virtual" in mode:
            # canonize distance is handled by the virtual tree
            # -> turn off explicit tree canonization
            compress_opts.setdefault("r", canonize_distance)
            if canonize_opts is not None:
                compress_opts.setdefault(
                    "include", canonize_opts.get("include", None)
                )
                compress_opts.setdefault(
                    "exclude", canonize_opts.get("exclude", None)
                )
            canonize_distance = None

        if canonize_distance:
            # gauge around pair by absorbing QR factors along bonds
            canonize_opts = ensure_dict(canonize_opts)
            canonize_opts.setdefault("equalize_norms", equalize_norms)
            self._canonize_around_tids(
                (tid1, tid2),
                gauges=gauges,
                gauge_smudge=gauge_smudge,
                max_distance=canonize_distance,
                **canonize_opts,
            )

        if mode == "basic":
            tensor_compress_bond(ta, tb, **compress_opts)
        elif mode == "virtual-tree":
            self._compress_between_virtual_tree_tids(
                tid1, tid2, **compress_opts
            )
        elif mode == "full-bond":
            self._compress_between_full_bond_tids(tid1, tid2, **compress_opts)
        elif mode == "local-fit":
            self._compress_between_local_fit(tid1, tid2, **compress_opts)
        else:
            # assume callable
            mode(self, tid1, tid2, **compress_opts)

        if equalize_norms:
            self.strip_exponent(tid1, equalize_norms)
            self.strip_exponent(tid2, equalize_norms)

        if canonize_after_distance:
            # 'undo' the inwards canonization
            canonize_after_opts = ensure_dict(canonize_after_opts)
            self._gauge_local_tids(
                tids=(tid1, tid2),
                max_distance=canonize_after_distance,
                gauges=gauges,
                **canonize_after_opts,
            )

        if callback is not None:
            callback(self, (tid1, tid2))

    def compress_between(
        self,
        tags1,
        tags2,
        max_bond=None,
        cutoff=1e-10,
        absorb="both",
        canonize_distance=0,
        canonize_opts=None,
        equalize_norms=False,
        **compress_opts,
    ):
        r"""Compress the bond between the two single tensors in this network
        specified by ``tags1`` and ``tags2`` using
        :func:`~quimb.tensor.tensor_core.tensor_compress_bond`::

              |    |    |    |           |    |    |    |
            ==●====●====●====●==       ==●====●====●====●==
             /|   /|   /|   /|          /|   /|   /|   /|
              |    |    |    |           |    |    |    |
            ==●====1====2====●==  ==>  ==●====L----R====●==
             /|   /|   /|   /|          /|   /|   /|   /|
              |    |    |    |           |    |    |    |
            ==●====●====●====●==       ==●====●====●====●==
             /|   /|   /|   /|          /|   /|   /|   /|

        This is an inplace operation. The compression is unlikely to be optimal
        with respect to the frobenius norm, unless the TN is already
        canonicalized at the two tensors. The ``absorb`` kwarg can be
        specified to yield an isometry on either the left or right resulting
        tensors.

        Parameters
        ----------
        tags1 :
            Tags uniquely identifying the first ('left') tensor.
        tags2 : str or sequence of str
            Tags uniquely identifying the second ('right') tensor.
        max_bond : int or None, optional
            The maxmimum bond dimension.
        cutoff : float, optional
            The singular value cutoff to use.
        canonize_distance : int, optional
            How far to locally canonize around the target tensors first.
        canonize_opts : None or dict, optional
            Other options for the local canonization.
        equalize_norms : bool or float, optional
            If set, rescale the norms of all tensors modified to this value,
            stripping the rescaling factor into the ``exponent`` attribute.
        compress_opts
            Supplied to :func:`~quimb.tensor.tensor_core.tensor_compress_bond`.

        See Also
        --------
        canonize_between
        """
        (tid1,) = self._get_tids_from_tags(tags1, which="all")
        (tid2,) = self._get_tids_from_tags(tags2, which="all")

        self._compress_between_tids(
            tid1,
            tid2,
            max_bond=max_bond,
            cutoff=cutoff,
            absorb=absorb,
            canonize_distance=canonize_distance,
            canonize_opts=canonize_opts,
            equalize_norms=equalize_norms,
            **compress_opts,
        )

    def compress_all(
        self,
        max_bond=None,
        cutoff=1e-10,
        canonize=True,
        tree_gauge_distance=None,
        canonize_distance=None,
        canonize_after_distance=None,
        mode="auto",
        inplace=False,
        **compress_opts,
    ):
        """Compress all bonds one by one in this network.

        Parameters
        ----------
        max_bond : int or None, optional
            The maxmimum bond dimension to compress to.
        cutoff : float, optional
            The singular value cutoff to use.
        tree_gauge_distance : int, optional
            How far to include local tree gauge information when compressing.
            If the local geometry is a tree, then each compression will be
            locally optimal up to this distance.
        canonize_distance : int, optional
            How far to locally canonize around the target tensors first, this
            is set automatically by ``tree_gauge_distance`` if not specified.
        canonize_after_distance : int, optional
            How far to locally canonize around the target tensors after, this
            is set automatically by ``tree_gauge_distance``, depending on
            ``mode`` if not specified.
        mode : {'auto', 'basic', 'virtual-tree'}, optional
            The mode to use for compressing the bonds. If 'auto', will use
            'basic' if ``tree_gauge_distance == 0`` else 'virtual-tree'.
        inplace : bool, optional
            Whether to perform the compression inplace.
        compress_opts
            Supplied to
            :func:`~quimb.tensor.tensor_core.TensorNetwork.compress_between`.

        Returns
        -------
        TensorNetwork

        See Also
        --------
        compress_between, canonize_all
        """
        tn = self if inplace else self.copy()

        canonize_distance, canonize_after_distance, mode = (
            choose_local_compress_gauge_settings(
                canonize,
                tree_gauge_distance,
                canonize_distance,
                canonize_after_distance,
                mode,
            )
        )

        tn.fuse_multibonds_()
        for ix in tuple(tn.ind_map):
            try:
                tid1, tid2 = tn.ind_map[ix]
            except (ValueError, KeyError):
                # not a bond, or index already compressed away
                continue
            tn._compress_between_tids(
                tid1,
                tid2,
                max_bond=max_bond,
                cutoff=cutoff,
                mode=mode,
                canonize_distance=canonize_distance,
                canonize_after_distance=canonize_after_distance,
                **compress_opts,
            )

        return tn

    compress_all_ = functools.partialmethod(compress_all, inplace=True)

    def compress_all_tree(self, inplace=False, **compress_opts):
        """Canonically compress this tensor network, assuming it to be a tree.
        This generates a tree spanning out from the most central tensor, then
        compresses all bonds inwards in a depth-first manner, using an infinite
        ``canonize_distance`` to shift the orthogonality center.
        """
        tn = self if inplace else self.copy()

        # order out spanning tree by depth first search
        def sorter(t, tn, distances, connectivity):
            return distances[t]

        tid0 = tn.most_central_tid()
        span = tn.get_tree_span([tid0], sorter=sorter)
        for tid1, tid2, _ in span:
            # absorb='right' shifts orthog center inwards
            tn._compress_between_tids(
                tid1,
                tid2,
                absorb="right",
                canonize_distance=float("inf"),
                **compress_opts,
            )

        return tn

    compress_all_tree_ = functools.partialmethod(
        compress_all_tree, inplace=True
    )

    def compress_all_1d(
        self,
        max_bond=None,
        cutoff=1e-10,
        canonize=True,
        inplace=False,
        **compress_opts,
    ):
        """Compress a tensor network that you know has a 1D topology, this
        proceeds by generating a spanning 'tree' from around the least central
        tensor, then optionally canonicalizing all bonds outwards and
        compressing inwards.

        Parameters
        ----------
        max_bond : int, optional
            The maximum bond dimension to compress to.
        cutoff : float, optional
            The singular value cutoff to use.
        canonize : bool, optional
            Whether to canonize all bonds outwards first.
        inplace : bool, optional
            Whether to perform the compression inplace.
        compress_opts
            Supplied to :func:`~quimb.tensor.tensor_core.tensor_compress_bond`.

        Returns
        -------
        TensorNetwork
        """
        tn = self if inplace else self.copy()

        tid0 = tn.least_central_tid()
        span = tn.get_tree_span([tid0])

        if canonize:
            for tida, tidb, _ in span:
                tn._canonize_between_tids(tida, tidb, absorb="right")
            compress_opts.setdefault("absorb", "right")
            compress_opts.setdefault("reduced", "left")
        else:
            compress_opts.setdefault("absorb", "both")

        for tida, tidb, _ in reversed(span):
            tn._compress_between_tids(
                tidb,
                tida,
                max_bond=max_bond,
                cutoff=cutoff,
                **compress_opts,
            )

        return tn

    compress_all_1d_ = functools.partialmethod(compress_all_1d, inplace=True)

    def compress_all_simple(
        self,
        max_bond=None,
        cutoff=1e-10,
        gauges=None,
        max_iterations=5,
        tol=0.0,
        smudge=1e-12,
        power=1.0,
        inplace=False,
        **gauge_simple_opts,
    ):
        """Compress all bond in this network by running simple update style
        gauging and then truncating in that basis everywhere simulteneously.
        """
        if max_iterations < 1:
            raise ValueError("Must have at least one iteration to compress.")

        tn = self if inplace else self.copy()

        gauges_supplied = gauges is not None
        if not gauges_supplied:
            gauges = {}

        # equalize the gauges
        tn.gauge_all_simple_(
            gauges=gauges,
            max_iterations=max_iterations,
            tol=tol,
            smudge=smudge,
            power=power,
            **gauge_simple_opts,
        )

        # truncate the tensors
        slicers = {}
        for ix, s in gauges.items():
            if cutoff != 0.0:
                max_cutoff = do("count_nonzero", s > cutoff * s[0])
                if max_bond is None:
                    ix_max_bond = max_cutoff
                else:
                    ix_max_bond = min(max_bond, max_cutoff)
            else:
                ix_max_bond = max_bond
            slicers[ix] = slice(None, ix_max_bond)
        tn.isel_(slicers)

        # truncate the gauges
        for ix in gauges:
            gauges[ix] = gauges[ix][slicers[ix]]

        # re-insert if not tracking externally
        if not gauges_supplied:
            tn.gauge_simple_insert(gauges)

        return tn

    compress_all_simple_ = functools.partialmethod(
        compress_all_simple, inplace=True
    )

    def _canonize_between_tids(
        self,
        tid1,
        tid2,
        absorb="right",
        gauges=None,
        gauge_smudge=1e-6,
        equalize_norms=False,
        **canonize_opts,
    ):
        Tl = self.tensor_map[tid1]
        Tr = self.tensor_map[tid2]
        tensor_canonize_bond(
            Tl,
            Tr,
            absorb=absorb,
            gauges=gauges,
            gauge_smudge=gauge_smudge,
            **canonize_opts,
        )

        if equalize_norms:
            self.strip_exponent(tid1, equalize_norms)
            self.strip_exponent(tid2, equalize_norms)

    def canonize_between(self, tags1, tags2, absorb="right", **canonize_opts):
        r"""'Canonize' the bond between the two single tensors in this network
        specified by ``tags1`` and ``tags2`` using ``tensor_canonize_bond``::

              |    |    |    |           |    |    |    |
            --●----●----●----●--       --●----●----●----●--
             /|   /|   /|   /|          /|   /|   /|   /|
              |    |    |    |           |    |    |    |
            --●----1----2----●--  ==>  --●---->~~~~R----●--
             /|   /|   /|   /|          /|   /|   /|   /|
              |    |    |    |           |    |    |    |
            --●----●----●----●--       --●----●----●----●--
             /|   /|   /|   /|          /|   /|   /|   /|


        This is an inplace operation. This can only be used to put a TN into
        truly canonical form if the geometry is a tree, such as an MPS.

        Parameters
        ----------
        tags1 :
            Tags uniquely identifying the first ('left') tensor, which will
            become an isometry.
        tags2 : str or sequence of str
            Tags uniquely identifying the second ('right') tensor.
        absorb : {'left', 'both', 'right'}, optional
            Which side of the bond to absorb the non-isometric operator.
        canonize_opts
            Supplied to :func:`~quimb.tensor.tensor_core.tensor_canonize_bond`.

        See Also
        --------
        compress_between
        """
        (tid1,) = self._get_tids_from_tags(tags1, which="all")
        (tid2,) = self._get_tids_from_tags(tags2, which="all")
        self._canonize_between_tids(tid1, tid2, absorb=absorb, **canonize_opts)

    def reduce_inds_onto_bond(
        self,
        inda,
        indb,
        tags=None,
        drop_tags=False,
        combine=True,
        ndim_cutoff=3,
    ):
        """Use QR factorization to 'pull' the indices ``inda`` and ``indb`` off
        of their respective tensors and onto the bond between them. This is an
        inplace operation.
        """
        (tida,) = self._get_tids_from_inds(inda)
        (tidb,) = self._get_tids_from_inds(indb)
        ta, tb = self._tids_get(tida, tidb)
        bix = bonds(ta, tb)

        if ta.ndim > ndim_cutoff:
            self._split_tensor_tid(
                tida,
                left_inds=None,
                right_inds=[inda, *bix],
                absorb="right",
                cutoff=0.0,
            )
            # get new location of ind
            (tida,) = self._get_tids_from_inds(inda)
        else:
            drop_tags = False

        if tb.ndim > ndim_cutoff:
            self._split_tensor_tid(
                tidb,
                left_inds=None,
                right_inds=[indb, *bix],
                absorb="right",
                cutoff=0.0,
            )
            # get new location of ind
            (tidb,) = self._get_tids_from_inds(indb)
        else:
            drop_tags = False

        # contract the reduced factors and get the tensor
        tags = tags_to_oset(tags)
        if combine:
            self._contract_between_tids(tida, tidb)
            (tab,) = self._inds_get(inda, indb)

            # modify with the desired tags
            if drop_tags:
                tab.modify(tags=tags)
            else:
                tab.modify(tags=tab.tags | tags)

        else:
            (ta,) = self._inds_get(inda)
            (tb,) = self._inds_get(indb)
            if drop_tags:
                ta.modify(tags=tags)
                tb.modify(tags=tags)
            else:
                ta.modify(tags=ta.tags | tags)
                tb.modify(tags=tb.tags | tags)

    def _get_neighbor_tids(self, tids, exclude_inds=()):
        """Get the tids of tensors connected to the tensor(s) at ``tids``.

        Parameters
        ----------
        tids : int or sequence of int
            The tensor identifier(s) to get the neighbors of.
        exclude_inds : sequence of str, optional
            Exclude these indices from being considered as connections.

        Returns
        -------
        oset[int]
        """
        tids = tags_to_oset(tids)

        neighbors = oset_union(
            self.ind_map[ind]
            for tid in tids
            for ind in self.tensor_map[tid].inds
            if ind not in exclude_inds
        )

        # discard rather than remove to account for scalar ``tid`` tensor
        neighbors -= tids

        return neighbors

    def get_tid_neighbor_map(self):
        """Get a mapping of each tensor id to the tensor ids of its neighbors."""
        neighbor_map = {tid: [] for tid in self.tensor_map}
        for tids in self.ind_map.values():
            for tida, tidb in itertools.combinations(tids, 2):
                neighbor_map[tida].append(tidb)
                neighbor_map[tidb].append(tida)
        return neighbor_map

    def _get_neighbor_inds(self, inds):
        """Get the indices connected to the index(es) at ``inds``.

        Parameters
        ----------
        inds : str or sequence of str
            The index(es) to get the neighbors of.

        Returns
        -------
        oset[str]
        """
        inds = tags_to_oset(inds)
        neighbor_inds = oset_union(
            self.tensor_map[tid].inds
            for ind in inds
            for tid in self.ind_map[ind]
        )
        neighbor_inds -= inds
        return neighbor_inds

    def _get_subgraph_tids(self, tids):
        """Get the tids of tensors connected, by any distance, to the tensor or
        region of tensors ``tids``.
        """
        region = tags_to_oset(tids)
        queue = list(self._get_neighbor_tids(region))
        while queue:
            tid = queue.pop()
            if tid not in region:
                region.add(tid)
                queue.extend(self._get_neighbor_tids([tid]))
        return region

    def _ind_to_subgraph_tids(self, ind):
        """Get the tids of tensors connected, by any distance, to the index
        ``ind``.
        """
        return self._get_subgraph_tids(self._get_tids_from_inds(ind))

    # networking methods from networkwing.py
    compute_centralities = compute_centralities
    compute_hierarchical_grouping = compute_hierarchical_grouping
    compute_hierarchical_linkage = compute_hierarchical_linkage
    compute_hierarchical_ordering = compute_hierarchical_ordering
    compute_hierarchical_ssa_path = compute_hierarchical_ssa_path
    compute_shortest_distances = compute_shortest_distances
    connected_bipartitions = connected_bipartitions
    gen_all_paths_between_tids = gen_all_paths_between_tids
    gen_inds_connected = gen_inds_connected
    gen_loops = gen_loops
    gen_patches = gen_patches
    gen_paths_loops = gen_paths_loops
    gen_sloops = gen_sloops
    gen_gloops = gen_gloops
    gen_gloops_edge_induced = gen_gloops_edge_induced
    get_local_patch = get_local_patch
    get_path_between_tids = get_path_between_tids
    get_loop_union = get_loop_union
    get_tree_span = get_tree_span
    isconnected = isconnected
    istree = istree
    least_central_tid = least_central_tid
    most_central_tid = most_central_tid
    subgraphs = subgraphs
    tids_are_connected = tids_are_connected

    def _draw_tree_span_tids(
        self,
        tids,
        span=None,
        min_distance=0,
        max_distance=None,
        include=None,
        exclude=None,
        ndim_sort="max",
        distance_sort="min",
        sorter=None,
        weight_bonds=True,
        color="order",
        colormap="Spectral",
        **draw_opts,
    ):
        tn = self.copy()

        tix = oset()
        ds = oset()

        if span is None:
            span = tn.get_tree_span(
                tids,
                min_distance=min_distance,
                max_distance=max_distance,
                include=include,
                exclude=exclude,
                ndim_sort=ndim_sort,
                distance_sort=distance_sort,
                sorter=sorter,
                weight_bonds=weight_bonds,
            )

        for i, (tid1, tid2, d) in enumerate(span):
            # get the tensors on either side of this tree edge
            t1, t2 = tn.tensor_map[tid1], tn.tensor_map[tid2]

            # get the ind(s) connecting them
            tix |= oset(bonds(t1, t2))

            if color == "distance":
                # tag the outer tensor with distance ``d``
                t1.add_tag(f"D{d}")
                ds.add(d)
            elif color == "order":
                d = len(span) - i
                t1.add_tag(f"D{d}")
                ds.add(d)

        if colormap is not None:
            if isinstance(colormap, str):
                import matplotlib.cm

                cmap = getattr(matplotlib.cm, colormap)
            else:
                cmap = colormap
            custom_colors = cmap(np.linspace(0, 1, len(ds)))
        else:
            custom_colors = None

        draw_opts.setdefault("legend", False)
        draw_opts.setdefault("edge_color", (0.85, 0.85, 0.85))
        draw_opts.setdefault("highlight_inds", tix)
        draw_opts.setdefault("custom_colors", custom_colors)

        return tn.draw(color=[f"D{d}" for d in sorted(ds)], **draw_opts)

    def draw_tree_span(
        self,
        tags,
        which="all",
        min_distance=0,
        max_distance=None,
        include=None,
        exclude=None,
        ndim_sort="max",
        distance_sort="min",
        weight_bonds=True,
        color="order",
        colormap="Spectral",
        **draw_opts,
    ):
        """Visualize a generated tree span out of the tensors tagged by
        ``tags``.

        Parameters
        ----------
        tags : str or sequence of str
            Tags specifiying a region of tensors to span out of.
        which : {'all', 'any': '!all', '!any'}, optional
            How to select tensors based on the tags.
        min_distance : int, optional
            See :meth:`~quimb.tensor.tensor_core.TensorNetwork.get_tree_span`.
        max_distance : None or int, optional
            See :meth:`~quimb.tensor.tensor_core.TensorNetwork.get_tree_span`.
        include : sequence of str, optional
            See :meth:`~quimb.tensor.tensor_core.TensorNetwork.get_tree_span`.
        exclude : sequence of str, optional
            See :meth:`~quimb.tensor.tensor_core.TensorNetwork.get_tree_span`.
        distance_sort : {'min', 'max'}, optional
            See :meth:`~quimb.tensor.tensor_core.TensorNetwork.get_tree_span`.
        color : {'order', 'distance'}, optional
            Whether to color nodes based on the order of the contraction or the
            graph distance from the specified region.
        colormap : str
            The name of a ``matplotlib`` colormap to use.

        See Also
        --------
        get_tree_span
        """
        return self._draw_tree_span_tids(
            self._get_tids_from_tags(tags, which=which),
            min_distance=min_distance,
            max_distance=max_distance,
            include=include,
            exclude=exclude,
            ndim_sort=ndim_sort,
            distance_sort=distance_sort,
            weight_bonds=weight_bonds,
            color=color,
            colormap=colormap,
            **draw_opts,
        )

    graph_tree_span = draw_tree_span

    def _canonize_around_tids(
        self,
        tids,
        min_distance=0,
        max_distance=None,
        include=None,
        exclude=None,
        span_opts=None,
        absorb="right",
        gauge_links=False,
        link_absorb="both",
        inwards=True,
        gauges=None,
        gauge_smudge=1e-6,
        **canonize_opts,
    ):
        span_opts = ensure_dict(span_opts)
        seq = self.get_tree_span(
            tids,
            min_distance=min_distance,
            max_distance=max_distance,
            include=include,
            exclude=exclude,
            inwards=inwards,
            **span_opts,
        )

        if gauge_links:
            # if specified we first gauge *between* the branches
            branches = oset()
            merges = oset()
            links = oset()

            # work out which bonds are branch-to-branch
            for tid1, tid2, d in seq:
                branches.add(tid1)
                merges.add(frozenset((tid1, tid2)))

            for tid1 in branches:
                for tid1_neighb in self._get_neighbor_tids(tid1):
                    if tid1_neighb not in branches:
                        # connects to out of tree -> ignore
                        continue
                    link = frozenset((tid1, tid1_neighb))
                    if link in merges:
                        # connects along tree not between branches -> ignore
                        continue
                    links.add(link)

            # do a simple update style gauging of each link
            for _ in range(int(gauge_links)):
                for tid1, tid2 in links:
                    self._canonize_between_tids(
                        tid1,
                        tid2,
                        absorb=link_absorb,
                        gauges=gauges,
                        gauge_smudge=gauge_smudge,
                        **canonize_opts,
                    )

        # gauge inwards *along* the branches
        for tid1, tid2, _ in seq:
            self._canonize_between_tids(
                tid1,
                tid2,
                absorb=absorb,
                gauges=gauges,
                gauge_smudge=gauge_smudge,
                **canonize_opts,
            )

        return self

    def canonize_around(
        self,
        tags,
        which="all",
        min_distance=0,
        max_distance=None,
        include=None,
        exclude=None,
        span_opts=None,
        absorb="right",
        gauge_links=False,
        link_absorb="both",
        equalize_norms=False,
        inplace=False,
        **canonize_opts,
    ):
        r"""Expand a locally canonical region around ``tags``::

                      --●---●--
                    |   |   |   |
                  --●---v---v---●--
                |   |   |   |   |   |
              --●--->---v---v---<---●--
            |   |   |   |   |   |   |   |
            ●--->--->---O---O---<---<---●
            |   |   |   |   |   |   |   |
              --●--->---^---^---^---●--
                |   |   |   |   |   |
                  --●---^---^---●--
                    |   |   |   |
                      --●---●--

                             <=====>
                             max_distance = 2 e.g.

        Shown on a grid here but applicable to arbitrary geometry. This is a
        way of gauging a tensor network that results in a canonical form if the
        geometry is described by a tree (e.g. an MPS or TTN). The canonizations
        proceed inwards via QR decompositions.

        The sequence generated by round-robin expanding the boundary of the
        originally specified tensors - it will only be unique for trees.

        Parameters
        ----------
        tags : str, or sequence  or str
            Tags defining which set of tensors to locally canonize around.
        which : {'all', 'any', '!all', '!any'}, optional
            How select the tensors based on tags.
        min_distance : int, optional
            How close, in terms of graph distance, to canonize tensors away.
            See :meth:`~quimb.tensor.tensor_core.TensorNetwork.get_tree_span`.
        max_distance : None or int, optional
            How far, in terms of graph distance, to canonize tensors away.
            See :meth:`~quimb.tensor.tensor_core.TensorNetwork.get_tree_span`.
        include : sequence of str, optional
            How to build the spanning tree to canonize along.
            See :meth:`~quimb.tensor.tensor_core.TensorNetwork.get_tree_span`.
        exclude : sequence of str, optional
            How to build the spanning tree to canonize along.
            See :meth:`~quimb.tensor.tensor_core.TensorNetwork.get_tree_span`.
        distance_sort  {'min', 'max'}, optional
            How to build the spanning tree to canonize along.
            See :meth:`~quimb.tensor.tensor_core.TensorNetwork.get_tree_span`.
        absorb : {'right', 'left', 'both'}, optional
            As we canonize inwards from tensor A to tensor B which to absorb
            the singular values into.
        gauge_links : bool, optional
            Whether to gauge the links *between* branches of the spanning tree
            generated (in a Simple Update like fashion).
        link_absorb : {'both', 'right', 'left'}, optional
            If performing the link gauging, how to absorb the singular values.
        equalize_norms : bool or float, optional
            Scale the norms of tensors acted on to this value, accumulating the
            log10 scaled factors in ``self.exponent``.
        inplace : bool, optional
            Whether to perform the canonization inplace.

        Returns
        -------
        TensorNetwork

        See Also
        --------
        get_tree_span
        """
        tn = self if inplace else self.copy()

        # the set of tensor tids that are in the 'bulk'
        border = tn._get_tids_from_tags(tags, which=which)

        return tn._canonize_around_tids(
            border,
            min_distance=min_distance,
            max_distance=max_distance,
            include=include,
            exclude=exclude,
            span_opts=span_opts,
            absorb=absorb,
            gauge_links=gauge_links,
            link_absorb=link_absorb,
            equalize_norms=equalize_norms,
            **canonize_opts,
        )

    canonize_around_ = functools.partialmethod(canonize_around, inplace=True)

    def gauge_all_canonize(
        self,
        max_iterations=5,
        absorb="both",
        gauges=None,
        gauge_smudge=1e-6,
        equalize_norms=False,
        inplace=False,
        **canonize_opts,
    ):
        """Iterative gauge all the bonds in this tensor network with a basic
        'canonization' strategy, equivalent to simple update style gauging with
        `power = 0.5`.
        """
        tn = self if inplace else self.copy()

        for _ in range(max_iterations):
            for ind in tuple(tn.ind_map.keys()):
                try:
                    tid1, tid2 = tn.ind_map[ind]
                except (KeyError, ValueError):
                    # fused multibond (removed) or not a bond (len(tids != 2))
                    continue
                tn._canonize_between_tids(
                    tid1,
                    tid2,
                    absorb=absorb,
                    gauges=gauges,
                    gauge_smudge=gauge_smudge,
                    **canonize_opts,
                )

                if equalize_norms:
                    tn.strip_exponent(tid1, equalize_norms)
                    tn.strip_exponent(tid2, equalize_norms)

        if equalize_norms is True:
            # this also redistributes the any collected norm exponent
            tn.equalize_norms_()

        return tn

    gauge_all_canonize_ = functools.partialmethod(
        gauge_all_canonize, inplace=True
    )

    def gauge_all_simple(
        self,
        max_iterations=5,
        tol=0.0,
        *,
        smudge=1e-12,
        power=1.0,
        damping=0.0,
        gauges=None,
        fuse_multibonds=True,
        equalize_norms=False,
        touched_tids=None,
        sweep_order="auto",
        info=None,
        progbar=False,
        reduce_opts=None,
        compress_opts=None,
        inplace=False,
    ):
        """Gauge all bonds with iterative 'simple update' steps. Supplied
        ``gauges`` are updated in place and kept separate from the network.
        Otherwise, initialize gauges and absorb them at the end to condition
        the network.

        The default few iterations condition the network. For cluster
        calculations, use enough iterations to converge the gauges.

        Parameters
        ----------
        max_iterations : int, optional
            The maximum number of iterations to perform.
        tol : float, optional
            The convergence tolerance for the singular values.
        smudge : float, optional
            A small value, relative to the largest singular value, to add to
            the singular values when gauging.
        power : float, optional
            A power to raise the singular values to when gauging.
        damping : float, optional
            The damping factor to apply to the gauging updates.
        gauges : dict, optional
            Supply the initial gauges to use.
        fuse_multibonds : bool, optional
            Fuse bonds between the same tensors. Usually helpful unless you
            need to keep these indices separate.
        equalize_norms : bool, optional
            Whether to equalize the norms of the tensors after each update.
        touched_tids : sequence of int, optional
            Tensor ids to start from. Initially mark only their bonds for
            update. Start the breadth first search from the first tensor.
        sweep_order : {'auto', 'alternate', 'fixed'}, optional
            Bond update order. Use 'alternate' to reverse each sweep, starting
            reversed, or 'fixed' to keep the same order. With 'auto',
            alternate on graphs with no loops, else use a fixed order.
            See :class:`.SweepScheduler`.
        info : dict, optional
            Store extra information about the gauging process in this dict.
            The following keys are filled:

            - 'iterations': the number of iterations performed.
            - 'max_sdiff': the maximum singular value difference of the final
              sweep (``-1.0`` if no diffs were computed).

        reduce_opts : dict, optional
            Supplied to :func:`~quimb.tensor.tensor_core.tensor_split` for the
            reduction step. Values set here take precedence over any defaults.
        compress_opts : dict, optional
            Supplied to :func:`~quimb.tensor.tensor_core.tensor_split`. Values
            set here take precedence over any defaults.
        progbar : bool, optional
            Whether to show a progress bar.
        inplace : bool, optional
            Whether to perform the gauging inplace.

        Returns
        -------
        TensorNetwork

        See Also
        --------
        gauge_simple_insert, gauge_simple_remove, gauge_simple_temp,
        gauge_all_canonize
        """
        tn = self if inplace else self.copy()

        gauges_supplied = gauges is not None
        if not gauges_supplied:
            gauges = {}

        # keep conditioned environments separate from raw gauges
        gauges_conditioned = {}
        # track which conditioned gauges are current
        have_conditioned = set()

        if info is None:
            info = {}
        # tensor_gauge_simple_bond adds log10 of removed gauge norms here
        info["exponent"] = 0.0

        if touched_tids is not None:
            touched = oset(
                ix for tid in touched_tids for ix in tn.tensor_map[tid].inds
            )
        else:
            touched = oset(tn._inner_inds)

        check_opt("sweep_order", sweep_order, ("auto", "alternate", "fixed"))
        if sweep_order == "auto" and touched_tids is not None:
            # check beyond the scheduler's initial region
            is_tree = (
                # short-cut (anything with num_bonds >= num_tensors is loopy)
                (tn.num_bonds < tn.num_tensors)
                # else must check inverse explictly due to disconnected tensors
                and (
                    compute_sweep_ranks(
                        nodes=tn.tensor_map,
                        edges=[
                            tuple(tids)
                            for tids in map(tn.ind_map.get, tn._inner_inds)
                            if len(tids) == 2
                        ],
                    )[1]
                )
            )
            sweep_order = "alternate" if is_tree else "fixed"

        # rank bonds outwards from touched tensors, skipping hyper indices
        bond_tid_pairs = [
            tuple(tids)
            for tids in map(tn.ind_map.get, touched)
            if len(tids) == 2
        ]
        sweeper = SweepScheduler(
            nodes=(*(touched_tids or ()), *concat(bond_tid_pairs)),
            edges=bond_tid_pairs,
            # fused bonds may have been removed from ind_map
            key_to_nodes=lambda ix: tn.ind_map.get(ix, ()),
            sweep_order=sweep_order,
        )
        sweeper.touch(touched)

        if progbar:
            import tqdm

            pbar = tqdm.tqdm()
        else:
            pbar = None

        it = 0
        unconverged = True
        compute_diff = (tol > 0.0) or (pbar is not None)

        while unconverged and it < max_iterations:
            # initialize max_sdiff so tensor_gauge_simple_bond tracks changes
            if compute_diff:
                info["max_sdiff"] = -1.0

            for bond_ind in sweeper.sweep():
                try:
                    tida, tidb = tn.ind_map[bond_ind]
                except (KeyError, ValueError):
                    # removed bond or index not shared by exactly two tensors
                    continue

                ta = tn.tensor_map[tida]
                tb = tn.tensor_map[tidb]

                tensor_gauge_simple_bond(
                    ta,
                    tb,
                    gauges,
                    smudge=smudge,
                    power=power,
                    damping=damping,
                    fuse_multibonds=fuse_multibonds,
                    bond_ind=bond_ind,
                    have_conditioned=have_conditioned,
                    gauges_conditioned=gauges_conditioned,
                    renorm=True,
                    info=info,
                    reduce_opts=reduce_opts,
                    compress_opts=compress_opts,
                )

                if equalize_norms:
                    # inverse gauges can change tensor norms
                    tn.strip_exponent(tida)
                    tn.strip_exponent(tidb)

                # keep old conditioned gauge for damping, but mark it outdated
                have_conditioned.discard(bond_ind)
                has_changed = (tol == 0.0) or (info["sdiff"] > tol)
                if has_changed:
                    # update neighbors, joining this sweep if possible
                    sweeper.touch(
                        ix
                        for ix in tn._get_neighbor_inds(bond_ind)
                        if ix in tn._inner_inds
                    )

            if pbar is not None:
                pbar.update()
                pbar.set_description(
                    f"max|dS|={info['max_sdiff']:.2e}, "
                    f"nfact={info['exponent']:.2f}"
                )

            unconverged = (tol == 0.0) or (info["max_sdiff"] > tol)
            it += 1

        # apply accumulated scale to the network
        nfact = info.pop("exponent")
        if equalize_norms:
            tn.exponent += nfact
        else:
            tn.multiply_each_(10 ** (nfact / tn.num_tensors))

        if not gauges_supplied:
            # absorb all bond gauges
            for ix, s in gauges.items():
                t1, t2 = map(tn.tensor_map.__getitem__, tn.ind_map[ix])
                s_1_2 = s**0.5
                t1.multiply_index_diagonal_(ix, s_1_2)
                t2.multiply_index_diagonal_(ix, s_1_2)

        info["iterations"] = it
        # if diffs were never computed (tol == 0.0 and no progbar) report -1.0
        info.setdefault("max_sdiff", -1.0)
        # running diff is just internal bookeeping
        info.pop("sdiff", None)

        return tn

    gauge_all_simple_ = functools.partialmethod(gauge_all_simple, inplace=True)

    def gauge_all_belief_propagation(
        self,
        max_iterations=5,
        tol=0.0,
        *,
        messages=None,
        output_inds=None,
        power=1.0,
        smudge=0.0,
        gauge_power=1.0,
        gauge_smudge=0.0,
        damping=0.0,
        diis=False,
        update="sequential",
        normalize=None,
        distance=None,
        tol_abs=None,
        tol_rolling_diff=None,
        local_convergence=True,
        optimize="auto-hq",
        reduce_opts=None,
        compress_opts=None,
        inplace=False,
        info=None,
        progbar=False,
        **contract_opts,
    ):
        """Gauge all bonds in this tensor network into a symmetric gauge using
        dense 2-norm belief propagation. This is equivalent to simple update
        gauging where the singular values are absorbed equally into both
        tensors finally.

        This is a convenience method for
        :func:`~quimb.tensor.belief_propagation.d2bp.gauge_d2bp`.

        Note the default settings perform a small number of iterations
        sufficient for conditioning a network, but not converging to a fixed
        point suitable for cluster calculations for example.

        Parameters
        ----------
        messages : dict[(str, int), array_like], optional
            The initial messages to use.
        output_inds : set[str], optional
            The indices to consider as output indices of the tensor network.
        power : float, optional
            Condition each message with this power when D2BP inserts it into
            an update contraction. D2BP transforms each square-root message
            eigenvalue ``s = sqrt(max(el, 0))`` to
            ``(s + smudge * max(s)) ** (2 * power)``. D2BP stores the raw
            messages.
        smudge : float, optional
            Add this value to the square-root message spectrum before D2BP
            applies ``power`` and squares the spectrum. It is relative to the
            largest square-root message eigenvalue.
        gauge_power : float, optional
            Condition the converged message spectra with this power when
            computing the final gauging projectors. This tempers the
            environment weight. It is independent of ``power``.
        gauge_smudge : float, optional
            Add this value to the converged square-root message spectra
            before applying ``gauge_power``. It is independent of ``smudge``.
        max_iterations : int, optional
            The maximum number of BP iterations.
        tol : float, optional
            The convergence tolerance for messages.
        damping : float, optional
            The damping parameter to use.
        diis : bool or dict, optional
            Whether to use direct inversion in the iterative subspace.
        update : {'sequential', 'parallel'}, optional
            Whether to update messages sequentially or in parallel.
        normalize : str or callable, optional
            How to normalize messages after each update.
        distance : str or callable, optional
            How to compute the distance between messages.
        tol_abs : float, optional
            The absolute convergence tolerance.
        tol_rolling_diff : float, optional
            The rolling mean convergence tolerance.
        local_convergence : bool, optional
            Whether to allow messages to locally converge.
        optimize : str or PathOptimizer, optional
            The path optimizer to use when contracting messages.
        reduce_opts : dict, optional
            Options supplied when converting squared messages to reduced
            factors.
        compress_opts : dict, optional
            Options supplied when computing the symmetric oblique projectors.
        inplace : bool, optional
            Whether to gauge this tensor network in place.
        info : dict, optional
            Store information about the BP run in this dictionary.
        progbar : bool, optional
            Whether to show a progress bar.
        contract_opts
            Other options supplied to ``cotengra.array_contract``.

        Returns
        -------
        TensorNetwork

        See Also
        --------
        gauge_all_simple
        """
        from .belief_propagation import gauge_d2bp

        return gauge_d2bp(
            self,
            messages=messages,
            output_inds=output_inds,
            power=power,
            smudge=smudge,
            gauge_power=gauge_power,
            gauge_smudge=gauge_smudge,
            max_iterations=max_iterations,
            tol=tol,
            damping=damping,
            diis=diis,
            update=update,
            normalize=normalize,
            distance=distance,
            tol_abs=tol_abs,
            tol_rolling_diff=tol_rolling_diff,
            local_convergence=local_convergence,
            optimize=optimize,
            reduce_opts=reduce_opts,
            compress_opts=compress_opts,
            inplace=inplace,
            info=info,
            progbar=progbar,
            **contract_opts,
        )

    gauge_all_belief_propagation_ = functools.partialmethod(
        gauge_all_belief_propagation,
        inplace=True,
    )

    def gauge_all_random(
        self, max_iterations=1, unitary=True, seed=None, inplace=False
    ):
        """Gauge all the bonds in this network randomly. This is largely for
        testing purposes.
        """
        tn = self if inplace else self.copy()

        if seed is not None:
            seed_rand(seed)

        for _ in range(max_iterations):
            for ix, tids in tn.ind_map.items():
                try:
                    tid1, tid2 = tids
                except (KeyError, ValueError):
                    continue

                t1 = tn.tensor_map[tid1]
                t2 = tn.tensor_map[tid2]

                d = t1.ind_size(ix)

                if unitary:
                    G = rand_uni(d, dtype=get_dtype_name(t1.data))
                    G = do("array", G, like=t1.data)
                    Ginv = dag(G)
                else:
                    G = rand_matrix(d, dtype=get_dtype_name(t1.data))
                    G = do("array", G, like=t1.data)
                    Ginv = do("linalg.inv", G)

                t1.gate_(G, ix)
                t2.gate_(Ginv.T, ix)

        return tn

    gauge_all_random_ = functools.partialmethod(gauge_all_random, inplace=True)

    def gauge_all(self, method="canonize", **gauge_opts):
        """Gauge all bonds in this network using one of several strategies.

        Parameters
        ----------
        method : str, optional
            The method to use for gauging. One of ``"canonize"``,
            ``"simple"``, ``"random"``, ``"bp"``, or
            ``"belief_propagation"``. Default is ``"canonize"``.
        gauge_opts : dict, optional
            Additional keyword arguments to pass to the chosen method.

        See Also
        --------
        gauge_all_canonize, gauge_all_simple, gauge_all_belief_propagation,
        gauge_all_random
        """
        check_opt(
            "method",
            method,
            ("canonize", "simple", "random", "bp", "belief_propagation"),
        )

        if method == "canonize":
            return self.gauge_all_canonize(**gauge_opts)
        if method == "simple":
            return self.gauge_all_simple(**gauge_opts)
        if method in ("bp", "belief_propagation"):
            return self.gauge_all_belief_propagation(**gauge_opts)
        if method == "random":
            return self.gauge_all_random(**gauge_opts)

    gauge_all_ = functools.partialmethod(gauge_all, inplace=True)

    def _gauge_local_tids(
        self,
        tids,
        max_distance=1,
        mode="graphdistance",
        max_iterations="max_distance",
        method="canonize",
        include=None,
        exclude=None,
        **gauge_local_opts,
    ):
        """Iteratively gauge all bonds in the local tensor network defined by
        ``tids`` according to one of several strategies.
        """
        if max_iterations == "max_distance":
            max_iterations = max_distance

        tn_loc = self._select_local_tids(
            tids,
            max_distance=max_distance,
            mode=mode,
            virtual=True,
            include=include,
            exclude=exclude,
        )

        if method == "canonize":
            tn_loc.gauge_all_canonize_(
                max_iterations=max_iterations, **gauge_local_opts
            )
        elif method == "simple":
            tn_loc.gauge_all_simple_(
                max_iterations=max_iterations, **gauge_local_opts
            )
        elif method == "random":
            tn_loc.gauge_all_random_(**gauge_local_opts)
        elif method in ("bp", "belief_propagation"):
            tn_loc.gauge_all_belief_propagation_(
                max_iterations=max_iterations, **gauge_local_opts
            )
        else:
            raise ValueError(f"Unknown method {method}")

        return tn_loc

    def gauge_local(
        self,
        tags,
        which="all",
        max_distance=1,
        max_iterations="max_distance",
        method="canonize",
        inplace=False,
        **gauge_local_opts,
    ):
        """Iteratively gauge all bonds in the tagged sub tensor network
        according to one of several strategies.

        Parameters
        ----------
        tags : str or sequence of str
            The tags defining the initial local region.
        which : {'all', 'any', '!all', '!any'}, optional
            How to select tensors based on ``tags``.
        max_distance : int, optional
            The maximum graph distance from the initial tagged region to
            include.
        max_iterations : int or 'max_distance', optional
            The maximum number of gauging iterations. If ``'max_distance'``,
            use the value of ``max_distance``.
        method : {'canonize', 'simple', 'random', 'bp',
                  'belief_propagation'}, optional
            The gauging strategy to use. ``'bp'`` and
            ``'belief_propagation'`` are aliases.
        inplace : bool, optional
            Whether to gauge this tensor network in place.
        gauge_local_opts
            Additional options supplied to the selected gauging method.

        Returns
        -------
        TensorNetwork
        """
        tn = self if inplace else self.copy()
        tids = self._get_tids_from_tags(tags, which)
        tn._gauge_local_tids(
            tids,
            max_distance=max_distance,
            max_iterations=max_iterations,
            method=method,
            **gauge_local_opts,
        )
        return tn

    gauge_local_ = functools.partialmethod(gauge_local, inplace=True)

    def gauge_simple_insert(
        self,
        gauges,
        remove=False,
        smudge=0.0,
        power=1.0,
        return_gauges="raw",
    ):
        """Insert the simple update style bond gauges found in ``gauges`` if
        they are present in this tensor network. The gauges inserted are also
        returned so that they can be removed later.

        Parameters
        ----------
        gauges : dict[str, array_like]
            The store of bond gauges, the keys being indices and the values
            being the vectors. Only bonds present in this dictionary will be
            gauged.
        remove : bool, optional
            Whether to remove the gauges from the store after inserting them.
        smudge : float, optional
            A small value, relative to the largest gauge value, to add to the
            gauge vectors to avoid singularities when inserting.
        power : float, optional
            A power to raise the gauge vectors to when inserting.
        return_gauges : {"raw", "inverse", None}, optional
            Whether to return the gauge vectors that were applied, their
            inverses, or nothing. The default is ``"raw"``.

        Returns
        -------
        (outer, inner) or None
            If requested, the outer and inner gauge records. Each record
            contains the tensor or tensors, index, and either the gauge vector
            applied or its inverse.
        """
        check_opt(
            "return_gauges",
            return_gauges,
            ("raw", "inverse", None),
        )
        if remove:
            _get = gauges.pop
        else:
            _get = gauges.get
        conditioner = _get_gauge_conditioner(power=power, smudge=smudge)

        # the gauges for each tensor, applied in one call each at the end
        pending = {}

        # absorb outer gauges fully into single tensor
        outer = [] if return_gauges is not None else None
        for ix in self.outer_inds():
            g = _get(ix, None)
            if g is None:
                continue

            g = conditioner(g)

            (t,) = self._inds_get(ix)
            _, inds, gs = pending.setdefault(id(t), (t, [], []))
            inds.append(ix)
            gs.append(g)
            if return_gauges is not None:
                gr = g if return_gauges == "raw" else g**-1
                outer.append((t, ix, gr))

        # absorb inner gauges half and half into both tensors
        inner = [] if return_gauges is not None else None
        for ix in self.inner_inds():
            g = _get(ix, None)
            if g is None:
                continue
            g = g**0.5
            tl, tr = self._inds_get(ix)
            for t in (tl, tr):
                _, inds, gs = pending.setdefault(id(t), (t, [], []))
                inds.append(ix)
                gs.append(g)
            if return_gauges is not None:
                gr = g if return_gauges == "raw" else g**-1
                inner.append(((tl, tr), ix, gr))

        for t, inds, gs in pending.values():
            t.multiply_index_diagonals_(inds, gs)

        if return_gauges is not None:
            return outer, inner

    def gauge_insert(
        self,
        gauges,
        smudge=0.0,
        power=1.0,
        return_gauges=None,
    ):
        """Insert either simple-update gauges or dense 2-norm belief
        propagation messages into this tensor network.

        Parameters
        ----------
        gauges : Mapping[str, array_like] or D2BP
            Simple-update gauge vectors, or a dense 2-norm belief propagation
            instance that supplies boundary messages.
        smudge : float, optional
            Add this relative value to the gauge or square-root message
            spectrum before insertion.
        power : float, optional
            Condition the gauge or square-root message spectrum with this
            power.
        return_gauges : {"raw", "inverse", None}, optional
            Whether to return the factors applied, their inverses, or nothing.
            This method always passes the option on, so the default here is
            ``None`` for both gauge types. The methods it calls keep their own
            defaults: ``"raw"`` for ``gauge_simple_insert`` and ``"inverse"``
            for ``D2BP.gauge_insert``.

        Returns
        -------
        object or None
            The gauge records from the insertion method it calls, if you ask
            for them.
        """
        if isinstance(gauges, collections.abc.Mapping):
            return self.gauge_simple_insert(
                gauges,
                smudge=smudge,
                power=power,
                return_gauges=return_gauges,
            )

        from .belief_propagation.d2bp import D2BP

        if isinstance(gauges, D2BP):
            return gauges.gauge_insert(
                self,
                smudge=smudge,
                power=power,
                return_gauges=return_gauges,
            )

        raise TypeError("`gauges` must be a mapping or a D2BP instance.")

    @staticmethod
    def gauge_simple_remove(outer=None, inner=None):
        """Remove the simple update style bond gauges inserted by
        ``gauge_simple_insert``.

        This method inverts every gauge it receives. Supply the records from
        ``return_gauges="raw"``, not the records from
        ``return_gauges="inverse"``.
        """
        # the inverse gauges for each tensor, applied in one call each
        pending = {}
        while outer:
            t, ix, g = outer.pop()
            _, inds, gs = pending.setdefault(id(t), (t, [], []))
            inds.append(ix)
            gs.append(g**-1)
        while inner:
            (tl, tr), ix, g = inner.pop()
            ginv = g**-1
            for t in (tl, tr):
                _, inds, gs = pending.setdefault(id(t), (t, [], []))
                inds.append(ix)
                gs.append(ginv)
        for t, inds, gs in pending.values():
            t.multiply_index_diagonals_(inds, gs)

    @contextlib.contextmanager
    def gauge_simple_temp(
        self,
        gauges,
        smudge=1e-12,
        power=1.0,
        ungauge_outer=True,
        ungauge_inner=True,
    ):
        """Context manager that temporarily inserts simple update style bond
        gauges into this tensor network, before optionally ungauging them.

        Parameters
        ----------
        self : TensorNetwork
            The TensorNetwork to be gauge-bonded.
        gauges : dict[str, array_like]
            The store of gauge bonds, the keys being indices and the values
            being the vectors. Only bonds present in this dictionary will be
            gauged.
        smudge : float, optional
            A small value, relative to the largest gauge value, to add to the
            gauge vectors to avoid singularities.
        power : float, optional
            A power to raise the gauge vectors to when inserting.
        ungauge_outer : bool, optional
            Whether to ungauge the outer bonds.
        ungauge_inner : bool, optional
            Whether to ungauge the inner bonds.

        Yields
        ------
        outer : list[(Tensor, int, array_like)]
            The tensors, indices and gauges that were performed on outer
            indices.
        inner : list[((Tensor, Tensor), int, array_like)]
            The tensors, indices and gauges that were performed on inner bonds.

        Examples
        --------

            >>> tn = TN_rand_reg(10, 4, 3)
            >>> tn ^ all
            -51371.66630218866

            >>> gauges = {}
            >>> tn.gauge_all_simple_(gauges=gauges)
            >>> len(gauges)
            20

            >>> tn ^ all
            28702551.673767876

            >>> with gauged_bonds(tn, gauges):
            ...     # temporarily insert gauges
            ...     print(tn ^ all)
            -51371.66630218887

            >>> tn ^ all
            28702551.67376789

        """
        outer, inner = self.gauge_simple_insert(
            gauges, smudge=smudge, power=power
        )
        try:
            yield outer, inner
        finally:
            self.gauge_simple_remove(
                outer=outer if ungauge_outer else None,
                inner=inner if ungauge_inner else None,
            )

    def _contract_compressed_tid_sequence(
        self,
        seq,
        *,
        output_inds=None,
        max_bond=None,
        cutoff=1e-10,
        tree_gauge_distance=1,
        canonize_distance=None,
        canonize_opts=None,
        canonize_after_distance=None,
        canonize_after_opts=None,
        gauge_boundary_only=True,
        compress_late=True,
        compress_mode="auto",
        compress_min_size=None,
        compress_span=False,
        compress_matrices=True,
        compress_exclude=None,
        compress_opts=None,
        strip_exponent=False,
        equalize_norms="auto",
        gauges=None,
        gauge_smudge=1e-6,
        callback_pre_contract=None,
        callback_post_contract=None,
        callback_pre_compress=None,
        callback_post_compress=None,
        callback=None,
        preserve_tensor=False,
        progbar=False,
        inplace=False,
    ):
        """Core routine for performing compressed contraction."""
        tn = self if inplace else self.copy()

        # options relating to the compression itself
        compress_opts = ensure_dict(compress_opts)

        if compress_mode == "auto":
            if (tree_gauge_distance == 0) or (gauges is not None):
                compress_mode = "basic"
            else:
                compress_mode = "virtual-tree"
        compress_opts.setdefault("mode", compress_mode)

        if canonize_distance is None:
            canonize_distance = tree_gauge_distance

        if canonize_after_distance is None:
            if compress_mode == "virtual-tree":
                # can avoid resetting the tree gauge
                canonize_after_distance = 0
            elif compress_mode == "basic":
                # do an eager tree guage and reset
                canonize_after_distance = tree_gauge_distance

        if (canonize_distance == -1) and (gauges is None):
            gauges = True
            canonize_distance = 0

        if equalize_norms == "auto":
            # if we are going to extract exponent at end, assume we
            # should do it throughout the computation as well
            equalize_norms = strip_exponent

        if gauges is True:
            gauges = {}
            if gauge_boundary_only:
                data_like = tn._get_any_tensor().data
                gauges = {
                    ix: do(
                        "ones",
                        (tn.ind_size(ix),),
                        dtype=data_like.dtype,
                        like=data_like,
                    )
                    for ix in tn.inner_inds()
                }
            else:
                tn.gauge_all_simple_(
                    gauges=gauges, equalize_norms=equalize_norms
                )

        # the boundary - the set of intermediate tensors
        boundary = oset()

        # options relating to locally canonizing around each compression
        if canonize_distance:
            canonize_opts = ensure_dict(canonize_opts)
            canonize_opts.setdefault("equalize_norms", equalize_norms)
            if gauge_boundary_only:
                canonize_opts["include"] = boundary
            else:
                canonize_opts["include"] = None

        # options relating to canonizing around tensors *after* compression
        if canonize_after_distance:
            canonize_after_opts = ensure_dict(canonize_after_opts)
            if gauge_boundary_only:
                canonize_after_opts["include"] = boundary
            else:
                canonize_after_opts["include"] = None

        def _do_contraction(tid1, tid2):
            """The inner closure that contracts the two tensors identified by
            ``tid1`` and ``tid2``.
            """
            if callback_pre_contract is not None:
                callback_pre_contract(tn, (tid1, tid2))

            # new tensor is now at ``tid2``
            tn._contract_between_tids(
                tid1,
                tid2,
                equalize_norms=equalize_norms,
                gauges=gauges,
            )

            # update the boundary
            boundary.add(tid2)

            if callback_post_contract is not None:
                callback_post_contract(tn, tid2)

            return tid2, tn.tensor_map[tid2]

        # keep track of pairs along the tree - often no point compressing these
        #     (potentially, on some complex graphs, one needs to compress)
        if not compress_span:
            dont_compress_pairs = {frozenset(s[:2]) for s in seq}
        else:
            # else just exclude the next few upcoming contractions, starting
            # with the first
            compress_span = int(compress_span)
            dont_compress_pairs = {
                frozenset(s[:2]) for s in seq[:compress_span]
            }

        def _should_skip_compression(tid1, tid2):
            """The inner closure deciding whether we should compress between
            ``tid1`` and tid2``.
            """
            if (compress_exclude is not None) and (tid2 in compress_exclude):
                # explicitly excluded from compression
                return True

            if frozenset((tid1, tid2)) in dont_compress_pairs:
                # or compressing pair that will be eventually or soon
                # contracted
                return True

            if (
                (not compress_matrices)
                and (len(tn._get_neighbor_tids([tid1])) <= 2)
                and (len(tn._get_neighbor_tids([tid1])) <= 2)
            ):
                # both are effectively matrices
                return True

            if compress_min_size is not None:
                t1, t2 = tn._tids_get(tid1, tid2)
                new_size = t1.size * t2.size
                for ind in t1.bonds(t2):
                    new_size //= t1.ind_size(ind)
                if new_size < compress_min_size:
                    # not going to produce a large tensor so don't bother
                    # compressing
                    return True

        # allow dynamic compresson options based on distance
        if callable(max_bond):
            chi_fn = max_bond
        else:

            def chi_fn(d):
                return max_bond

        if callable(cutoff):
            eps_fn = cutoff
        else:

            def eps_fn(d):
                return cutoff

        def _compress_neighbors(tid, t, d):
            """Inner closure that compresses tensor ``t`` with identifier
            ``tid`` at distance ``d``, with its neighbors.
            """
            chi = chi_fn(d)
            eps = eps_fn(d)

            if max_bond is None and eps == 0.0:
                # skip compression
                return

            for tid_neighb in tn._get_neighbor_tids(tid):
                # first just check for accumulation of small multi-bonds
                t_neighb = tn.tensor_map[tid_neighb]
                tensor_fuse_squeeze(t, t_neighb, gauges=gauges)

                if _should_skip_compression(tid, tid_neighb):
                    continue

                # check for compressing large shared (multi) bonds
                if (chi is None) or bonds_size(t, t_neighb) > chi:
                    if callback_pre_compress is not None:
                        callback_pre_compress(tn, (tid, tid_neighb))

                    tn._compress_between_tids(
                        tid,
                        tid_neighb,
                        max_bond=chi,
                        cutoff=eps,
                        canonize_distance=canonize_distance,
                        canonize_opts=canonize_opts,
                        canonize_after_distance=canonize_after_distance,
                        canonize_after_opts=canonize_after_opts,
                        equalize_norms=equalize_norms,
                        gauges=gauges,
                        gauge_smudge=gauge_smudge,
                        **compress_opts,
                    )

                    if callback_post_compress is not None:
                        callback_post_compress(tn, (tid, tid_neighb))

        num_contractions = len(seq)

        if progbar:
            import tqdm

            max_size = 0.0
            pbar = tqdm.tqdm(total=num_contractions)
        else:
            max_size = pbar = None

        for i in range(num_contractions):
            # tid1 -> tid2 is inwards on the contraction tree, ``d`` is the
            # graph distance from the original region, optional
            tid1, tid2, *maybe_d = seq[i]

            if maybe_d:
                (d,) = maybe_d
            else:
                d = float("inf")

            if compress_span:
                # only keep track of the next few contractions to ignore
                # (note if False whole seq is already excluded)
                for s in seq[i + compress_span - 1 : i + compress_span]:
                    dont_compress_pairs.add(frozenset(s[:2]))

            if compress_late:
                # we compress just before we have to contract involved tensors
                t1, t2 = tn._tids_get(tid1, tid2)
                _compress_neighbors(tid1, t1, d)
                _compress_neighbors(tid2, t2, d)

            tid_new, t_new = _do_contraction(tid1, tid2)

            if progbar:
                new_size = math.log2(t_new.size)
                max_size = max(max_size, new_size)
                pbar.set_description(
                    f"log2[SIZE]: {new_size:.2f}/{max_size:.2f}"
                )
                pbar.update()

            if not compress_late:
                # we compress as soon as we produce a new tensor
                _compress_neighbors(tid_new, t_new, d)

            if callback is not None:
                callback(tn, tid_new)

        if progbar:
            pbar.close()

        if gauges:
            tn.gauge_simple_insert(gauges, remove=True)

        return maybe_unwrap(
            tn,
            preserve_tensor_network=inplace,
            preserve_tensor=preserve_tensor,
            strip_exponent=strip_exponent,
            equalize_norms=equalize_norms,
            output_inds=output_inds,
        )

    def _contract_around_tids(
        self,
        tids,
        seq=None,
        min_distance=0,
        max_distance=None,
        span_opts=None,
        max_bond=None,
        cutoff=1e-10,
        canonize_opts=None,
        **kwargs,
    ):
        """Contract around ``tids``, by following a greedily generated
        spanning tree, and compressing whenever two tensors in the outer
        'boundary' share more than one index.
        """
        if seq is None:
            span_opts = ensure_dict(span_opts)
            seq = self.get_tree_span(
                tids,
                min_distance=min_distance,
                max_distance=max_distance,
                **span_opts,
            )

        canonize_opts = ensure_dict(canonize_opts)
        canonize_opts["exclude"] = oset(
            itertools.chain(canonize_opts.get("exclude", ()), tids)
        )

        return self._contract_compressed_tid_sequence(
            seq,
            max_bond=max_bond,
            cutoff=cutoff,
            compress_exclude=tids,
            **kwargs,
        )

    def contract_around_center(self, **opts):
        tid_center = self.most_central_tid()
        opts.setdefault("span_opts", {})
        opts["span_opts"].setdefault("distance_sort", "min")
        opts["span_opts"].setdefault("ndim_sort", "max")
        return self.copy()._contract_around_tids([tid_center], **opts)

    def contract_around_corner(self, **opts):
        tid_corner = self.least_central_tid()
        opts.setdefault("span_opts", {})
        opts["span_opts"].setdefault("distance_sort", "max")
        opts["span_opts"].setdefault("ndim_sort", "min")
        return self.copy()._contract_around_tids([tid_corner], **opts)

    def contract_around(
        self,
        tags,
        which="all",
        min_distance=0,
        max_distance=None,
        span_opts=None,
        max_bond=None,
        cutoff=1e-10,
        tree_gauge_distance=1,
        canonize_distance=None,
        canonize_opts=None,
        canonize_after_distance=None,
        canonize_after_opts=None,
        gauge_boundary_only=True,
        compress_late=True,
        compress_min_size=None,
        compress_opts=None,
        compress_span=False,
        compress_matrices=True,
        equalize_norms=False,
        gauges=None,
        gauge_smudge=1e-6,
        callback_pre_contract=None,
        callback_post_contract=None,
        callback_pre_compress=None,
        callback_post_compress=None,
        callback=None,
        inplace=False,
        **kwargs,
    ):
        """Perform a compressed contraction inwards towards the tensors
        identified by ``tags``.
        """
        tids = self._get_tids_from_tags(tags, which=which)

        return self._contract_around_tids(
            tids,
            min_distance=min_distance,
            max_distance=max_distance,
            span_opts=span_opts,
            max_bond=max_bond,
            cutoff=cutoff,
            tree_gauge_distance=tree_gauge_distance,
            canonize_distance=canonize_distance,
            canonize_opts=canonize_opts,
            canonize_after_distance=canonize_after_distance,
            canonize_after_opts=canonize_after_opts,
            gauge_boundary_only=gauge_boundary_only,
            compress_late=compress_late,
            compress_min_size=compress_min_size,
            compress_opts=compress_opts,
            compress_span=compress_span,
            compress_matrices=compress_matrices,
            equalize_norms=equalize_norms,
            gauges=gauges,
            gauge_smudge=gauge_smudge,
            callback_pre_contract=callback_pre_contract,
            callback_post_contract=callback_post_contract,
            callback_pre_compress=callback_pre_compress,
            callback_post_compress=callback_post_compress,
            callback=callback,
            inplace=inplace,
            **kwargs,
        )

    contract_around_ = functools.partialmethod(contract_around, inplace=True)

    def contract_compressed(
        self,
        optimize,
        *,
        output_inds=None,
        max_bond="auto",
        cutoff=1e-10,
        tree_gauge_distance=1,
        canonize_distance=None,
        canonize_opts=None,
        canonize_after_distance=None,
        canonize_after_opts=None,
        gauge_boundary_only=True,
        compress_late=None,
        compress_mode="auto",
        compress_min_size=None,
        compress_span=True,
        compress_matrices=True,
        compress_exclude=None,
        compress_opts=None,
        strip_exponent=False,
        equalize_norms="auto",
        gauges=None,
        gauge_smudge=1e-6,
        callback_pre_contract=None,
        callback_post_contract=None,
        callback_pre_compress=None,
        callback_post_compress=None,
        callback=None,
        preserve_tensor=False,
        progbar=False,
        inplace=False,
        **kwargs,
    ):
        """Contract this tensor network using the hyperoptimized approximate
        contraction method introduced in https://arxiv.org/abs/2206.07044.

        Only supports non-hyper tensor networks.

        Parameters
        ----------
        optimize : str, sequence, HyperCompressedOptimizer, ContractionTreeCompressed
            The contraction strategy to use. The options are:

            - str: use the preset strategy with the given name,
            - path_like: use this exact path,
            - ``cotengra.HyperCompressedOptimizer``: find the contraction using
              this optimizer
            - ``cotengra.ContractionTreeCompressed``: use this exact tree

            Note that the strategy should be one that specifically targets
            compressed contraction, paths for exact contraction will likely
            perform badly. See the cotengra documentation for more details.
            Values for ``max_bond`` and ``compress_late`` are inherited from
            the optimizer if possible (and not specified).
        output_inds : sequence of str, optional
            Output indices. Note that hyper indices are not supported and this
            is just for specifying the output order.
        max_bond : "auto", int or None, optional
            The maximum bond dimension to allow during compression.

            - ``"auto"``: try and inherit value from the optimizer, or use
              the current maximum bond dimension squared if not available.
            - int: a specific maximum bond dimension to use.
            - ``None``: no maximum bond dimension (compression still possible
              via cutoff) - not recommended.

        cutoff : float, optional
            The singular value cutoff to use during compression.
        tree_gauge_distance : int, optional
            The distance to 'tree gauge' around a pair of tensors before
            compressing. Depending on if `compress_mode="basic"` this sets
            `canonize_distance` and `canonize_after_distance`.
        canonize_distance : int, optional
            The distance to canonize around a pair of tensors before
            compressing.
        canonize_opts : dict, optional
            Additional keyword arguments to pass to the canonize routine.
        canonize_after_distance : int, optional
            The distance to canonize around a pair of tensors after
            compressing.
        canonize_after_opts : dict, optional
            Additional keyword arguments to pass to the canonize routine after
            compressing.
        gauge_boundary_only : bool, optional
            Whether to only gauge the 'boundary' tensors, that is, intermediate
            tensors.
        compress_late : None or bool, optional
            Whether to compress just before contracting the tensors involved or
            immediately after. Early compression is cheaper and a better
            default especially for contractions beyond planar. Late compression
            leaves more information in the tensors for possibly better quality
            gauging and compression. Whilst the largest tensor ('contraction
            width') is typically unchanged, the total memory and cost can be
            quite a lot higher. By default, this is `None`, which will try and
            inherit the value from the optimizer, else default to False.
        compress_mode : {'auto', 'basic', 'virtual-tree', ...}, optional
            How to compress a pair of tensors. If 'auto', then 'basic' is used
            if `tree_gauge_distance=0` or `gauges` are supplied, otherwise
            'virtual-tree' is used. See `_compress_between_tids` for other
            valid options.
        compress_min_size : int, optional
            Skip compressing a pair of tensors if their contraction would yield
            a tensor smaller than this size.
        compress_opts : dict, optional
            Additional keyword arguments to pass to the core pariwise
            compression routine.
        compress_span : bool or int, optional
            Whether to compress between tensors that are going to be
            contracted. If an `int`, this specifies that if two tensors will be
            contracted in the next `compress_span` contractions, then their
            bonds should be compressed.
        compress_matrices : bool, optional
            Whether to compress pairs of tensors that are effectively matrices.
        compress_exclude : set[int], optional
            An explicit set of tensor ids to exclude from compression.
        strip_exponent : bool, optional
            Whether the strip an overall exponent, log10, from the *final*
            contraction. If a TensorNetwork is returned, this exponent is
            accumulated in the `exponent` attribute. If a Tensor or scalar is
            returned, the exponent is returned separately.
        equalize_norms : bool or "auto", optional
             Whether to equalize the norms of the tensors *during* the
            contraction. By default ("auto") this follows `strip_exponent`.
            The overall scaling is accumulated, log10, into `tn.exponent`. If
            `True`, at the end this exponent is redistributed. If a float,
            this is the target norm to equalize tensors to, e.g. `1.0`, and the
            exponent is *not* redistributed, which is useful in the case that
            the non-log value is beyond standard precision.
        gauges : dict[str, array_like], optional
            If supplied, use simple update style gauges during the contraction.
            The keys should be indices and the values singular value vectors.
            Only bonds present in this dictionary will be gauged.
        gauge_smudge : float, optional
            If using simple update style gauging, add a small value relative
            to the largest singular value to avoid singularities.
        callback_pre_contract : callable, optional
            A function to call before contracting a pair of tensors. It should
            have signature `fn(tn, (tid1, tid2))`.
        callback_post_contract : callable, optional
            A function to call after contracting a pair of tensors. It should
            have signature `fn(tn, tid)`.
        callback_pre_compress : callable, optional
            A function to call before compressing a pair of tensors. It should
            have signature `fn(tn, (tid1, tid2))`.
        callback_post_compress : callable, optional
            A function to call after compressing a pair of tensors. It should
            have signature `fn(tn, (tid1, tid2))`.
        callback : callable, optional
            A function to call after each full step of contraction and
            compressions. It should have signature `fn(tn, tid)`.
        preserve_tensor : bool, optional
            If `True`, return a Tensor object even if it represents a scalar.
            Ignore if `inplace=True`, in which case a TensorNetwork is always
            returned.
        progbar : bool, optional
            Whether to show a progress bar.
        inplace : bool, optional
            Whether to perform the contraction inplace.
        kwargs : dict, optional
            Additional keyword passed to `_contract_compressed_tid_sequence`.
        """
        import cotengra as ctg

        if isinstance(optimize, (str, ctg.PathOptimizer, ctg.ContractionTree)):
            tree = self.contraction_tree(optimize, output_inds=output_inds)

            if not isinstance(tree, ctg.ContractionTreeCompressed):
                warnings.warn(
                    "The contraction tree is not a compressed one, "
                    "this may be very inefficient."
                )

            # try and get the settings the tree was optimized with respect to
            minimize = tree.get_default_objective()
            if max_bond == "auto":
                max_bond = getattr(minimize, "chi", "auto")
            if compress_late is None:
                compress_late = getattr(minimize, "compress_late", None)

            path = tree.get_path()
        else:
            # assume explicit path
            path = self.contraction_path(optimize, output_inds=output_inds)

        if max_bond == "auto":
            max_bond = self.max_bond() ** 2
        if compress_late is None:
            compress_late = False

        # generate the list of merges (tid1 -> tid2)
        tids = list(self.tensor_map)
        seq = []
        for i, j in path:
            if i > j:
                i, j = j, i

            tid2 = tids.pop(j)
            tid1 = tids.pop(i)
            tids.append(tid2)

            seq.append((tid1, tid2))

        return self._contract_compressed_tid_sequence(
            seq=seq,
            max_bond=max_bond,
            cutoff=cutoff,
            output_inds=output_inds,
            tree_gauge_distance=tree_gauge_distance,
            canonize_distance=canonize_distance,
            canonize_opts=canonize_opts,
            canonize_after_distance=canonize_after_distance,
            canonize_after_opts=canonize_after_opts,
            gauge_boundary_only=gauge_boundary_only,
            compress_late=compress_late,
            compress_mode=compress_mode,
            compress_min_size=compress_min_size,
            compress_opts=compress_opts,
            compress_span=compress_span,
            compress_matrices=compress_matrices,
            compress_exclude=compress_exclude,
            strip_exponent=strip_exponent,
            equalize_norms=equalize_norms,
            gauges=gauges,
            gauge_smudge=gauge_smudge,
            callback_pre_contract=callback_pre_contract,
            callback_post_contract=callback_post_contract,
            callback_pre_compress=callback_pre_compress,
            callback_post_compress=callback_post_compress,
            callback=callback,
            preserve_tensor=preserve_tensor,
            progbar=progbar,
            inplace=inplace,
            **kwargs,
        )

    contract_compressed_ = functools.partialmethod(
        contract_compressed, inplace=True
    )

    def new_bond(self, tags1, tags2, **opts):
        """Inplace addition of a dummmy (size 1) bond between the single
        tensors specified by by ``tags1`` and ``tags2``.

        Parameters
        ----------
        tags1 : sequence of str
            Tags identifying the first tensor.
        tags2 : sequence of str
            Tags identifying the second tensor.
        opts
            Supplied to :func:`~quimb.tensor.tensor_core.new_bond`.

        See Also
        --------
        new_bond
        """
        (tid1,) = self._get_tids_from_tags(tags1, which="all")
        (tid2,) = self._get_tids_from_tags(tags2, which="all")
        new_bond(self.tensor_map[tid1], self.tensor_map[tid2], **opts)

    def _cut_between_tids(self, tid1, tid2, left_ind, right_ind):
        TL, TR = self.tensor_map[tid1], self.tensor_map[tid2]
        (bnd,) = bonds(TL, TR)
        TL.reindex_({bnd: left_ind})
        TR.reindex_({bnd: right_ind})

    def cut_between(self, left_tags, right_tags, left_ind, right_ind):
        """Cut the bond between the tensors specified by ``left_tags`` and
        ``right_tags``, giving them the new inds ``left_ind`` and
        ``right_ind`` respectively.
        """
        (tid1,) = self._get_tids_from_tags(left_tags)
        (tid2,) = self._get_tids_from_tags(right_tags)
        self._cut_between_tids(tid1, tid2, left_ind, right_ind)

    def cut_bond(self, bond, new_left_ind=None, new_right_ind=None):
        """Cut the bond index specified by ``bond`` between the tensors it
        connects. Use ``cut_between`` for control over which tensor gets which
        new index ``new_left_ind``  or ``new_right_ind``. The index must
        connect exactly two tensors.

        Parameters
        ----------
        bond : str
            The index to cut.
        new_left_ind : str, optional
            The new index to give to the left tensor (lowest ``tid`` value).
        new_right_ind : str, optional
            The new index to give to the right tensor (highest ``tid`` value).
        """
        tid1, tid2 = sorted(self.ind_map[bond])
        tl, tr = self._tids_get(tid1, tid2)
        if new_left_ind is None:
            new_left_ind = rand_uuid()
        if new_right_ind is None:
            new_right_ind = rand_uuid()
        tl.reindex_({bond: new_left_ind})
        tr.reindex_({bond: new_right_ind})
        return new_left_ind, new_right_ind

    def drape_bond_between(
        self,
        tagsa,
        tagsb,
        tags_target,
        left_ind=None,
        right_ind=None,
        inplace=False,
    ):
        r"""Take the bond(s) connecting the tensors tagged at ``tagsa`` and
        ``tagsb``, and 'drape' it through the tensor tagged at ``tags_target``,
        effectively adding an identity tensor between the two and contracting
        it with the third::

             ┌─┐    ┌─┐      ┌─┐     ┌─┐
            ─┤A├─Id─┤B├─    ─┤A├─┐ ┌─┤B├─
             └─┘    └─┘      └─┘ │ │ └─┘
                         left_ind│ │right_ind
                 ┌─┐     -->     ├─┤
                ─┤C├─           ─┤D├─
                 └┬┘             └┬┘     where D = C ⊗ Id
                  │               │

        This increases the size of the target tensor by ``d**2``, and
        disconnects the tensors at ``tagsa`` and ``tagsb``.

        Parameters
        ----------
        tagsa : str or sequence of str
            The tag(s) identifying the first tensor.
        tagsb : str or sequence of str
            The tag(s) identifying the second tensor.
        tags_target : str or sequence of str
            The tag(s) identifying the target tensor.
        left_ind : str, optional
            The new index to give to the left tensor.
        right_ind : str, optional
            The new index to give to the right tensor.
        inplace : bool, optional
            Whether to perform the draping inplace.

        Returns
        -------
        TensorNetwork
        """
        # TODO: tids version?
        tn = self if inplace else self.copy()

        ta = tn[tagsa]
        tb = tn[tagsb]
        _, bix, _ = tensor_make_single_bond(ta, tb)
        d = ta.ind_size(bix)

        if left_ind is None:
            left_ind = rand_uuid()
        if left_ind != bix:
            ta.reindex_({bix: left_ind})

        if right_ind is None:
            right_ind = rand_uuid()
        elif right_ind == left_ind:
            raise ValueError("right_ind cannot be the same as left_ind")
        if right_ind != bix:
            tb.reindex_({bix: right_ind})

        t_target = tn[tags_target]
        t_target.new_ind_pair_with_identity_(left_ind, right_ind, d)

        return tn

    drape_bond_between_ = functools.partialmethod(
        drape_bond_between, inplace=True
    )

    def isel(self, selectors, inplace=False):
        """Select specific values for some dimensions/indices of this tensor
        network, thereby removing them.

        Parameters
        ----------
        selectors : dict[str, int or slice or "r"]
            Mapping of index(es) to which value to take. The values can be:

            - int: select a specific value for that index.
            - slice: select a range of values for that index.
            - "r": contract a random vector in.

        inplace : bool, optional
            Whether to select inplace or not.

        Returns
        -------
        TensorNetwork

        See Also
        --------
        Tensor.isel
        """
        tn = self if inplace else self.copy()

        for tid in oset_union(map(self.ind_map.__getitem__, selectors)):
            tn.tensor_map[tid].isel_(selectors)

        return tn

    isel_ = functools.partialmethod(isel, inplace=True)

    def sum_reduce(self, ind, inplace=False):
        """Sum over the index ``ind`` of this tensor network, removing it. This
        is like contracting a vector of ones in, or marginalizing a classical
        probability distribution.

        Parameters
        ----------
        ind : str
            The index to sum over.
        inplace : bool, optional
            Whether to perform the reduction inplace.
        """
        tn = self if inplace else self.copy()
        (t,) = tn._inds_get(ind)
        t.sum_reduce_(ind)
        return tn

    sum_reduce_ = functools.partialmethod(sum_reduce, inplace=True)

    def vector_reduce(self, ind, v, inplace=False):
        """Contract the vector ``v`` with the index ``ind`` of this tensor
        network, removing it.

        Parameters
        ----------
        ind : str
            The index to contract.
        v : array_like
            The vector to contract with.
        inplace : bool, optional
            Whether to perform the reduction inplace.

        Returns
        -------
        TensorNetwork
        """
        tn = self if inplace else self.copy()
        (t,) = tn._inds_get(ind)
        t.vector_reduce_(ind, v)
        return tn

    vector_reduce_ = functools.partialmethod(vector_reduce, inplace=True)

    def cut_iter(self, *inds):
        """Cut and iterate over one or more indices in this tensor network.
        Each network yielded will have that index removed, and the sum of all
        networks will equal the original network. This works by iterating over
        the product of all combinations of each bond supplied to ``isel``.
        As such, the number of networks produced is exponential in the number
        of bonds cut.

        Parameters
        ----------
        inds : sequence of str
            The bonds to cut.

        Yields
        ------
        TensorNetwork


        Examples
        --------

        Here we'll cut the two extra bonds of a cyclic MPS and sum the
        contraction of the resulting 49 OBC MPS norms:

            >>> psi = MPS_rand_state(10, bond_dim=7, cyclic=True)
            >>> norm = psi.H & psi
            >>> bnds = bonds(norm[0], norm[-1])
            >>> sum(tn ^ all for tn in norm.cut_iter(*bnds))
            1.0

        See Also
        --------
        TensorNetwork.isel, TensorNetwork.cut_between
        """
        ranges = [range(self.ind_size(ix)) for ix in inds]
        for which in itertools.product(*ranges):
            selector = dict(zip(inds, which))
            yield self.isel(selector)

    def insert_operator(self, A, where1, where2, tags=None, inplace=False):
        r"""Insert an operator on the bond between the specified tensors,
        e.g.::

              |   |              |   |
            --1---2--    ->    --1-A-2--
              |                  |

        Parameters
        ----------
        A : array
            The operator to insert.
        where1 : str, sequence of str, or int
            The tags defining the 'left' tensor.
        where2 : str, sequence of str, or int
            The tags defining the 'right' tensor.
        tags : str or sequence of str
            Tags to add to the new operator's tensor.
        inplace : bool, optional
            Whether to perform the insertion inplace.
        """
        tn = self if inplace else self.copy()

        d = A.shape[0]

        T1, T2 = tn[where1], tn[where2]
        (bnd,) = bonds(T1, T2)
        db = T1.ind_size(bnd)

        if d != db:
            raise ValueError(
                f"This operator has dimension {d} but needs dimension {db}."
            )

        # reindex one tensor, and add a new A tensor joining the bonds
        nbnd = rand_uuid()
        T2.reindex_({bnd: nbnd})
        TA = Tensor(A, inds=(bnd, nbnd), tags=tags)
        tn |= TA

        return tn

    insert_operator_ = functools.partialmethod(insert_operator, inplace=True)

    def _insert_gauge_tids(
        self,
        U,
        tid1,
        tid2,
        Uinv=None,
        tol=1e-10,
        bond=None,
    ):
        t1, t2 = self._tids_get(tid1, tid2)

        if bond is None:
            (bond,) = t1.bonds(t2)

        if Uinv is None:
            Uinv = do("linalg.inv", U)

            # if we get wildly larger inverse due to singular U, try pseudo-inv
            if vdot(Uinv, Uinv) / vdot(U, U) > 1 / tol:
                Uinv = do("linalg.pinv", U, rcond=tol**0.5)

            # if still wildly larger inverse raise an error
            if vdot(Uinv, Uinv) / vdot(U, U) > 1 / tol:
                raise np.linalg.LinAlgError("Ill conditioned inverse.")

        t1.gate_(Uinv.T, bond)
        t2.gate_(U, bond)

    def insert_gauge(self, U, where1, where2, Uinv=None, tol=1e-10):
        """Insert the gauge transformation ``U^-1 @ U`` into the bond between
        the tensors, ``T1`` and ``T2``, defined by ``where1`` and ``where2``.
        The resulting tensors at those locations will be ``T1 @ U^-1`` and
        ``U @ T2``.

        Parameters
        ----------
        U : array
            The gauge to insert.
        where1 : str, sequence of str, or int
            Tags defining the location of the 'left' tensor.
        where2 : str, sequence of str, or int
            Tags defining the location of the 'right' tensor.
        Uinv : array
            The inverse gauge, ``U @ Uinv == Uinv @ U == eye``, to insert.
            If not given will be calculated using :func:`numpy.linalg.inv`.
        """
        (tid1,) = self._get_tids_from_tags(where1, which="all")
        (tid2,) = self._get_tids_from_tags(where2, which="all")
        self._insert_gauge_tids(U, tid1, tid2, Uinv=Uinv, tol=tol)

    # ----------------------- contracting the network ----------------------- #

    def contract_tags(
        self,
        tags,
        which="any",
        output_inds=None,
        optimize=None,
        get=None,
        backend=None,
        strip_exponent=False,
        equalize_norms="auto",
        check_zero=False,
        preserve_tensor=False,
        inplace=False,
        **contract_opts,
    ):
        """Contract the tensors that match any or all of ``tags``.

        Parameters
        ----------
        tags : sequence of str
            The list of tags to filter the tensors by. Use ``all`` or ``...``
            (``Ellipsis``) to contract all tensors.
        which : {'all', 'any'}
            Whether to require matching all or any of the tags.
        output_inds : sequence of str, optional
            The indices to specify as outputs of the contraction. If not given,
            and the tensor network has no hyper-indices, these are computed
            automatically as every index appearing once.
        optimize : str, PathOptimizer, ContractionTree or path_like, optional
            The contraction path optimization strategy to use.

            - ``None``: use the default strategy,
            - ``str``: use the preset strategy with the given name,
            - ``cotengra.HyperOptimizer``: find the contraction using this
              optimizer, supports slicing,
            - ``opt_einsum.PathOptimizer``: find the path using this optimizer.
            - ``cotengra.ContractionTree``: use this exact tree, supports
              slicing,
            - ``path_like``: use this exact path.

            Contraction with ``cotengra`` might be a bit more efficient but the
            main reason would be to handle sliced contraction automatically.
        get : str, optional
            What to return. If:

            * ``None`` (the default) - return the resulting scalar or Tensor.
            * ``'expression'`` - return a callbable expression that performs
              the contraction and operates on the raw arrays.
            * ``'tree'`` - return the ``cotengra.ContractionTree`` describing
              the contraction in detail.
            * ``'path'`` - return the raw 'path' as a list of tuples.
            * ``'symbol-map'`` - return the dict mapping indices to 'symbols'
              (single unicode letters) used internally by ``cotengra``
            * ``'path-info'`` - return the ``opt_einsum.PathInfo`` path object
              with detailed information such as flop cost. The symbol-map is
              also added to the ``quimb_symbol_map`` attribute.

        backend : {'auto', 'numpy', 'jax', 'cupy', 'tensorflow', ...}, optional
            Which backend to use to perform the contraction. Supplied to
            `cotengra`.
        strip_exponent : bool, optional
            Whether the strip an overall exponent, log10, from the *final*
            contraction. If a TensorNetwork is returned, this exponent is
            accumulated in the `exponent` attribute. If a Tensor or scalar is
            returned, the exponent is returned separately.
        equalize_norms : bool or "auto", optional
            Whether to equalize the norms of the tensors *during* the
            contraction. By default ("auto") this follows `strip_exponent`.
        check_zero : bool, optional
            If ``True``, when stripping the exponent or equalizing norms,
            check for exactly zero tensors, so that an exactly zero result is
            returned as a zero mantissa with exponent ``0.0`` rather than
            ``nan``. Off by default to avoid data dependent branching when
            tracing and computing gradients etc.
        preserve_tensor : bool, optional
            Whether to return a tensor regardless of whether the output object
            is a scalar (has no indices) or not.
        inplace : bool, optional
            Whether to perform the contraction inplace.
        contract_opts
            Passed to :func:`~quimb.tensor.tensor_core.tensor_contract`.

        Returns
        -------
        TensorNetwork, Tensor or scalar
            The result of the contraction, still a ``TensorNetwork`` if the
            contraction was only partial.

        See Also
        --------
        contract, contract_cumulative
        """
        tn, tagged_ts = self.partition_tensors(
            tags,
            which=which,
            inplace=inplace,
        )

        if not tagged_ts:
            raise ValueError(
                "No tags were found - nothing to contract. "
                "(Change this to a no-op maybe?)"
            )

        if equalize_norms == "auto":
            # if we are going to extract exponent at end, assume we
            # should do it throughout the computation as well
            equalize_norms = strip_exponent

        # whether we should let tensor_contract return a raw scalar
        preserve_tensor = preserve_tensor or inplace or (tn.num_tensors >= 1)

        if (tn.num_tensors == 0) and (not inplace):
            # nothing left to hold the exponent, so include it in the result
            base_exponent = tn.exponent
        else:
            base_exponent = None

        t = tensor_contract(
            *tagged_ts,
            output_inds=output_inds,
            optimize=optimize,
            get=get,
            backend=backend,
            strip_exponent=equalize_norms,
            exponent=base_exponent,
            check_zero=check_zero,
            preserve_tensor=preserve_tensor,
            **contract_opts,
        )

        if equalize_norms:
            # exponent already returned separately
            t, exponent = t
        elif strip_exponent:
            # explicitly remove exponent now
            if isinstance(t, Tensor):
                tnorm = t.norm()
            else:
                # already scalar
                tnorm = do("abs", t)

            if check_zero and tnorm == 0.0:
                # exact zero, leave unscaled
                exponent = 0.0
            else:
                t /= tnorm
                exponent = do("log10", tnorm)
        else:
            exponent = None

        if (tn.num_tensors == 0) and (not inplace):
            # contracted all down to single tensor or scalar -> return it
            # (apart from if inplace -> we want to keep the tensor network)
            if exponent is not None:
                if strip_exponent:
                    # return separately
                    return t, exponent

                # scale by stripped exponent directly
                t = t * 10**exponent

            return t

        tn.add_tensor(t, virtual=True)

        if exponent is not None:
            # scale by stripped exponent lazily
            tn.exponent += exponent

        return tn

    contract_tags_ = functools.partialmethod(contract_tags, inplace=True)

    def contract(
        self,
        tags=...,
        output_inds=None,
        optimize=None,
        get=None,
        max_bond=None,
        strip_exponent=False,
        equalize_norms="auto",
        check_zero=False,
        preserve_tensor=False,
        backend=None,
        inplace=False,
        **kwargs,
    ):
        """Contract some, or all, of the tensors in this network. This method
        dispatches to ``contract_tags``, ``contract_structured``, or
        ``contract_compressed`` based on the various arguments.

        Parameters
        ----------
        tags : sequence of str, all, or Ellipsis, optional
            Any tensors with any of these tags will be contracted. Use ``all``
            or ``...`` (``Ellipsis``) to contract all tensors. ``...`` will try
            and use a 'structured' contract method if possible.
        output_inds : sequence of str, optional
            The indices to specify as outputs of the contraction. If not given,
            and the tensor network has no hyper-indices, these are computed
            automatically as every index appearing once. If the network has
            hyper-indices, `output_inds` must be specified.
        optimize : str, PathOptimizer, ContractionTree or path_like, optional
            The contraction path optimization strategy to use.

            - ``None``: use the default strategy,
            - ``str``: use the preset strategy with the given name,
            - ``cotengra.HyperOptimizer``: find the contraction using this
              optimizer, supports slicing,
            - ``opt_einsum.PathOptimizer``: find the path using this optimizer.
            - ``cotengra.ContractionTree``: use this exact tree, supports
              slicing,
            - ``path_like``: use this exact path.

            Contraction with ``cotengra`` might be a bit more efficient but the
            main reason would be to handle sliced contraction automatically.
        get : str, optional
            What to return. If:

            - ``None`` (the default) - return the resulting scalar or Tensor.
            - ``'expression'`` - return a callbable expression that performs
              the contraction and operates on the raw arrays.
            - ``'tree'`` - return the ``cotengra.ContractionTree`` describing
              the contraction in detail.
            - ``'path'`` - return the raw 'path' as a list of tuples.
            - ``'symbol-map'`` - return the dict mapping indices to 'symbols'
              (single unicode letters) used internally by ``cotengra``
            - ``'path-info'`` - return the ``opt_einsum.PathInfo`` path object
              with detailed information such as flop cost. The symbol-map is
              also added to the ``quimb_symbol_map`` attribute.

        strip_exponent : bool, optional
            Whether the strip an overall exponent, log10, from the *final*
            contraction. If a TensorNetwork is returned, this exponent is
            accumulated in the `exponent` attribute. If a Tensor or scalar is
            returned, the exponent is returned separately.
        equalize_norms : bool, float or "auto", optional
            Whether to equalize the norms of the tensors *during* the
            contraction, accumulating the scale in an exponent. By default
            ("auto") this follows `strip_exponent`. A float sets the norm of
            each intermediate tensor, except for a single full contraction,
            which only uses it as ``True``.
        check_zero : bool, optional
            If ``True``, when stripping the exponent or equalizing norms,
            check for exactly zero tensors, so that an exactly zero result is
            returned as a zero mantissa with exponent ``0.0`` rather than
            ``nan``. Off by default to avoid data dependent branching when
            tracing and computing gradients etc.
        preserve_tensor : bool, optional
            Whether to return a tensor regardless of whether the output object
            is a scalar (has no indices) or not.
        backend : {'auto', 'numpy', 'jax', 'cupy', 'tensorflow', ...}, optional
            Which backend to use to perform the contraction. Supplied to
            `cotengra`.
        inplace : bool, optional
            Whether to perform the contraction inplace. If ``True`` and all
            tensors are being contracted, this forces the return type to
            be preserved as a ``TensorNetwork``.
        kwargs
            Passed to :func:`~quimb.tensor.tensor_core.tensor_contract`,
            :meth:`~quimb.tensor.tensor_core.TensorNetwork.contract_compressed`
            .

        Returns
        -------
        TensorNetwork, Tensor or scalar
            The result of the contraction, still a ``TensorNetwork`` if the
            contraction was only partial or `inplace=True` was used.

        See Also
        --------
        contract_tags, contract_cumulative
        """
        # for visibility we put these in the function signature
        kwargs["output_inds"] = output_inds
        kwargs["optimize"] = optimize
        kwargs["get"] = get
        kwargs["backend"] = backend
        kwargs["preserve_tensor"] = preserve_tensor
        kwargs["equalize_norms"] = equalize_norms

        all_tags = (tags is all) or (tags is ...)

        if max_bond is not None:
            if not all_tags:
                raise NotImplementedError
            if kwargs.pop("get", None) is not None:
                raise NotImplementedError
            if kwargs.pop("backend", None) is not None:
                raise NotImplementedError
            if check_zero:
                raise NotImplementedError(
                    "check_zero is not yet supported for compressed "
                    "contraction."
                )

            return self.contract_compressed(
                max_bond=max_bond,
                strip_exponent=strip_exponent,
                inplace=inplace,
                **kwargs,
            )

        # this checks whether certain TN classes have a manually specified
        #     contraction pattern (e.g. 1D along the line)
        if self._CONTRACT_STRUCTURED and (
            (tags is ...) or isinstance(tags, slice)
        ):
            return self.contract_structured(
                tags,
                strip_exponent=strip_exponent,
                check_zero=check_zero,
                inplace=inplace,
                **kwargs,
            )

        # contracting everything to single output
        if all_tags and not inplace:
            del kwargs["equalize_norms"]
            if equalize_norms == "auto":
                equalize_norms = strip_exponent
            # a single contraction can only rescale while contracting
            equalize_norms = bool(equalize_norms)

            out = tensor_contract(
                *self.tensor_map.values(),
                strip_exponent=strip_exponent or equalize_norms,
                exponent=self.exponent,
                check_zero=check_zero,
                **kwargs,
            )
            if equalize_norms and not strip_exponent and get is None:
                # fold the stripped exponent back in
                out, exponent = out
                out = out * 10**exponent
            return out

        # contract some or all tensors, but keeping tensor network
        return self.contract_tags(
            tags,
            strip_exponent=strip_exponent,
            check_zero=check_zero,
            inplace=inplace,
            **kwargs,
        )

    contract_ = functools.partialmethod(contract, inplace=True)

    def contract_cumulative(
        self,
        tags_seq,
        output_inds=None,
        strip_exponent=False,
        equalize_norms="auto",
        check_zero=False,
        preserve_tensor=False,
        inplace=False,
        **contract_opts,
    ):
        """Cumulative contraction of tensor network. Contract the first set of
        tags, then that set with the next set, then both of those with the next
        and so forth. Could also be described as an manually ordered
        contraction of all tags in ``tags_seq``.

        Parameters
        ----------
        tags_seq : sequence of sequence of str
            The list of tag-groups to cumulatively contract.
        output_inds : sequence of str, optional
            The indices to specify as outputs of the contraction. If not given,
            and the tensor network has no hyper-indices, these are computed
            automatically as every index appearing once.
        strip_exponent : bool, optional
            Whether the strip an overall exponent, log10, from the *final*
            contraction. If a TensorNetwork is returned, this exponent is
            accumulated in the `exponent` attribute. If a Tensor or scalar is
            returned, the exponent is returned separately.
        equalize_norms : bool or "auto", optional
            Whether to equalize the norms of the tensors *during* the
            contraction. By default ("auto") this follows `strip_exponent`.
        check_zero : bool, optional
            If ``True``, when stripping the exponent or equalizing norms,
            check for exactly zero tensors, so that an exactly zero result is
            returned as a zero mantissa with exponent ``0.0`` rather than
            ``nan``. Off by default to avoid data dependent branching when
            tracing and computing gradients etc.
        preserve_tensor : bool, optional
            Whether to return a tensor regardless of whether the output object
            is a scalar (has no indices) or not.
        inplace : bool, optional
            Whether to perform the contraction inplace.
        contract_opts
            Passed to :func:`~quimb.tensor.tensor_core.tensor_contract`.

        Returns
        -------
        TensorNetwork, Tensor or scalar
            The result of the contraction, still a ``TensorNetwork`` if the
            contraction was only partial.

        See Also
        --------
        contract, contract_tags
        """
        tn = self if inplace else self.copy()
        c_tags = oset()

        if equalize_norms == "auto":
            # if we are going to extract exponent at end, assume we
            # should do it throughout the computation as well
            equalize_norms = strip_exponent

        for tags in tags_seq:
            # accumulate tags from each contractions
            c_tags |= tags_to_oset(tags)

            # peform the next contraction
            tn.contract_tags_(
                c_tags,
                which="any",
                equalize_norms=equalize_norms,
                check_zero=check_zero,
                **contract_opts,
            )

            if tn.num_tensors == 1:
                # nothing more to contract
                break

        return maybe_unwrap(
            tn,
            preserve_tensor_network=inplace,
            preserve_tensor=preserve_tensor,
            strip_exponent=strip_exponent,
            equalize_norms=equalize_norms,
            output_inds=output_inds,
            check_zero=check_zero,
        )

    def contraction_path(
        self,
        optimize=None,
        output_inds=None,
        **kwargs,
    ):
        """Compute the contraction path, a sequence of (int, int), for
        the contraction of this entire tensor network using strategy
        ``optimize``.

        Parameters
        ----------
        optimize : str, PathOptimizer, ContractionTree or path_like, optional
            The contraction path optimization strategy to use.

            - ``None``: use the default strategy,
            - ``str``: use the preset strategy with the given name,
            - ``cotengra.HyperOptimizer``: find the contraction using this
              optimizer, supports slicing,
            - ``opt_einsum.PathOptimizer``: find the path using this optimizer.
            - ``cotengra.ContractionTree``: use this exact tree, supports
              slicing,
            - ``path_like``: use this exact path.

        output_inds : sequence of str, optional
            The indices to specify as outputs of the contraction. If not given,
            and the tensor network has no hyper-indices, these are computed
            automatically as every index appearing once.
        kwargs : dict, optional
            Passed to :func:`cotengra.array_contract_path`.

        Returns
        -------
        list[tuple[int, int]]
        """
        inputs, shapes = zip(*((t.inds, t.shape) for t in self))
        return array_contract_path(
            inputs,
            output=output_inds,
            shapes=shapes,
            optimize=optimize,
            **kwargs,
        )

    def contraction_info(
        self,
        optimize=None,
        output_inds=None,
        **kwargs,
    ):
        """Compute the ``opt_einsum.PathInfo`` object describing the
        contraction of this entire tensor network using strategy ``optimize``.
        Note any sliced indices will be ignored.

        Parameters
        ----------
        optimize : str, PathOptimizer, ContractionTree or path_like, optional
            The contraction path optimization strategy to use.

            - ``None``: use the default strategy,
            - ``str``: use the preset strategy with the given name,
            - ``cotengra.HyperOptimizer``: find the contraction using this
              optimizer, supports slicing,
            - ``opt_einsum.PathOptimizer``: find the path using this optimizer.
            - ``cotengra.ContractionTree``: use this exact tree, supports
              slicing,
            - ``path_like``: use this exact path.

        output_inds : sequence of str, optional
            The indices to specify as outputs of the contraction. If not given,
            and the tensor network has no hyper-indices, these are computed
            automatically as every index appearing once.
        kwargs : dict, optional
            Passed to :func:`cotengra.array_contract_tree`.

        Returns
        -------
        opt_einsum.PathInfo
        """
        inputs, shapes = zip(*((t.inds, t.shape) for t in self))
        return array_contract_pathinfo(
            inputs,
            output=output_inds,
            shapes=shapes,
            optimize=optimize,
            **kwargs,
        )

    def contraction_tree(
        self,
        optimize=None,
        output_inds=None,
        **kwargs,
    ):
        """Return the :class:`cotengra.ContractionTree` corresponding to
        contracting this entire tensor network with strategy ``optimize``.

        Parameters
        ----------
        optimize : str, PathOptimizer, ContractionTree or path_like, optional
            The contraction path optimization strategy to use.

            - ``None``: use the default strategy,
            - ``str``: use the preset strategy with the given name,
            - ``cotengra.HyperOptimizer``: find the contraction using this
              optimizer, supports slicing,
            - ``opt_einsum.PathOptimizer``: find the path using this optimizer.
            - ``cotengra.ContractionTree``: use this exact tree, supports
              slicing,
            - ``path_like``: use this exact path.

        output_inds : sequence of str, optional
            The indices to specify as outputs of the contraction. If not given,
            and the tensor network has no hyper-indices, these are computed
            automatically as every index appearing once.
        kwargs : dict, optional
            Passed to :func:`cotengra.array_contract_tree`.

        Returns
        -------
        cotengra.ContractionTree
        """
        inputs, shapes = zip(*((t.inds, t.shape) for t in self))
        return array_contract_tree(
            inputs,
            output=output_inds,
            shapes=shapes,
            optimize=optimize,
            **kwargs,
        )

    def contraction_width(self, optimize=None, **contract_opts):
        """Compute the 'contraction width' of this tensor network. This
        is defined as log2 of the maximum tensor size produced during the
        contraction sequence. If every index in the network has dimension 2
        this corresponds to the maximum rank tensor produced.
        """
        tree = self.contraction_tree(optimize, **contract_opts)
        return tree.contraction_width()

    def contraction_cost(self, optimize=None, **contract_opts):
        """Compute the 'contraction cost' of this tensor network. This
        is defined as log10 of the total number of scalar operations during the
        contraction sequence.
        """
        tree = self.contraction_tree(optimize, **contract_opts)
        return tree.contraction_cost()

    def __rshift__(self, tags_seq):
        """Overload of '>>' for TensorNetwork.contract_cumulative."""
        return self.contract_cumulative(tags_seq)

    def __irshift__(self, tags_seq):
        """Overload of '>>=' for inplace TensorNetwork.contract_cumulative."""
        return self.contract_cumulative(tags_seq, inplace=True)

    def __xor__(self, tags):
        """Overload of '^' for TensorNetwork.contract."""
        return self.contract(tags)

    def __ixor__(self, tags):
        """Overload of '^=' for inplace TensorNetwork.contract."""
        return self.contract(tags, inplace=True)

    def __matmul__(self, other):
        """Overload "@" to mean full contraction with another network."""
        return TensorNetwork((self, other)) ^ ...

    def as_network(self, virtual=True):
        """Matching method (for ensuring object is a tensor network) to
        :meth:`~quimb.tensor.tensor_core.Tensor.as_network`, which simply
        returns ``self`` if ``virtual=True``.
        """
        return self if virtual else self.copy()

    def aslinearoperator(
        self,
        left_inds,
        right_inds,
        ldims=None,
        rdims=None,
        backend=None,
        optimize=None,
    ):
        """View this ``TensorNetwork`` as a
        :class:`~quimb.tensor.tensor_core.TNLinearOperator`.
        """
        return TNLinearOperator(
            self,
            left_inds,
            right_inds,
            ldims,
            rdims,
            optimize=optimize,
            backend=backend,
        )

    @functools.wraps(tensor_split)
    def split(self, left_inds, right_inds=None, **split_opts):
        """Decompose this tensor network across a bipartition of outer indices.

        This method matches ``Tensor.split`` by converting to a
        ``TNLinearOperator`` first. Note unless an iterative method is passed
        to ``method``, the full dense tensor will be contracted.
        """
        if right_inds is None:
            oix = self.outer_inds()
            right_inds = tuple(ix for ix in oix if ix not in left_inds)
        T = self.aslinearoperator(left_inds, right_inds)
        return T.split(**split_opts)

    def trace(self, left_inds, right_inds, **contract_opts):
        """Trace over ``left_inds`` joined with ``right_inds``"""
        tn = self.reindex(dict(zip(left_inds, right_inds)))
        return tn.contract_tags(..., **contract_opts)

    def to_dense(self, *inds_seq, to_qarray=False, **contract_opts):
        """Convert this network into an dense array, with a single dimension
        for each of inds in ``inds_seqs``. E.g. to convert several sites
        into a density matrix: ``TN.to_dense(('k0', 'k1'), ('b0', 'b1'))``.
        """
        tags = contract_opts.pop("tags", all)
        t = self.contract(
            tags,
            output_inds=tuple(concat(inds_seq)),
            preserve_tensor=True,
            **contract_opts,
        )
        return t.to_dense(*inds_seq, to_qarray=to_qarray)

    to_qarray = functools.partialmethod(to_dense, to_qarray=True)

    def compute_reduced_factor(
        self,
        side,
        left_inds,
        right_inds,
        gauges=None,
        gauge_smudge=0.0,
        gauge_power=1.0,
        optimize="auto-hq",
        contract_opts=None,
        reduce_opts=None,
        **kwargs,
    ):
        """Compute either the left or right 'reduced factor' of this tensor
        network. I.e., view as an operator, ``X``, mapping ``left_inds`` to
        ``right_inds`` and compute ``L`` or ``R`` such that ``X = U_R @ R`` or
        ``X = L @ U_L``, with ``U_R`` and ``U_L`` unitary operators that are
        not computed. Only ``dag(X) @ X`` or ``X @ dag(X)`` is contracted,
        which is generally cheaper than contracting ``X`` itself.

        Parameters
        ----------
        self : TensorNetwork
            The tensor network to compute the reduced factor of.
        side : {'left', 'right'}
            Whether to compute the left or right reduced factor. If 'right'
            then ``dag(X) @ X`` is contracted, otherwise ``X @ dag(X)``.
        left_inds : sequence of str
            The indices forming the left side of the operator.
        right_inds : sequence of str
            The indices forming the right side of the operator.
        gauges : Mapping[str, array_like] or D2BP, optional
            Simple-update gauge vectors, or a dense 2-norm belief propagation
            instance that supplies its messages as squared environments. This
            method absorbs vector gauges into a copy of the local tensor
            network. It puts conditioned gauges on the contracted boundary,
            and raw square roots on the internal and open indices.
            BP messages are inserted directly between the bra and ket,
            without square-root factorization.
        gauge_smudge : float, optional
            For simple-update gauges, add this relative value before this
            method applies ``gauge_power``. For D2BP messages, add it to the
            square-root message spectrum.
        gauge_power : float, optional
            Condition the contracted boundary environments with this power.
        optimize : str or PathOptimizer, optional
            How to optimize the contraction of the squared operator. Note any
            value in ``contract_opts`` will take precedence over this.
        contract_opts : dict, optional
            Options to pass to
            :meth:`~quimb.tensor.tensor_core.TensorNetwork.to_dense`.
        reduce_opts : dict, optional
            Options to pass to :func:`squared_op_to_reduced_factor`, for
            example ``method="cholesky"``.
        kwargs
            Extra keyword arguments are combined into `contract_opts`, though
            existing items in `contract_opts` take precedence over `kwargs`.


        Returns
        -------
        array_like
        """
        check_opt("side", side, ("left", "right"))

        contract_opts = kwargs | ensure_dict(contract_opts)
        contract_opts.setdefault("optimize", optimize)

        reduce_opts = ensure_dict(reduce_opts)

        if left_inds is None:
            right_inds = tags_to_oset(right_inds)
            left_inds = self._outer_inds - right_inds
        elif isinstance(left_inds, str):
            left_inds = (left_inds,)

        if right_inds is None:
            left_inds = tags_to_oset(left_inds)
            right_inds = self._outer_inds - left_inds
        elif isinstance(right_inds, str):
            right_inds = (right_inds,)

        d0 = self.inds_size(left_inds)
        d1 = self.inds_size(right_inds)

        if side == "right":
            # form dag(X) @ X --> left_inds are contracted
            ixmap = {ix: rand_uuid() for ix in right_inds}
            lix = ixmap.values()
            rix = ixmap.keys()
            env_inds = left_inds
            open_inds = right_inds
        else:  # 'left'
            # form X @ dag(X) --> right_inds are contracted
            ixmap = {ix: rand_uuid() for ix in left_inds}
            lix = ixmap.keys()
            rix = ixmap.values()
            env_inds = right_inds
            open_inds = left_inds

        # note: problem is hermitian but we still need to get
        # lix and rix correct way round for blocksparse arrays

        tn = self
        bra_map = dict(ixmap)
        environment_tensors = []
        if gauges:
            from .belief_propagation.d2bp import D2BP

            if isinstance(gauges, collections.abc.Mapping):
                # use diagonal simple update style gauges as environment
                tn = self.copy()
                conditioner = _get_gauge_conditioner(
                    power=gauge_power,
                    smudge=gauge_smudge,
                )

                for ix in tn.ind_map:
                    g = gauges.get(ix, None)
                    if g is None:
                        continue
                    if ix in env_inds:
                        # 'external' index, possibly condition
                        g = conditioner(g)
                        (t,) = tn._inds_get(ix)
                        t.multiply_index_diagonal_(ix, g)
                    elif ix in open_inds:
                        # 'output' index, treat as one side of bond
                        (t,) = tn._inds_get(ix)
                        t.multiply_index_diagonal_(ix, g**0.5)
                    else:
                        # 'inner' index, absorb equally
                        tl, tr = tn._inds_get(ix)
                        # TODO: just mult g**1 into one side?
                        g = g**0.5
                        tl.multiply_index_diagonal_(ix, g)
                        tr.multiply_index_diagonal_(ix, g)

            elif isinstance(gauges, D2BP):
                # use belief propagation messages as environment
                for ix in env_inds:
                    (tid,) = self.ind_map[ix]
                    try:
                        m = gauges.get_message(
                            (ix, tid),
                            power=gauge_power,
                            smudge=gauge_smudge,
                        )
                    except KeyError:
                        # output indices have no associated message
                        continue

                    bix = rand_uuid()
                    bra_map[ix] = bix
                    environment_tensors.append(Tensor(m, inds=(bix, ix)))

            else:
                raise TypeError(
                    "`gauges` must be a mapping or a D2BP instance."
                )

        # contract to dense array
        # operator messages use the usual outer-leg conjugation phases
        bra = tn.reindex(bra_map).conj()
        tnd = bra & tn
        for tm in environment_tensors:
            tnd |= tm
        XX = tnd.to_dense(lix, rix, **contract_opts)

        return squared_op_to_reduced_factor(
            XX,
            d0,
            d1,
            right=(side == "right"),
            **reduce_opts,
        )

    def insert_projectors_between_regions(
        self,
        ltags,
        rtags,
        Pl,
        Pr,
        *,
        left_inds=None,
        right_inds=None,
        bond_ind=None,
        left_dims=None,
        right_dims=None,
        select_which="any",
        new_tags=None,
        new_ltags=None,
        new_rtags=None,
        inplace=False,
    ):
        r"""Insert a pair of already computed 'projector' arrays between two
        tensor-network regions::

            A──A───B──B           A──A─╮     ╭─B──B
            │  │   │  │    -->    │  │ Pl━━━Pr |  |
            A──A───B──B           A──A─╯  :  ╰─B──B
                : :                       :
                : right_inds              bond_ind
            left_inds

        The projectors should use the fused order specified by ``left_inds``
        and ``right_inds`` respectively. By default, these are equal and
        calculated by `bonds` called on the two regions. The left projector
        should have shape ``(d, new_bond_dim)`` and the right projector shape
        ``(new_bond_dim, d)``, where ``d`` is the product of the respective
        index dimensions. The projectors can also be supplied unfused, with
        one axis per index instead of the single fused axis.

        Parameters
        ----------
        ltags : sequence of str
            The tags of the tensors in the left region.
        rtags : sequence of str
            The tags of the tensors in the right region.
        Pl : array_like
            The left projector, with the fused original bonds as its first
            dimension and the new bond as its second dimension, or unfused
            with one axis per index in ``left_inds`` and then the new bond.
        Pr : array_like
            The right projector, with the new bond as its first dimension and
            the fused original bonds as its second dimension, or unfused with
            the new bond and then one axis per index in ``right_inds``.
        left_inds : sequence of str, optional
            The ordered indices of the left region to connect to the left
            projector, `Pl`. Calculated automatically as the bonds connecting
            the two regions by default.
        right_inds : sequence of str, optional
            The ordered indices of the right region to connect to the right
            projector, `Pr`. If not supplied, assumed to match ``left_inds``.
        left_dims : sequence of int, optional
            The dimensions of the left indices, ordered as they are fused in
            ``Pl``. They are discovered automatically by default.
        right_dims : sequence of int, optional
            The dimensions of the right indices, ordered as they are fused in
            ``Pr``. They are discovered automatically by default.
        select_which : {'any', 'all'}, optional
            How to select the regions based on the tags, see
            :meth:`~quimb.tensor.tensor_core.TensorNetwork.select`.
        new_tags : str or sequence of str, optional
            The tag(s) to add to both new projector tensors.
        new_ltags : str or sequence of str, optional
            The tag(s) to add to only the new left projector tensor.
        new_rtags : str or sequence of str, optional
            The tag(s) to add to only the new right projector tensor.
        bond_ind : str, optional
            The index to use for the new bond between the projectors. A random
            index is generated by default.
        inplace : bool, optional
            Whether to perform the insertion in-place.

        Returns
        -------
        TensorNetwork
            The tensor network with the projectors inserted.

        See Also
        --------
        insert_compressor_between_regions, compute_oblique_projectors
        """
        tn = self if inplace else self.copy()

        ltn = tn.select(ltags, which=select_which)
        rtn = tn.select(rtags, which=select_which)

        if left_inds is None:
            left_inds = bonds(ltn, rtn)

        if right_inds is None:
            right_inds = left_inds

        if left_dims is None:
            left_dims = tuple(ltn.ind_size(ix) for ix in left_inds)

        if right_dims is None:
            right_dims = tuple(rtn.ind_size(ix) for ix in right_inds)

        if bond_ind is None:
            bond_ind = rand_uuid()

        # projectors with one axis per index are already unfused
        if do("ndim", Pl) == 2:
            Pl = unfuse(Pl, axis=0, axis_dims=left_dims)
        if do("ndim", Pr) == 2:
            Pr = unfuse(Pr, axis=1, axis_dims=right_dims)

        # cut the original bonds
        new_lix = [rand_uuid() for _ in left_inds]
        new_rix = [rand_uuid() for _ in right_inds]
        ltn.reindex_(dict(zip(left_inds, new_lix)))
        rtn.reindex_(dict(zip(right_inds, new_rix)))

        # add the projectors as tagged tensors
        new_tags = tags_to_oset(new_tags)
        new_ltags = new_tags | tags_to_oset(new_ltags)
        new_rtags = new_tags | tags_to_oset(new_rtags)
        tn |= Tensor(Pl, inds=(*new_lix, bond_ind), tags=new_ltags)
        tn |= Tensor(Pr, inds=(bond_ind, *new_rix), tags=new_rtags)

        return tn

    insert_projectors_between_regions_ = functools.partialmethod(
        insert_projectors_between_regions, inplace=True
    )

    def insert_compressor_between_regions(
        self,
        ltags,
        rtags,
        max_bond=None,
        cutoff=1e-10,
        mode="oblique",
        max_bond_oversample="auto",
        select_which="any",
        insert_into=None,
        new_tags=None,
        new_ltags=None,
        new_rtags=None,
        bond_ind=None,
        gauges=None,
        gauge_smudge=0.0,
        gauge_power=1.0,
        optimize="auto-hq",
        contract_opts=None,
        reduce_opts=None,
        compress_opts=None,
        inplace=False,
        **kwargs,
    ):
        """Compute and insert a pair of 'oblique' projection tensors (see for
        example https://arxiv.org/abs/1905.02351) that effectively compresses
        between two regions of the tensor network. Useful for various
        approximate contraction methods such as HOTRG and CTMRG.

        Parameters
        ----------
        ltags : sequence of str
            The tags of the tensors in the left region.
        rtags : sequence of str
            The tags of the tensors in the right region.
        max_bond : int or None, optional
            The maximum bond dimension to use for the compression (i.e. shared
            by the two projection tensors). If ``None`` then the maximum
            is controlled by ``cutoff``.
        cutoff : float, optional
            The cutoff to use for the compression.
        mode : {"oblique", "nystrom"}, optional
            How to compute the projectors.
        select_which : {'any', 'all'}, optional
            How to select the regions based on the tags, see
            :meth:`~quimb.tensor.tensor_core.TensorNetwork.select`.
        insert_into : TensorNetwork, optional
            If given, insert the new tensors into this tensor network, assumed
            to have the same relevant indices as ``self``.
        new_tags : str or sequence of str, optional
            The tag(s) to add to both the new tensors.
        new_ltags : str or sequence of str, optional
            The tag(s) to add to the new left projection tensor.
        new_rtags : str or sequence of str, optional
            The tag(s) to add to the new right projection tensor.
        gauges : Mapping[str, array_like] or D2BP, optional
            Simple-update gauge vectors to absorb into copies of the local
            regions, or a dense 2-norm belief propagation instance that
            supplies its messages as boundary environments when this method
            constructs the projectors.
        gauge_smudge : float, optional
            Add this value to the boundary environments before this method
            constructs the projectors. It is relative to the largest gauge or
            square-root message eigenvalue.
        gauge_power : float, optional
            Condition the contracted boundary environments with this power.
        optimize : str or PathOptimizer, optional
            How to optimize the contraction of the projection tensors. Note any
            value in ``contract_opts`` will take precedence over this.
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
            Whether perform the insertion in-place. If ``insert_into`` is
            supplied then this doesn't matter, and that tensor network will
            be modified and returned.
        kwargs
            Extra keyword arguments are combined into `compress_opts`, though
            existing items in `compress_opts` take precedence over `kwargs`.

        Returns
        -------
        TensorNetwork

        See Also
        --------
        insert_projectors_between_regions, compute_reduced_factor, select
        """
        contract_opts = ensure_dict(contract_opts)
        contract_opts.setdefault("optimize", optimize)

        compress_opts = kwargs | ensure_dict(compress_opts)
        if compress_opts.pop("absorb", "both") != "both":
            raise NotImplementedError("Only `absorb=both` supported.")
        compress_opts.setdefault("max_bond", max_bond)
        compress_opts.setdefault("cutoff", cutoff)

        reduce_opts = ensure_dict(reduce_opts)

        if bond_ind is None:
            bond_ind = rand_uuid()

        tn = self if (inplace or (insert_into is not None)) else self.copy()

        # get views of the left and right regions - 'X' and 'Y'
        ltn = tn.select(ltags, which=select_which, virtual=False)
        rtn = tn.select(rtags, which=select_which, virtual=False)

        if (mode == "nystrom") and gauges:
            # nystrom does not use compute_reduced_factor
            (ltn | rtn).gauge_insert(
                gauges,
                smudge=gauge_smudge,
                power=gauge_power,
                return_gauges=None,
            )

        # get the connecting indices and corresponding sizes
        bix = bonds(ltn, rtn)
        bix_sizes = [ltn.ind_size(ix) for ix in bix]

        if mode == "nystrom":
            # only use
            lix = [ix for ix in ltn.outer_inds() if ix not in bix]
            rix = [ix for ix in rtn.outer_inds() if ix not in bix]
            dbond = prod(bix_sizes)
            dleft = prod(map(ltn.ind_size, lix))
            dright = prod(map(rtn.ind_size, rix))
            current_rank = min(dbond, dleft, dright)
            # if current_rank <= max_bond:
            # mode = "oblique"

        if mode == "oblique":
            # contract the reduced factors
            Rl = ltn.compute_reduced_factor(
                side="right",
                left_inds=None,
                right_inds=bix,
                gauges=gauges,
                gauge_smudge=gauge_smudge,
                gauge_power=gauge_power,
                contract_opts=contract_opts,
                reduce_opts=reduce_opts,
            )
            Rr = rtn.compute_reduced_factor(
                side="left",
                left_inds=bix,
                right_inds=None,
                gauges=gauges,
                gauge_smudge=gauge_smudge,
                gauge_power=gauge_power,
                contract_opts=contract_opts,
                reduce_opts=reduce_opts,
            )

            # unfuse here for max compat with block sparse array
            Rl = unfuse(Rl, axis=1, axis_dims=bix_sizes)
            Rr = unfuse(Rr, axis=0, axis_dims=bix_sizes)

            # then form the 'oblique' projectors
            Pl, Pr = compute_oblique_projectors(Rl, Rr, **compress_opts)

        elif mode == "nystrom":
            from .decomp import ldmul, rdmul, svd_truncated
            from .tensor_builder import rand_tensor

            max_bond = min(current_rank, max_bond)

            if callable(max_bond_oversample):
                max_bond_oversample = max_bond_oversample(max_bond)
            elif max_bond_oversample == "auto":
                max_bond_oversample = max(max_bond * 2, max_bond + 20)

            ixbl = rand_uuid()
            for ix in lix:
                ltn |= rand_tensor(
                    shape=(max_bond_oversample, ltn.ind_size(ix)),
                    inds=(ixbl, ix),
                    dist="rademacher",
                )
            tml = ltn.contract(
                all,
                output_inds=(ixbl, *bix),
                **contract_opts,
            )

            ixbr = rand_uuid()
            for ix in rix:
                rtn |= rand_tensor(
                    shape=(rtn.ind_size(ix), max_bond_oversample),
                    inds=(ix, ixbr),
                    dist="rademacher",
                )
            tmr = rtn.contract(
                all,
                output_inds=(*bix, ixbr),
                **contract_opts,
            )

            Ml = tml.to_dense((ixbl,), bix)
            Mr = tmr.to_dense(bix, (ixbr,))

            U, s, VH = svd_truncated(Ml @ Mr, absorb=None, **compress_opts)
            sqi = s**-0.5
            Pl = Mr @ rdmul(dag(VH), sqi)
            Pr = ldmul(sqi, dag(U)) @ Ml
        else:
            raise ValueError(f"mode `{mode}` is invalid.")

        target = insert_into if insert_into is not None else tn
        return target.insert_projectors_between_regions(
            ltags,
            rtags,
            Pl,
            Pr,
            left_inds=bix,
            right_inds=bix,
            left_dims=bix_sizes,
            right_dims=bix_sizes,
            select_which=select_which,
            new_tags=new_tags,
            new_ltags=new_ltags,
            new_rtags=new_rtags,
            bond_ind=bond_ind,
            inplace=True,
        )

    insert_compressor_between_regions_ = functools.partialmethod(
        insert_compressor_between_regions, inplace=True
    )

    @functools.wraps(tensor_network_distance)
    def distance(self, *args, **kwargs):
        return tensor_network_distance(self, *args, **kwargs)

    distance_normalized = functools.partialmethod(distance, normalized=True)

    def fit(
        self,
        tn_target,
        method="als",
        tol=1e-9,
        inplace=False,
        progbar=False,
        **fitting_opts,
    ):
        r"""Optimize the entries of this tensor network with respect to a least
        squares fit of ``tn_target`` which should have the same outer indices.
        Depending on ``method`` this calls
        :func:`~quimb.tensor.tensor_core.tensor_network_fit_als` or
        :func:`~quimb.tensor.tensor_core.tensor_network_fit_autodiff`. The
        quantity minimized is:

        .. math::

            D(A, B)
            = | A - B |_{\mathrm{fro}}
            = \mathrm{Tr} [(A - B)^{\dagger}(A - B)]^{1/2}
            = ( \langle A | A \rangle - 2 \mathrm{Re} \langle A | B \rangle|
            + \langle B | B \rangle ) ^{1/2}

        Parameters
        ----------
        tn_target : TensorNetwork
            The target tensor network to try and fit the current one to.
        method : {'als', 'autodiff', 'tree'}, optional
            How to perform the fitting. The options are:

            - 'als': alternating least squares (ALS) optimization,
            - 'autodiff': automatic differentiation optimization,
            - 'tree': ALS where the fitted tensor network has a tree structure
              and thus a canonical form can be utilized for much greater
              efficiency and stability.

            Generally ALS is better for simple geometries, autodiff better for
            complex ones. Tree best if the tensor network has a tree structure.
        tol : float, optional
            The target norm distance.
        inplace : bool, optional
            Update the current tensor network in place.
        progbar : bool, optional
            Show a live progress bar of the fitting process.
        fitting_opts
            Supplied to either
            :func:`~quimb.tensor.tensor_core.tensor_network_fit_als`,
            :func:`~quimb.tensor.tensor_core.tensor_network_fit_autodiff`, or
            :func:`~quimb.tensor.tensor_core.tensor_network_fit_tree`.

        Returns
        -------
        tn_opt : TensorNetwork
            The optimized tensor network.

        See Also
        --------
        tensor_network_fit_als, tensor_network_fit_autodiff,
        tensor_network_fit_tree, tensor_network_distance,
        tensor_network_1d_compress
        """
        fitting_opts["tol"] = tol
        fitting_opts["inplace"] = inplace
        fitting_opts["progbar"] = progbar

        tn_target = tn_target.as_network()

        if method == "als":
            return tensor_network_fit_als(self, tn_target, **fitting_opts)
        if method == "autodiff":
            return tensor_network_fit_autodiff(self, tn_target, **fitting_opts)
        elif method == "tree":
            return tensor_network_fit_tree(self, tn_target, **fitting_opts)
        else:
            raise ValueError(
                f"Unrecognized method {method}. Should be one of: "
                "{'als', 'autodiff', 'tree'}."
            )

    fit_ = functools.partialmethod(fit, inplace=True)

    # --------------- information about indices and dimensions -------------- #

    @property
    def tags(self):
        return oset(self.tag_map)

    def all_inds(self):
        """Return a tuple of all indices in this network."""
        return tuple(self.ind_map)

    def ind_size(self, ind):
        """Find the size of ``ind``."""
        tid = next(iter(self.ind_map[ind]))
        return self.tensor_map[tid].ind_size(ind)

    def inds_size(self, inds):
        """Return the total size of dimensions corresponding to ``inds``."""
        return prod(map(self.ind_size, inds))

    def ind_sizes(self):
        """Get dict of each index mapped to its size."""
        return {i: self.ind_size(i) for i in self.ind_map}

    def inner_inds(self):
        """Tuple of interior indices, assumed to be any indices that appear
        twice or more (this only holds generally for non-hyper tensor
        networks).
        """
        return tuple(self._inner_inds)

    def outer_inds(self):
        """Tuple of exterior indices, assumed to be any lone indices (this only
        holds generally for non-hyper tensor networks).
        """
        return tuple(self._outer_inds)

    def outer_dims_inds(self):
        """Get the 'outer' pairs of dimension and indices, i.e. as if this
        tensor network was fully contracted.
        """
        return tuple((self.ind_size(i), i) for i in self._outer_inds)

    def outer_size(self):
        """Get the total size of the 'outer' indices, i.e. as if this tensor
        network was fully contracted.
        """
        return self.inds_size(self._outer_inds)

    def get_multibonds(
        self,
        include=None,
        exclude=None,
    ):
        """Get a dict of 'multibonds' in this tensor network, i.e. groups of
        two or more indices that appear on exactly the same tensors and thus
        could be fused, for example.

        Parameters
        ----------
        include : sequence of str, optional
            Only consider these indices, by default all indices.
        exclude : sequence of str, optional
            Ignore these indices, by default the outer indices of this TN.

        Returns
        -------
        dict[tuple[str], tuple[int]]
            A dict mapping the tuple of indices that could be fused to the
            tuple of tensor ids they appear on.
        """
        if include is None:
            include = self.ind_map
        if exclude is None:
            exclude = self._outer_inds

        seen = collections.defaultdict(list)
        for ix in include:
            tids = self.ind_map[ix]

            # outer bonds should always be kept separate
            if ix not in exclude:
                seen[tuple(sorted(tids))].append(ix)

        return {tuple(ixs): tids for tids, ixs in seen.items() if len(ixs) > 1}

    def get_hyperinds(self, output_inds=None):
        """Get a tuple of all 'hyperinds', defined as those indices which don't
        appear exactly twice on either the tensors *or* in the 'outer' (i.e.
        output) indices.

        Note the default set of 'outer' indices is calculated as only those
        indices that appear once on the tensors, so these likely need to be
        manually specified, otherwise, for example, an index that appears on
        two tensors *and* the output will incorrectly be identified as
        non-hyper.

        Parameters
        ----------
        output_inds : None, str or sequence of str, optional
            The outer or output index or indices. If not specified then taken
            as every index that appears only once on the tensors (and thus
            non-hyper).

        Returns
        -------
        tuple[str]
            The tensor network hyperinds.
        """
        if output_inds is None:
            output_inds = set(self.outer_inds())
        else:
            output_inds = tags_to_oset(output_inds)

        return tuple(
            ix
            for ix, tids in self.ind_map.items()
            if (len(tids) + int(ix in output_inds)) != 2
        )

    def compute_contracted_inds(self, *tids, output_inds=None):
        """Get the indices describing the tensor contraction of tensors
        corresponding to ``tids``.
        """
        if output_inds is None:
            output_inds = self._outer_inds

        # number of times each index appears on tensors
        freqs = frequencies(concat(self.tensor_map[tid].inds for tid in tids))

        return tuple(
            ix
            for ix, c in freqs.items()
            if
            # ind also appears elsewhere -> keep
            (c != len(self.ind_map[ix]))
            or
            # explicitly in output -> keep
            (ix in output_inds)
        )

    def squeeze(
        self,
        fuse=False,
        include=None,
        exclude=None,
        inplace=False,
    ):
        """Drop singlet bonds and dimensions from this tensor network. If
        ``fuse=True`` also fuse all multibonds between tensors.

        Parameters
        ----------
        fuse : bool, optional
            Whether to fuse multibonds between tensors as well as squeezing.
        include : sequence of str, optional
            Only squeeze these indices, by default all indices.
        exclude : sequence of str, optional
            Ignore these indices, by default the outer indices of this TN.
        inplace : bool, optional
            Whether to perform the squeeze and optional fuse inplace.

        Returns
        -------
        TensorNetwork
        """
        tn = self if inplace else self.copy()

        for t in tn:
            t.squeeze_(include=include, exclude=exclude)

        if fuse:
            tn.fuse_multibonds_(include=include, exclude=exclude)

        return tn

    squeeze_ = functools.partialmethod(squeeze, inplace=True)

    def isometrize(self, method="qr", allow_no_left_inds=False, inplace=False):
        """Project every tensor in this network into an isometric form,
        assuming they have ``left_inds`` marked.

        Parameters
        ----------
        method : str, optional
            The method used to generate the isometry. The options are:

            - "qr": use the Q factor of the QR decomposition of ``x`` with the
              constraint that the diagonal of ``R`` is positive.
            - "svd": uses ``U @ VH`` of the SVD decomposition of ``x``. This is
              useful for finding the 'closest' isometric matrix to ``x``, such
              as when it has been expanded with noise etc. But is less stable
              for differentiation / optimization.
            - "exp": use the matrix exponential of ``x - dag(x)``, first
              completing ``x`` with zeros if it is rectangular. This is a good
              parametrization for optimization, but more expensive for
              non-square ``x``.
            - "cayley": use the Cayley transform of ``x - dag(x)``, first
              completing ``x`` with zeros if it is rectangular. This is a good
              parametrization for optimization (one the few compatible with
              `HIPS/autograd` e.g.), but more expensive for non-square ``x``.
            - "householder": use the Householder reflection method directly.
              This requires that the backend implements
              "linalg.householder_product".
            - "torch_householder": use the Householder reflection method
              directly, using the ``torch_householder`` package. This requires
              that the package is installed and that the backend is
              ``"torch"``. This is generally the best parametrizing method for
              "torch" if available.
            - "mgs": use a python implementation of the modified Gram Schmidt
              method directly. This is slow if not compiled but a useful
              reference.

            Not all backends support all methods or differentiating through all
            methods.
        allow_no_left_inds : bool, optional
            If ``True`` then allow tensors with no ``left_inds`` to be
            left alone, rather than raising an error.
        inplace : bool, optional
            If ``True`` then perform the operation in-place.

        Returns
        -------
        TensorNetwork
        """
        tn = self if inplace else self.copy()
        for t in tn:
            if t.left_inds is None:
                if allow_no_left_inds:
                    continue
                raise ValueError(
                    "The tensor {} doesn't have left indices "
                    "marked using the `left_inds` attribute."
                )
            t.isometrize_(method=method)
        return tn

    isometrize_ = functools.partialmethod(isometrize, inplace=True)
    unitize = deprecated(isometrize, "unitize", "isometrize")
    unitize_ = deprecated(isometrize_, "unitize_", "isometrize_")

    def randomize(self, dtype=None, seed=None, inplace=False, **randn_opts):
        """Randomize every tensor in this TN - see
        :meth:`quimb.tensor.tensor_core.Tensor.randomize`.

        Parameters
        ----------
        dtype : {None, str}, optional
            The data type of the random entries. If left as the default
            ``None``, then the data type of the current array will be used.
        seed : None or int, optional
            Seed for the random number generator.
        inplace : bool, optional
            Whether to perform the randomization inplace, by default ``False``.
        randn_opts
            Supplied to :func:`~quimb.gen.rand.randn`.

        Returns
        -------
        TensorNetwork
        """
        tn = self if inplace else self.copy()

        if seed is not None:
            seed_rand(seed)

        for t in tn:
            t.randomize_(dtype=dtype, **randn_opts)

        return tn

    randomize_ = functools.partialmethod(randomize, inplace=True)

    def strip_exponent(self, tid_or_tensor, value=None, check_zero=False):
        """Scale the elements of tensor corresponding to ``tid`` so that the
        norm of the array is some value, which defaults to ``1``. The log of
        the scaling factor, base 10, is then accumulated in the ``exponent``
        attribute.

        Parameters
        ----------
        tid : str or Tensor
            The tensor identifier or actual tensor.
        value : None or float, optional
            The value to scale the norm of the tensor to.
        check_zero : bool, optional
            Whether to check if the tensor has zero norm and in that case do
            nothing, since the `exponent` would be -inf. Off by default to
            avoid data dependent computational graphs when tracing and
            computing gradients etc.
        """
        if (value is None) or (value is True):
            value = 1.0

        if isinstance(tid_or_tensor, Tensor):
            t = tid_or_tensor
        else:
            t = self.tensor_map[tid_or_tensor]

        stripped_factor = t.norm() / value

        if check_zero and (stripped_factor == 0.0):
            return

        t.modify(apply=lambda data: data / stripped_factor)
        self.exponent = self.exponent + do("log10", stripped_factor)

    def distribute_exponent(self, new_exponent=0.0):
        """Distribute the exponent ``p`` of this tensor network (i.e.
        corresponding to ``tn * 10**p``) equally among all tensors.

        Parameters
        ----------
        new_exponent : float, optional
            The target exponent, by default ``0.0``, meaning the tensor network
            is 'scaled' by a trivial factor of ``10**0 = 1``. A non-zero value
            can be used to match the exponent of another tensor network etc.
        """
        # multiply each tensor by the nth root of 10**exponent
        x = 10 ** ((self.exponent - new_exponent) / self.num_tensors)
        self.multiply_each_(x)

        # reset the exponent
        self.exponent = new_exponent

    def equalize_norms(self, value=None, check_zero=False, inplace=False):
        """Make the Frobenius norm of every tensor in this TN equal without
        changing the overall value if ``value=None``, or set the norm of every
        tensor to ``value`` by scalar multiplication only, accumulating the
        overall scaling factor, log10, in ``tn.exponent``.

        Parameters
        ----------
        value : None or float, optional
            Set the norm of each tensor to this value specifically. If supplied
            the change in overall scaling will be accumulated in
            ``tn.exponent`` in the form of a base 10 power.
        check_zero : bool, optional
            Whether, if and when equalizing norms, to check if tensors have
            zero norm and in that case do nothing, since the `exponent` would
            be -inf. Off by default to avoid data dependent computational
            graphs when tracing and computing gradients etc.
        inplace : bool, optional
            Whether to perform the norm equalization inplace or not.

        Returns
        -------
        TensorNetwork
        """
        tn = self if inplace else self.copy()

        for tid in tn.tensor_map:
            tn.strip_exponent(tid, value=value, check_zero=check_zero)

        if value is None:
            tn.distribute_exponent()

        return tn

    equalize_norms_ = functools.partialmethod(equalize_norms, inplace=True)

    def balance_bonds(self, inplace=False):
        """Apply :func:`~quimb.tensor.tensor_contract.tensor_balance_bond` to
        all bonds in this tensor network.

        Parameters
        ----------
        inplace : bool, optional
            Whether to perform the bond balancing inplace or not.

        Returns
        -------
        TensorNetwork
        """
        tn = self if inplace else self.copy()

        for tids in tn.ind_map.values():
            if len(tids) != 2:
                continue
            tid1, tid2 = tids
            t1, t2 = [tn.tensor_map[x] for x in (tid1, tid2)]
            tensor_balance_bond(t1, t2)

        return tn

    balance_bonds_ = functools.partialmethod(balance_bonds, inplace=True)

    def fuse_multibonds(
        self,
        gauges=None,
        include=None,
        exclude=None,
        inplace=False,
    ):
        """Fuse any multi-bonds (more than one index shared by the same pair
        of tensors) into a single bond.

        Parameters
        ----------
        gauges : None or dict[str, array_like], optional
            If supplied, also fuse the gauges contained in this dict.
        include : sequence of str, optional
            Only consider these indices, by default all indices.
        exclude : sequence of str, optional
            Ignore these indices, by default the outer indices of this TN.
        """
        tn = self if inplace else self.copy()

        multibonds = self.get_multibonds(include=include, exclude=exclude)
        for inds, tids in multibonds.items():
            tensor_multifuse(tuple(tn._tids_get(*tids)), inds, gauges)

        return tn

    fuse_multibonds_ = functools.partialmethod(fuse_multibonds, inplace=True)

    def expand_bond_dimension(
        self,
        new_bond_dim,
        mode=None,
        rand_strength=None,
        rand_dist="normal",
        inds_to_expand=None,
        inplace=False,
    ):
        """Increase the dimension of all or some of the bonds in this tensor
        network to at least ``new_bond_dim``, optinally adding some random
        noise to the new entries.

        Parameters
        ----------
        new_bond_dim : int
            The minimum bond dimension to expand to, if the bond dimension is
            already larger than this it will be left unchanged.
        rand_strength : float, optional
            The strength of random noise to add to the new array entries,
            if any. The noise is drawn from a normal distribution with
            standard deviation ``rand_strength``.
        inds_to_expand : sequence of str, optional
            The indices to expand, if not all.
        inplace : bool, optional
            Whether to expand this tensor network in place, or return a new
            one.

        Returns
        -------
        TensorNetwork
        """
        tn = self if inplace else self.copy()

        if inds_to_expand is None:
            # find all 'bonds' - indices connecting two or more tensors
            inds_to_expand = self._inner_inds
        else:
            inds_to_expand = tags_to_oset(inds_to_expand)

        for t in tn._inds_get(*inds_to_expand):
            for ind in t.inds:
                if ind in inds_to_expand:
                    t.expand_ind(
                        ind,
                        new_bond_dim,
                        mode=mode,
                        rand_strength=rand_strength,
                        rand_dist=rand_dist,
                    )

        return tn

    expand_bond_dimension_ = functools.partialmethod(
        expand_bond_dimension, inplace=True
    )

    def flip(self, inds, inplace=False):
        """Flip the dimension corresponding to indices ``inds`` on all tensors
        that share it.
        """
        tn = self if inplace else self.copy()

        if isinstance(inds, str):
            inds = (inds,)

        for ind in inds:
            tids = tn.ind_map[ind]
            for tid in tids:
                tn.tensor_map[tid].flip_(ind)

        return tn

    flip_ = functools.partialmethod(flip, inplace=True)

    def rank_simplify(
        self,
        output_inds=None,
        equalize_norms=False,
        cache=None,
        max_combinations=500,
        check_zero=False,
        inplace=False,
    ):
        """Simplify this tensor network by performing contractions that don't
        increase the rank of any tensors.

        Parameters
        ----------
        output_inds : sequence of str, optional
            Explicitly set which indices of the tensor network are output
            indices and thus should not be modified.
        equalize_norms : bool or float
            Actively renormalize the tensors during the simplification process.
            Useful for very large TNs. The scaling factor will be stored as an
            exponent in ``tn.exponent``.
        cache : None or set
            Persistent cache used to mark already checked tensors.
        check_zero : bool, optional
            Whether, if and when equalizing norms, to check if tensors have
            zero norm and in that case do nothing, since the `exponent` would
            be -inf. Off by default to avoid data dependent computational
            graphs when tracing and computing gradients etc.
        inplace : bool, optional
            Whether to perform the rand reduction inplace.

        Returns
        -------
        TensorNetwork

        See Also
        --------
        full_simplify, column_reduce, diagonal_reduce
        """
        tn = self if inplace else self.copy()

        if output_inds is None:
            output_inds = tn._outer_inds

        # pairs of tensors we have already checked
        if cache is None:
            cache = set()

        # first parse all tensors
        scalars = []
        count = collections.Counter()
        for tid, t in tuple(tn.tensor_map.items()):
            # remove floating scalar tensors -->
            #     these have no indices so won't be caught otherwise
            if t.ndim == 0:
                tn.pop_tensor(tid)
                scalars.append(t.data)
                continue

            # ... and remove any redundant repeated indices on the same tensor
            t.collapse_repeated_()

            # ... also build the index counter at the same time
            count.update(t.inds)

        # this ensures the output indices are not removed (+1 each)
        count.update(output_inds)

        # special case, everything connected by one index
        trivial = len(count) == 1

        # sorted list of unique indices to check -> start with lowly connected
        def rank_weight(ind):
            return (
                tn.ind_size(ind),
                -sum(tn.tensor_map[tid].ndim for tid in tn.ind_map[ind]),
            )

        queue = oset(sorted(count, key=rank_weight))

        # number of tensors for which there will be more pairwise combinations
        # than max_combinations
        combi_cutoff = int(0.5 * ((8 * max_combinations + 1) ** 0.5 + 1))

        while queue:
            # get next index
            ind = queue.popright()

            # the tensors it connects
            try:
                tids = tn.ind_map[ind]
            except KeyError:
                # index already contracted alongside another
                continue

            # index only appears on one tensor and not in output -> can sum
            if count[ind] == 1:
                (tid,) = tids
                t = tn.tensor_map[tid]
                t.sum_reduce_(ind)

                # check if we have created a scalar
                if t.ndim == 0:
                    tn.pop_tensor(tid)
                    scalars.append(t.data)

                continue

            # otherwise check pairwise contractions
            cands = []
            combos_checked = 0

            if len(tids) > combi_cutoff:
                # sort size of the tensors so that when we are limited by
                #     max_combinations we check likely ones first
                tids = sorted(tids, key=lambda tid: tn.tensor_map[tid].ndim)

            for tid_a, tid_b in itertools.combinations(tids, 2):
                ta = tn.tensor_map[tid_a]
                tb = tn.tensor_map[tid_b]

                cache_key = ("rs", tid_a, tid_b, id(ta.data), id(tb.data))
                if cache_key in cache:
                    continue

                combos_checked += 1

                # work out the output indices of candidate contraction
                involved = frequencies(itertools.chain(ta.inds, tb.inds))
                out_ab = []
                deincr = []
                for oix, c in involved.items():
                    if c != count[oix]:
                        out_ab.append(oix)
                        if c == 2:
                            deincr.append(oix)
                    # else this the last occurence of index oix -> remove it

                # check if candidate contraction will reduce rank
                new_ndim = len(out_ab)
                old_ndim = max(ta.ndim, tb.ndim)

                if new_ndim <= old_ndim:
                    res = (new_ndim - old_ndim, tid_a, tid_b, out_ab, deincr)
                    cands.append(res)
                else:
                    cache.add(cache_key)

                if cands and (trivial or combos_checked > max_combinations):
                    # can do contractions in any order
                    # ... or hyperindex is very large, stop checking
                    break

            if not cands:
                # none of the parwise contractions reduce rank
                continue

            _, tid_a, tid_b, out_ab, deincr = min(cands)
            ta = tn.pop_tensor(tid_a)
            tb = tn.pop_tensor(tid_b)
            tab = ta.contract(tb, output_inds=out_ab)

            for ix in deincr:
                count[ix] -= 1

            if not out_ab:
                # handle scalars produced at the end
                scalars.append(tab)
                continue

            tn |= tab

            if equalize_norms:
                tn.strip_exponent(tab, equalize_norms, check_zero=check_zero)

            for ix in out_ab:
                # now we need to check outputs indices again
                queue.add(ix)

        if scalars:
            if equalize_norms:
                # move overall scaling factor into exponent, absorb phase
                signs = []
                for s in scalars:
                    sa = do("abs", s)
                    if check_zero and (sa == 0.0):
                        # whole contraction is zero
                        signs = [0.0]
                        break
                    signs.append(s / sa)
                    tn.exponent += do("log10", sa)
                scalars = signs

            if tn.num_tensors:
                tn *= prod(scalars)
            else:
                # no tensors left! re-add one with all the scalars
                tn |= Tensor(prod(scalars))

        return tn

    rank_simplify_ = functools.partialmethod(rank_simplify, inplace=True)

    def diagonal_reduce(
        self,
        output_inds=None,
        atol=1e-12,
        cache=None,
        inplace=False,
    ):
        """Find tensors with diagonal structure and collapse those axes. This
        will create a tensor 'hyper' network with indices repeated 2+ times, as
        such, output indices should be explicitly supplied when contracting, as
        they can no longer be automatically inferred. For example:

            >>> tn_diag = tn.diagonal_reduce()
            >>> tn_diag.contract(all, output_inds=[])

        Parameters
        ----------
        output_inds : sequence of str, optional
            Which indices to explicitly consider as outer legs of the tensor
            network and thus not replace. If not given, these will be taken as
            all the indices that appear once.
        atol : float, optional
            When identifying diagonal tensors, the absolute tolerance with
            which to compare to zero with.
        cache : None or set
            Persistent cache used to mark already checked tensors.
        inplace, bool, optional
            Whether to perform the diagonal reduction inplace.

        Returns
        -------
        TensorNetwork

        See Also
        --------
        full_simplify, rank_simplify, antidiag_gauge, column_reduce
        """
        tn = self if inplace else self.copy()

        if cache is None:
            cache = set()

        if output_inds is None:
            output_inds = set(tn._outer_inds)

        queue = list(tn.tensor_map)
        while queue:
            tid = queue.pop()
            t = tn.tensor_map[tid]

            cache_key = ("dr", tid, id(t.data))
            if cache_key in cache:
                continue

            ij = find_diag_axes(t.data, atol=atol)

            # no diagonals
            if ij is None:
                cache.add(cache_key)
                continue

            i, j = ij
            ix_i, ix_j = t.inds[i], t.inds[j]
            if ix_j in output_inds:
                if ix_i in output_inds:
                    # both indices are outer indices - leave them
                    continue
                # just j is, make sure j -> i
                ixmap = {ix_i: ix_j}
            else:
                ixmap = {ix_j: ix_i}

            # update wherever else the changed index appears (e.g. 'c' above)
            tn.reindex_(ixmap)

            # take the multidimensional diagonal of the tensor
            #     (which now has a repeated index)
            t.collapse_repeated_()

            # tensor might still have other diagonal indices
            queue.append(tid)

        return tn

    diagonal_reduce_ = functools.partialmethod(diagonal_reduce, inplace=True)

    def antidiag_gauge(
        self,
        output_inds=None,
        atol=1e-12,
        cache=None,
        inplace=False,
    ):
        """Flip the order of any bonds connected to antidiagonal tensors.
        Whilst this is just a gauge fixing (with the gauge being the flipped
        identity) it then allows ``diagonal_reduce`` to then simplify those
        indices.

        Parameters
        ----------
        output_inds : sequence of str, optional
            Which indices to explicitly consider as outer legs of the tensor
            network and thus not flip. If not given, these will be taken as
            all the indices that appear once.
        atol : float, optional
            When identifying antidiagonal tensors, the absolute tolerance with
            which to compare to zero with.
        cache : None or set
            Persistent cache used to mark already checked tensors.
        inplace, bool, optional
            Whether to perform the antidiagonal gauging inplace.

        Returns
        -------
        TensorNetwork

        See Also
        --------
        full_simplify, rank_simplify, diagonal_reduce, column_reduce
        """
        tn = self if inplace else self.copy()

        if output_inds is None:
            output_inds = set(self.outer_inds())

        if cache is None:
            cache = set()

        done = set()

        queue = list(tn.tensor_map)
        while queue:
            tid = queue.pop()
            t = tn.tensor_map[tid]

            cache_key = ("ag", tid, id(t.data))
            if cache_key in cache:
                continue

            ij = find_antidiag_axes(t.data, atol=atol)

            # tensor not anti-diagonal
            if ij is None:
                cache.add(cache_key)
                continue

            # work out which, if any, index to flip
            i, j = ij
            ix_i, ix_j = t.inds[i], t.inds[j]
            if ix_i in output_inds:
                if ix_j in output_inds:
                    # both are output indices, don't flip
                    continue
                # don't flip i as it is an output index
                ix_flip = ix_j
            else:
                ix_flip = ix_i

            # can get caught in loop unless we only flip once
            if ix_flip in done:
                continue

            # only flip one index
            tn.flip_([ix_flip])
            done.add(ix_flip)
            queue.append(tid)

        return tn

    antidiag_gauge_ = functools.partialmethod(antidiag_gauge, inplace=True)

    def column_reduce(
        self,
        output_inds=None,
        atol=1e-12,
        cache=None,
        inplace=False,
    ):
        """Find bonds on this tensor network which have tensors where all but
        one column (of the respective index) is non-zero, allowing the
        'cutting' of that bond.

        Parameters
        ----------
        output_inds : sequence of str, optional
            Which indices to explicitly consider as outer legs of the tensor
            network and thus not slice. If not given, these will be taken as
            all the indices that appear once.
        atol : float, optional
            When identifying singlet column tensors, the absolute tolerance
            with which to compare to zero with.
        cache : None or set
            Persistent cache used to mark already checked tensors.
        inplace, bool, optional
            Whether to perform the column reductions inplace.

        Returns
        -------
        TensorNetwork

        See Also
        --------
        full_simplify, rank_simplify, diagonal_reduce, antidiag_gauge
        """
        tn = self if inplace else self.copy()

        if output_inds is None:
            output_inds = set(self.outer_inds())

        if cache is None:
            cache = set()

        queue = list(tn.tensor_map)
        while queue:
            tid = queue.pop()
            t = tn.tensor_map[tid]

            cache_key = ("cr", tid, id(t.data))
            if cache_key in cache:
                continue

            ax_i = find_columns(t.data, atol=atol)

            # no singlet columns
            if ax_i is None:
                cache.add(cache_key)
                continue

            ax, i = ax_i
            ind = t.inds[ax]

            # don't want to modify 'outer' shape of TN
            if ind in output_inds:
                continue

            tn.isel_({ind: i})
            queue.append(tid)

        return tn

    column_reduce_ = functools.partialmethod(column_reduce, inplace=True)

    def split_simplify(
        self,
        atol=1e-12,
        equalize_norms=False,
        cache=None,
        check_zero=False,
        inplace=False,
        **split_opts,
    ):
        """Find tensors which have low rank SVD decompositions across any
        combination of bonds and perform them.

        Parameters
        ----------
        atol : float, optional
            Cutoff used when attempting low rank decompositions.
        equalize_norms : bool or float
            Actively renormalize the tensors during the simplification process.
            Useful for very large TNs. The scaling factor will be stored as an
            exponent in ``tn.exponent``.
        cache : None or set
            Persistent cache used to mark already checked tensors.
        check_zero : bool, optional
            Whether, if and when equalizing norms, to check if tensors have
            zero norm and in that case do nothing, since the `exponent` would
            be -inf. Off by default to avoid data dependent computational
            graphs when tracing and computing gradients etc.
        inplace, bool, optional
            Whether to perform the split simplification inplace.
        """
        tn = self if inplace else self.copy()

        # we don't want to repeatedly check the split decompositions of the
        #     same tensor as we cycle through simplification methods
        if cache is None:
            cache = set()

        for tid, t in tuple(tn.tensor_map.items()):
            # id's are reused when objects go out of scope -> use tid as well
            cache_key = ("sp", tid, id(t.data))
            if cache_key in cache:
                continue

            cands = []
            for lix, rix in gen_bipartitions(t.inds):
                tl, tr = t.split(
                    lix,
                    right_inds=rix,
                    get="tensors",
                    cutoff=atol,
                    **split_opts,
                )
                new_size = max(tl.size, tr.size)
                score = new_size / t.size
                if score < 1.0:
                    cands.append((score, lix, rix, tl, tr))

            if not cands:
                cache.add(cache_key)
                continue

            # accept the decomposition that minimizes the new size
            _, lix, rix, tl, tr = min(cands, key=lambda x: x[0])

            tn.pop_tensor(tid)
            tn |= tl
            tn |= tr

            if equalize_norms:
                tn.strip_exponent(tl, equalize_norms, check_zero=check_zero)
                tn.strip_exponent(tr, equalize_norms, check_zero=check_zero)

        return tn

    split_simplify_ = functools.partialmethod(split_simplify, inplace=True)

    def pair_simplify(
        self,
        cutoff=1e-12,
        output_inds=None,
        max_inds=10,
        cache=None,
        equalize_norms=False,
        max_combinations=500,
        check_zero=False,
        inplace=False,
        **split_opts,
    ):
        tn = self if inplace else self.copy()

        if output_inds is None:
            output_inds = tn._outer_inds

        queue = list(tn.ind_map)

        def gen_pairs():
            # number of tensors for which there will be more pairwise
            # combinations than max_combinations
            combi_cutoff = int(0.5 * ((8 * max_combinations + 1) ** 0.5 + 1))

            while queue:
                ind = queue.pop()
                try:
                    tids = tn.ind_map[ind]
                except KeyError:
                    continue

                if len(tids) > combi_cutoff:
                    # sort size of the tensors so that when we are limited by
                    #     max_combinations we check likely ones first
                    tids = sorted(
                        tids, key=lambda tid: tn.tensor_map[tid].ndim
                    )

                for _, (tid1, tid2) in zip(
                    range(max_combinations),
                    itertools.combinations(tids, 2),
                ):
                    if (tid1 in tn.tensor_map) and (tid2 in tn.tensor_map):
                        yield tid1, tid2

        for pair in gen_pairs():
            if cache is not None:
                key = (
                    "pc",
                    frozenset(
                        (tid, id(tn.tensor_map[tid].data)) for tid in pair
                    ),
                )
                if key in cache:
                    continue

            t1, t2 = tn._tids_get(*pair)
            inds = self.compute_contracted_inds(*pair, output_inds=output_inds)

            if len(inds) > max_inds:
                # don't check exponentially many bipartitions
                continue

            t12 = tensor_contract(
                t1, t2, output_inds=inds, preserve_tensor=True
            )
            current_size = t1.size + t2.size

            cands = []
            for lix, rix in gen_bipartitions(inds):
                tl, tr = t12.split(
                    left_inds=lix,
                    right_inds=rix,
                    get="tensors",
                    cutoff=cutoff,
                    **split_opts,
                )
                new_size = tl.size + tr.size
                if new_size < current_size:
                    cands.append((new_size / current_size, pair, tl, tr))

            if not cands:
                # no decompositions decrease the size
                if cache is not None:
                    cache.add(key)
                continue

            # accept the decomposition that minimizes the new size
            _, pair, tl, tr = min(cands, key=lambda x: x[0])
            for tid in tuple(pair):
                tn.pop_tensor(tid)
            tn |= tl
            tn |= tr

            tensor_fuse_squeeze(tl, tr)
            if equalize_norms:
                tn.strip_exponent(tl, equalize_norms, check_zero=check_zero)
                tn.strip_exponent(tr, equalize_norms, check_zero=check_zero)

            queue.extend(tl.inds)
            queue.extend(tr.inds)

        return tn

    pair_simplify_ = functools.partialmethod(pair_simplify, inplace=True)

    def loop_simplify(
        self,
        output_inds=None,
        max_loop_length=None,
        max_inds=10,
        cutoff=1e-12,
        loops=None,
        cache=None,
        equalize_norms=False,
        check_zero=False,
        inplace=False,
        **split_opts,
    ):
        """Try and simplify this tensor network by identifying loops and
        checking for low-rank decompositions across groupings of the loops
        outer indices.

        Parameters
        ----------
        max_loop_length : None or int, optional
            Largest length of loop to search for, if not set, the size will be
            set to the length of the first (and shortest) loop found.
        cutoff : float, optional
            Cutoff to use for the operator decomposition.
        loops : None, sequence or callable
            Loops to check, or a function that generates them.
        cache : set, optional
            For performance reasons can supply a cache for already checked
            loops.
        check_zero : bool, optional
            Whether, if and when equalizing norms, to check if tensors have
            zero norm and in that case do nothing, since the `exponent` would
            be -inf. Off by default to avoid data dependent computational
            graphs when tracing and computing gradients etc.
        inplace : bool, optional
            Whether to replace the loops inplace.
        split_opts
            Supplied to :func:`~quimb.tensor.tensor_core.tensor_split`.

        Returns
        -------
        TensorNetwork
        """
        tn = self if inplace else self.copy()

        if output_inds is None:
            output_inds = tn._outer_inds

        if loops is None:
            loops = tuple(tn.gen_loops(max_loop_length))
        elif callable(loops):
            loops = loops(tn, max_loop_length)

        for loop in loops:
            if any(tid not in tn.tensor_map for tid in loop):
                # some tensors have been compressed away already
                continue

            if cache is not None:
                key = (
                    "lp",
                    frozenset(
                        (tid, id(tn.tensor_map[tid].data)) for tid in loop
                    ),
                )
                if key in cache:
                    continue

            oix = tn.compute_contracted_inds(*loop, output_inds=output_inds)
            if len(oix) > max_inds:
                continue

            ts = tuple(tn._tids_get(*loop))
            current_size = sum(t.size for t in ts)
            tloop = tensor_contract(*ts, output_inds=oix)

            cands = []
            for left_inds, right_inds in gen_bipartitions(oix):
                if not (
                    tn.tids_are_connected(self._get_tids_from_inds(left_inds))
                    and tn.tids_are_connected(
                        self._get_tids_from_inds(right_inds)
                    )
                ):
                    continue

                tl, tr = tensor_split(
                    tloop,
                    left_inds=left_inds,
                    right_inds=right_inds,
                    get="tensors",
                    cutoff=cutoff,
                    **split_opts,
                )

                new_size = tl.size + tr.size
                if new_size < current_size:
                    cands.append((new_size / current_size, loop, tl, tr))

            if not cands:
                # no decompositions decrease the size
                if cache is not None:
                    cache.add(key)
                continue

            # perform the decomposition that minimizes the new size
            _, loop, tl, tr = min(cands, key=lambda x: x[0])
            for tid in loop:
                tn.pop_tensor(tid)
            tn |= tl
            tn |= tr

            tensor_fuse_squeeze(tl, tr)
            if equalize_norms:
                tn.strip_exponent(tl, equalize_norms, check_zero=check_zero)
                tn.strip_exponent(tr, equalize_norms, check_zero=check_zero)

        return tn

    loop_simplify_ = functools.partialmethod(loop_simplify, inplace=True)

    def full_simplify(
        self,
        seq="ADCR",
        output_inds=None,
        atol=1e-12,
        equalize_norms=False,
        cache=None,
        rank_simplify_opts=None,
        loop_simplify_opts=None,
        split_simplify_opts=None,
        custom_methods=(),
        split_method="svd",
        check_zero="auto",
        inplace=False,
        progbar=False,
    ):
        """Perform a series of tensor network 'simplifications' in a loop until
        there is no more reduction in the number of tensors or indices. Note
        that apart from rank-reduction, the simplification methods make use of
        the non-zero structure of the tensors, and thus changes to this will
        potentially produce different simplifications.

        Parameters
        ----------
        seq : str, optional
            Which simplifications and which order to perform them in.

                * ``'A'`` : stands for ``antidiag_gauge``
                * ``'D'`` : stands for ``diagonal_reduce``
                * ``'C'`` : stands for ``column_reduce``
                * ``'R'`` : stands for ``rank_simplify``
                * ``'S'`` : stands for ``split_simplify``
                * ``'L'`` : stands for ``loop_simplify``

            If you want to keep the tensor network 'simple', i.e. with no
            hyperedges, then don't use ``'D'`` (moreover ``'A'`` is redundant).
        output_inds : sequence of str, optional
            Explicitly set which indices of the tensor network are output
            indices and thus should not be modified. If not specified the
            tensor network is assumed to be a 'standard' one where indices that
            only appear once are the output indices.
        atol : float, optional
            The absolute tolerance when indentifying zero entries of tensors
            and performing low-rank decompositions.
        equalize_norms : bool or float
            Actively renormalize the tensors during the simplification process.
            Useful for very large TNs. If `True`, the norms, in the formed of
            stripped exponents, will be redistributed at the end. If an actual
            number, the final tensors will all have this norm, and the scaling
            factor will be stored as a base-10 exponent in ``tn.exponent``.
        cache : None or set
            A persistent cache for each simplification process to mark
            already processed tensors.
        check_zero : bool, optional
            Whether to check if tensors have zero norm and in that case do
            nothing if and when equalizing norms, rather than generating a NaN.
            If 'auto' this will only be turned on if other methods that
            explicitly check data entries ("A", "D", "C", "S", "L") are being
            used (the default).
        progbar : bool, optional
            Show a live progress bar of the simplification process.
        inplace : bool, optional
            Whether to perform the simplification inplace.

        Returns
        -------
        TensorNetwork

        See Also
        --------
        diagonal_reduce, rank_simplify, antidiag_gauge, column_reduce,
        split_simplify, loop_simplify
        """
        tn = self if inplace else self.copy()

        rank_simplify_opts = ensure_dict(rank_simplify_opts)
        loop_simplify_opts = ensure_dict(loop_simplify_opts)
        loop_simplify_opts.setdefault("method", split_method)
        split_simplify_opts = ensure_dict(split_simplify_opts)
        split_simplify_opts.setdefault("method", split_method)

        # all the methods
        if output_inds is None:
            output_inds = self.outer_inds()

        if check_zero == "auto":
            # any method but R checks data entries anyway
            check_zero = bool(set(seq) - {"R"})

        tn.squeeze_(exclude=output_inds)

        if cache is None:
            cache = set()

        # for the index trick reductions, faster to supply set
        ix_o = set(output_inds)

        # keep simplifying until the number of tensors and indices equalizes
        old_nt, old_ni = -1, -1
        nt, ni = tn.num_tensors, tn.num_indices

        if progbar:
            import tqdm

            pbar = tqdm.tqdm()
            pbar.set_description(f"{nt}, {ni}")

        while (nt, ni) != (old_nt, old_ni):
            for meth in seq:
                if progbar:
                    pbar.update()
                    pbar.set_description(
                        f"{meth} {tn.num_tensors}, {tn.num_indices}"
                    )

                if meth in custom_methods:
                    custom_methods[meth](
                        tn, output_inds=output_inds, atol=atol, cache=cache
                    )
                elif meth == "D":
                    tn.diagonal_reduce_(
                        output_inds=ix_o, atol=atol, cache=cache
                    )
                elif meth == "R":
                    tn.rank_simplify_(
                        output_inds=ix_o,
                        cache=cache,
                        equalize_norms=equalize_norms,
                        check_zero=check_zero,
                        **rank_simplify_opts,
                    )
                elif meth == "A":
                    tn.antidiag_gauge_(
                        output_inds=ix_o, atol=atol, cache=cache
                    )
                elif meth == "C":
                    tn.column_reduce_(output_inds=ix_o, atol=atol, cache=cache)
                elif meth == "S":
                    tn.split_simplify_(
                        atol=atol,
                        cache=cache,
                        equalize_norms=equalize_norms,
                        check_zero=check_zero,
                        **split_simplify_opts,
                    )
                elif meth == "L":
                    tn.loop_simplify_(
                        output_inds=ix_o,
                        cutoff=atol,
                        cache=cache,
                        equalize_norms=equalize_norms,
                        check_zero=check_zero,
                        **loop_simplify_opts,
                    )
                elif meth == "P":
                    tn.pair_simplify_(
                        output_inds=ix_o,
                        cutoff=atol,
                        cache=cache,
                        equalize_norms=equalize_norms,
                        check_zero=check_zero,
                        **loop_simplify_opts,
                    )
                else:
                    raise ValueError(f"'{meth}' is not a valid simplify type.")

            old_nt, old_ni = nt, ni
            nt, ni = tn.num_tensors, tn.num_indices

        if equalize_norms:
            if equalize_norms is True:
                # this also redistributes the collected exponents
                value = None
            else:
                value = equalize_norms
            tn.equalize_norms_(value=value, check_zero=check_zero)

        if progbar:
            pbar.close()

        return tn

    full_simplify_ = functools.partialmethod(full_simplify, inplace=True)

    def hyperinds_resolve(
        self,
        mode="dense",
        sorter=None,
        output_inds=None,
        inplace=False,
    ):
        """Convert this into a regular tensor network, where all indices
        appear at most twice, by inserting COPY tensor or tensor networks
        for each hyper index.

        Parameters
        ----------
        mode : {'dense', 'mps', 'tree'}, optional
            What type of COPY tensor(s) to insert.
        sorter : None, callable, "centrality", or "clustering", optional
            If given, a function to sort the indices that a single hyperindex
            will be turned into. Th function is called like
            ``tids.sort(key=sorter)``. "centrality" will sort by the
            centrality of the tensors, "clustering" will sort using a
            hierarchical clustering.
        inplace : bool, optional
            Whether to insert the COPY tensors inplace.

        Returns
        -------
        TensorNetwork
        """
        check_opt("mode", mode, ("dense", "mps", "tree"))

        tn = self if inplace else self.copy()

        if output_inds is None:
            output_inds = self.outer_inds()

        if sorter == "centrality":
            from cotengra.cotengra import nodes_to_centrality

            cents = nodes_to_centrality(
                {tid: t.inds for tid, t in tn.tensor_map.items()}
            )

            def sorter(tid):
                return cents[tid]

        if sorter == "clustering":
            tn_orig = tn.copy()

        ssa_path = None

        copy_tensors = []
        for ix, tids in tuple(tn.ind_map.items()):
            if len(tids) > 2:
                d = tn.ind_size(ix)

                tids = list(tids)
                if sorter == "clustering":
                    if mode == "tree":
                        tids.sort()
                        ssa_path = tn_orig.compute_hierarchical_ssa_path(
                            tids,
                            optimal_ordering=False,
                            exclude_inds=(ix,),
                            are_sorted=True,
                        )
                    else:
                        tids = tn_orig.compute_hierarchical_ordering(
                            tids, optimal_ordering=True, exclude_inds=(ix,)
                        )

                elif sorter is not None:
                    tids.sort(key=sorter)

                # reindex tensors surrounding ind
                copy_inds = []
                for tid in tids:
                    new_ix = rand_uuid()
                    t = tn.tensor_map[tid]
                    t.reindex_({ix: new_ix})
                    copy_inds.append(new_ix)

                if ix in output_inds:
                    copy_inds.append(ix)

                # inject new tensor(s) to connect dangling inds
                if mode == "dense":
                    copy_tensors.append(
                        COPY_tensor(d=d, inds=copy_inds, dtype=t.dtype)
                    )
                elif mode == "mps":
                    copy_tensors.extend(
                        COPY_mps_tensors(d=d, inds=copy_inds, dtype=t.dtype)
                    )
                elif mode == "tree":
                    copy_tensors.extend(
                        COPY_tree_tensors(
                            d=d,
                            inds=copy_inds,
                            dtype=t.dtype,
                            ssa_path=ssa_path,
                        )
                    )

        tn.add(copy_tensors)
        return tn

    hyperinds_resolve_ = functools.partialmethod(
        hyperinds_resolve, inplace=True
    )

    def compress_simplify(
        self,
        output_inds=None,
        atol=1e-6,
        simplify_sequence_a="ADCRS",
        simplify_sequence_b="RPL",
        hyperind_resolve_mode="tree",
        hyperind_resolve_sort="clustering",
        final_resolve=False,
        split_method="svd",
        max_simplification_iterations=100,
        converged_tol=0.01,
        equalize_norms=True,
        check_zero=True,
        progbar=False,
        inplace=False,
        **full_simplify_opts,
    ):
        tn = self if inplace else self.copy()

        if output_inds is None:
            output_inds = self.outer_inds()

        simplify_opts = {
            "atol": atol,
            "equalize_norms": equalize_norms,
            "check_zero": check_zero,
            "progbar": progbar,
            "output_inds": output_inds,
            "cache": set(),
            "split_method": split_method,
            **full_simplify_opts,
        }

        # order of tensors when converting hyperinds
        if callable(hyperind_resolve_sort) or (hyperind_resolve_sort is None):
            sorter = hyperind_resolve_sort
        elif hyperind_resolve_sort == "centrality":
            from cotengra.cotengra import nodes_to_centrality

            def sorter(tid):
                return cents[tid]
        elif hyperind_resolve_sort == "random":
            import random

            def sorter(tid):
                return random.random()

        else:
            sorter = hyperind_resolve_sort

        hyperresolve_opts = {
            "mode": hyperind_resolve_mode,
            "sorter": sorter,
            "output_inds": output_inds,
        }

        tn.full_simplify_(simplify_sequence_a, **simplify_opts)
        for i in range(max_simplification_iterations):
            nv, ne = tn.num_tensors, tn.num_indices
            if hyperind_resolve_sort == "centrality":
                # recompute centralities
                cents = nodes_to_centrality(
                    {tid: t.inds for tid, t in tn.tensor_map.items()}
                )
            tn.hyperinds_resolve_(**hyperresolve_opts)
            tn.full_simplify_(simplify_sequence_b, **simplify_opts)
            tn.full_simplify_(simplify_sequence_a, **simplify_opts)
            if (tn.num_tensors == 1) or (
                tn.num_tensors > (1 - converged_tol) * nv
                and tn.num_indices > (1 - converged_tol) * ne
            ):
                break

        if final_resolve:
            if hyperind_resolve_sort == "centrality":
                # recompute centralities
                cents = nodes_to_centrality(
                    {tid: t.inds for tid, t in tn.tensor_map.items()}
                )
            tn.hyperinds_resolve_(**hyperresolve_opts)
            tn.full_simplify_(simplify_sequence_b, **simplify_opts)

        return tn

    compress_simplify_ = functools.partialmethod(
        compress_simplify, inplace=True
    )

    def max_bond(self):
        """Return the size of the largest bond (i.e. index connecting 2+
        tensors) in this network."""
        return max(map(self.ind_size, self._inner_inds), default=None)

    @property
    def shape(self):
        """Effective, i.e. outer, shape of this TensorNetwork."""
        return tuple(di[0] for di in self.outer_dims_inds())

    @property
    def dtype(self):
        """The dtype of this TensorNetwork, this is the minimal common type
        of all the tensors data.
        """
        # TODO: support non numpy dtypes here
        return get_common_dtype(*self.arrays)

    def _get_any_tensor(self) -> Tensor:
        """Get any tensor from this network."""
        return next(iter(self.tensor_map.values()), None)

    @property
    def dtype_name(self):
        """The name of the data type of the array elements, asssuming it to be
        the same for all tensors.
        """
        return self._get_any_tensor().dtype_name

    @property
    def backend(self):
        """Get the backend of any tensor in this network, asssuming it to be
        the same for all tensors.
        """
        return self._get_any_tensor().backend

    def get_namespace(self):
        """Get the array namespace of any tensor in this network, asssuming
        it to be the same for all tensors.
        """
        return self._get_any_tensor().get_namespace()

    def iscomplex(self):
        """Check if the dtype of this TensorNetwork is complex, assuming it to
        be the same for all tensors.
        """
        return self._get_any_tensor().iscomplex()

    def isblocksparse(self):
        """Check if the tensors in this TensorNetwork are blocksparse, assuming
        it to be the same for all tensors.
        """
        return self._get_any_tensor().isblocksparse()

    def isfermionic(self):
        """Check if the tensors in this TensorNetwork are fermionic, assuming
        it to be the same for all tensors.
        """
        return self._get_any_tensor().isfermionic()

    def astype(self, dtype, inplace=False):
        """Convert the type of all tensors in this network to ``dtype``."""
        TN = self if inplace else self.copy()
        for t in TN:
            t.astype(dtype, inplace=True)
        return TN

    astype_ = functools.partialmethod(astype, inplace=True)

    def __getstate__(self):
        # This allows pickling, by removing all tensor owner weakrefs
        d = self.__dict__.copy()
        d["tensor_map"] = {k: t.copy() for k, t in d["tensor_map"].items()}
        return d

    def __setstate__(self, state):
        # This allows picklings, by restoring the returned TN as owner
        self.__dict__ = state.copy()
        for tid, t in self.__dict__["tensor_map"].items():
            t.add_owner(self, tid=tid)

    def _repr_info(self):
        """General info to show in various reprs. Sublasses can add more
        relevant info to this dict.
        """
        return {
            "tensors": self.num_tensors,
            "indices": self.num_indices,
        }

    def _repr_info_str(self):
        """Render the general info as a string."""
        return ", ".join(
            "{}={}".format(k, f"'{v}'" if isinstance(v, str) else v)
            for k, v in self._repr_info().items()
        )

    def _repr_html_(self):
        """Render this TensorNetwork as HTML, for Jupyter notebooks."""
        s = "<samp style='font-size: 12px;'>"
        s += "<details>"
        s += "<summary>"
        s += f"{auto_color_html(self.__class__.__name__)}"
        s += f"({self._repr_info_str()})"
        s += "</summary>"
        for i, t in enumerate(self):
            s += t._repr_html_()
            if i >= 99:
                # only show 100 tensors
                s += "<p>...</p>"
                break
        s += "</details>"
        s += "</samp>"
        return s

    def __str__(self):
        return (
            f"{self.__class__.__name__}([{os.linesep}"
            + "".join(f"    {t!r},{os.linesep}" for t in self.tensors)
            + f"], {self._repr_info_str()})"
        )

    def __repr__(self):
        return f"{self.__class__.__name__}({self._repr_info_str()})"

    draw = draw_tn
    draw_3d = functools.partialmethod(draw, dim=3, backend="matplotlib3d")
    draw_interactive = functools.partialmethod(draw, backend="plotly")
    draw_3d_interactive = functools.partialmethod(
        draw, dim=3, backend="plotly"
    )
    graph = draw_tn

    visualize_tensors = visualize_tensors


TNLO_HANDLED_FUNCTIONS = {}


class TNLinearOperator(spla.LinearOperator):
    r"""Get a linear operator - something that replicates the matrix-vector
    operation - for an arbitrary uncontracted TensorNetwork, e.g::

                 : --O--O--+ +-- :                 --+
                 :   |     | |   :                   |
                 : --O--O--O-O-- :    acting on    --V
                 :   |     |     :                   |
                 : --+     +---- :                 --+
        left_inds^               ^right_inds

    This can then be supplied to scipy's sparse linear algebra routines.
    The ``left_inds`` / ``right_inds`` convention is that the linear operator
    will have shape matching ``(*left_inds, *right_inds)``, so that the
    ``right_inds`` are those that will be contracted in a normal
    matvec / matmat operation::

        _matvec =    --0--v    , _rmatvec =     v--0--

    Parameters
    ----------
    tns : sequence of Tensors or TensorNetwork
        A representation of the hamiltonian
    left_inds : sequence of str
        The 'left' inds of the effective hamiltonian network.
    right_inds : sequence of str
        The 'right' inds of the effective hamiltonian network. These should be
        ordered the same way as ``left_inds``.
    ldims : tuple of int, or None
        The dimensions corresponding to left_inds. Will figure out if None.
    rdims : tuple of int, or None
        The dimensions corresponding to right_inds. Will figure out if None.
    optimize : str, optional
        The path optimizer to use for the 'matrix-vector' contraction.
    backend : str, optional
        The array backend to use for the 'matrix-vector' contraction.
    is_conj : bool, optional
        Whether this object should represent the *adjoint* operator.

    See Also
    --------
    TNLinearOperator1D
    """

    def __init__(
        self,
        tns,
        left_inds,
        right_inds,
        ldims=None,
        rdims=None,
        optimize=None,
        backend=None,
        is_conj=False,
    ):
        if backend is None:
            self.backend = get_tensor_linop_backend()
        else:
            self.backend = backend
        self.optimize = optimize

        if isinstance(tns, TensorNetwork):
            self._tensors = tns.tensors

            if ldims is None or rdims is None:
                ldims = tuple(map(tns.ind_size, left_inds))
                rdims = tuple(map(tns.ind_size, right_inds))

        else:
            self._tensors = tuple(tns)

            if ldims is None or rdims is None:
                ix_sz = dict(concat(zip(t.inds, t.shape) for t in tns))
                ldims = tuple(ix_sz[i] for i in left_inds)
                rdims = tuple(ix_sz[i] for i in right_inds)

        self.left_inds, self.right_inds = left_inds, right_inds
        self.ldims, ld = ldims, prod(ldims)
        self.rdims, rd = rdims, prod(rdims)
        self.tags = oset_union(t.tags for t in self._tensors)

        self._kws = {
            "get": "expression",
            "constants": range(len(self._tensors)),
        }
        self._ins = ()

        # conjugate inputs/ouputs rather all tensors if necessary
        self.is_conj = is_conj
        self._conj_linop = None
        self._adjoint_linop = None
        self._transpose_linop = None
        self._contractors = {}

        super().__init__(dtype=self._tensors[0].dtype, shape=(ld, rd))

    def _matvec(self, vec):
        in_data = (
            vec.reshape(self.rdims)
            if type(vec) is np.ndarray
            else do("reshape", vec, self.rdims)
        )

        if self.is_conj:
            in_data = (
                in_data.conj() if type(in_data) is np.ndarray else conj(in_data)
            )

        # cache the contractor
        if "matvec" not in self._contractors:
            # generate a expression that acts directly on the data
            iT = Tensor(in_data, inds=self.right_inds)
            self._contractors["matvec"] = tensor_contract(
                *self._tensors,
                iT,
                output_inds=self.left_inds,
                optimize=self.optimize,
                **self._kws,
            )

        fn = self._contractors["matvec"]
        out_data = fn(*self._ins, in_data, backend=self.backend)

        if self.is_conj:
            out_data = conj(out_data)

        return out_data.ravel()

    def _matmat(self, mat):
        d = mat.shape[-1]
        in_data = (
            mat.reshape((*self.rdims, d))
            if type(mat) is np.ndarray
            else do("reshape", mat, (*self.rdims, d))
        )

        if self.is_conj:
            in_data = (
                in_data.conj() if type(in_data) is np.ndarray else conj(in_data)
            )

        # for matmat need different contraction scheme for different d sizes
        key = f"matmat_{d}"

        # cache the contractor
        if key not in self._contractors:
            # generate a expression that acts directly on the data
            iT = Tensor(in_data, inds=(*self.right_inds, "_mat_ix"))
            o_ix = (*self.left_inds, "_mat_ix")
            self._contractors[key] = tensor_contract(
                *self._tensors,
                iT,
                output_inds=o_ix,
                optimize=self.optimize,
                **self._kws,
            )

        fn = self._contractors[key]
        out_data = fn(*self._ins, in_data, backend=self.backend)

        if self.is_conj:
            out_data = conj(out_data)

        return do("reshape", out_data, (-1, d))

    def trace(self):
        if "trace" not in self._contractors:
            tn = TensorNetwork(self._tensors)
            self._contractors["trace"] = tn.trace(
                self.left_inds, self.right_inds, optimize=self.optimize
            )
        return self._contractors["trace"]

    def copy(self, conj=False, transpose=False):
        if transpose:
            inds = self.right_inds, self.left_inds
            dims = self.rdims, self.ldims
        else:
            inds = self.left_inds, self.right_inds
            dims = self.ldims, self.rdims

        if conj:
            is_conj = not self.is_conj
        else:
            is_conj = self.is_conj

        return TNLinearOperator(
            self._tensors,
            *inds,
            *dims,
            is_conj=is_conj,
            optimize=self.optimize,
            backend=self.backend,
        )

    def conj(self):
        if self._conj_linop is None:
            self._conj_linop = self.copy(conj=True)
        return self._conj_linop

    def _transpose(self):
        if self._transpose_linop is None:
            self._transpose_linop = self.copy(transpose=True)
        return self._transpose_linop

    def _adjoint(self):
        """Hermitian conjugate of this TNLO."""
        # cache the adjoint
        if self._adjoint_linop is None:
            self._adjoint_linop = self.copy(conj=True, transpose=True)
        return self._adjoint_linop

    def to_dense(self, *inds_seq, to_qarray=False, **contract_opts):
        """Convert this TNLinearOperator into a dense array, defaulting to
        grouping the left and right indices respectively.
        """
        contract_opts.setdefault("optimize", self.optimize)

        if self.is_conj:
            ts = (t.conj() for t in self._tensors)
        else:
            ts = self._tensors

        if not inds_seq:
            inds_seq = self.left_inds, self.right_inds

        return tensor_contract(*ts, **contract_opts).to_dense(
            *inds_seq,
            to_qarray=to_qarray,
        )

    toarray = to_dense
    to_qarray = functools.partialmethod(to_dense, to_qarray=True)

    @functools.wraps(tensor_split)
    def split(self, **split_opts):
        return tensor_split(
            self,
            left_inds=self.left_inds,
            right_inds=self.right_inds,
            **split_opts,
        )

    @property
    def A(self):
        return self.to_dense()

    def astype(self, dtype):
        """Convert this ``TNLinearOperator`` to type ``dtype``."""
        return TNLinearOperator(
            (t.astype(dtype) for t in self._tensors),
            left_inds=self.left_inds,
            right_inds=self.right_inds,
            ldims=self.ldims,
            rdims=self.rdims,
            optimize=self.optimize,
            backend=self.backend,
        )

    def __array_function__(self, func, types, args, kwargs):
        if (func not in TNLO_HANDLED_FUNCTIONS) or (
            not all(issubclass(t, self.__class__) for t in types)
        ):
            return NotImplemented
        return TNLO_HANDLED_FUNCTIONS[func](*args, **kwargs)


def tnlo_implements(np_function):
    """Register an __array_function__ implementation for TNLinearOperator
    objects.
    """

    def decorator(func):
        TNLO_HANDLED_FUNCTIONS[np_function] = func
        return func

    return decorator


@tnlo_implements(np.trace)
def _tnlo_trace(x):
    return x.trace()


class PTensor(Tensor):
    """A tensor whose data array is lazily generated from a set of parameters
    and a function.

    Parameters
    ----------
    fn : callable
        The function that generates the tensor data from ``params``.
    params : sequence of numbers
        The initial parameters supplied to the generating function like
        ``fn(params)``.
    inds : optional
        Should match the shape of ``fn(params)``,
        see :class:`~quimb.tensor.tensor_core.Tensor`.
    tags : optional
        See :class:`~quimb.tensor.tensor_core.Tensor`.
    left_inds : optional
        See :class:`~quimb.tensor.tensor_core.Tensor`.

    See Also
    --------
    PTensor
    """

    __slots__ = (
        "_data",
        "_inds",
        "_left_inds",
        "_owners",
        "_tags",
    )

    def __init__(self, fn, params, inds=(), tags=None, left_inds=None):
        super().__init__(
            PArray(fn, params),
            inds=inds,
            tags=tags,
            left_inds=left_inds,
        )

    @classmethod
    def from_parray(cls, parray, inds=(), tags=None, left_inds=None):
        obj = cls.__new__(cls)
        super(PTensor, obj).__init__(
            parray,
            inds=inds,
            tags=tags,
            left_inds=left_inds,
        )
        return obj

    def copy(self):
        """Copy this parametrized tensor."""
        return PTensor.from_parray(
            self._data.copy(),
            inds=self.inds,
            tags=self.tags,
            left_inds=self.left_inds,
        )

    def _set_data(self, x):
        if not isinstance(x, PArray):
            raise TypeError(
                "You can only directly update the data of a ``PTensor`` with "
                "another ``PArray``. You can chain another function with the "
                "``.modify(apply=fn)`` method. Alternatively you can convert "
                "this ``PTensor to a normal ``Tensor`` with "
                "``t.unparametrize()``"
            )
        self._data = x

    @property
    def data(self):
        return self._data.data

    @property
    def fn(self):
        return self._data.fn

    @fn.setter
    def fn(self, x):
        self._data.fn = x

    def get_params(self):
        """Get the parameters of this ``PTensor``."""
        return self._data.params

    def set_params(self, params):
        """Set the parameters of this ``PTensor``."""
        self._data.params = params

    @property
    def params(self):
        return self.get_params()

    @params.setter
    def params(self, x):
        self.set_params(x)

    @property
    def shape(self):
        return self._data.shape

    @property
    def backend(self):
        """The backend inferred from the data."""
        return infer_backend(self.params)

    def isfermionic(self):
        """Check whether the generated tensor data is fermionic."""
        return isfermionic(self.data)

    def _apply_function(self, fn):
        """Apply ``fn`` to the data array of this ``PTensor`` (lazily), by
        composing it with the current parametrized array function.
        """
        self._data.add_function(fn)

    def conj(self, inplace=False, output_inds=None, inner_dummy_labels=()):
        """Conjugate this parametrized tensor lazily.

        Parameters
        ----------
        inplace : bool, optional
            Whether to conjugate this tensor in place.
        output_inds : sequence of str, optional
            Indices to treat as outputs when applying fermionic conjugation
            phases. Fermionic output phases are not supported for parametrized
            tensors.
        inner_dummy_labels : collection, optional
            Unused, since fermionic output phases are not supported.
        """
        if output_inds and self.isfermionic():
            raise NotImplementedError(
                "Fermionic PTensor conjugation with `output_inds` is not "
                "supported."
            )

        t = self if inplace else self.copy()
        t._apply_function(conj)
        return t

    conj_ = functools.partialmethod(conj, inplace=True)

    def unparametrize(self):
        """Turn this PTensor into a normal Tensor."""
        return Tensor(
            data=self.data,
            inds=self.inds,
            tags=self.tags,
            left_inds=self.left_inds,
        )

    def __getstate__(self):
        # Save _data directly
        return self._data, self._inds, self._tags, self._left_inds

    def __setstate__(self, state):
        self._data, self._inds, tags, self._left_inds = state
        self._tags = tags.copy()
        self._owners = {}


class IsoTensor(Tensor):
    """A ``Tensor`` subclass which keeps its ``left_inds`` by default even
    when its data is changed.
    """

    __slots__ = (
        "_data",
        "_inds",
        "_left_inds",
        "_owners",
        "_tags",
    )

    def modify(self, **kwargs):
        kwargs.setdefault("left_inds", self.left_inds)
        super().modify(**kwargs)

    def fuse(self, *args, inplace=False, **kwargs):
        t = self if inplace else self.copy()
        t.left_inds = None
        return Tensor.fuse(t, *args, inplace=True, **kwargs)


# avoid circular imports by importing and attaching methods here
from .gating import (
    tensor_network_gate_inds,
    tensor_network_gate_sandwich_inds,
)

TensorNetwork.gate_inds = tensor_network_gate_inds
TensorNetwork.gate_inds_ = functools.partialmethod(
    tensor_network_gate_inds, inplace=True
)
TensorNetwork.gate_sandwich_inds = tensor_network_gate_sandwich_inds
TensorNetwork.gate_sandwich_inds_ = functools.partialmethod(
    tensor_network_gate_sandwich_inds, inplace=True
)
