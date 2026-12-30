"""Generic methods for compressing 1D-like tensor networks, where the tensor
network can locally have arbitrary structure and outer indices.

- [x] the direct method
- [x] the density matrix method
- [x] successive randomized compression (SRC) method
- [x] src-oversampled
- [x] successive deterministic compression (SDC) method
- [x] sdc-oversampled
- [x] successive deterministic compression with randomized SVDs (SDCR) method
- [x] sdcr-oversampled
- [x] the zip-up method
- [x] the zip-up first / oversampled method
- [x] the 1-site variational fit method, including sums of tensor networks
- [x] the 2-site variational fit method, including sums of tensor networks

"""

import collections
import functools
import itertools
import math
import warnings

from autoray import do

from ...utils import check_opt
from ..tensor_builder import TN_matching
from ..tensor_core import (
    Tensor,
    TensorNetwork,
    ensure_dict,
    get_inner_dummy_labels,
    oset,
    parse_site_tag_groups,
    rand_uuid,
    tensor_contract,
)
from ..tnag.compress import (
    _TNAG_COMPRESS_METHODS,
    tensor_network_ag_compress,
)
from ..tnag.core import tensor_network_apply_op_vec


def enforce_1d_like(tn, site_tags=None, fix_bonds=True, inplace=False):
    """Check and optionally fix bonds for a 1D site ordering.

    Tensors joined by a bond must each have exactly one of the given
    ``site_tags``. Each site can contain multiple tensors and outer indices.
    Hyper indices connecting more than two tensors are rejected.

    Bonds within a site or between adjacent sites are allowed. ``fix_bonds``
    controls how to handle bonds between non-adjacent sites, including bonds
    wrapping from the first site to the last.

    Parameters
    ----------
    tn : TensorNetwork
        The tensor network to check.
    site_tags : sequence of str, optional
        Tags that group and order the sites. Defaults to ``tn.site_tags``.
    fix_bonds : bool or None, optional
        If ``True``, replace each long-range bond with a string of identity
        tensors along the site order. If ``False``, raise ``ValueError`` for
        long-range bonds. If ``None``, leave them unchanged for compression
        methods that handle them directly. Inserting identities requires
        the array backend to support ``eye``.
    inplace : bool, optional
        Whether to modify ``tn`` when inserting identity tensors. Otherwise
        return a copy.

    Returns
    -------
    TensorNetwork
        The checked network, including any inserted identity tensors.
        This is ``tn`` if ``inplace=True``, otherwise a copy.

    Raises
    ------
    ValueError
        If a tensor joined by a bond does not have exactly one site tag,
        an index connects more than two tensors, or a long-range bond is
        found with ``fix_bonds=False``.
    """
    tn = tn if inplace else tn.copy()

    if site_tags is None:
        site_tags = tn.site_tags

    tag_to_site = {tag: i for i, tag in enumerate(site_tags)}
    tid_to_site = {}

    def _check_tensor_site(tid, t):
        if tid in tid_to_site:
            return tid_to_site[tid]

        sites = []
        for tag in t.tags:
            site = tag_to_site.get(tag, None)
            if site is not None:
                sites.append(site)
        if len(sites) != 1:
            raise ValueError(
                f"{t} does not have one site tag, it has {sites}."
            )

        return sites[0]

    for ix, tids in list(tn.ind_map.items()):
        if len(tids) == 1:
            # assume outer
            continue
        elif len(tids) != 2:
            raise ValueError(
                f"TN has a hyper index, {ix}, connecting more than 2 tensors."
            )

        tida, tidb = tids
        ta = tn.tensor_map[tida]
        tb = tn.tensor_map[tidb]

        # get which single site each tensor belongs too
        sa = _check_tensor_site(tida, ta)
        sb = _check_tensor_site(tidb, tb)
        if sa > sb:
            sa, sb = sb, sa
            ta, tb = tb, ta

        if sb - sa > 1:
            if fix_bonds is None:
                # long range bond allowed
                continue
            if not fix_bonds:
                raise ValueError(
                    f"Tensor {ta} and {tb} are not nearest "
                    "neighbors, and `fix_bonds=False`."
                )

            # not 1d like: bond is not nearest neighbor
            # but can insert identites along string to fix
            data = do("eye", ta.ind_size(ix), like=ta.data)

            ixl = ix
            for i in range(sa + 1, sb):
                ixr = rand_uuid()
                tn |= Tensor(data=data, inds=[ixl, ixr], tags=site_tags[i])
                ixl = ixr

            tb.reindex_({ix: ixl})

    return tn


def possibly_permute_(tn: TensorNetwork, permute_arrays: bool | str):
    # possibly put the array indices in canonical order (e.g. when MPS or MPO)
    if permute_arrays and hasattr(tn, "permute_arrays"):
        if permute_arrays is True:
            # use default order
            tn.permute_arrays()
        else:
            # use given order
            tn.permute_arrays(permute_arrays)


def tensor_network_1d_compress_direct(
    tn: TensorNetwork,
    max_bond=None,
    cutoff=1e-10,
    site_tags=None,
    normalize=False,
    canonize=True,
    cutoff_mode="rsum2",
    permute_arrays=True,
    optimize="auto-hq",
    sweep_reverse=False,
    equalize_norms=False,
    contract_opts=None,
    canonize_opts=None,
    compress_opts=None,
    inplace=False,
    **kwargs,
):
    """Compress a 1D-like tensor network using the 'direct' or 'naive' method,
    that is, explicitly contracting site-wise to form a MPS-like TN,
    canonicalizing in one direction, then compressing in the other. This has
    the same scaling as the density matrix (dm) method, but a larger prefactor.
    It can still be faster for small bond dimensions however, and is
    potentially higher precision since it works in the space of singular values
    directly rather than singular values squared. It is not quite optimal in
    terms of error due to the compounding errors of the SVDs.

    Parameters
    ----------
    tn : TensorNetwork
        The tensor network to compress. Every tensor should have exactly one of
        the site tags. Each site can have multiple tensors and output indices.
    max_bond : int
        The maximum bond dimension to compress to.
    cutoff : float, optional
        A dynamic threshold for discarding singular values when compressing.
    site_tags : sequence of str or tag groups, optional
        Tags that identify and order sites. Defaults to ``tn.site_tags``.
        Each item can group tags as described by
        :func:`~quimb.tensor.parse_site_tag_groups`. The output has one tensor
        per item.
    normalize : bool, optional
        Whether to normalize the final tensor network, making use of the fact
        that the output tensor network is in right canonical form.
    canonize : bool, optional
        Whether to canonicalize the network in one direction before compressing
        in the other. If `False` long range indices are handled by inserting
        identities.
    cutoff_mode : {"rsum2", "rel", ...}, optional
        The mode to use when truncating the singular values of the decomposed
        tensors. See :func:`~quimb.tensor.tensor_split`.
    permute_arrays : bool or str, optional
        Whether to permute the array indices of the final tensor network into
        canonical order. If ``True`` will use the default order, otherwise if a
        string this specifies a custom order.
    optimize : str, optional
        The contraction path optimizer to use.
    sweep_reverse : bool, optional
        Whether to sweep in the reverse direction, resulting in a left
        canonical form instead of right canonical.
    equalize_norms : bool or float, optional
        A float sets the target norm for the orthogonality center and stores
        the removed scale in ``tn.exponent``. ``True`` distributes the scale
        across tensors and can change the canonical form.
    inplace : bool, optional
        Whether to perform the compression inplace or not.
    contract_opts : dict, optional
        Supplied to :func:`~quimb.tensor.tensor_contract`. Values set here
        take precedence over any defaults.
    canonize_opts : dict, optional
        Supplied to :func:`~quimb.tensor.TensorNetwork.canonize_between` when
        canonizing between sites. Values set here take precedence over any
        defaults.
    compress_opts : dict, optional
        Supplied to :func:`~quimb.tensor.TensorNetwork.compress_between` when
        compressing between sites. Values set here take precedence over any
        defaults.
    kwargs
        Extra keyword arguments are combined into `compress_opts`, though
        existing items in `compress_opts` take precedence over `kwargs`.

    Returns
    -------
    TensorNetwork
        The compressed tensor network, with canonical center at
        ``site_tags[0]`` ('right canonical' form) or ``site_tags[-1]`` ('left
        canonical' form) if ``sweep_reverse``.
    """
    contract_opts = ensure_dict(contract_opts)
    contract_opts.setdefault("optimize", optimize)

    canonize_opts = ensure_dict(canonize_opts)
    canonize_opts.setdefault("equalize_norms", equalize_norms)

    compress_opts = kwargs | ensure_dict(compress_opts)
    compress_opts.setdefault("max_bond", max_bond)
    compress_opts.setdefault("cutoff", cutoff)
    compress_opts.setdefault("cutoff_mode", cutoff_mode)
    compress_opts.setdefault("absorb", "left")
    compress_opts.setdefault("reduced", "right")
    compress_opts.setdefault("equalize_norms", False)

    if site_tags is None:
        site_tags = tn.site_tags
    if sweep_reverse:
        site_tags = tuple(reversed(site_tags))
    site_tags, untag_groups = parse_site_tag_groups(tn, site_tags)

    new = enforce_1d_like(
        tn,
        site_tags=site_tags,
        # canonizing moves long range bonds along, else insert identities
        fix_bonds=None if canonize else True,
        inplace=inplace,
    )

    # contract the first site group
    new.contract_tags_(site_tags[0], **contract_opts)

    # sweep right
    for i in range(1, len(site_tags)):
        # contract the next site group
        new.contract_tags_(site_tags[i], **contract_opts)
        #     │ │ │ │ │ │ │ │ │ │
        #     ▶━▶━▶━▶═○─○─○─○─○─○
        #              ╲│ │ │ │ │
        #           : : ○─○─○─○─○
        #         i-1 i

        if canonize:
            # bonds of site i-1 to sites other than i-2 or i are long range
            ta, tb = new[site_tags[i - 1]], new[site_tags[i]]
            neighbor_inds = set(tb.inds)
            if i > 1:
                neighbor_inds.update(new[site_tags[i - 2]].inds)
            swap_inds = [
                ix
                for ix in ta.inds
                if (ix not in neighbor_inds) and (ix not in new._outer_inds)
            ]

            # shift canonical center rightwards, moving long range bonds
            # onto site i, until they become nearest neighbor bonds
            new.canonize_between(
                site_tags[i - 1],
                site_tags[i],
                swap_inds=swap_inds or None,
                # the sites might only be joined by long range bonds
                create_bond=bool(swap_inds),
                **canonize_opts,
            )
            #     │ │ │ │ │ │ │ │ │ │
            #     ▶━▶━▶━▶━▶─○─○─○─○─○
            #              ╲│ │ │ │ │
            #           : : ○─○─○─○─○
            #         i-1 i

    # sweep left
    for i in range(len(site_tags) - 1, 0, -1):
        # compress and shift canonical center leftwards
        new.compress_between(site_tags[i - 1], site_tags[i], **compress_opts)
        #     │ │ │ │ │ │ │ │ │ │
        #     ▶━▶━▶━▶━▶━▶━○─◀─◀─◀
        #                      :
        #                 : :  max_bond
        #               i-1 i
        if equalize_norms:
            # only rescale the non-isometric tensor
            new.strip_exponent(new[site_tags[i - 1]], value=equalize_norms)

    if normalize:
        # make use of the fact that the output is in right canonical form
        t0 = new[site_tags[0]]
        t0.normalize_()
        new.exponent = 0.0
    elif equalize_norms is True:
        # redistribute the exponent equally among the tensors
        new.equalize_norms_()

    # possibly put the array indices in canonical order (e.g. when MPS or MPO)
    possibly_permute_(new, permute_arrays)

    untag_groups(new)
    return new


def _form_final_tn_from_tensor_sequence(
    tn: TensorNetwork,
    ts: list[Tensor],
    normalize: bool,
    sweep_reverse: bool,
    permute_arrays: bool | str,
    equalize_norms: bool | float,
    exponent=0.0,
    inplace=False,
) -> TensorNetwork:
    """Form the final, compressed tensor network given the the original target
    (uncompressed) tensor network and the new sequence of tensors, e.g.
    sequence of unitaries from the dm method.

    Parameters
    ----------
    tn : TensorNetwork
        The original target tensor network.
    ts : list of Tensor
        The sequence of tensors describing the compressed tensor network,
        assumed to be in 'right canonical' form.
    normalize : bool
        Whether to normalize the final tensor network, making use of the fact
        that the output tensor network is in right canonical form.
    sweep_reverse : bool
        Whether to reverse the order the tensors are inserted, e.g. if
        `site_tags` have been reversed, purely for cosmetic ordering of the
        resulting `tensor_map`.
    permute_arrays : bool or str
        Whether to permute the array indices of the final tensor network into
        canonical order. If ``True`` will use the default order, if any (e.g.
        MatrixProductState), otherwise if a string this specifies a custom
        order.
    equalize_norms : bool or float
        A float sets the target norm for the orthogonality center and stores
        the removed scale in ``tn.exponent``. ``True`` distributes the scale
        across tensors and can change the canonical form.
    exponent : float
        An exponent value to add to the final tensor network's existing
        exponent, e.g. generated during the compression procedure.
    inplace : bool
        Whether to perform the compression inplace or not.
    """
    if normalize:
        # in right canonical form already
        ts[0].normalize_()
        new_exponent = 0.0
        equalize_norms = False
    else:
        new_exponent = tn.exponent + exponent

    # the right canonical form puts the orthogonality center first
    center = ts[0]

    if sweep_reverse:
        # this is purely cosmetic for ordering tensor_map dict entries
        ts.reverse()

    # form the final TN
    if inplace:
        # simply replace all tensors
        new = tn
        new.remove_all_tensors()
        new.add(ts, virtual=True)
    else:
        new = TensorNetwork(ts, virtual=True)
        # cast as whatever the input was e.g. MPS, MPO
        new.view_like_(tn)

    # add the existing exponent to any generated during the compression
    new.exponent = new_exponent

    # possibly put the array indices in canonical order (e.g. when MPS or MPO)
    possibly_permute_(new, permute_arrays)

    # XXX: do better than simply waiting til the end to equalize norms
    if equalize_norms is True:
        new.equalize_norms_()
    elif equalize_norms:
        # only rescale the non-isometric tensor, keeping the canonical form
        new.strip_exponent(center, value=equalize_norms)

    return new


def _phase_dm_operator(rho: Tensor, left_inds, right_inds):
    """Apply fermionic signs before decomposing ``rho``.

    If the first left index is not dual, flip all right indices. This makes
    the kept eigenspace match a direct SVD.
    """
    data = rho.data
    if not data.indices[rho.inds.index(left_inds[0])].dual:
        axes_to_flip = tuple(
            axis for axis, ind in enumerate(rho.inds) if ind in right_inds
        )
        rho.modify(data=data.phase_flip(*axes_to_flip))


def tensor_network_1d_compress_dm(
    tn: TensorNetwork,
    max_bond=None,
    cutoff=1e-10,
    site_tags=None,
    normalize=False,
    cutoff_mode="rsum1",
    permute_arrays=True,
    optimize="auto-hq",
    sweep_reverse=False,
    canonize=True,
    equalize_norms=False,
    contract_opts=None,
    compress_opts=None,
    inplace=False,
    **kwargs,
):
    """Compress any 1D-like tensor network using the 'density matrix' method
    (https://tensornetwork.org/mps/algorithms/denmat_mpo_mps/).

    This typically scales better the 'direct' by a factor of 'D' (the inner
    bond dimension for MPS-MPO compression e.g.) and uses pure contraction and
    a hermitian eigendecomposition which can suit GPUs. While it can take the
    full spectrum into account during truncation, it only has sqrt(precision)
    compared to most other methods since it works with the squared singular
    values. As such its relative accuracy is limited to ~1e-8 for float64.

    When a site's outer density matrix size is larger than the internal rank
    (for example during two layer norm contractions), a QR reduction is used
    to form a smaller core (see 'QR-SVD' in https://arxiv.org/abs/2406.09769).

    Parameters
    ----------
    tn : TensorNetwork
        The tensor network to compress. Every tensor should have exactly one of
        the site tags. Each site can have multiple tensors and output indices.
    max_bond : int
        The maximum bond dimension to compress to.
    cutoff : float, optional
        The truncation error to use when compressing the double layer tensor
        network.
    site_tags : sequence of str or tag groups, optional
        Tags that identify and order sites. Defaults to ``tn.site_tags``.
        Each item can group tags as described by
        :func:`~quimb.tensor.parse_site_tag_groups`. The output has one tensor
        per item.
    normalize : bool, optional
        Whether to normalize the final tensor network, making use of the fact
        that the output tensor network is in right canonical form.
    cutoff_mode : {"rsum1", "rel", ...}, optional
        The mode to use when truncating the singular values of the decomposed
        tensors. See :func:`~quimb.tensor.tensor_split`. Note for the density
        matrix method the default 'rsum1' mode acts like 'rsum2' for the direct
        method due to truncating in the squared space.
    permute_arrays : bool or str, optional
        Whether to permute the array indices of the final tensor network into
        canonical order. If ``True`` will use the default order, otherwise if a
        string this specifies a custom order.
    optimize : str, optional
        The contraction path optimizer to use.
    sweep_reverse : bool, optional
        Whether to sweep in the reverse direction, resulting in a left
        canonical form instead of right canonical.
    canonize : bool, optional
        Dummy argument to match the signature of other compression methods.
    equalize_norms : bool or float, optional
        A float sets the target norm for the orthogonality center and stores
        the removed scale in ``tn.exponent``. ``True`` distributes the scale
        across tensors and can change the canonical form.
    inplace : bool, optional
        Whether to perform the compression inplace or not.
    contract_opts : dict, optional
        Supplied to :func:`~quimb.tensor.tensor_contract`. Values set here take
        precedence over any defaults.
    compress_opts : dict, optional
        Supplied to :func:`~quimb.tensor.tensor_core.tensor_split`. Values set
        here take precedence over any defaults.
    kwargs
        Extra keyword arguments are combined into `compress_opts`, though
        existing items in `compress_opts` take precedence over `kwargs`.

    Returns
    -------
    TensorNetwork
        The compressed tensor network, with canonical center at
        ``site_tags[0]`` ('right canonical' form) or ``site_tags[-1]`` ('left
        canonical' form) if ``sweep_reverse``.
    """
    contract_opts = ensure_dict(contract_opts)
    contract_opts.setdefault("optimize", optimize)
    contract_opts.setdefault("preserve_tensor", True)

    compress_opts = kwargs | ensure_dict(compress_opts)
    compress_opts.setdefault("max_bond", max_bond)
    compress_opts.setdefault("absorb", "lorthog")
    compress_opts.setdefault("method", "eigh")
    compress_opts.setdefault("positive", 1)
    compress_opts.setdefault("cutoff", cutoff)
    compress_opts.setdefault("cutoff_mode", cutoff_mode)

    if not canonize:
        warnings.warn("`canonize=False` is ignored for the `dm` method.")

    if site_tags is None:
        site_tags = tn.site_tags
    if sweep_reverse:
        site_tags = tuple(reversed(site_tags))
    site_tags, untag_groups = parse_site_tag_groups(tn, site_tags)
    N = len(site_tags)

    ket = enforce_1d_like(
        tn, site_tags=site_tags, fix_bonds=None, inplace=inplace
    )
    fermion = ket.isfermionic()

    # partition outer indices, and create conjugate bra indices
    ket_site_inds = []
    bra_site_inds = []
    ketbra_indmap = {}
    for tag in site_tags:
        k_inds_i = []
        b_inds_i = []
        for kix in ket.select(tag)._outer_inds & ket._outer_inds:
            bix = rand_uuid()
            k_inds_i.append(kix)
            b_inds_i.append(bix)
            ketbra_indmap[kix] = bix
        ket_site_inds.append(tuple(k_inds_i))
        bra_site_inds.append(tuple(b_inds_i))

    bra = ket.H
    # doing this means forming the norm doesn't do its own mangling
    bra.mangle_inner_()
    # needed to conjugate the right environments consistently with `bra`:
    # e.g. if `tn` is strip of a norm network, dummy modes already paired
    inner_dummy_labels = get_inner_dummy_labels(ket) if fermion else ()
    # form the overlapping double layer TN
    norm = bra & ket
    # open the bra's indices back up
    bra.reindex_(ketbra_indmap)

    # map every ket index to its bra layer equivalent
    kb_indmap = {}
    for tk, tb in zip(ket.tensors, bra.tensors):
        kb_indmap.update(zip(tk.inds, tb.inds))

    # construct dense left environments
    # (n.b. K, B generally *collection* of tensors)
    #
    #     K══K══K══K══            ╔═K══          ╔═
    #     │  │  │  │       ->    LE │     = ... LE
    #     B══B══B══B══            ╚═B══          ╚═
    #     0  1  2  3            i-1 i            i
    #
    left_envs = {}
    left_envs[1] = norm.select(site_tags[0]).contract(
        drop_tags=True, **contract_opts
    )
    # always normalize these to avoid long chains blowup - scale irrelevant
    left_envs[1].normalize_()
    for i in range(2, N):
        left_envs[i] = tensor_contract(
            left_envs[i - 1],
            *norm.select_tensors(site_tags[i - 1]),
            drop_tags=True,
            **contract_opts,
        )
        left_envs[i].normalize_()

    # build projectors and right environments
    Us = [None] * N
    right_env_ket = None
    right_env_bra = None
    new_bonds = collections.defaultdict(rand_uuid)
    exponent = 0.0

    for i in range(N - 1, 0, -1):
        left_inds = list(ket_site_inds[i])
        right_inds = list(bra_site_inds[i])
        if right_env_ket is not None:
            left_inds.append(new_bonds["k", i + 1])
            right_inds.append(new_bonds["b", i + 1])

        # ket side bonds of left environment bound rank of rho
        lk_inds = [ix for ix in left_envs[i].inds if ix in ket.ind_map]
        rank = math.prod(map(left_envs[i].ind_size, lk_inds))
        size = math.prod(map(ket.ind_size, ket_site_inds[i]))
        if right_env_ket is not None:
            size *= right_env_ket.ind_size(new_bonds["k", i + 1])

        # construct conjugate projector separately below
        bix = rand_uuid()

        if size > rank:
            # rho explicilty rank deficient, so QR ket side instead
            #
            #          │   ┃                │  ┃  ... left_inds
            #       ═══K══REk     =>        QQQQ
            #      :                         ┃   ... qix
            #      :                       ══R
            #      lk_inds                :
            #     i-1  i  i+1
            #
            x_tensors = list(ket.select_tensors(site_tags[i]))
            if right_env_ket is not None:
                x_tensors.append(right_env_ket)
            xi = tensor_contract(*x_tensors, **contract_opts)

            qix = rand_uuid()
            tq, tr = xi.split(
                left_inds=left_inds,
                right_inds=lk_inds,
                method="qr",
                absorb="right",
                cutoff=0.0,
                get="tensors",
                bond_ind=qix,
                # keep Q even with no dummy modes, like the eigh projectors
                **({"charge_side": "right"} if fermion else {}),
            )

            # form the smaller core, which has same spectrum as rho
            #
            #          ┃   ... qix
            #       ╔══R                     ┃
            #      LE            =>          si
            #       ╚══R*                    ┃
            #          ┃   ... qix_b
            #
            # conjugate like the right environment, qix being the outer index
            qix_b = rand_uuid()
            trb = tr.conj(
                output_inds=(qix,),
                inner_dummy_labels=inner_dummy_labels,
            )
            trb.reindex_({qix: qix_b, **{ix: kb_indmap[ix] for ix in lk_inds}})
            si = tensor_contract(tr, left_envs[i], trb, **contract_opts)

            if fermion:
                _phase_dm_operator(si, (qix,), (qix_b,))

            # split it, then map the eigenvectors back with Q
            #
            #                   │  ┃         │  ┃  ... left_inds
            #      ┃            QQQQ         UUUU
            #      si    =>      ┃     =>     ┃   ... bix
            #      ┃             W
            #                    ┃
            #
            tw = si.split(
                left_inds=(qix,),
                right_inds=(qix_b,),
                get="tensors",
                bond_ind=bix,
                **compress_opts,
            )[0]
            U = tq @ tw
        else:
            # form the reduced density matrix
            #
            #                          ket_site_inds[i]
            #          │   ┃           :  new_bonds["k", i + 1]
            #       ╔══K══REk          │  ┃
            #      LE            =>    rhoi
            #       ╚══B══REb          │  ┃
            #          │   ┃           :  new_bonds["b", i + 1]
            #                          bra_site_inds[i]
            #     i-1  i  i+1
            #
            rho_tensors = [
                left_envs[i],
                *ket.select_tensors(site_tags[i]),
                *bra.select_tensors(site_tags[i]),
            ]
            if right_env_ket is not None:
                rho_tensors.extend([right_env_ket, right_env_bra])

            # contract and then split it
            #
            #                    │  ┃  ... left_inds
            #     │  ┃           UUUU
            #     │  ┃            ┃
            #     rhoi    =>      s    ... bix, with size max_bond
            #     │  ┃            ┃
            #     │  ┃           UHUH
            #                    │  ┃  ... right_inds
            #
            rhoi = tensor_contract(*rho_tensors, **contract_opts)

            if fermion:
                _phase_dm_operator(rhoi, left_inds, right_inds)

            U = rhoi.split(
                left_inds=left_inds,
                right_inds=right_inds,
                get="tensors",
                bond_ind=bix,
                **compress_opts,
            )[0]

        # turn bond into 'virtual right' indices
        #
        #     │  ┃
        #     UUUU
        #      ┃   ...new_bonds["k", i]
        #     ✂
        #      ┃   ...new_bonds["b", i], on the conjugate
        #     UHUH
        #     │  ┃
        #
        U.reindex_({bix: new_bonds["k", i]})
        Us[i] = U

        # attach the unitaries to the right environments and contract
        #
        #         ┃
        #       UUUUU†             new_bonds["k", i]
        #       │   ┃     =>       ┃
        #     ══K══REk          ══REk
        #
        #       i   i+1            i
        #
        #     ══B══REb          ══REb
        #       │   ┃     =>       ┃
        #       UHUHU†             new_bonds["b", i]
        #         ┃
        #
        if fermion:
            Uc = _conj_project(U, new_bonds["k", i])
        else:
            Uc = U.H
        kb_indmap[new_bonds["k", i]] = new_bonds["b", i]
        right_ket_tensors = [*ket.select_tensors(site_tags[i]), Uc]
        if right_env_ket is not None:
            # we have already done one move -> have right envs
            right_ket_tensors.append(right_env_ket)

        right_env_ket, result_exponent = tensor_contract(
            *right_ket_tensors,
            drop_tags=True,
            # simple always strip, to avoid long chain blowup
            strip_exponent=True,
            **contract_opts,
        )
        exponent += result_exponent

        # derive the bra environment by conjugating and relabeling the ket
        right_env_bra = right_env_ket.conj(
            output_inds=(new_bonds["k", i],),
            inner_dummy_labels=inner_dummy_labels,
        )
        right_env_bra.reindex_(
            {ix: kb_indmap[ix] for ix in right_env_bra.inds}
        )

    # form the final site
    #
    #     │   ┏━━         │
    #     K══REk     =    U━━
    #     0   1           0
    #
    Us[0] = tensor_contract(
        *ket.select_tensors(site_tags[0]), right_env_ket, **contract_opts
    )
    if not equalize_norms:
        # put the stripped scale back into the canonical center only
        Us[0].modify(data=Us[0].data * 10**exponent)
        exponent = 0.0

    new = _form_final_tn_from_tensor_sequence(
        tn=tn,
        ts=Us,
        normalize=normalize,
        sweep_reverse=sweep_reverse,
        permute_arrays=permute_arrays,
        equalize_norms=equalize_norms,
        exponent=exponent,
        inplace=inplace,
    )

    untag_groups(new)
    return new


def tensor_network_1d_compress_zipup(
    tn: TensorNetwork,
    max_bond=None,
    cutoff=1e-10,
    site_tags=None,
    canonize=True,
    normalize=False,
    cutoff_mode="rel",
    permute_arrays=True,
    optimize="auto-hq",
    sweep_reverse=False,
    equalize_norms=False,
    contract_opts=None,
    canonize_opts=None,
    compress_opts=None,
    inplace=False,
    **kwargs,
):
    """Compress a 1D-like tensor network using the 'zip-up' algorithm due to
    'Minimally Entangled Typical Thermal State Algorithms', E.M. Stoudenmire &
    Steven R. White (https://arxiv.org/abs/1002.1305). The returned tensor
    network will have one tensor per site, in the order given by ``site_tags``,
    with canonical center at ``site_tags[0]`` ('right' canonical form).

    The zipup algorithm scales better than the direct and density matrix
    methods when multiple tensors are present at each site (such as MPO-MPS
    multiplication), but is less accurate due to the compressions taking place
    in an only pseudo-canonical gauge. It generally also only makes sense in
    the fixed bond dimension case, as opposed to relying on a specific
    `cutoff` only.

    Parameters
    ----------
    tn : TensorNetwork
        The tensor network to compress. Every tensor should have exactly one of
        the site tags. Each site can have multiple tensors and output indices.
    max_bond : int
        The maximum bond dimension to compress to.
    cutoff : float, optional
        A dynamic threshold for discarding singular values when compressing.
    site_tags : sequence of str or tag groups, optional
        Tags that identify and order sites. Defaults to ``tn.site_tags``.
        Each item can group tags as described by
        :func:`~quimb.tensor.parse_site_tag_groups`. The output has one tensor
        per item.
    canonize : bool, optional
        Whether to pseudo canonicalize the initial tensor network.
    normalize : bool, optional
        Whether to normalize the final tensor network, making use of the fact
        that the output tensor network is in right canonical form.
    cutoff_mode : {"rel", "rsum2", ...}, optional
        The mode to use when truncating the singular values of the decomposed
        tensors. See :func:`~quimb.tensor.tensor_split`.
    permute_arrays : bool or str, optional
        Whether to permute the array indices of the final tensor network into
        canonical order. If ``True`` will use the default order, otherwise if a
        string this specifies a custom order.
    optimize : str, optional
        The contraction path optimizer to use.
    sweep_reverse : bool, optional
        Whether to sweep in the reverse direction, resulting in a left
        canonical form instead of right canonical.
    equalize_norms : bool or float, optional
        A float sets the target norm for the orthogonality center and stores
        the removed scale in ``tn.exponent``. ``True`` distributes the scale
        across tensors and can change the canonical form.
    contract_opts : dict, optional
        Supplied to :func:`~quimb.tensor.tensor_contract`. Values set here
        take precedence over any defaults.
    canonize_opts : dict, optional
        Supplied to :func:`~quimb.tensor.TensorNetwork.canonize_around_` when
        pseudo-canonicalizing. Values set here take precedence over defaults.
    inplace : bool, optional
        Whether to perform the compression inplace or not.
    compress_opts : dict, optional
        Supplied to :func:`~quimb.tensor.tensor_split`. Values set here take
        precedence over defaults.
    kwargs
        Extra keyword arguments are combined into `compress_opts`, though
        existing items in `compress_opts` take precedence over `kwargs`.

    Returns
    -------
    TensorNetwork
        The compressed tensor network, with canonical center at
        ``site_tags[0]`` ('right canonical' form) or ``site_tags[-1]`` ('left
        canonical' form) if ``sweep_reverse``.
    """
    contract_opts = ensure_dict(contract_opts)
    contract_opts.setdefault("optimize", optimize)

    canonize_opts = ensure_dict(canonize_opts)
    canonize_opts.setdefault("equalize_norms", equalize_norms)

    compress_opts = kwargs | ensure_dict(compress_opts)
    compress_opts.setdefault("max_bond", max_bond)
    compress_opts.setdefault("cutoff", cutoff)
    compress_opts.setdefault("cutoff_mode", cutoff_mode)
    compress_opts.setdefault("absorb", "left")

    if site_tags is None:
        site_tags = tn.site_tags
    if sweep_reverse:
        site_tags = tuple(reversed(site_tags))
    site_tags, untag_groups = parse_site_tag_groups(tn, site_tags)
    N = len(site_tags)

    tn = enforce_1d_like(
        tn, site_tags=site_tags, fix_bonds=None, inplace=inplace
    )

    # calculate the local site (outer) indices
    site_inds = [
        tuple(tn.select(tag)._outer_inds & tn._outer_inds) for tag in site_tags
    ]

    if canonize:
        # put in 'pseudo' left canonical form:
        # (NB: diagrams assume MPO-MPS but algorithm is agnostic)
        #
        #     │ │ │ │ │ │ │ │ │ │
        #     ▶─▶─▶─▶─▶─▶─▶─▶─▶─○  MPO
        #     │ │ │ │ │ │ │ │ │ │
        #     ▶─▶─▶─▶─▶─▶─▶─▶─▶─○  MPS
        #
        site_of = {
            tid: i
            for i, tag in enumerate(site_tags)
            for tid in tn._get_tids_from_tags(tag)
        }

        def sorter(tid, tn, distances, connectivity):
            # absorb whole sites in order, so each tensor is first reached
            # from the site to its right. otherwise a layer with smaller
            # bonds there, e.g. a right canonical MPS, is reached through
            # the bonds within its own site and left ungauged
            return (site_of[tid], connectivity[tid])

        canonize_opts["span_opts"] = {
            "sorter": sorter,
            **ensure_dict(canonize_opts.get("span_opts")),
        }
        tn = tn.canonize_around_(site_tags[-1], **canonize_opts)

    # zip along the bonds
    ts = [None] * N
    bix = None
    Us = None
    exponent = 0.0
    for i in range(N - 1, 0, -1):
        #          U*s VH
        #      │ │     │ │
        #     ─▶─▶──□━━◀━◀━
        #      │ │ ╱    :
        #     ─▶─▶    max_bond
        #        i
        #        .... contract
        if Us is None:
            # first site
            C = tensor_contract(
                *tn.select_tensors(site_tags[i]), **contract_opts
            )
        else:
            C = tensor_contract(
                Us,
                *tn.select_tensors(site_tags[i]),
                strip_exponent=equalize_norms,
                **contract_opts,
            )
            if equalize_norms:
                C, result_exponent = C
                exponent += result_exponent
        #         i
        #      │  │    │ │
        #     ─▶──□━━━━◀━◀━
        #      │ ╱   :
        #     ─▶  :  bix
        #         C
        right_inds = list(site_inds[i])
        if bix is not None:
            right_inds.append(bix)

        # the new bond index, keep track for above
        bix = rand_uuid()

        Us, VH = C.split(
            left_inds=None,
            right_inds=right_inds,
            bond_ind=bix,
            get="tensors",
            **compress_opts,
        )
        Us.drop_tags()
        ts[i] = VH
        #           i
        #      │    │  │ │
        #     ─▶──□━◀━━◀━◀━
        #      │ ╱
        #     ─▶  : :
        #       U*s VH

    # compute final site
    ts[0] = tensor_contract(
        Us, *tn.select_tensors(site_tags[0]), **contract_opts
    )

    new = _form_final_tn_from_tensor_sequence(
        tn=tn,
        ts=ts,
        normalize=normalize,
        sweep_reverse=sweep_reverse,
        permute_arrays=permute_arrays,
        equalize_norms=equalize_norms,
        exponent=exponent,
        inplace=inplace,
    )

    untag_groups(new)
    return new


def _do_direct_sweep(
    tn: TensorNetwork,
    site_tags,
    max_bond,
    cutoff,
    cutoff_mode,
    equalize_norms,
    normalize,
    permute_arrays,
    compress_opts=None,
    **kwargs,
):
    compress_opts = kwargs | ensure_dict(compress_opts)
    compress_opts.setdefault("max_bond", max_bond)
    compress_opts.setdefault("cutoff", cutoff)
    compress_opts.setdefault("cutoff_mode", cutoff_mode)
    compress_opts.setdefault("absorb", "left")
    compress_opts.setdefault("reduced", "right")
    compress_opts.setdefault("equalize_norms", False)

    for i in range(len(site_tags) - 1, 0, -1):
        # compress and shift canonical center
        tn.compress_between(site_tags[i - 1], site_tags[i], **compress_opts)
        if equalize_norms:
            # only rescale the non-isometric tensor
            tn.strip_exponent(tn[site_tags[i - 1]], value=equalize_norms)

    if normalize:
        # make use of the fact that the output is in right canonical form
        tn[site_tags[0]].normalize_()
        tn.exponent = 0.0
        equalize_norms = False

    # possibly put the array indices in canonical order (e.g. when MPS or MPO)
    possibly_permute_(tn, permute_arrays)

    if equalize_norms is True:
        tn.equalize_norms_()
    elif equalize_norms:
        # only rescale the non-isometric tensor, keeping the canonical form
        tn.strip_exponent(tn[site_tags[0]], value=equalize_norms)

    return tn


def tensor_network_1d_compress_zipup_oversample(
    tn: TensorNetwork,
    max_bond=None,
    max_bond_oversample=None,
    cutoff=1e-10,
    cutoff_oversample="auto",
    site_tags=None,
    canonize=True,
    normalize=False,
    cutoff_mode="rsum2",
    cutoff_mode_oversample="rel",
    permute_arrays=True,
    optimize="auto-hq",
    sweep_reverse=False,
    equalize_norms=False,
    contract_opts=None,
    canonize_opts=None,
    compress_opts=None,
    compress_opts_final=None,
    inplace=False,
    **kwargs,
):
    """Compress this 1D-like tensor network using the 'zip-up first' algorithm,
    that is, first compressing the tensor network to a larger bond dimension
    using the 'zip-up' algorithm, then compressing to the desired bond
    dimension using a direct sweep.

    Depending on the value of ``max_bond`` and ``max_bond_oversample``, this
    can be scale better than the direct and density matrix methods, but reach
    close to the same accuracy. As with the 'zip-up' method, there is no
    advantage unless there are multiple tensors per site, and it generally only
    makes sense in the fixed bond dimension case, as opposed to relying on a
    specific `cutoff` only.

    Parameters
    ----------
    tn : TensorNetwork
        The tensor network to compress. Every tensor should have exactly one of
        the site tags. Each site can have multiple tensors and output indices.
    max_bond : int
        The final maximum bond dimension to compress to.
    max_bond_oversample : int, optional
        The intermediate maximum bond dimension to compress to using the
        'zip-up' algorithm. If not given and `max_bond` is, this is set as
        twice the target bond dimension, ``2 * max_bond``.
    cutoff : float, optional
        A dynamic threshold for discarding singular values when compressing.
    cutoff_oversample : float or "auto", optional
        A dynamic threshold for discarding singular values when compressing to
        the intermediate bond dimension using the 'zip-up' algorithm.
        With ``"auto"``, use ``0.0`` for randomized SVD and ``1e-10`` for
        exact decompositions, independently of the final sweep's ``cutoff``.
    site_tags : sequence of str or tag groups, optional
        Tags that identify and order sites. Defaults to ``tn.site_tags``.
        Each item can group tags as described by
        :func:`~quimb.tensor.parse_site_tag_groups`. The output has one tensor
        per item.
    canonize : bool, optional
        Whether to pseudo canonicalize the initial tensor network.
    normalize : bool, optional
        Whether to normalize the final tensor network, making use of the fact
        that the output tensor network is in right canonical form.
    cutoff_mode : {"rsum2", "rel", ...}, optional
        The mode used in the final canonical sweep.
        See :func:`~quimb.tensor.tensor_split`.
    cutoff_mode_oversample : {"rel", "rsum2", ...}, optional
        The mode used in the intermediate pseudo-canonical zipup step,
        independently of the final sweep. Defaults to ``"rel"``.
    permute_arrays : bool or str, optional
        Whether to permute the array indices of the final tensor network into
        canonical order. If ``True`` will use the default order, otherwise if a
        string this specifies a custom order.
    optimize : str, optional
        The contraction path optimizer to use.
    sweep_reverse : bool, optional
        Whether to sweep in the reverse direction, resulting in a left
        canonical form instead of right canonical.
    equalize_norms : bool or float, optional
        A float sets the target norm for the orthogonality center and stores
        the removed scale in ``tn.exponent``. ``True`` distributes the scale
        across tensors and can change the canonical form.
    contract_opts : dict, optional
        Supplied to :func:`~quimb.tensor.tensor_contract`. Values set here
        take precedence over any defaults.
    canonize_opts : dict, optional
        Supplied to :func:`tensor_network_1d_compress_zipup` when
        pseudo-canonicalizing in the oversampling step.
    compress_opts : dict, optional
        Supplied to :func:`~quimb.tensor.tensor_split` in the intermediate
        zipup step only. Values set here take precedence over defaults.
    compress_opts_final : dict, optional
        Options for the final direct sweep, independently of ``compress_opts``.
        Defaults to exact SVD. Values set here override the final sweep's
        ``max_bond``, ``cutoff``, and ``cutoff_mode``.
    inplace : bool, optional
        Whether to perform the compression inplace or not.
    kwargs
        Extra keyword arguments are combined into `compress_opts`, though
        existing items in `compress_opts` take precedence over `kwargs`.

    Returns
    -------
    TensorNetwork
        The compressed tensor network, with canonical center at
        ``site_tags[0]`` ('right canonical' form) or ``site_tags[-1]`` ('left
        canonical' form) if ``sweep_reverse``.
    """
    compress_opts = kwargs | ensure_dict(compress_opts)

    if max_bond_oversample is None:
        if max_bond is not None:
            max_bond_oversample = 2 * max_bond
        else:
            warnings.warn(
                "Both `max_bond` and `max_bond_oversample` are None, "
                "typically relying on `cutoff` and `cutoff_oversample` only is"
                " not recommended for this method."
            )
    elif isinstance(max_bond_oversample, float):
        if max_bond is not None:
            # assume a multiplier
            max_bond_oversample = round(max_bond * max_bond_oversample)
        else:
            raise ValueError(
                "`max_bond_oversample` cannot be "
                "a float (a multiplier) if `max_bond` is None."
            )
    else:
        # assume manually supplied, `max_bond` is not needed
        max_bond_oversample = int(max_bond_oversample)

    if site_tags is None:
        site_tags = tn.site_tags
    if sweep_reverse:
        site_tags = tuple(reversed(site_tags))
    site_tags, untag_groups = parse_site_tag_groups(tn, site_tags)

    # yields right canonical form w.r.t site_tags
    tn = tensor_network_1d_compress_zipup(
        tn,
        max_bond=max_bond_oversample,
        cutoff=cutoff_oversample,
        site_tags=site_tags,
        canonize=canonize,
        cutoff_mode=cutoff_mode_oversample,
        optimize=optimize,
        permute_arrays=False,  # handle after direct sweep
        sweep_reverse=True,
        equalize_norms=equalize_norms,
        contract_opts=contract_opts,
        canonize_opts=canonize_opts,
        compress_opts=compress_opts,
        inplace=inplace,
    )
    # direct sweep in other direction
    new = _do_direct_sweep(
        tn=tn,
        site_tags=site_tags,
        max_bond=max_bond,
        cutoff=cutoff,
        cutoff_mode=cutoff_mode,
        equalize_norms=equalize_norms,
        normalize=normalize,
        permute_arrays=permute_arrays,
        compress_opts=compress_opts_final,
    )

    untag_groups(new)
    return new


def _conj_project(tq: Tensor, bond_ind: str) -> Tensor:
    """Conjugate the isometry ``tq``, such that the pair resolves to the
    identity when inserted back into a tensor network on ``bond_ind``.

    Fermionic data needs possible phases on the contracted indices.

    Parameters
    ----------
    tq : Tensor
        The isometry, ``bond_ind`` being its only index not contracted back
        into the network.
    bond_ind : str
        The new bond index produced when ``tq`` was split off.

    Returns
    -------
    Tensor
    """
    tqc = tq.copy()

    if tq.isfermionic():
        axes = tq.inds.index(bond_ind)
        tqc.modify(data=tq.data.conj_project(axes=axes))
    else:
        tqc.conj_()

    return tqc


def _do_sweep_compress_from_low_rank_left_envs(
    tn: TensorNetwork,
    local_tns: list[TensorNetwork],
    left_envs: dict[int, Tensor],
    left_env_inds: dict[int, list[str]],
    contract_opts: dict,
    project_opts: dict,
    equalize_norms: bool | float,
    normalize: bool,
    sweep_reverse: bool,
    permute_arrays: bool | str,
    inplace: bool,
) -> TensorNetwork:
    """Form a compressed MPS for any method that produces a sequence of
    low-rank 'left environments' such as SRC.

    Parameters
    ----------
    tn : TensorNetwork
        The original target tensor network.
    local_tns : list[TensorNetwork, ...]
        The tensor network partitioned into each local site.
    left_envs : sequence[int, Tensor]
        The left environment tensors, keyed by the site they are the
        environment for.
    left_env_inds : dict[int, sequence[str]]
        The 'left' indices of each left environment, typically only one.
    contract_opts : dict
        Supplied to :func:`~quimb.tensor.tensor_contract` when contracting
        tensors during the sweep. Values set here take precedence over
        defaults.
    project_opts : dict
        Supplied to :func:`~quimb.tensor.tensor_split` when forming the
        orthogonal projectors. The method should produce a left isometry, for
        example ``method="svd:eig"``. Values set here take precedence over
        defaults.
    equalize_norms : bool or float
        A float sets the target norm for the orthogonality center and stores
        the removed scale in ``tn.exponent``. ``True`` distributes the scale
        across tensors and can change the canonical form.
    normalize : bool
        Whether to normalize the final tensor network, making use of the fact
        that the output tensor network is in right canonical form.
    sweep_reverse : bool
        Whether to reverse the order the tensors are inserted, e.g. if
        `site_tags` have been reversed, purely for cosmetic ordering of the
        resulting `tensor_map`.
    permute_arrays : bool or str
        Whether to permute the array indices of the final tensor network into
        canonical order. If ``True`` will use the default order, if any (e.g.
        MatrixProductState), otherwise if a string this specifies a custom
        order.
    inplace : bool
        Whether to perform the compression inplace or not.

    Returns
    -------
    TensorNetwork
    """
    project_opts = ensure_dict(project_opts)
    project_opts.setdefault("method", "qr")
    project_opts.setdefault("absorb", "lorthog")
    project_opts.setdefault("cutoff", 0.0)

    # we sweep in from the right
    L = len(local_tns)
    Us = [None] * L
    right_env = None
    exponent = 0.0
    for i in range(L - 1, 0, -1):
        # contract the environments with the current site
        #
        #     left_env_inds[i]
        #         ┃
        #         ┃   │   ┃
        #         ▓▓━━█━━▓▓       (MPO-MPS example)
        #      LE ▓▓  │  ▓▓ RE
        #         ▓▓━━█━━▓▓
        #        i-1  i  i+1
        #
        ts = [left_envs[i], *local_tns[i]]
        if i < L - 1:
            ts.append(right_env)
        t = tensor_contract(*ts, **contract_opts)

        # perform QR to get the projector!
        #
        #  left_env_inds[i]
        #       ┃
        #       ┃  │  ┃
        #     R ░━━▒▒▒▒ Q
        #          i  i+1
        #
        tq, _ = t.split(
            left_inds=None,  # auto calc
            right_inds=left_env_inds[i],
            get="tensors",
            **project_opts,
        )
        Us[i] = tq

        # now we contract the projector with one more site
        # to form the right environment tensor
        #
        #         ┃
        #       ▒▒▒▒ Qdag
        #       │  ┃         (MPO-MPS example)
        #     ━━█━━▓▓
        #       │  ▓▓ RE
        #     ━━█━━▓▓
        #       i  i+1
        #
        # the new bond is the only index of tq not already in t
        (bond_ind,) = (ix for ix in tq.inds if ix not in t.inds)
        ts = [*local_tns[i], _conj_project(tq, bond_ind)]
        if i < L - 1:
            # include the right environment
            ts.append(right_env)

        right_env = tensor_contract(
            *ts, strip_exponent=equalize_norms, **contract_opts
        )
        if equalize_norms:
            # exponent also returned
            right_env, result_exponent = right_env
            exponent += result_exponent

    # handle the final site
    #
    #       │  ┃
    #       █━━▓▓
    #       │  ▓▓ RE
    #       █━━▓▓
    #     i=0  1
    #
    Us[0] = (local_tns[0] | right_env).contract(all, **contract_opts)

    # inherit all tags on each site from original tensor network
    for i in range(L):
        Us[i].modify(tags=local_tns[i].tags)

    new = _form_final_tn_from_tensor_sequence(
        tn=tn,
        ts=Us,
        normalize=normalize,
        sweep_reverse=sweep_reverse,
        permute_arrays=permute_arrays,
        equalize_norms=equalize_norms,
        exponent=exponent,
        inplace=inplace,
    )

    return new


def _src_get_local_noise_tensors(
    tn,
    rng,
    noise_mode,
    noise_dist,
    max_bond,
    Bix,
    inds,
    ind_sizes,
    site_tag,
):
    xp = tn.get_namespace()

    def fill_fn(shape):
        return xp.random.array(shape, dist=noise_dist, rng=rng)

    # get random sampling tensors for the previous site
    if noise_mode == "joint":
        # one big noise tensor for all output legs on this site
        tws = [
            Tensor(
                data=fill_fn((max_bond, *ind_sizes)),
                inds=(Bix, *inds),
                tags=(site_tag,),
            )
        ]
    elif noise_mode == "separable":
        # one stack of noise vectors for each leg on this site
        tws = [
            Tensor(
                data=fill_fn((max_bond, d)),
                inds=(Bix, ix),
                tags=(site_tag,),
            )
            for ix, d in zip(inds, ind_sizes)
        ]
    elif noise_mode == "symmetric":
        # reuse the same noise for all output legs on this site
        data = fill_fn((max_bond, ind_sizes[0]))
        tws = [
            Tensor(
                data=data,
                inds=(Bix, ix),
                tags=(site_tag,),
            )
            for ix in inds
        ]
    else:
        raise ValueError(
            f"Unknown noise mode {noise_mode!r}, "
            "should be one of 'separable', 'symmetric', or 'joint'."
        )

    return tws


def tensor_network_1d_compress_sdc(
    tn: TensorNetwork,
    max_bond: int,
    cutoff=1e-10,
    site_tags=None,
    normalize=False,
    cutoff_mode="rel",
    permute_arrays=True,
    optimize="auto-hq",
    sweep_reverse=False,
    canonize=True,
    equalize_norms=False,
    contract_opts=None,
    project_opts=None,
    compress_opts=None,
    inplace=False,
    **kwargs,
):
    """Compress any 1D-like tensor network using 'Successive Deterministic
    Compression' (SDC) https://arxiv.org/abs/2601.19650.

    This first forms a sequence of low-rank left environments using successive
    SVDs, then uses these to form the compressed tensor network with a sweep in
    the opposite direction. SDC is a deterministic analogue of successive
    randomized compression (SRC).

    Parameters
    ----------
    tn : TensorNetwork
        The tensor network to compress. Every tensor should have exactly one of
        the site tags. Each site can have multiple tensors and output indices.
    max_bond : int, optional
        The maximum bond dimension to compress to. If not given, only
        ``cutoff`` is used.
    cutoff : float, optional
        A dynamic threshold for discarding singular values when forming the
        low-rank left environments.
    site_tags : sequence of str or tag groups, optional
        Tags that identify and order sites. Defaults to ``tn.site_tags``.
        Each item can group tags as described by
        :func:`~quimb.tensor.parse_site_tag_groups`. The output has one tensor
        per item.
    normalize : bool, optional
        Whether to normalize the final tensor network, making use of the fact
        that the output tensor network is in right canonical form.
    cutoff_mode : {"rel", "rsum2", ...}, optional
        The mode to use when truncating the singular values of the left
        environments. See :func:`~quimb.tensor.tensor_split`.
    permute_arrays : bool or str, optional
        Whether to permute the array indices of the final tensor network into
        canonical order. If ``True`` will use the default order, otherwise if a
        string this specifies a custom order.
    optimize : str, optional
        The contraction path optimizer to use.
    sweep_reverse : bool, optional
        Whether to sweep in the reverse direction, resulting in a left
        canonical form instead of right canonical.
    canonize : bool, optional
        Whether to pseudo canonicalize the initial tensor network. This is not
        used by the SDC method, and so ignored.
    equalize_norms : bool or float, optional
        A float sets the target norm for the orthogonality center and stores
        the removed scale in ``tn.exponent``. ``True`` distributes the scale
        across tensors and can change the canonical form.
    contract_opts : dict, optional
        Supplied to :func:`~quimb.tensor.tensor_contract`. Values set here
        take precedence over any defaults.
    project_opts : dict, optional
        Supplied to :func:`~quimb.tensor.tensor_split` when forming the
        orthogonal projectors in the final sweep. The method should produce a
        left isometry, for example ``method="svd:eig"``. Values set here take
        precedence over defaults.
    compress_opts : dict, optional
        Supplied to :func:`~quimb.tensor.tensor_split` when forming the
        low-rank left environments, defaulting to ``method="svd:eig"``. Values
        set here take precedence over defaults.
    inplace : bool, optional
        Whether to perform the compression inplace or not.
    kwargs
        Extra keyword arguments are combined into `compress_opts`, though
        existing items in `compress_opts` take precedence over `kwargs`.

    Returns
    -------
    TensorNetwork
        The compressed tensor network, with canonical center at
        ``site_tags[0]`` ('right canonical' form) or ``site_tags[-1]`` ('left
        canonical' form) if ``sweep_reverse``.
    """
    if not canonize:
        warnings.warn("`canonize=False` is ignored for the `sdc` method.")

    contract_opts = ensure_dict(contract_opts)
    contract_opts.setdefault("optimize", optimize)
    contract_opts.setdefault("drop_tags", True)

    compress_opts = kwargs | ensure_dict(compress_opts)
    compress_opts.setdefault("method", "svd:eig")
    compress_opts.setdefault("max_bond", max_bond)
    compress_opts.setdefault("cutoff", cutoff)
    compress_opts.setdefault("cutoff_mode", cutoff_mode)
    compress_opts.setdefault("absorb", "rfactor")

    if site_tags is None:
        site_tags = tn.site_tags
    if sweep_reverse:
        site_tags = tuple(reversed(site_tags))
    site_tags, untag_groups = parse_site_tag_groups(tn, site_tags)
    L = len(site_tags)

    tn = enforce_1d_like(
        tn, site_tags=site_tags, fix_bonds=None, inplace=inplace
    )

    # first segment the tensor network into local sites
    local_tns = []
    local_inds = []
    cut_bonds = []
    cut = oset()
    output_inds = tn._outer_inds
    for i in range(L):
        # local network
        tni = tn.select(site_tags[i])
        local_tns.append(tni)
        # outer indices found on this site
        oix = oset.from_dict(tni.ind_map).intersection(output_inds)
        local_inds.append(oix)
        # all bonds (inc. long range) between sites <= i and sites > i
        vix = tni._outer_inds - output_inds
        cut = (cut - vix) | (vix - cut)
        cut_bonds.append(cut)

    left_envs = {}
    left_env_inds = {}
    for i in range(L - 1):
        # form the left environments
        #
        #      bix     ki      bix   ki
        #        ┃     │          ┃  │         (MPO-MPS example)
        #        ┗━▓▓━━█━━      Q ░░░░
        #       LE ▓▓  │    =>       ┗━━▓▓━━
        #          ▓▓━━█━━     new_bix  ▓▓ R
        #                               ▓▓━━
        #         i-1  i                 i
        #
        ts = [*local_tns[i]]
        left_inds = tuple(local_inds[i])
        if i > 0:
            ts.insert(0, left_envs[i])
            left_inds = (*left_env_inds[i], *left_inds)
        next_bix = rand_uuid()
        right_inds = cut_bonds[i]

        t = tensor_contract(
            *ts,
            output_inds=(*left_inds, *right_inds),
            **contract_opts,
        )
        if equalize_norms:
            # we don't need to track scaling since we are just projecting
            t.normalize_()

        _, tr = t.split(
            left_inds=left_inds,
            right_inds=right_inds,
            bond_ind=next_bix,
            get="tensors",
            **compress_opts,
        )
        left_envs[i + 1] = tr
        left_env_inds[i + 1] = (next_bix,)

    new = _do_sweep_compress_from_low_rank_left_envs(
        tn=tn,
        local_tns=local_tns,
        left_envs=left_envs,
        left_env_inds=left_env_inds,
        contract_opts=contract_opts,
        project_opts=project_opts,
        equalize_norms=equalize_norms,
        normalize=normalize,
        sweep_reverse=sweep_reverse,
        permute_arrays=permute_arrays,
        inplace=inplace,
    )

    untag_groups(new)
    return new


def tensor_network_1d_compress_sdc_oversample(
    tn: TensorNetwork,
    max_bond: int,
    max_bond_oversample=None,
    cutoff=1e-10,
    cutoff_oversample=0.0,
    site_tags=None,
    canonize=True,
    normalize=False,
    cutoff_mode="rsum2",
    cutoff_mode_oversample="rel",
    permute_arrays=True,
    optimize="auto-hq",
    sweep_reverse=False,
    equalize_norms=False,
    contract_opts=None,
    project_opts=None,
    compress_opts=None,
    compress_opts_final=None,
    inplace=False,
    **kwargs,
):
    """Compress this 1D-like tensor network using the 'sdc-oversample'
    algorithm, that is, first compressing the tensor network to a larger bond
    dimension using successive deterministic compression (SDC), then
    compressing to the desired bond dimension using a direct sweep.

    Parameters
    ----------
    tn : TensorNetwork
        The tensor network to compress. Every tensor should have exactly one of
        the site tags. Each site can have multiple tensors and output indices.
    max_bond : int
        The final maximum bond dimension to compress to.
    max_bond_oversample : int, optional
        The intermediate maximum bond dimension to compress to using the SDC
        algorithm. If not given, this is set as
        ``max(round(1.5 * max_bond), max_bond + 10)``. If given as a float,
        this is assumed to be a multiplier of `max_bond`.
    cutoff : float, optional
        A dynamic threshold for discarding singular values during the final
        direct sweep.
    cutoff_oversample : float, optional
        A dynamic threshold for discarding singular values when forming the
        SDC left environments at the intermediate bond dimension.
    site_tags : sequence of str or tag groups, optional
        Tags that identify and order sites. Defaults to ``tn.site_tags``.
        Each item can group tags as described by
        :func:`~quimb.tensor.parse_site_tag_groups`. The output has one tensor
        per item.
    canonize : bool, optional
        Whether to pseudo canonicalize the initial tensor network. This is not
        used by the SDC method, and so ignored.
    normalize : bool, optional
        Whether to normalize the final tensor network, making use of the fact
        that the output tensor network is in right canonical form.
    cutoff_mode : {"rsum2", "rel", ...}, optional
        The mode used in the final canonical sweep.
        See :func:`~quimb.tensor.tensor_split`.
    cutoff_mode_oversample : {"rel", "rsum2", ...}, optional
        The mode used for the intermediate low-rank left environments,
        independently of the final sweep. Defaults to ``"rel"``.
    permute_arrays : bool or str, optional
        Whether to permute the array indices of the final tensor network into
        canonical order. If ``True`` will use the default order, otherwise if a
        string this specifies a custom order.
    optimize : str, optional
        The contraction path optimizer to use.
    sweep_reverse : bool, optional
        Whether to sweep in the reverse direction, resulting in a left
        canonical form instead of right canonical.
    equalize_norms : bool or float, optional
        A float sets the target norm for the orthogonality center and stores
        the removed scale in ``tn.exponent``. ``True`` distributes the scale
        across tensors and can change the canonical form.
    contract_opts : dict, optional
        Supplied to :func:`~quimb.tensor.tensor_contract`. Values set here
        take precedence over any defaults.
    project_opts : dict, optional
        Supplied to :func:`~quimb.tensor.tensor_split` when forming the
        orthogonal projectors in the SDC step. Values set here take precedence
        over defaults.
    compress_opts : dict, optional
        Supplied to :func:`~quimb.tensor.tensor_split` in the intermediate
        SDC step only. Values set here take precedence over defaults.
    compress_opts_final : dict, optional
        Options for the final direct sweep, independently of ``compress_opts``.
        Defaults to exact SVD. Values set here override the final sweep's
        ``max_bond``, ``cutoff``, and ``cutoff_mode``.
    inplace : bool, optional
        Whether to perform the compression inplace or not.
    kwargs
        Extra keyword arguments are combined into `compress_opts`, though
        existing items in `compress_opts` take precedence over `kwargs`.

    Returns
    -------
    TensorNetwork
        The compressed tensor network, with canonical center at
        ``site_tags[0]`` ('right canonical' form) or ``site_tags[-1]`` ('left
        canonical' form) if ``sweep_reverse``.
    """
    compress_opts = kwargs | ensure_dict(compress_opts)

    if max_bond is None:
        raise ValueError(
            "`max_bond` must be given for the `sdc-oversample` method."
        )

    if max_bond_oversample is None:
        max_bond_oversample = max(round(1.5 * max_bond), max_bond + 10)
    elif isinstance(max_bond_oversample, float):
        max_bond_oversample = round(max_bond * max_bond_oversample)
    else:
        max_bond_oversample = int(max_bond_oversample)

    if not canonize:
        warnings.warn(
            "`canonize=False` is ignored for the `sdc-oversample` method."
        )

    if site_tags is None:
        site_tags = tn.site_tags
    if sweep_reverse:
        site_tags = tuple(reversed(site_tags))
    site_tags, untag_groups = parse_site_tag_groups(tn, site_tags)

    # yields right canonical form with respect to site_tags
    tn = tensor_network_1d_compress_sdc(
        tn,
        max_bond=max_bond_oversample,
        cutoff=cutoff_oversample,
        site_tags=site_tags,
        normalize=False,
        cutoff_mode=cutoff_mode_oversample,
        permute_arrays=False,
        optimize=optimize,
        sweep_reverse=True,
        equalize_norms=equalize_norms,
        contract_opts=contract_opts,
        project_opts=project_opts,
        compress_opts=compress_opts,
        inplace=inplace,
    )

    # direct sweep in the other direction
    new = _do_direct_sweep(
        tn=tn,
        site_tags=site_tags,
        max_bond=max_bond,
        cutoff=cutoff,
        cutoff_mode=cutoff_mode,
        equalize_norms=equalize_norms,
        normalize=normalize,
        permute_arrays=permute_arrays,
        compress_opts=compress_opts_final,
    )

    untag_groups(new)
    return new


def tensor_network_1d_compress_sdcr(
    tn: TensorNetwork,
    max_bond: int,
    cutoff="auto",
    site_tags=None,
    normalize=False,
    cutoff_mode="rel",
    permute_arrays=True,
    optimize="auto-hq",
    sweep_reverse=False,
    canonize=True,
    equalize_norms=False,
    contract_opts=None,
    project_opts=None,
    compress_opts=None,
    inplace=False,
    **kwargs,
):
    """Compress any 1D-like tensor network using 'Successive Deterministic
    Compression' (SDC) https://arxiv.org/abs/2601.19650, but forming the
    low-rank left environments with a randomized rather than exact SVD. Since
    the left environments are just a 'sketch' and can be very rough, no
    oversampling or power iterations are used by default.

    Parameters
    ----------
    tn : TensorNetwork
        The tensor network to compress. Every tensor should have exactly one of
        the site tags. Each site can have multiple tensors and output indices.
    max_bond : int
        The maximum bond dimension to compress to, also the rank of the
        randomized sketches.
    cutoff : float or "auto", optional
        A non-cumulative threshold for discarding singular values. With
        ``"auto"``, use only ``max_bond``.
    site_tags : sequence of str or tag groups, optional
        Tags that identify and order sites. Defaults to ``tn.site_tags``.
        Each item can group tags as described by
        :func:`~quimb.tensor.parse_site_tag_groups`. The output has one tensor
        per item.
    normalize : bool, optional
        Whether to normalize the final tensor network, making use of the fact
        that the output tensor network is in right canonical form.
    cutoff_mode : {"rel", "abs"}, optional
        The mode to use when truncating the singular values of the left
        environments. Defaults to ``"rel"``. See
        :func:`~quimb.tensor.tensor_split`.
    permute_arrays : bool or str, optional
        Whether to permute the array indices of the final tensor network into
        canonical order. If ``True`` will use the default order, otherwise if a
        string this specifies a custom order.
    optimize : str, optional
        The contraction path optimizer to use.
    sweep_reverse : bool, optional
        Whether to sweep in the reverse direction, resulting in a left
        canonical form instead of right canonical.
    canonize : bool, optional
        Whether to pseudo canonicalize the initial tensor network. This is not
        used by the SDC method, and so ignored.
    equalize_norms : bool or float, optional
        A float sets the target norm for the orthogonality center and stores
        the removed scale in ``tn.exponent``. ``True`` distributes the scale
        across tensors and can change the canonical form.
    contract_opts : dict, optional
        Supplied to :func:`~quimb.tensor.tensor_contract`. Values set here
        take precedence over any defaults.
    project_opts : dict, optional
        Supplied to :func:`~quimb.tensor.tensor_split` when forming the
        orthogonal projectors in the final sweep. The method should produce a
        left isometry, for example ``method="svd:eig"``. Values set here take
        precedence over defaults.
    compress_opts : dict, optional
        Supplied to :func:`~quimb.tensor.tensor_split` when forming the
        low-rank left environments, defaulting to
        ``method="svd:rand", num_iterations=0, oversample=0``. Values set here
        take precedence over defaults, for example ``oversample=10`` for more
        accurate sketches, or ``seed=42`` for reproducibility.
    inplace : bool, optional
        Whether to perform the compression inplace or not.
    kwargs
        Extra keyword arguments are combined into `compress_opts`, though
        existing items in `compress_opts` take precedence over `kwargs`.

    Returns
    -------
    TensorNetwork
        The compressed tensor network, with canonical center at
        ``site_tags[0]`` ('right canonical' form) or ``site_tags[-1]`` ('left
        canonical' form) if ``sweep_reverse``.
    """
    if max_bond is None:
        raise ValueError("`max_bond` must be given for the `sdcr` method.")

    if not canonize:
        warnings.warn("`canonize=False` is ignored for the `sdcr` method.")

    compress_opts = kwargs | ensure_dict(compress_opts)
    compress_opts.setdefault("method", "svd:rand")
    compress_opts.setdefault("num_iterations", 0)
    compress_opts.setdefault("oversample", 0)

    return tensor_network_1d_compress_sdc(
        tn,
        max_bond=max_bond,
        cutoff=cutoff,
        site_tags=site_tags,
        normalize=normalize,
        cutoff_mode=cutoff_mode,
        permute_arrays=permute_arrays,
        optimize=optimize,
        sweep_reverse=sweep_reverse,
        equalize_norms=equalize_norms,
        contract_opts=contract_opts,
        project_opts=project_opts,
        compress_opts=compress_opts,
        inplace=inplace,
    )


def tensor_network_1d_compress_sdcr_oversample(
    tn: TensorNetwork,
    max_bond: int,
    max_bond_oversample=None,
    cutoff=1e-10,
    cutoff_oversample=0.0,
    site_tags=None,
    canonize=True,
    normalize=False,
    cutoff_mode="rsum2",
    cutoff_mode_oversample="rel",
    permute_arrays=True,
    optimize="auto-hq",
    sweep_reverse=False,
    equalize_norms=False,
    contract_opts=None,
    project_opts=None,
    compress_opts=None,
    compress_opts_final=None,
    inplace=False,
    **kwargs,
):
    """Compress this 1D-like tensor network using the 'sdcr-oversample'
    algorithm, that is, first compressing the tensor network to a larger bond
    dimension using successive deterministic compression with random sketches,
    then compressing to the desired bond dimension using a direct sweep.

    Parameters
    ----------
    tn : TensorNetwork
        The tensor network to compress. Every tensor should have exactly one of
        the site tags. Each site can have multiple tensors and output indices.
    max_bond : int
        The final maximum bond dimension to compress to.
    max_bond_oversample : int, optional
        The intermediate maximum bond dimension to compress to using the SDCR
        algorithm. If not given, this is set as
        ``max(round(1.5 * max_bond), max_bond + 10)``. If given as a float,
        this is assumed to be a multiplier of `max_bond`.
    cutoff : float, optional
        A dynamic threshold for discarding singular values during the final
        direct sweep.
    cutoff_oversample : float, optional
        A non-cumulative threshold for discarding singular values in the SDCR
        step, interpreted using ``cutoff_mode_oversample``.
    cutoff_mode_oversample : {"rel", "abs"}, optional
        How to interpret the SDCR step's cutoff. Defaults to ``"rel"``,
        independently of the final direct sweep's ``cutoff_mode``.
    site_tags : sequence of str or tag groups, optional
        Tags that identify and order sites. Defaults to ``tn.site_tags``.
        Each item can group tags as described by
        :func:`~quimb.tensor.parse_site_tag_groups`. The output has one tensor
        per item.
    canonize : bool, optional
        Whether to pseudo canonicalize the initial tensor network. This is not
        used by the SDC method, and so ignored.
    normalize : bool, optional
        Whether to normalize the final tensor network, making use of the fact
        that the output tensor network is in right canonical form.
    cutoff_mode : {"rsum2", "rel", ...}, optional
        The mode to use when truncating singular values in the final direct
        sweep. See :func:`~quimb.tensor.tensor_split`.
    permute_arrays : bool or str, optional
        Whether to permute the array indices of the final tensor network into
        canonical order. If ``True`` will use the default order, otherwise if a
        string this specifies a custom order.
    optimize : str, optional
        The contraction path optimizer to use.
    sweep_reverse : bool, optional
        Whether to sweep in the reverse direction, resulting in a left
        canonical form instead of right canonical.
    equalize_norms : bool or float, optional
        A float sets the target norm for the orthogonality center and stores
        the removed scale in ``tn.exponent``. ``True`` distributes the scale
        across tensors and can change the canonical form.
    contract_opts : dict, optional
        Supplied to :func:`~quimb.tensor.tensor_contract`. Values set here
        take precedence over any defaults.
    project_opts : dict, optional
        Supplied to :func:`~quimb.tensor.tensor_split` when forming the
        orthogonal projectors in the SDCR step. Values set here take precedence
        over defaults.
    compress_opts : dict, optional
        Supplied to :func:`~quimb.tensor.tensor_split` in the SDCR step, where
        the randomized defaults are applied. These options only affect the
        intermediate step and take precedence over defaults.
    compress_opts_final : dict, optional
        Options for the final direct sweep, independently of ``compress_opts``.
        Defaults to exact SVD. Values set here override the final sweep's
        ``max_bond``, ``cutoff``, and ``cutoff_mode``.
    inplace : bool, optional
        Whether to perform the compression inplace or not.
    kwargs
        Extra keyword arguments are combined into `compress_opts`, though
        existing items in `compress_opts` take precedence over `kwargs`.

    Returns
    -------
    TensorNetwork
        The compressed tensor network, with canonical center at
        ``site_tags[0]`` ('right canonical' form) or ``site_tags[-1]`` ('left
        canonical' form) if ``sweep_reverse``.
    """
    compress_opts = kwargs | ensure_dict(compress_opts)

    if max_bond is None:
        raise ValueError(
            "`max_bond` must be given for the `sdcr-oversample` method."
        )

    if max_bond_oversample is None:
        max_bond_oversample = max(round(1.5 * max_bond), max_bond + 10)
    elif isinstance(max_bond_oversample, float):
        max_bond_oversample = round(max_bond * max_bond_oversample)
    else:
        max_bond_oversample = int(max_bond_oversample)

    if not canonize:
        warnings.warn(
            "`canonize=False` is ignored for the `sdcr-oversample` method."
        )

    if site_tags is None:
        site_tags = tn.site_tags
    if sweep_reverse:
        site_tags = tuple(reversed(site_tags))
    site_tags, untag_groups = parse_site_tag_groups(tn, site_tags)

    # yields right canonical form with respect to site_tags
    tn = tensor_network_1d_compress_sdcr(
        tn,
        max_bond=max_bond_oversample,
        cutoff=cutoff_oversample,
        site_tags=site_tags,
        normalize=False,
        cutoff_mode=cutoff_mode_oversample,
        permute_arrays=False,
        optimize=optimize,
        sweep_reverse=True,
        equalize_norms=equalize_norms,
        contract_opts=contract_opts,
        project_opts=project_opts,
        compress_opts=compress_opts,
        inplace=inplace,
    )

    # direct sweep in the other direction, always exact
    new = _do_direct_sweep(
        tn=tn,
        site_tags=site_tags,
        max_bond=max_bond,
        cutoff=cutoff,
        cutoff_mode=cutoff_mode,
        equalize_norms=equalize_norms,
        normalize=normalize,
        permute_arrays=permute_arrays,
        compress_opts=compress_opts_final,
    )

    untag_groups(new)
    return new


def tensor_network_1d_compress_src(
    tn: TensorNetwork,
    max_bond: int,
    cutoff=0.0,
    site_tags=None,
    normalize=False,
    noise_mode="joint",
    noise_dist="normal",
    seed=None,
    permute_arrays=True,
    sweep_reverse=False,
    canonize=True,
    equalize_norms=False,
    contract_opts=None,
    project_opts=None,
    compress_opts=None,
    inplace=False,
    **kwargs,
):
    """Compress any 1D-like tensor network using 'Successive Randomized
    Compression' (SRC) https://arxiv.org/abs/2504.06475.

    Parameters
    ----------
    tn : TensorNetwork
        The tensor network to compress. Every tensor should have exactly one of
        the site tags. Each site can have multiple tensors and output indices.
    max_bond : int
        The maximum bond dimension to compress to.
    cutoff : float, optional
        Unused for SRC, use ``max_bond``.
    site_tags : sequence of str or tag groups, optional
        Tags that identify and order sites. Defaults to ``tn.site_tags``.
        Each item can group tags as described by
        :func:`~quimb.tensor.parse_site_tag_groups`. The output has one tensor
        per item.
    normalize : bool, optional
        Whether to normalize the final tensor network, making use of the fact
        that the output tensor network is in right canonical form.
    noise_mode : {'joint', 'separable', 'symmetric'}, optional
        How to generate the random noise tensors. 'joint' generates a single
        random tensor for all outer indices on a site. 'separable' generates a
        random vector for each outer index. 'symmetric' reuses the same random
        vector for all outer indices on a site.
    noise_dist : {"normal", "rademacher"}, optional
        The distribution to use when generating the random noise tensors.
    seed : None, int, or random generator, optional
        A random seed or generator to use. If not given, use the backend's
        global random state.
    permute_arrays : bool or str, optional
        Whether to permute the array indices of the final tensor network into
        canonical order. If ``True`` will use the default order, otherwise if a
        string this specifies a custom order.
    sweep_reverse : bool, optional
        Whether to sweep in the reverse direction, resulting in a left
        canonical form instead of right canonical.
    canonize : bool, optional
        Whether to pseudo canonicalize the initial tensor network. This is
        always effectively ``True`` for the SRC method, and so ignored.
    equalize_norms : bool or float, optional
        A float sets the target norm for the orthogonality center and stores
        the removed scale in ``tn.exponent``. ``True`` distributes the scale
        across tensors and can change the canonical form.
    contract_opts : dict, optional
        Supplied to :func:`~quimb.tensor.tensor_contract`. Values set here
        take precedence over any defaults.
    project_opts : dict, optional
        Supplied to :func:`~quimb.tensor.tensor_split` when forming the
        orthogonal projectors. The method should product a left isometry, for
        example ``method="svd:eig"``. Values set here take precedence over
        defaults.
    inplace : bool, optional
        Whether to perform the compression inplace or not.
    kwargs
        Extra keyword arguments are combined into `contract_opts`, though
        existing items in `contract_opts` take precedence over `kwargs`.

    Returns
    -------
    TensorNetwork
        The compressed tensor network, with canonical center at
        ``site_tags[0]`` ('right canonical' form) or ``site_tags[-1]`` ('left
        canonical' form) if ``sweep_reverse``.
    """
    if not canonize:
        warnings.warn("`canonize=False` is ignored for the `src` method.")

    if max_bond is None:
        raise ValueError("`max_bond` must be given for the `src` method.")

    if cutoff != 0.0:
        warnings.warn(
            "`cutoff` is ignored for the `src` method, use `max_bond` instead."
        )

    contract_opts = kwargs | ensure_dict(contract_opts)
    contract_opts.setdefault("drop_tags", True)

    if compress_opts:
        warnings.warn(
            "`compress_opts` is ignored for the `src` method, since there is "
            "no final compression step, see `project_opts` instead."
        )

    # batch index for the noise samples
    Bix = rand_uuid()
    if site_tags is None:
        site_tags = tn.site_tags
    if sweep_reverse:
        site_tags = tuple(reversed(site_tags))
    site_tags, untag_groups = parse_site_tag_groups(tn, site_tags)
    L = len(site_tags)

    tn = enforce_1d_like(
        tn, site_tags=site_tags, fix_bonds=None, inplace=inplace
    )

    if seed is not None:
        xp = tn.get_namespace()
        rng = xp.random.default_rng(seed)
    else:
        rng = None

    # first we segment the tensor network into local sites
    local_tns = []
    local_inds = []
    cut_bonds = []
    cut = oset()
    output_inds = tn._outer_inds
    for i in range(L):
        # local network
        tni = tn.select(site_tags[i])
        local_tns.append(tni)
        # outer indices found on this site
        oix = oset.from_dict(tni.ind_map).intersection(output_inds)
        local_inds.append(oix)
        # all bonds (inc. long range) between sites <= i and sites > i
        vix = tni._outer_inds - output_inds
        cut = (cut - vix) | (vix - cut)
        cut_bonds.append(cut)

    # first we form the left environment tensors with sampling noise
    left_envs = {}
    left_env_inds = [(Bix,)] * L
    for i in range(1, L):
        tws = _src_get_local_noise_tensors(
            tn,
            rng=rng,
            noise_mode=noise_mode,
            noise_dist=noise_dist,
            max_bond=max_bond,
            Bix=Bix,
            inds=local_inds[i - 1],
            ind_sizes=[tn.ind_size(ix) for ix in local_inds[i - 1]],
            site_tag=site_tags[i - 1],
        )
        # contract it with the previous site and environment
        #
        #     bix
        #      /\       (MPO-MPS example)
        #     |  w
        #     |  |
        #    LE--i--
        #    LE  |    bonds
        #    LE--i--
        #
        ts = [*local_tns[i - 1], *tws]
        if i > 1:
            ts.append(left_envs[i - 1])
        left_envs[i] = tensor_contract(
            *ts,
            output_inds=(
                # batch index is hyper, so we have to specify it
                Bix,
                # other outputs are all bonds crossing the cut
                *cut_bonds[i - 1],
            ),
            **contract_opts,
        )
        if equalize_norms:
            left_envs[i].normalize_()

    new = _do_sweep_compress_from_low_rank_left_envs(
        tn=tn,
        local_tns=local_tns,
        left_envs=left_envs,
        left_env_inds=left_env_inds,
        contract_opts=contract_opts,
        project_opts=project_opts,
        equalize_norms=equalize_norms,
        normalize=normalize,
        sweep_reverse=sweep_reverse,
        permute_arrays=permute_arrays,
        inplace=inplace,
    )

    untag_groups(new)
    return new


def tensor_network_1d_compress_src_oversample(
    tn: TensorNetwork,
    max_bond: int,
    max_bond_oversample=None,
    cutoff=1e-10,
    cutoff_oversample=0.0,
    noise_mode="joint",
    noise_dist="normal",
    seed=None,
    site_tags=None,
    canonize=True,
    normalize=False,
    cutoff_mode="rsum2",
    permute_arrays=True,
    optimize="auto-hq",
    sweep_reverse=False,
    equalize_norms=False,
    contract_opts=None,
    project_opts=None,
    compress_opts=None,
    compress_opts_final=None,
    inplace=False,
    **kwargs,
):
    """Compress this 1D-like tensor network using the 'src first' algorithm,
    i.e. src with oversampling, that is, first compressing the tensor network
    to a larger bond dimension using the 'src' (successive randomized
    compression, https://arxiv.org/abs/2504.06475) algorithm, then compressing
    to the desired bond dimension using a direct sweep.

    Parameters
    ----------
    tn : TensorNetwork
        The tensor network to compress. Every tensor should have exactly one of
        the site tags. Each site can have multiple tensors and output indices.
    max_bond : int
        The final maximum bond dimension to compress to.
    max_bond_oversample : int, optional
        The intermediate maximum bond dimension to compress to using the
        'src' algorithm. If not given and `max_bond` is, this is set as
        ``max(round(1.5 * max_bond), max_bond + 10)``. If given as a float,
        this is assumed to be a multiplier of `max_bond`.
    cutoff : float, optional
         A dynamic threshold for discarding singular values when compressing
        during the final direct sweep.
    cutoff_oversample : float, optional
        Unused for SRC.
    noise_mode : {'separable', 'symmetric', 'joint'}, optional
        How to generate the random noise tensors for the SRC step.
    noise_dist : {"normal", "rademacher"}, optional
        The distribution to use when generating the random noise tensors for
        the SRC step.
    seed : None, int, or random generator, optional
        A random seed or generator to use for the SRC step. If not given, use
        the backend's global random state.
    site_tags : sequence of str or tag groups, optional
        Tags that identify and order sites. Defaults to ``tn.site_tags``.
        Each item can group tags as described by
        :func:`~quimb.tensor.parse_site_tag_groups`. The output has one tensor
        per item.
    canonize : bool, optional
        Whether to pseudo canonicalize the initial tensor network.
    normalize : bool, optional
        Whether to normalize the final tensor network, making use of the fact
        that the output tensor network is in right canonical form.
    cutoff_mode : {"rsum2", "rel", ...}, optional
        The mode to use when truncating the singular values of the decomposed
        tensors during the final direct sweep.
    permute_arrays : bool or str, optional
        Whether to permute the array indices of the final tensor network into
        canonical order. If ``True`` will use the default order, otherwise if a
        string this specifies a custom order.
    optimize : str, optional
        The contraction path optimizer to use.
    sweep_reverse : bool, optional
        Whether to sweep in the reverse direction, resulting in a left
        canonical form instead of right canonical.
    equalize_norms : bool or float, optional
        A float sets the target norm for the orthogonality center and stores
        the removed scale in ``tn.exponent``. ``True`` distributes the scale
        across tensors and can change the canonical form.
    contract_opts : dict, optional
        Supplied to :func:`~quimb.tensor.tensor_contract`. Values set here
        take precedence over any defaults.
    project_opts : dict, optional
        Supplied to :func:`~quimb.tensor.tensor_split` when forming the
        orthogonal projectors in the SRC step. The method should product a left
        isometry, for example ``method="svd:eig"``. Values set here take
        precedence over defaults.
    inplace : bool, optional
        Whether to perform the compression inplace or not.
    compress_opts : dict, optional
        Supplied to :func:`~quimb.tensor.tensor_split` during the final direct
        sweep. Values set here take precedence over defaults.
    compress_opts_final : dict, optional
        Options for the final direct sweep. Values set here take precedence
        over ``compress_opts`` and ``kwargs``, which also target the final
        sweep for this method.
    kwargs
        Extra keyword arguments are combined into `compress_opts`, though
        existing items in `compress_opts` take precedence over `kwargs`.

    Returns
    -------
    TensorNetwork
        The compressed tensor network.
    """
    contract_opts = ensure_dict(contract_opts)
    contract_opts.setdefault("optimize", optimize)

    compress_opts = (
        kwargs | ensure_dict(compress_opts) | ensure_dict(compress_opts_final)
    )

    if max_bond is None:
        raise ValueError(
            "`max_bond` must be given for the `src-oversample` method."
        )

    if max_bond_oversample is None:
        # sensible default oversampling (taken from paper)
        max_bond_oversample = max(round(1.5 * max_bond), max_bond + 10)
    elif isinstance(max_bond_oversample, float):
        # assume a multiplier
        max_bond_oversample = round(max_bond * max_bond_oversample)
    else:
        # assume manually supplied
        max_bond_oversample = int(max_bond_oversample)

    if not canonize:
        warnings.warn(
            "`canonize=False` is ignored for the `src-oversample` method."
        )

    if site_tags is None:
        site_tags = tn.site_tags
    if sweep_reverse:
        site_tags = tuple(reversed(site_tags))
    site_tags, untag_groups = parse_site_tag_groups(tn, site_tags)

    # yields right canonical form w.r.t site_tags
    tn = tensor_network_1d_compress_src(
        tn,
        max_bond=max_bond_oversample,
        cutoff=cutoff_oversample,
        site_tags=site_tags,
        noise_mode=noise_mode,
        noise_dist=noise_dist,
        seed=seed,
        normalize=False,  # handled after direct sweep
        permute_arrays=False,  # handle after direct sweep
        sweep_reverse=True,  # handled above, opposite to direct sweep
        equalize_norms=equalize_norms,
        contract_opts=contract_opts,
        project_opts=project_opts,
        inplace=inplace,
    )
    # direct sweep in other direction
    new = _do_direct_sweep(
        tn=tn,
        site_tags=site_tags,
        max_bond=max_bond,
        cutoff=cutoff,
        cutoff_mode=cutoff_mode,
        equalize_norms=equalize_norms,
        normalize=normalize,
        permute_arrays=permute_arrays,
        compress_opts=compress_opts,
    )

    untag_groups(new)
    return new


def tensor_network_1d_compress_srcmps(
    tn: TensorNetwork,
    max_bond: int,
    cutoff=0.0,
    tn_fit=None,
    site_tags=None,
    normalize=False,
    noise_dist="normal",
    seed=None,
    permute_arrays=True,
    sweep_reverse=False,
    canonize=True,
    equalize_norms=False,
    contract_opts=None,
    project_opts=None,
    compress_opts=None,
    inplace=False,
    **kwargs,
):
    """Compress any 1D-like tensor network using 'Successive Randomized
    Compression' (SRC) https://arxiv.org/abs/2504.06475 but using a random or
    a supplied MPS as the 'sampling noise'.

    Parameters
    ----------
    tn : TensorNetwork
        The tensor network to compress. Every tensor should have exactly one of
        the site tags. Each site can have multiple tensors and output indices.
    max_bond : int
        The maximum bond dimension to compress to.
    cutoff : float, optional
        Unused for SRC, use ``max_bond``.
    tn_fit : TensorNetwork, dict, or str, optional
        The MPS specificing the sampling noise (its bond dimension effectively
        sets the compression rank). If not given, a random MPS with bond
        dimension ``max_bond`` is used. If a string or dict, this is used to
        construct the MPS from ``tn``. Note it is conjugated before use.
    site_tags : sequence of str or tag groups, optional
        Tags that identify and order sites. Defaults to ``tn.site_tags``.
        Each item can group tags as described by
        :func:`~quimb.tensor.parse_site_tag_groups`. The output has one tensor
        per item.
    normalize : bool, optional
        Whether to normalize the final tensor network, making use of the fact
        that the output tensor network is in right canonical form.
    noise_dist : {"normal", "rademacher"}, optional
        The distribution to use when generating the random sampling MPS, only
        relevant if ``tn_fit`` is not supplied.
    seed : None, int, or random generator, optional
        A random seed or generator to use when generating the random sampling
        MPS. If not given, use the backend's global random state. This is only
        relevant if ``tn_fit`` is not supplied.
    permute_arrays : bool or str, optional
        Whether to permute the array indices of the final tensor network into
        canonical order. If ``True`` will use the default order, otherwise if a
        string this specifies a custom order.
    canonize : bool, optional
        Whether to pseudo canonicalize the initial tensor network.
    sweep_reverse : bool, optional
        Whether to sweep in the reverse direction, resulting in a left
        canonical form instead of right canonical.
    equalize_norms : bool or float, optional
        A float sets the target norm for the orthogonality center and stores
        the removed scale in ``tn.exponent``. ``True`` distributes the scale
        across tensors and can change the canonical form.
    contract_opts : dict, optional
        Supplied to :func:`~quimb.tensor.tensor_contract`. Values set here
        take precedence over any defaults.
    project_opts : dict, optional
        Supplied to :func:`~quimb.tensor.tensor_split` when forming the
        orthogonal projectors. The method should produce a left isometry, for
        example ``method="svd:eig"``. Values set here take precedence over
        defaults.
    inplace : bool, optional
        Whether to perform the compression inplace or not.
    kwargs
        Extra keyword arguments are combined into `contract_opts`, though
        existing items in `contract_opts` take precedence over `kwargs`.

    Returns
    -------
    TensorNetwork
        The compressed tensor network.
    """
    if not canonize:
        warnings.warn("`canonize=False` is ignored for the `src` method.")
    if cutoff != 0.0:
        warnings.warn(
            "`cutoff` is ignored for the `srcmps` "
            "method, use `max_bond` instead."
        )

    contract_opts = kwargs | ensure_dict(contract_opts)
    contract_opts.setdefault("optimize", "auto")
    contract_opts.setdefault("drop_tags", True)

    if compress_opts:
        warnings.warn(
            "`compress_opts` is ignored for the `srcmps` method, since there "
            "is no final compression step, see `project_opts` instead."
        )

    if site_tags is None:
        site_tags = tn.site_tags
    if sweep_reverse:
        site_tags = tuple(reversed(site_tags))
    site_tags, untag_groups = parse_site_tag_groups(tn, site_tags)
    L = len(site_tags)

    tn = enforce_1d_like(
        tn, site_tags=site_tags, fix_bonds=None, inplace=inplace
    )

    local_tns = []
    for i in range(L):
        tni = tn.select(site_tags[i])
        local_tns.append(tni)

    # parse the sampling MPS
    if not isinstance(tn_fit, TensorNetwork):
        if tn_fit is None:
            tn_fit = TN_matching(
                tn,
                max_bond=max_bond,
                site_tags=site_tags,
                # explicitly exclude long range bonds from guess geometry
                edges=itertools.pairwise(site_tags),
                dist=noise_dist,
                seed=seed,
            )
        else:
            # copy, so the caller's options are left unchanged
            if isinstance(tn_fit, str):
                tn_fit = {"method": tn_fit}
            else:
                tn_fit = dict(tn_fit)
            tn_fit.setdefault("max_bond", max_bond)
            tn_fit.setdefault("cutoff", cutoff)
            tn_fit.setdefault("site_tags", site_tags)
            # handled at the end
            tn_fit.setdefault("permute_arrays", False)
            tn_fit = tensor_network_1d_compress(tn, **tn_fit)

    # treat the guess as the bra side, its bonds may share names with `tn`
    tn_fit = tn_fit.conj(mangle_inner=True)

    # compute the left environments
    left_envs = {}
    left_env_inds = {}
    for i in range(1, L):
        # contract it with the previous site and environment
        #
        #         tn_fit
        #       ▓▓━━░━━ . left_env_inds[i]
        #       ▓▓  │
        #    LE ▓▓──█── .    (MPO-MPS example)
        #       ▓▓  │
        #       ▓▓━━█━━ .
        #          i-1  i
        #
        ts = [*local_tns[i - 1], tn_fit[site_tags[i - 1]]]
        if i >= 2:
            ts.append(left_envs[i - 1])

        left_envs[i] = tensor_contract(*ts, **contract_opts)
        if equalize_norms:
            # we don't need to track scaling since we are just projecting
            left_envs[i].normalize_()

        # get the bonds along the sampling MPS
        left_env_inds[i] = tn_fit[site_tags[i - 1]].bonds(tn_fit[site_tags[i]])

    new = _do_sweep_compress_from_low_rank_left_envs(
        tn=tn,
        local_tns=local_tns,
        left_envs=left_envs,
        left_env_inds=left_env_inds,
        contract_opts=contract_opts,
        project_opts=project_opts,
        equalize_norms=equalize_norms,
        normalize=normalize,
        sweep_reverse=sweep_reverse,
        permute_arrays=permute_arrays,
        inplace=inplace,
    )

    untag_groups(new)
    return new


def tensor_network_1d_compress_srcmps_oversample(
    tn: TensorNetwork,
    max_bond: int,
    max_bond_oversample=None,
    cutoff=1e-10,
    cutoff_oversample=0.0,
    tn_fit=None,
    noise_dist="normal",
    seed=None,
    site_tags=None,
    canonize=True,
    normalize=False,
    cutoff_mode="rsum2",
    permute_arrays=True,
    optimize="auto-hq",
    sweep_reverse=False,
    equalize_norms=False,
    contract_opts=None,
    project_opts=None,
    compress_opts=None,
    compress_opts_final=None,
    inplace=False,
    **kwargs,
):
    """Compress this 1D-like tensor network using the 'srcmps-oversample'
    algorithm, i.e. src with oversampling and matrix product state noise, that
    is, first compressing the tensor network to a larger bond dimension using
    the 'src' (successive randomized compression,
    https://arxiv.org/abs/2504.06475) algorithm, then compressing to the
    desired bond dimension using a direct sweep.

    Parameters
    ----------
    tn : TensorNetwork
        The tensor network to compress. Every tensor should have exactly one of
        the site tags. Each site can have multiple tensors and output indices.
    max_bond : int
        The final maximum bond dimension to compress to.
    max_bond_oversample : int, optional
        The intermediate maximum bond dimension to compress to using the
        'srcmps' algorithm. If not given and `max_bond` is, this is set as
        ``max(round(1.5 * max_bond), max_bond + 10)``. If given as a float,
        this is assumed to be a multiplier of `max_bond`.
    cutoff : float, optional
         A dynamic threshold for discarding singular values when compressing
        during the final direct sweep.
    cutoff_oversample : float, optional
        Unused for SRC.
    tn_fit : TensorNetwork, optional
        The MPS specificing the sampling noise (its bond dimension effectively
        sets the compression rank).
    noise_dist : {"normal", "rademacher"}, optional
        The distribution to use when generating the random sampling MPS, only
        relevant if ``tn_fit`` is not supplied.
    seed : None, int, or random generator, optional
        A random seed or generator to use for the SRCMPS step. If not given,
        use the backend's global random state.
    site_tags : sequence of str or tag groups, optional
        Tags that identify and order sites. Defaults to ``tn.site_tags``.
        Each item can group tags as described by
        :func:`~quimb.tensor.parse_site_tag_groups`. The output has one tensor
        per item.
    canonize : bool, optional
        Whether to pseudo canonicalize the initial tensor network.
    normalize : bool, optional
        Whether to normalize the final tensor network, making use of the fact
        that the output tensor network is in right canonical form.
    cutoff_mode : {"rsum2", "rel", ...}, optional
        The mode to use when truncating the singular values of the decomposed
        tensors during the final direct sweep.
    permute_arrays : bool or str, optional
        Whether to permute the array indices of the final tensor network into
        canonical order. If ``True`` will use the default order, otherwise if a
        string this specifies a custom order.
    optimize : str, optional
        The contraction path optimizer to use.
    sweep_reverse : bool, optional
        Whether to sweep in the reverse direction, resulting in a left
        canonical form instead of right canonical.
    equalize_norms : bool or float, optional
        A float sets the target norm for the orthogonality center and stores
        the removed scale in ``tn.exponent``. ``True`` distributes the scale
        across tensors and can change the canonical form.
    contract_opts : dict, optional
        Supplied to :func:`~quimb.tensor.tensor_contract`. Values set here
        take precedence over any defaults.
    project_opts : dict, optional
        Supplied to :func:`~quimb.tensor.tensor_split` when forming the
        orthogonal projectors in the SRC step. The method should produce a left
        isometry, for example ``method="svd:eig"``. Values set here take
        precedence over defaults.
    compress_opts : dict, optional
        Supplied to :func:`~quimb.tensor.tensor_split` during the final direct
        sweep. Values set here take precedence over defaults.
    compress_opts_final : dict, optional
        Options for the final direct sweep. Values set here take precedence
        over ``compress_opts`` and ``kwargs``, which also target the final
        sweep for this method.
    inplace : bool, optional
        Whether to perform the compression inplace or not.
    kwargs
        Extra keyword arguments are combined into `compress_opts`, though
        existing items in `compress_opts` take precedence over `kwargs`.

    Returns
    -------
    TensorNetwork
        The compressed tensor network.
    """
    contract_opts = ensure_dict(contract_opts)
    contract_opts.setdefault("optimize", optimize)

    compress_opts = (
        kwargs | ensure_dict(compress_opts) | ensure_dict(compress_opts_final)
    )

    if max_bond is None:
        raise ValueError(
            "`max_bond` must be given for the `srcmps-oversample` method."
        )

    if max_bond_oversample is None:
        # sensible default oversampling
        max_bond_oversample = max(round(1.5 * max_bond), max_bond + 10)
    elif isinstance(max_bond_oversample, float):
        # assume a multiplier
        max_bond_oversample = round(max_bond * max_bond_oversample)
    else:
        # assume manually supplied
        max_bond_oversample = int(max_bond_oversample)

    if not canonize:
        warnings.warn(
            "`canonize=False` is ignored for the `srcmps-oversample` method."
        )

    if site_tags is None:
        site_tags = tn.site_tags
    if sweep_reverse:
        site_tags = tuple(reversed(site_tags))
    site_tags, untag_groups = parse_site_tag_groups(tn, site_tags)

    # yields right canonical form w.r.t site_tags
    tn = tensor_network_1d_compress_srcmps(
        tn,
        max_bond=max_bond_oversample,
        cutoff=cutoff_oversample,
        tn_fit=tn_fit,
        noise_dist=noise_dist,
        seed=seed,
        site_tags=site_tags,
        normalize=False,  # handled after direct sweep
        permute_arrays=False,  # handle after direct sweep
        sweep_reverse=True,  # handled above, opposite to direct sweep
        equalize_norms=equalize_norms,
        contract_opts=contract_opts,
        project_opts=project_opts,
        inplace=inplace,
    )
    # direct sweep in other direction
    new = _do_direct_sweep(
        tn=tn,
        site_tags=site_tags,
        max_bond=max_bond,
        cutoff=cutoff,
        cutoff_mode=cutoff_mode,
        equalize_norms=equalize_norms,
        normalize=normalize,
        permute_arrays=permute_arrays,
        compress_opts=compress_opts,
    )

    untag_groups(new)
    return new


# ---------------------------- fitting methods ------------------------------ #


def _conjugate_fit_update(fit_update: Tensor) -> None:
    """Conjugate a local fit update in place.

    For fermionic data, also phase every dual axis of the update. This
    includes exposed fit bonds. It is a local adjoint, not the network-level
    conjugation used to build the overlap.
    """
    if fit_update.isfermionic():
        fit_update.modify(data=fit_update.data.conj(phase_dual=True))
    else:
        fit_update.conj_()


def _tn1d_fit_sum_sweep_1site(
    tn_fit: TensorNetwork,
    tn_overlaps: list[TensorNetwork],
    site_tags: list[str],
    max_bond=None,
    cutoff=0.0,
    envs=None,
    prepare=True,
    reverse=False,
    compute_tdiff=True,
    optimize="auto-hq",
):
    """Core sweep of the 1-site 1D fit algorithm."""

    if cutoff != 0.0:
        raise ValueError("Non-zero `cutoff` not supported for 1-site fit.")

    N = len(site_tags)
    K = len(tn_overlaps)

    if max_bond is not None:
        current_bond_dim = tn_fit.max_bond()
        if current_bond_dim < max_bond:
            tn_fit.expand_bond_dimension_(max_bond)
            prepare = True

    if envs is None:
        envs = {}
        prepare = True

    if prepare:
        for k in range(K):
            envs.setdefault(("L", 0, k), TensorNetwork())
            envs.setdefault(("R", N - 1, k), TensorNetwork())

        if not reverse:
            # move canonical center to left
            tn_fit.canonize_around_(site_tags[0])
            # compute each of K right environments
            for i in reversed(range(N - 1)):
                site_r = site_tags[i + 1]
                for k, tn_overlap in enumerate(tn_overlaps):
                    tni = envs["R", i + 1, k] | tn_overlap.select(site_r)
                    envs["R", i, k] = tni.contract(all, optimize=optimize)
        else:
            # move canonical center to right
            tn_fit.canonize_around_(site_tags[-1])
            # compute each of K left environments
            for i in range(1, N):
                site_l = site_tags[i - 1]
                for k, tn_overlap in enumerate(tn_overlaps):
                    tni = envs["L", i - 1, k] | tn_overlap.select(site_l)
                    envs["L", i, k] = tni.contract(all, optimize=optimize)

    # track the maximum change in any tensor norm
    max_tdiff = -1.0

    sweep = range(N)
    if reverse:
        sweep = reversed(sweep)

    for i in sweep:
        site = site_tags[i]

        if not reverse:
            if i > 0:
                # move canonical center
                site_l = site_tags[i - 1]
                tn_fit.canonize_between(site_l, site)

                # recalculate K left environments
                for k, tn_overlap in enumerate(tn_overlaps):
                    tni = envs["L", i - 1, k] | tn_overlap.select(site_l)
                    envs["L", i, k] = tni.contract(all, optimize=optimize)
        else:
            if i < N - 1:
                # move canonical center
                site_r = site_tags[i + 1]
                tn_fit.canonize_between(site_r, site)

                # recalculate right environment
                for k, tn_overlap in enumerate(tn_overlaps):
                    tni = envs["R", i + 1, k] | tn_overlap.select(site_r)
                    envs["R", i, k] = tni.contract(all, optimize=optimize)

        tfi = tn_fit[site_tags[i]]
        tfinew = None

        for k, tn_overlap in enumerate(tn_overlaps):
            # form local overlap
            tnik = (
                envs["L", i, k]
                | tn_overlap.select_any(site_tags[i])
                | envs["R", i, k]
            )

            # remove old tensor
            del tnik["__FIT__", site]

            # contract its new value, maintaining index order
            tfiknew = tnik.contract(
                all, optimize=optimize, output_inds=tfi.inds
            )

            # sum into fitted tensor
            if tfinew is None:
                tfinew = tfiknew
            else:
                tfinew += tfiknew

        _conjugate_fit_update(tfinew)

        if compute_tdiff:
            # track change in tensor norm
            dt = tfi.distance_normalized(tfinew)
            max_tdiff = max(max_tdiff, dt)

        # reinsert into all viewing tensor networks
        tfi.modify(data=tfinew.data)

    return max_tdiff


def _tn1d_fit_sum_sweep_2site(
    tn_fit: TensorNetwork,
    tn_overlaps: list[TensorNetwork],
    site_tags: list[str],
    max_bond=None,
    cutoff=1e-10,
    envs=None,
    prepare=True,
    reverse=False,
    optimize="auto-hq",
    compute_tdiff=True,
    **compress_opts,
):
    """Core sweep of the 2-site 1D fit algorithm."""

    N = len(site_tags)
    K = len(tn_overlaps)

    if envs is None:
        envs = {}
        prepare = True

    if prepare:
        for k in range(K):
            envs.setdefault(("L", 0, k), TensorNetwork())
            envs.setdefault(("R", N - 1, k), TensorNetwork())

        if not reverse:
            # move canonical center to left
            tn_fit.canonize_around_(site_tags[0])
            # compute each of K right environments
            for i in range(N - 2, 0, -1):
                site_r = site_tags[i + 1]
                for k, tn_overlap in enumerate(tn_overlaps):
                    tni = envs["R", i + 1, k] | tn_overlap.select(site_r)
                    envs["R", i, k] = tni.contract(all, optimize=optimize)
        else:
            # move canonical center to right
            tn_fit.canonize_around_(site_tags[-1])
            # compute each of K left environments
            for i in range(1, N - 1):
                site_l = site_tags[i - 1]
                for k, tn_overlap in enumerate(tn_overlaps):
                    tni = envs["L", i - 1, k] | tn_overlap.select(site_l)
                    envs["L", i, k] = tni.contract(all, optimize=optimize)

    # track the maximum change in any tensor norm
    max_tdiff = -1.0

    sweep = range(N - 1)
    if reverse:
        sweep = reversed(sweep)

    for i in sweep:
        site0 = site_tags[i]
        site1 = site_tags[i + 1]

        if not reverse:
            if i > 0:
                site_l = site_tags[i - 1]
                # recalculate K left environments
                for k, tn_overlap in enumerate(tn_overlaps):
                    tni = envs["L", i - 1, k] | tn_overlap.select(site_l)
                    envs["L", i, k] = tni.contract(all, optimize=optimize)
        else:
            if i < N - 2:
                site_r = site_tags[i + 2]
                # recalculate right environment
                for k, tn_overlap in enumerate(tn_overlaps):
                    tni = envs["R", i + 2, k] | tn_overlap.select(site_r)
                    envs["R", i + 1, k] = tni.contract(all, optimize=optimize)

        tfi0 = tn_fit[site0]
        tfi1 = tn_fit[site1]
        (bond,) = tfi0.bonds(tfi1)
        left_inds = tuple(ix for ix in tfi0.inds if ix != bond)
        right_inds = tuple(ix for ix in tfi1.inds if ix != bond)
        tfinew = None

        for k, tn_overlap in enumerate(tn_overlaps):
            # form local overlap
            tnik = (
                envs["L", i, k]
                | tn_overlap.select_any((site0, site1))
                | envs["R", i + 1, k]
            )

            # remove old tensors
            del tnik["__FIT__", site0]
            del tnik["__FIT__", site1]

            # contract its new value, maintaining index order
            tfiknew = tnik.contract(
                all, optimize=optimize, output_inds=left_inds + right_inds
            )

            # sum into fitted tensor
            if tfinew is None:
                tfinew = tfiknew
            else:
                tfinew += tfiknew

        _conjugate_fit_update(tfinew)

        tfinew0, tfinew1 = tfinew.split(
            max_bond=max_bond,
            cutoff=cutoff,
            absorb="left" if reverse else "right",
            left_inds=left_inds,
            right_inds=right_inds,
            bond_ind=bond,
            get="tensors",
            **compress_opts,
        )

        if compute_tdiff:
            # track change in tensor norm
            dt = (tfi0 | tfi1).distance_normalized(tfinew0 | tfinew1)
            max_tdiff = max(max_tdiff, dt)

        # reinsert into all viewing tensor networks
        tfinew0.transpose_like_(tfi0)
        tfinew1.transpose_like_(tfi1)
        tfi0.modify(data=tfinew0.data, left_inds=tfinew0.left_inds)
        tfi1.modify(data=tfinew1.data, left_inds=tfinew1.left_inds)

    return max_tdiff


def tensor_network_1d_compress_fit(
    tns: TensorNetwork | list[TensorNetwork],
    max_bond=None,
    cutoff=None,
    tn_fit=None,
    bsz="auto",
    initial_bond_dim=8,
    max_iterations=10,
    tol=0.0,
    site_tags=None,
    cutoff_mode="rsum2",
    sweep_sequence="RL",
    noise_dist="normal",
    seed=None,
    normalize=False,
    permute_arrays=True,
    optimize="auto-hq",
    canonize=True,
    sweep_reverse=False,
    equalize_norms=False,
    compress_opts=None,
    inplace_fit=False,
    inplace=False,
    progbar=False,
    **kwargs,
):
    """Compress any 1D-like (can have multiple tensors per site) tensor network
    or sum of tensor networks to an exactly 1D (one tensor per site) tensor
    network of bond dimension `max_bond` using the 1-site or 2-site variational
    fitting (or 'DMRG-style') method. The tensor network(s) can have arbitrary
    inner and outer structure.

    This method has the lowest scaling of the standard 1D compression methods
    and can also provide the most accurate compression, but the actual speed
    and accuracy depend on the number of iterations required and initial guess,
    making it a more 'hands-on' method.

    It's also the only method to support fitting to a sum of tensor networks
    directly, rather than having to forming the explicitly summed TN first.

    Parameters
    ----------
    tns : TensorNetwork or Sequence[TensorNetwork]
        The tensor network or tensor networks to compress. Each tensor network
        should have the same outer index structure, and within each tensor
        network every tensor should have exactly one of the site tags.
    max_bond : int
        The maximum bond dimension to compress to. If not given, this is set
        as the maximum bond dimension of the initial guess tensor network, if
        any, else infinite for ``bsz=2``.
    cutoff : float, optional
        A dynamic threshold for discarding singular values when compressing.
        This is only relevant for the 2-site sweeping algorithm (``bsz=2``),
        where it defaults to 1e-10.
    tn_fit : TensorNetwork, dict, or str, optional
        An initial guess for the compressed tensor network. It should matching
        outer indices and site tags with ``tn``. If a `dict`, this is assumed
        to be options to supply to `tensor_network_1d_compress` to construct
        the initial guess, inheriting various defaults like `initial_bond_dim`.
        If a string, e.g. ``"zipup"``, this is shorthand for that compression
        method with default settings. If not given, a random 1D tensor network
        will be used.
    bsz : {"auto", 1, 2}, optional
        The size of the block to optimize while sweeping. If ``"auto"``, this
        will be inferred from the value of ``max_bond`` and ``cutoff``.
    initial_bond_dim : int, optional
        The initial bond dimension to use when creating the initial guess. This
        is only relevant if ``tn_fit`` is not given. For each sweep the allowed
        bond dimension is doubled, up to ``max_bond``. For 1-site this occurs
        via explicit bond expansion, while for 2-site it occurs during the
        2-site tensor decomposition.
    max_iterations : int, optional
        The maximum number of variational sweeps to perform.
    tol : float, optional
        The convergence tolerance, in terms of local tensor distance
        normalized. If zero, there will be exactly ``max_iterations`` sweeps.
    site_tags : sequence of str or tag groups, optional
        Tags that identify and order sites. Defaults to ``tn.site_tags``.
        Each item can group tags as described by
        :func:`~quimb.tensor.parse_site_tag_groups`. The output has one tensor
        per item.
    cutoff_mode : {"rsum2", "rel", ...}, optional
        The mode to use when truncating the singular values of the decomposed
        tensors. See :func:`~quimb.tensor.tensor_split`, if using the 2-site
        sweeping algorithm.
    sweep_sequence : str, optional
        The sequence of sweeps to perform, e.g. ``"LR"`` means first sweep left
        to right, then right to left. The sequence is cycled. The final
        canonical form of the output tensor network depends on the last sweep
        direction and ``sweep_reverse``.
    noise_dist : {"normal", "rademacher"}, optional
        The distribution to use when generating the random sampling MPS, only
        relevant if ``tn_fit`` is not supplied.
    seed : None, int, or random generator, optional
        A random seed or generator to use when generating the initial guess.
        If not given, use the backend's global random state. This is only
        relevant if ``tn_fit`` is not supplied.
    normalize : bool, optional
        Whether to normalize the final tensor network, making use of the fact
        that the output tensor network is in left or right canonical form.
    permute_arrays : bool or str, optional
        Whether to permute the array indices of the final tensor network into
        canonical order. If ``True`` will use the default order, otherwise if a
        string this specifies a custom order.
    optimize : str, optional
        The contraction path optimizer to use.
    canonize : bool, optional
        Dummy argument to match the signature of other compression methods.
    sweep_reverse : bool, optional
        Whether to sweep in the reverse direction, swapping whether the final
        tensor network is in right or left canonical form, which also depends
        on the last sweep direction.
    equalize_norms : bool or float, optional
        Whether to equalize the norms of the tensors after compression. If an
        explicit value is given, then the norms will be set to that value, and
        the overall scaling factor will be accumulated into `.exponent`.
    compress_opts : dict, optional
        Supplied to :func:`~quimb.tensor.tensor_split`, if using the 2-site
        sweeping algorithm. Values set here take precedence over defaults.
    inplace_fit : bool, optional
        Whether to perform the compression inplace on the initial guess tensor
        network, ``tn_fit``, if supplied.
    inplace : bool, optional
        Whether to perform the compression inplace on the target tensor network
        supplied, or ``tns[0]`` if a sequence to sum is supplied.
    progbar : bool, optional
        Whether to show a progress bar. Note the progress bar shows the maximum
        change of any single tensor norm, *not* the global change in norm or
        truncation error.
    kwargs
        Extra keyword arguments are combined into `compress_opts`, though
        existing items in `compress_opts` take precedence over `kwargs`.

    Returns
    -------
    TensorNetwork
        The compressed tensor network. Depending on ``sweep_reverse`` and the
        last sweep direction, the canonical center will be at either L:
        ``site_tags[0]`` or R: ``site_tags[-1]``, or the opposite if
        ``sweep_reverse``.
    """
    if not canonize:
        warnings.warn("`canonize=False` is ignored for the `fit` method.")

    if isinstance(tns, TensorNetwork):
        # fit to single tensor network
        tns = (tns,)
    else:
        # fit to sum of tensor networks
        tns = tuple(tns)

    # how to partition the tensor network(s)
    if site_tags is None:
        site_tags = next(
            tn.site_tags for tn in tns if hasattr(tn, "site_tags")
        )
    tns_to_tag = tns
    if isinstance(tn_fit, TensorNetwork):
        tns_to_tag = (*tns, tn_fit)
    site_tags, untag_groups = parse_site_tag_groups(tns_to_tag, site_tags)

    tns = tuple(
        enforce_1d_like(
            tn, site_tags=site_tags, fix_bonds=None, inplace=inplace
        )
        for tn in tns
    )

    # choose the block size of the sweeping function
    if bsz == "auto":
        if max_bond is not None:
            if (cutoff is None) or (cutoff == 0.0):
                # max_bond specified, no cutoff -> 1-site
                bsz = 1
            else:
                # max_bond and cutoff specified -> 2-site
                bsz = 2
        else:
            if cutoff == 0.0:
                # no max_bond or cutoff -> 1-site
                bsz = 1
            else:
                # no max_bond, but cutoff -> 2-site
                bsz = 2
    f_sweep = {
        1: _tn1d_fit_sum_sweep_1site,
        2: _tn1d_fit_sum_sweep_2site,
    }[bsz]

    if cutoff is None:
        # set default cutoff
        cutoff = 1e-10 if bsz == 2 else 0.0

    compress_opts = kwargs | ensure_dict(compress_opts)

    if bsz == 2:
        compress_opts.setdefault("cutoff_mode", cutoff_mode)

    # choose our initial guess
    if not isinstance(tn_fit, TensorNetwork):
        if max_bond is None:
            if bsz == 1:
                raise ValueError(
                    "Need to specify at least one of `max_bond` "
                    "or `tn_fit` when using 1-site sweeping."
                )
            max_bond = float("inf")
            current_bond_dim = initial_bond_dim
        else:
            # don't start larger than the target bond dimension
            current_bond_dim = min(initial_bond_dim, max_bond)

        if max_bond != float("inf"):
            if max_iterations <= 1:
                # single sweep, no need to start smaller and expand
                current_bond_dim = max_bond
            else:
                # if we are only doing a small number of iterations, we need
                # to make sure the doubling logic can actually reach max_bond
                max_increase = 2 ** (max_iterations)
                current_bond_dim = max(
                    current_bond_dim,
                    max_bond // max_increase + bool(max_bond % max_increase),
                )

        if tn_fit is None:
            # random initial guess
            tn_fit = TN_matching(
                tns[0],
                max_bond=current_bond_dim,
                site_tags=site_tags,
                # explicitly exclude long range bonds from guess geometry
                edges=itertools.pairwise(site_tags),
                dist=noise_dist,
                seed=seed,
            )
        else:
            # copy, so the caller's options are left unchanged
            if isinstance(tn_fit, str):
                tn_fit = {"method": tn_fit}
            else:
                tn_fit = dict(tn_fit)
            tn_fit.setdefault("max_bond", current_bond_dim)
            tn_fit.setdefault("cutoff", cutoff)
            tn_fit.setdefault("site_tags", site_tags)
            tn_fit.setdefault("optimize", optimize)
            # handled after fitting
            tn_fit.setdefault("permute_arrays", False)
            tn_fit = tensor_network_1d_compress(tns[0], **tn_fit)
            # we generated it so we can always do inplace fitting
            inplace_fit = True
    else:
        # a guess was supplied
        current_bond_dim = tn_fit.max_bond()
        if max_bond is None:
            # assume we want to limit bond dimension to the initial guess
            max_bond = current_bond_dim

    # choose to conjugate the smaller, fitting network
    tn_fit = tn_fit.conj(inplace=inplace_fit)
    tn_fit.add_tag("__FIT__")

    # make sure each TN has the same scaling exponent -> average of inputs
    new_exponent = sum(tn.exponent for tn in tns) / len(tns)
    if not isinstance(new_exponent, float) or new_exponent != 0.0:
        for tn in tns:
            tn.distribute_exponent(new_exponent=new_exponent)
        tn_fit.distribute_exponent(new_exponent=new_exponent)

    # note these are all views of `tn_fit` and thus will update as it does
    tn_overlaps = [(tn_fit | tn) for tn in tns]

    if any(tn_overlap.outer_inds() for tn_overlap in tn_overlaps):
        raise ValueError(
            "The outer indices of one or more of "
            "`tns` and `tn_fit` don't seem to match."
        )

    sweeps = itertools.cycle(sweep_sequence)
    if max_iterations is None:
        its = itertools.count()
    else:
        its = range(max_iterations)

    envs = {}
    old_direction = ""

    if progbar:
        from quimb.utils import progbar as ProgBar

        its = ProgBar(its, total=max_iterations)

    # whether to compute the maximum change in tensor norm
    compute_tdiff = (tol != 0.0) or progbar

    try:
        for i in its:
            next_direction = next(sweeps)
            reverse = {"R": False, "L": True}[next_direction]
            if sweep_reverse:
                reverse = not reverse

            if current_bond_dim < max_bond:
                # double bond dimension, up to max_bond
                current_bond_dim = min(2 * current_bond_dim, max_bond)

            # perform a single sweep
            max_tdiff = f_sweep(
                tn_fit,
                tn_overlaps,
                max_bond=current_bond_dim,
                cutoff=cutoff,
                envs=envs,
                prepare=(i == 0) or (next_direction == old_direction),
                site_tags=site_tags,
                reverse=reverse,
                optimize=optimize,
                compute_tdiff=compute_tdiff,
                **compress_opts,
            )

            if progbar:
                its.set_description(f"max_tdiff={max_tdiff:.2e}")
            if tol != 0.0 and max_tdiff < tol:
                # converged
                break

            old_direction = next_direction
    except KeyboardInterrupt:
        pass
    finally:
        if progbar:
            its.close()

    tn_fit.drop_tags("__FIT__")
    tn_fit.conj_()

    if normalize:
        if reverse:
            tn_fit[site_tags[0]].normalize_()
        else:
            tn_fit[site_tags[-1]].normalize_()
        tn_fit.exponent = 0.0
        equalize_norms = False
        if inplace:
            tns[0].exponent = 0.0

    if inplace:
        tn0 = tns[0]
        tn0.remove_all_tensors()
        tn0.add_tensor_network(
            tn_fit, virtual=not inplace_fit, check_collisions=False
        )
        tn_fit = tn0

    # possibly put the array indices in canonical order (e.g. when MPS or MPO)
    possibly_permute_(tn_fit, permute_arrays)

    # XXX: do better than simply waiting til the end to equalize norms
    if equalize_norms is True:
        tn_fit.equalize_norms_()
    elif equalize_norms:
        tn_fit.equalize_norms_(value=equalize_norms)

    untag_groups(tn_fit)
    return tn_fit


def tensor_network_1d_compress_fit_guess(
    tn: TensorNetwork | list[TensorNetwork],
    guess: str,
    max_bond=None,
    cutoff=1e-10,
    cutoff_fit=0.0,
    bsz=1,
    max_iterations=8,
    canonize=True,
    **kwargs,
):
    """Compress any 1D-like (can have multiple tensors per site) tensor network
    to an exactly 1D (one tensor per site) tensor network of bond dimension
    `max_bond` using by default 1-site variational fitting (or 'DMRG-style')
    method starting with a non-random guess tensor network, e.g. from the cheap
    zip-up or projector methods.

    Parameters
    ----------
    tn : TensorNetwork
        The tensor network to compress. Every tensor should have exactly one of
        the site tags. Each site can have multiple tensors and output indices.
    guess : str
        The method to use to generate the initial guess.
    max_bond : int
        The maximum bond dimension to compress to.
    cutoff : float, optional
        The cutoff used for the *guess* compression method.
    cutoff_fit : float, optional
        The cutoff used for the *fit* compression method.
    bsz : int, optional
        The block size to use for the variational fitting sweep.
    max_iterations : int, optional
        The maximum number of variational sweeps to perform.
    canonize : bool, optional
        Whether to canonicalize the guess tensor network.
    kwargs
        Supplied to :func:`tensor_network_1d_compress_fit`.

    Returns
    -------
    TensorNetwork
        The compressed tensor network.
    """
    tn_fit = {
        "method": guess,
        # use cutoff in guess, but not in fitting
        "cutoff": cutoff,
        "canonize": canonize,
    }

    return tensor_network_1d_compress_fit(
        tn,
        max_bond=max_bond,
        cutoff=cutoff_fit,
        tn_fit=tn_fit,
        bsz=bsz,
        max_iterations=max_iterations,
        inplace_fit=True,
        **kwargs,
    )


tensor_network_1d_compress_fit_zipup = functools.partial(
    tensor_network_1d_compress_fit_guess, guess="zipup"
)
tensor_network_1d_compress_fit_projector = functools.partial(
    tensor_network_1d_compress_fit_guess, guess="projector"
)


def tensor_network_1d_compress_fit_oversample(
    tn: TensorNetwork | list[TensorNetwork],
    max_bond=None,
    max_bond_oversample=None,
    cutoff=1e-10,
    cutoff_fit=0.0,
    tn_fit=None,
    bsz=1,
    site_tags=None,
    noise_dist="normal",
    seed=None,
    canonize=True,
    normalize=False,
    cutoff_mode="rsum2",
    permute_arrays=True,
    optimize="auto-hq",
    sweep_reverse=False,
    equalize_norms=False,
    compress_opts=None,
    compress_opts_final=None,
    inplace=False,
    **kwargs,
):
    """Compress this 1D-like tensor network using the 'fit-oversample'
    algorithm, that is, first compressing the tensor network to a larger bond
    dimension using *a single sweep* of the 'fit' algorithm, then compressing
    to the desired bond dimension using a direct sweep.

    Parameters
    ----------
    tn : TensorNetwork
        The tensor network to compress. Every tensor should have exactly one of
        the site tags. Each site can have multiple tensors and output indices.
    max_bond : int
        The final maximum bond dimension to compress to.
    max_bond_oversample : int, optional
        The intermediate maximum bond dimension to compress to using the
        'fit' algorithm. If not given and `max_bond` is, this is set as
        ``max(round(1.5 * max_bond), max_bond + 10)``. If given as a float,
        this is assumed to be a multiplier of `max_bond`.
    cutoff : float, optional
        A dynamic threshold for discarding singular values when compressing
        during the final direct sweep.
    cutoff_fit : float, optional
        A dynamic threshold for discarding singular values when compressing to
        the intermediate bond dimension using the 'fit' algorithm (only
        relevant if ``bsz=2``).
    tn_fit : TensorNetwork, dict, or str, optional
        An initial guess for the 'fit' step, see
        :func:`~quimb.tensor.tn1d.compress.tensor_network_1d_compress_fit`.
        A guess built from a `dict` or string, e.g. ``"zipup"``, uses
        ``max_bond_oversample``. If not given, a random 1D tensor network is
        used.
    bsz : {1, 2}, optional
        The block size to use for the variational fitting sweep.
    site_tags : sequence of str or tag groups, optional
        Tags that identify and order sites. Defaults to ``tn.site_tags``.
        Each item can group tags as described by
        :func:`~quimb.tensor.parse_site_tag_groups`. The output has one tensor
        per item.
    noise_dist : {"normal", "rademacher"}, optional
        The distribution to use when generating the random sampling MPS, only
        relevant if ``tn_fit`` is not supplied.
    seed : None, int, or random generator, optional
        A random seed or generator to use for the fit step. If not given, use
        the backend's global random state.
    canonize : bool, optional
        Whether to pseudo canonicalize the initial tensor network.
    normalize : bool, optional
        Whether to normalize the final tensor network, making use of the fact
        that the output tensor network is in right canonical form.
    cutoff_mode : {"rsum2", "rel", ...}, optional
        The mode to use when truncating the singular values of the decomposed
        tensors. See :func:`~quimb.tensor.tensor_split`.
    permute_arrays : bool or str, optional
        Whether to permute the array indices of the final tensor network into
        canonical order. If ``True`` will use the default order, otherwise if a
        string this specifies a custom order.
    optimize : str, optional
        The contraction path optimizer to use.
    sweep_reverse : bool, optional
        Whether to sweep in the reverse direction, resulting in a left
        canonical form instead of right canonical.
    equalize_norms : bool or float, optional
        A float sets the target norm for the orthogonality center and stores
        the removed scale in ``tn.exponent``. ``True`` distributes the scale
        across tensors and can change the canonical form.
    inplace : bool, optional
        Whether to perform the compression inplace or not.
    compress_opts : dict, optional
        Supplied to :func:`~quimb.tensor.tensor_split` during the final direct
        sweep. Values set here take precedence over defaults.
    compress_opts_final : dict, optional
        Options for the final direct sweep. Values set here take precedence
        over ``compress_opts`` and ``kwargs``, which also target the final
        sweep for this method.
    kwargs
        Extra keyword arguments are combined into `compress_opts`, though
        existing items in `compress_opts` take precedence over `kwargs`.

    Returns
    -------
    TensorNetwork
        The compressed tensor network, with canonical center at
        ``site_tags[0]`` ('right canonical' form) or ``site_tags[-1]`` ('left
        canonical' form) if ``sweep_reverse``.
    """
    compress_opts = (
        kwargs | ensure_dict(compress_opts) | ensure_dict(compress_opts_final)
    )

    if max_bond is None:
        raise ValueError(
            "`max_bond` must be given for the `fit-oversample` method."
        )

    if max_bond_oversample is None:
        # sensible default oversampling
        max_bond_oversample = max(round(1.5 * max_bond), max_bond + 10)
    elif isinstance(max_bond_oversample, float):
        # assume a multiplier
        max_bond_oversample = round(max_bond * max_bond_oversample)
    else:
        # assume manually supplied
        max_bond_oversample = int(max_bond_oversample)

    if not canonize:
        warnings.warn(
            "`canonize=False` is ignored for the `fit-oversample` method."
        )

    if site_tags is None:
        site_tags = tn.site_tags
    if sweep_reverse:
        site_tags = tuple(reversed(site_tags))
    site_tags, untag_groups = parse_site_tag_groups(tn, site_tags)

    # yields right canonical form w.r.t site_tags
    tn = tensor_network_1d_compress_fit(
        tn,
        max_bond=max_bond_oversample,
        cutoff=cutoff_fit,
        tn_fit=tn_fit,
        bsz=bsz,
        max_iterations=1,
        site_tags=site_tags,
        noise_dist=noise_dist,
        seed=seed,
        normalize=False,  # handled after direct sweep
        permute_arrays=False,  # handle after direct sweep
        sweep_sequence="R",  # to ensure right canonical form
        sweep_reverse=False,  # handled above, opposite to direct sweep
        equalize_norms=equalize_norms,
        optimize=optimize,
        inplace=inplace,
    )

    # direct sweep in other direction
    new = _do_direct_sweep(
        tn=tn,
        site_tags=site_tags,
        max_bond=max_bond,
        cutoff=cutoff,
        cutoff_mode=cutoff_mode,
        equalize_norms=equalize_norms,
        normalize=normalize,
        permute_arrays=permute_arrays,
        compress_opts=compress_opts,
    )

    untag_groups(new)
    return new


# ------------------------ interface to all methods ------------------------- #


_TN1D_COMPRESS_METHODS = {
    "direct": tensor_network_1d_compress_direct,
    "dm": tensor_network_1d_compress_dm,
    "zipup": tensor_network_1d_compress_zipup,
    "zipup-first": tensor_network_1d_compress_zipup_oversample,
    "zipup-oversample": tensor_network_1d_compress_zipup_oversample,
    "sdc": tensor_network_1d_compress_sdc,
    "sdc-oversample": tensor_network_1d_compress_sdc_oversample,
    "sdcr": tensor_network_1d_compress_sdcr,
    "sdcr-oversample": tensor_network_1d_compress_sdcr_oversample,
    "src": tensor_network_1d_compress_src,
    "src-first": tensor_network_1d_compress_src_oversample,
    "src-oversample": tensor_network_1d_compress_src_oversample,
    "srcmps": tensor_network_1d_compress_srcmps,
    "srcmps-first": tensor_network_1d_compress_srcmps_oversample,
    "srcmps-oversample": tensor_network_1d_compress_srcmps_oversample,
    "fit": tensor_network_1d_compress_fit,
    "fit-zipup": tensor_network_1d_compress_fit_zipup,
    "fit-projector": tensor_network_1d_compress_fit_projector,
    "fit-oversample": tensor_network_1d_compress_fit_oversample,
}


# the fit methods are left out, since where their center ends up depends on
# the direction of the last sweep they make
_TN1D_CANONICAL_COMPRESS_METHODS = frozenset(_TN1D_COMPRESS_METHODS) - {
    "fit",
    "fit-zipup",
    "fit-projector",
}


def is_canonical_1d_compress(method, **opts):
    """Whether compressing with ``method``, via
    :func:`tensor_network_1d_compress`, is sure to leave the output in right
    canonical form, with the orthogonality center at the first site, or in
    left canonical form, with the center at the last site, if
    ``sweep_reverse=True``. This holds for the 1D specific methods, apart
    from the fit methods, but not for the arbitrary geometry methods or a
    callable.

    Parameters
    ----------
    method : str or callable
        The compression method.
    opts
        The other options of the compression. The output is not treated as
        canonical if ``absorb`` or ``reduced`` is given, either directly or in
        the nested ``compress_opts``, ``compress_opts_final`` or
        ``project_opts`` dicts. Each compression function sets its own
        defaults for these, such as ``absorb="left"`` and ``reduced="right"``
        for ``direct``, so that its output is canonical, and a given value may
        override them. The same holds for ``equalize_norms=True`` given
        directly, or any true value in the nested dicts, since these rescale
        the isometries. A float given directly only rescales the
        orthogonality center, so the output stays canonical.

    Returns
    -------
    bool
    """
    if method not in _TN1D_CANONICAL_COMPRESS_METHODS:
        return False
    if opts.get("equalize_norms", False) is True:
        return False
    nested = [
        ensure_dict(opts.get(key, None))
        for key in ("compress_opts", "compress_opts_final", "project_opts")
    ]
    if any(o.get("equalize_norms", False) for o in nested):
        return False
    return all(
        o.get(key, None) is None
        for o in [opts, *nested]
        for key in ("absorb", "reduced")
    )


_TN1D_COMPRESS_DEFAULT_CUTOFFS = {
    # choose from compress method, svd:rand by default
    "sdcr": "auto",
    # these can't be used with any kind of cutoff
    "src": 0.0,
    "srcmps": 0.0,
    # everything else gets default of 1e-10
}


def tensor_network_1d_compress(
    tn: TensorNetwork | list[TensorNetwork],
    max_bond=None,
    cutoff="auto",
    method="dm",
    site_tags=None,
    canonize=True,
    permute_arrays=True,
    optimize="auto-hq",
    sweep_reverse=False,
    equalize_norms=False,
    inplace=False,
    **kwargs,
) -> TensorNetwork:
    """Compress a 1D-like tensor network, or sequence of such networks
    representing a sum, using the specified method, into an exactly 1D tensor
    network of bond dimension `max_bond`. The only requirement is that each
    tensor has exactly one of the site tags, which determines which site it
    will be grouped and compressed into. Each such 'site' can have multiple
    tensors and output indices. Long range bonds are handled automatically by
    inserting identities, but note that this function is intended for 1D-like
    *open boundary* tensor networks and always produces an open boundary
    compressed tensor network. See :func:`tensor_network_ag_compress` for
    arbitrary geometry tensor network compression methods for non 1D-like TNs.

    Parameters
    ----------
    tn : TensorNetwork or sequence of TensorNetwork
        The tensor network(s) to compress. Every tensor should have exactly one
        of the site tags. Each site can have multiple tensors and output
        indices. If a sequence is given, these tensor networks will be
        compressed as their sum (only supported by the 'fit' method).
    max_bond : int
        The maximum bond dimension to compress to.
    cutoff : float or "auto", optional
        A dynamic threshold for discarding singular values when compressing.
        With ``"auto"``, use ``0.0`` for ranomized svd like methods, else
        1e-10. For oversampling methods, this is the cutoff of the final direct
        sweep, not the intermediate step.
    method : str or callable, optional
        The compression method to use. A callable is passed the same arguments
        as a built-in 1D method. The named options are:

        - ``"direct"`` : direct SVD sweep.
        - ``"dm"`` : density matrix method.
        - ``"zipup"`` : zip-up method.
        - ``"zipup-first"`` or ``"zipup-oversample"`` : zip-up with
          oversampling.
        - ``"sdc"``: successive deterministic compression method.
        - ``"sdc-oversample"`` : successive deterministic compression with
          oversampling.
        - ``"sdcr"``: successive deterministic compression, with randomized
          rather than exact SVDs.
        - ``"sdcr-oversample"`` : randomized successive deterministic
          compression with oversampling.
        - ``"src"``: successive randomized compression method.
        - ``"src-first"`` or ``"src-oversample"`` : successive
          randomized compression with oversampling.
        - ``"srcmps"``: successive randomized compression method using an MPS
          as the sampling noise.
        - ``"srcmps-first"`` or ``"srcmps-oversample"`` : successive
          randomized compression using an MPS as the sampling noise with
          oversampling.
        - ``"fit"`` : variational fitting (DMRG-style) method.
        - ``"fit-{method}"`` : variational fitting starting from a guess
          generated using `{method}`, e.g. ``"fit-zipup"``.
        - ``"fit-oversample"`` : variational fitting with oversampling.
        - any other method supported by :func:`tensor_network_ag_compress`.

        Oversampling methods first compress to `max_bond_oversample` (typically
        chosen as 1.5 or 2x `max_bond`) using the specified method, then
        compress to `max_bond` using a direct sweep.
    site_tags : sequence of str or tag groups, optional
        Tags that identify and order sites. Defaults to ``tn.site_tags``.
        Each item can group tags as described by
        :func:`~quimb.tensor.parse_site_tag_groups`. The output has one tensor
        per item.
    canonize : bool, optional
        Whether to perform canonicalization, pseudo or otherwise depending on
        the method, before compressing. Ignored for ``method='dm'`` and
        ``method='fit'``.
    permute_arrays : bool or str, optional
        Whether to permute the array indices of the final tensor network into
        canonical order. If ``True`` will use the default order, otherwise if a
        string this specifies a custom order.
    optimize : str, optional
        The contraction path optimizer to use.
    sweep_reverse : bool, optional
        Whether to sweep in the reverse direction, resulting in a left
        canonical form instead of right canonical (for the fit method, this
        also depends on the last sweep direction).
    equalize_norms : bool or float, optional
        Whether to equalize the norms of the tensors after compression. If a
        float, the overall scale is accumulated into `.exponent`. Methods that
        leave a canonical form rescale only the orthogonality center to this
        value, keeping that form, while other methods rescale every tensor to
        it. If ``True``, the scale is instead spread equally over all the
        tensors.
    inplace : bool, optional
        Whether to perform the compression inplace.
    kwargs
        Supplied to the chosen compression method.

    Returns
    -------
    TensorNetwork
    """
    if cutoff == "auto":
        cutoff = _TN1D_COMPRESS_DEFAULT_CUTOFFS.get(method, 1e-10)

    if callable(method):
        f_tn1d = method
    else:
        f_tn1d = _TN1D_COMPRESS_METHODS.get(method, None)

    if f_tn1d is not None:
        # 1D specific compression methods

        # XXX: check if system has only a long range cyclic bond
        # -> warn that these methods are not suitable for PBC?

        return f_tn1d(
            tn,
            max_bond=max_bond,
            cutoff=cutoff,
            site_tags=site_tags,
            canonize=canonize,
            permute_arrays=permute_arrays,
            optimize=optimize,
            sweep_reverse=sweep_reverse,
            equalize_norms=equalize_norms,
            inplace=inplace,
            **kwargs,
        )

    # generic tensor network compression methods
    check_opt(
        "method",
        method,
        (*_TN1D_COMPRESS_METHODS, *_TNAG_COMPRESS_METHODS),
    )
    if site_tags is None:
        site_tags = tn.site_tags
    site_tags, untag_groups = parse_site_tag_groups(tn, site_tags)

    # possibly insert identity tensors to make geometry exactly 1D-like
    tn = enforce_1d_like(tn, site_tags=site_tags, inplace=inplace)

    tnc = tensor_network_ag_compress(
        tn,
        max_bond=max_bond,
        cutoff=cutoff,
        method=method,
        site_tags=site_tags,
        canonize=canonize,
        optimize=optimize,
        equalize_norms=equalize_norms,
        inplace=True,
        sweep_reverse=sweep_reverse,
        **kwargs,
    )

    if permute_arrays:
        possibly_permute_(tnc, permute_arrays)

    untag_groups(tnc)
    return tnc


# --------------- MPO-MPS gating using 1D compression methods --------------- #


def mps_gate_with_mpo_lazy(mps, mpo, inplace=False):
    """Apply an MPO to an MPS lazily, i.e. nothing is contracted, but the new
    TN object has the same outer indices as the original MPS.
    """
    return tensor_network_apply_op_vec(
        A=mpo, x=mps, contract=False, inplace=inplace
    )


def mps_gate_with_mpo_direct(
    mps,
    mpo,
    max_bond=None,
    cutoff=1e-10,
    inplace=False,
    **compress_opts,
):
    """Apply an MPO to an MPS using the boundary compression method, that is,
    explicitly contracting site-wise to form a MPS-like TN, canonicalizing in
    one direction, then compressing in the other. This has the same scaling as
    the density matrix (dm) method, but a larger prefactor. It can still be
    faster for small bond dimensions however, and is potentially higher
    precision since it works in the space of singular values directly rather
    than singular values squared. It is not quite optimal in terms of error due
    to the compounding errors of the SVDs.

    Parameters
    ----------
    mps : MatrixProductState
        The MPS to gate.
    mpo : MatrixProductOperator
        The MPO to gate with.
    max_bond : int
        The maximum bond dimension to compress to.
    cutoff : float, optional
        A dynamic threshold for discarding singular values when compressing.
    compress_opts
        Supplied to :func:`~quimb.tensor.tensor_split`.
    """
    # form the double layer tensor network
    tn = mps_gate_with_mpo_lazy(mps, mpo, inplace=inplace)

    # directly compress it without first contracting site-wise
    return tensor_network_1d_compress_direct(
        tn,
        max_bond=max_bond,
        cutoff=cutoff,
        inplace=inplace,
        **compress_opts,
    )


def mps_gate_with_mpo_dm(
    mps,
    mpo,
    max_bond=None,
    cutoff=1e-10,
    inplace=False,
    **compress_opts,
):
    """Gate this MPS with an MPO, using the density matrix compression method.

    Parameters
    ----------
    mps : MatrixProductState
        The MPS to gate.
    mpo : MatrixProductOperator
        The MPO to gate with.
    max_bond : int, optional
        The maximum bond dimension to keep when compressing the double layer
        tensor network, if any.
    cutoff : float, optional
        The truncation error to use when compressing the double layer tensor
        network, if any.
    compress_opts
        Supplied to :func:`~quimb.tensor.tensor_split`.
    """
    # form the double layer tensor network
    tn = mps_gate_with_mpo_lazy(mps, mpo, inplace=inplace)

    # directly compress it without first contracting site-wise
    return tensor_network_1d_compress_dm(
        tn, max_bond, cutoff, inplace=inplace, **compress_opts
    )


def mps_gate_with_mpo_zipup(
    mps,
    mpo,
    max_bond=None,
    cutoff=1e-10,
    canonize=True,
    optimize="auto-hq",
    **compress_opts,
):
    """Apply an MPO to an MPS using the 'zip-up' algorithm due to
    'Minimally Entangled Typical Thermal State Algorithms', E.M. Stoudenmire &
    Steven R. White (https://arxiv.org/abs/1002.1305).

    Parameters
    ----------
    mps : MatrixProductState
        The MPS to gate.
    mpo : MatrixProductOperator
        The MPO to gate with.
    max_bond : int
        The maximum bond dimension to compress to.
    cutoff : float, optional
        A dynamic threshold for discarding singular values when compressing.
    site_tags : sequence of str or tag groups, optional
        Tags that identify and order sites. Defaults to ``tn.site_tags``.
        Each item can group tags as described by
        :func:`~quimb.tensor.parse_site_tag_groups`. The output has one tensor
        per item.
    canonize : bool, optional
        Whether to pseudo canonicalize the initial tensor network.
    normalize : bool, optional
        Whether to normalize the final tensor network, making use of the fact
        that the output tensor network is in right canonical form.
    permute_arrays : bool or str, optional
        Whether to permute the array indices of the final tensor network into
        canonical order. If ``True`` will use the default order, otherwise if a
        string this specifies a custom order.
    optimize : str, optional
        The contraction path optimizer to use.
    compress_opts
        Supplied to :func:`~quimb.tensor.tensor_split`.

    Returns
    -------
    MatrixProductState
        The compressed MPS, in right canonical form.
    """
    # form double layer
    tn = mps_gate_with_mpo_lazy(mps, mpo)

    # compress it using zip-up
    return tensor_network_1d_compress_zipup(
        tn,
        max_bond=max_bond,
        cutoff=cutoff,
        canonize=canonize,
        optimize=optimize,
        **compress_opts,
    )


def mps_gate_with_mpo_zipup_first(
    mps,
    mpo,
    max_bond=None,
    max_bond_oversample=None,
    cutoff=1e-10,
    cutoff_oversample="auto",
    canonize=True,
    optimize="auto-hq",
    **compress_opts,
):
    """Apply an MPO to an MPS by first using the zip-up method with a larger
    bond dimension, then doing a regular compression sweep to the target final
    bond dimension. This avoids forming an intermediate MPS with bond dimension
    ``mps.max_bond() * mpo.max_bond()``.

    Parameters
    ----------
    mps : MatrixProductState
        The MPS to gate.
    mpo : MatrixProductOperator
        The MPO to gate with.
    max_bond : int
        The target final bond dimension.
    max_bond_oversample : int, optional
        The maximum bond dimension to use when zip-up compressing the double
        layer tensor network. If not given, defaults to ``2 * max_bond``.
        Needs to be smaller than ``mpo.max_bond()`` for any savings.
    cutoff : float, optional
        The truncation error to use when performing the final regular
        compression sweep.
    cutoff_oversample : float or "auto", optional
        The singular-value cutoff for the zip-up compression. With ``"auto"``,
        use ``0.0`` for randomized SVD and ``1e-10`` for exact decompositions,
        independently of the final sweep's ``cutoff``.
    canonize : bool, optional
        Whether to pseudo canonicalize the initial tensor network.
    optimize : str, optional
        The contraction path optimizer to use.
    compress_opts
        Supplied to :func:`tensor_network_1d_compress_zipup_oversample`.
        Extra split options affect the intermediate zipup step. Use
        ``compress_opts_final`` to configure the final direct sweep.

    Returns
    -------
    MatrixProductState
        The compressed MPS, in right canonical form.
    """
    new = mps_gate_with_mpo_lazy(mps, mpo)
    return tensor_network_1d_compress_zipup_oversample(
        new,
        max_bond=max_bond,
        max_bond_oversample=max_bond_oversample,
        cutoff=cutoff,
        cutoff_oversample=cutoff_oversample,
        canonize=canonize,
        optimize=optimize,
        **compress_opts,
    )


def mps_gate_with_mpo_fit(mps, mpo, max_bond, **kwargs):
    """Gate an MPS with an MPO using the variational fitting or DMRG-style
    method.

    Parameters
    ----------
    mps : MatrixProductState
        The MPS to gate.
    mpo : MatrixProductOperator
        The MPO to gate with.
    max_bond : int
        The maximum bond dimension to compress to.

    Returns
    -------
    MatrixProductState
        The gated MPS.
    """
    tn = mps_gate_with_mpo_lazy(mps, mpo)
    return tensor_network_1d_compress_fit(tn, max_bond, **kwargs)


def mps_gate_with_mpo_autofit(
    self,
    mpo,
    max_bond,
    cutoff=0.0,
    init_guess=None,
    **fit_opts,
):
    """Fit a MPS to a MPO applied to an MPS using geometry generic versions
    of either ALS or autodiff. This is usually much less efficient that using
    the 1D specific methods.

    Some nice alternatives to the default fit_opts:

        - method="autodiff"
        - method="als", solver="lstsq"

    """
    if cutoff != 0.0:
        raise ValueError("cutoff must be zero for fitting")

    target = mps_gate_with_mpo_lazy(self, mpo)

    if init_guess is None:
        ansatz = self.copy()
        ansatz.expand_bond_dimension_(max_bond)
    else:
        raise NotImplementedError

    return ansatz.fit_(target, **fit_opts)


def mps_gate_with_mpo_projector(
    self,
    mpo,
    max_bond,
    cutoff=1e-10,
    canonize=True,
    canonize_opts=None,
    inplace=False,
    **compress_opts,
):
    """Apply an MPO to an MPS using local projectors, in the style of CTMRG
    or HOTRG, without using information beyond the neighboring 4 tensors.
    """
    tn = mps_gate_with_mpo_lazy(self, mpo)

    if canonize:
        # precondition
        canonize_opts = ensure_dict(canonize_opts)
        tn.gauge_all_(**canonize_opts)

    tn_calc = tn.copy()

    for i in range(tn.L - 1):
        ltags = (tn.site_tag(i),)
        rtags = (tn.site_tag(i + 1),)

        tn_calc.insert_compressor_between_regions_(
            ltags,
            rtags,
            new_ltags=ltags,
            new_rtags=rtags,
            max_bond=max_bond,
            cutoff=cutoff,
            insert_into=tn,
            bond_ind=self.bond(i, i + 1),
            **compress_opts,
        )

    if inplace:
        for i in range(tn.L):
            ti = self[i]
            data = tensor_contract(
                *tn[i], output_inds=ti.inds, optimize="auto-hq"
            ).data
            ti.modify(data=data)

    else:
        for i in range(tn.L):
            tn.contract_tags_(
                tn.site_tag(i),
                output_inds=self[i].inds,
                optimize="auto-hq",
            )

        tn.view_like_(self)

    return tn
