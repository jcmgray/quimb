"""Belief propagation for standard tensor networks. This:

- assumes no hyper indices, only standard bonds.
- assumes a single ('dense') tensor per site
- works directly on the '1-norm' i.e. scalar tensor network
- supports sparse COO-format tensors, which have specialized numba kernels

This is the simplest version of belief propagation, and is useful for
simple investigations.
"""

import itertools
import math

import autoray as ar

from quimb.tensor import Tensor, TensorNetwork, rand_uuid
from quimb.tensor.contraction import array_contract
from quimb.tensor.networking import NetworkPatch, SweepScheduler

from .bp_common import (
    BeliefPropagationCommon,
    combine_local_contractions,
    normalize_message_pair,
    parse_gloops_edge_induced,
    process_loop_series_expansion_weights,
    update_max_mdiff,
)
from .hd1bp import (
    compute_all_tensor_messages_tree,
)
from .sparse_ops import (
    compute_all_tensor_messages_coo,
    contract_tensor_messages_coo,
    parse_coo,
    sum_all_but_axis_coo,
)


def initialize_messages(tn, fill_fn=None):
    messages = {}
    for ix, tids in tn.ind_map.items():
        if len(tids) != 2:
            continue
        tida, tidb = tids

        for tid_from, tid_to in [(tida, tidb), (tidb, tida)]:
            t_from = tn.tensor_map[tid_from]
            if fill_fn is not None:
                d = t_from.ind_size(ix)
                m = fill_fn((d,))
            elif parse_coo(t_from.data) is not None:
                # sparse COO tensor
                m = sum_all_but_axis_coo(t_from.data, t_from.inds.index(ix))
            else:
                m = array_contract(
                    arrays=(t_from.data,),
                    inputs=(tuple(range(t_from.ndim)),),
                    output=(t_from.inds.index(ix),),
                )
            messages[ix, tid_to] = m

    return messages


class D1BP(BeliefPropagationCommon):
    """Dense (as in one tensor per site) 1-norm (as in for 'classical' systems)
    belief propagation algorithm. Allows message reuse. This version assumes no
    hyper indices (i.e. a standard tensor network). This is the simplest
    version of belief propagation.

    The tensors can be sparse COO-format tensors, either from pydata-sparse or
    scipy-sparse.

    Parameters
    ----------
    tn : TensorNetwork
        The tensor network to run BP on.
    messages : dict[(str, int), array_like], optional
        The initial messages to use, effectively defaults to all ones if not
        specified.
    damping : float or callable, optional
        Mix old and new messages as ``damping * old + (1 - damping) * new``.
        This can make convergence more reliable but slower.
    diis : bool or dict, optional
        Use direct inversion in the iterative subspace (DIIS) to estimate
        messages with lower error. A dict can contain DIIS options:
        ``max_history``, ``beta``, ``rcond``.
    update : {'sequential', 'parallel'}, optional
        With 'sequential', use new messages in later updates of the same
        sweep. With 'parallel', use only messages from the previous sweep.
        Sequential updates usually help convergence. Parallel updates can
        converge to different solutions.
    sweep_order : {'auto', 'alternate', 'fixed', None}, optional
        Sequential update order. Use 'alternate' to reverse each sweep,
        starting reversed, or 'fixed' to keep the same order. With 'auto',
        alternate on graphs with no loops, else use a fixed order. With None,
        use reverse insertion order. See :class:`.SweepScheduler`.
    normalize : {'L1', 'L2', 'L2phased', 'Linf', callable}, optional
        Norm to use after each update. With None, choose automatically.
        Callables should take a message and return its normalized form.
        'L2phased' also normalizes the phase, and is the default for complex
        dtypes.
    distance : {'L1', 'L2', 'L2phased', 'Linf', 'cosine', callable}, optional
        Distance between messages to check convergence. With None, choose
        automatically. Callables should take two messages and return their
        distance. 'L2phased' normalizes their phases before computing the L2
        distance. It is the default for complex dtypes when normalization
        does not already fix the phase.
    local_convergence : bool, optional
        Stop updating messages whose input messages have converged.
    contract_every : int, optional
        If not None, 'contract' (via BP) the tensor network every
        ``contract_every`` iterations. The resulting values are stored in
        ``zvals`` at corresponding points ``zval_its``.
    inplace : bool, optional
        Whether to perform any operations inplace on the input tensor network.

    Attributes
    ----------
    tn : TensorNetwork
        The target tensor network.
    messages : dict[(str, int), array_like]
        The current messages. The key is a tuple of the index and tensor id
        that the message is being sent to.
    key_pairs : dict[(str, int), (str, int)]
        A dictionary mapping the key of a message to the key of the message
        propagating in the opposite direction.
    """

    def __init__(
        self,
        tn: TensorNetwork,
        *,
        messages=None,
        damping=0.0,
        diis=False,
        update="sequential",
        sweep_order="auto",
        normalize=None,
        distance=None,
        local_convergence=True,
        message_init_function=None,
        contract_every=None,
        inplace=False,
    ):
        # check for pydata-sparse.COO or scipy-sparse.COO tensors
        # -> use optimized sparse array + dense message contractions if so
        self.sparse = any(parse_coo(t.data) is not None for t in tn)

        super().__init__(
            tn=tn,
            damping=damping,
            diis=diis,
            update=update,
            normalize=normalize,
            distance=distance,
            contract_every=contract_every,
            inplace=inplace,
            backend="numpy" if self.sparse else None,
        )

        self.local_convergence = local_convergence
        self.sweeper = SweepScheduler(
            nodes=self.tn.tensor_map,
            edges=[
                tuple(tids)
                for tids in self.tn.ind_map.values()
                if len(tids) == 2
            ],
            key_to_nodes=lambda tid: (tid,),
            sweep_order=sweep_order,
        )

        if callable(messages):
            self.messages = initialize_messages(self.tn, messages)
        elif messages is None:
            self.messages = initialize_messages(self.tn, message_init_function)
        else:
            self.messages = messages

        # pair messages sent in opposite directions
        self.key_pairs = {}
        for ix, tids in tn.ind_map.items():
            if len(tids) != 2:
                continue
            tida, tidb = tids
            self.key_pairs[ix, tidb] = (ix, tida)
            self.key_pairs[ix, tida] = (ix, tidb)

    def iterate(self, tol=5e-6):
        if (not self.local_convergence) or (not self.sweeper.touched):
            # check all messages when none are marked for update
            self.sweeper.touch(self.tn.tensor_map)

        ncheck = 0
        nconv = 0
        # nan prevents convergence based on skipped distance checks
        max_mdiff = float("nan") if tol == 0.0 else -1.0

        def _compute_ms(tid):
            nonlocal ncheck
            ncheck += 1
            t = self.tn.tensor_map[tid]
            ms = [self.messages[ix, tid] for ix in t.inds]
            coo = parse_coo(t.data)
            if coo is not None:
                # compute via optimized sparse contraction
                new_ms = compute_all_tensor_messages_coo(coo, ms)
            else:
                new_ms = compute_all_tensor_messages_tree(
                    t.data, ms, self.backend
                )
            new_ms = [self._normalize_fn(m) for m in new_ms]
            new_ks = [self.key_pairs[ix, tid] for ix in t.inds]

            return new_ks, new_ms

        def _update_m(key, new_m):
            nonlocal nconv, max_mdiff

            old_m = self.messages[key]

            if tol == 0.0:
                # skip redundant distance (e.g. for traced arrays)
                self.sweeper.touch((key[1],))
                if self.damping:
                    # not yet at its new value
                    self.sweeper.touch((self.key_pairs[key][1],))
            else:
                # measure change before damping
                mdiff = self._distance_fn(old_m, new_m)

                if mdiff <= tol:
                    nconv += 1
                else:
                    # update messages from the destination tensor, also if nan
                    self.sweeper.touch((key[1],))
                    if self.damping or math.isnan(mdiff):
                        # recheck the source, as nothing else may mark it
                        self.sweeper.touch((self.key_pairs[key][1],))

                max_mdiff = update_max_mdiff(max_mdiff, mdiff)

            if self.damping:
                new_m = self._damping_fn(old_m, new_m)

            self.messages[key] = new_m

        if self.update == "sequential":
            # use each new message in subsequent updates
            for tid in self.sweeper.sweep():
                keys, new_ms = _compute_ms(tid)
                for key, new_m in zip(keys, new_ms):
                    _update_m(key, new_m)

        elif self.update == "parallel":
            new_data = {}
            # compute all messages before updating any
            for tid in self.sweeper.sweep():
                keys, new_ms = _compute_ms(tid)
                for key, new_m in zip(keys, new_ms):
                    new_data[key] = new_m
            for key, new_m in new_data.items():
                _update_m(key, new_m)

        return {
            "nconv": nconv,
            "ncheck": ncheck,
            "npending": len(self.sweeper.touched),
            "max_mdiff": max_mdiff,
        }

    def normalize_message_pairs(self):
        """Normalize all messages such that for each bond `<m_i|m_j> = 1` and
        `<m_i|m_i> = <m_j|m_j>` (but in general != 1).
        """
        for ix, tids in self.tn.ind_map.items():
            if len(tids) != 2:
                continue
            tida, tidb = tids
            mi = self.messages[ix, tida]
            mj = self.messages[ix, tidb]
            mi, mj = normalize_message_pair(mi, mj)
            self.messages[ix, tida] = mi
            self.messages[ix, tidb] = mj

    def normalize_tensors(self, strip_exponent=True):
        """Normalize every local tensor contraction so that it equals 1. Gather
        the overall normalization factor into ``self.exponent`` and the sign
        into ``self.sign`` by default.

        Parameters
        ----------
        strip_exponent : bool, optional
            Whether to collect the sign and exponent. If ``False`` then the
            value of the BP contraction is set to 1.
        """
        for tid, t in self.tn.tensor_map.items():
            tval = self.local_tensor_contract(tid)
            tabs = ar.do("abs", tval)
            tsgn = tval / tabs
            tlog = ar.do("log10", tabs)
            t /= tsgn * tabs
            if strip_exponent:
                self.sign = tsgn * self.sign
                self.exponent = tlog + self.exponent

    def get_normalized_tn(self):
        """Get a normalized copy of the target tensor network.

        This method rescales each tensor so its local BP contraction is one.
        It uses the current messages. It returns the normalization scale
        separately. It does not modify the target network, the messages, or
        the scale in this instance.

        Returns
        -------
        tn : TensorNetwork
            The normalized copy of the target tensor network.
        sign : scalar
            The phase or sign of the normalization scale.
        exponent : float
            The base-10 exponent of the normalization scale.
        """
        tn = self.tn.copy()
        tn.exponent = 0.0
        sign = self.sign
        exponent = self.exponent

        for tid, t in tn.tensor_map.items():
            tval = self.local_tensor_contract(tid)
            tabs = ar.do("abs", tval)
            tsgn = tval / tabs
            t /= tsgn * tabs
            sign = tsgn * sign
            exponent = ar.do("log10", tabs) + exponent

        return tn, sign, exponent

    def get_gauged_tn(self):
        """Gauge the original TN by inserting the BP-approximated transfer
        matrix eigenvectors, which may be complex. The BP-contraction of this
        gauged network is then simply the product of zeroth entries of each
        tensor.
        """
        tng = self.tn.copy()
        for ind, tids in self.tn.ind_map.items():
            tida, tidb = tids
            ka = (ind, tida)
            kb = (ind, tidb)
            ma = self.messages[ka]
            mb = self.messages[kb]

            el, ev = ar.do("linalg.eig", ar.do("outer", ma, mb))
            k = ar.do("argsort", -ar.do("abs", el))
            ev = ev[:, k]
            Uinv = ev
            U = ar.do("linalg.inv", ev)
            tng._insert_gauge_tids(U, tida, tidb, Uinv)
        return tng

    def get_cluster(self, tids, tn=None):
        """Get the region of tensors given by `tids`, with the messages
        on the border contracted in, removing those dangling indices.

        Parameters
        ----------
        tids : sequence of int
            The tensor ids forming a region.
        tn : TensorNetwork, optional
            The tensor network from which to select the region. The boundary
            messages always come from this D1BP instance.

        Returns
        -------
        TensorNetwork
        """
        if tn is None:
            tn = self.tn

        # take copy as we are going contract messages in
        tnr = tn._select_tids(tids, virtual=False)
        oixr = tnr.outer_inds()
        for ix in oixr:
            # get the tensor this index belongs to
            (tid,) = tnr._get_tids_from_inds(ix)
            t = tnr.tensor_map[tid]
            # contract the message in, removing index
            t.vector_reduce_(ix, self.messages[ix, tid])
        return tnr

    def get_cluster_excited(self, gloop):
        """Build the local loop excitation tensor network for ``gloop``.

        Insert BP messages on boundary bonds and excitation projectors on
        all or selected inner bonds. See https://arxiv.org/abs/2409.03108.

        Parameters
        ----------
        gloop : sequence[int] or NetworkPatch
            The region ``tids``. A
            :class:`~quimb.tensor.networking.NetworkPatch` also selects the
            subset of inner excited bonds. Non-excited inner bonds are treated
            like boundary bonds. See
            :func:`~quimb.tensor.networking.gen_gloops_edge_induced`.

        Returns
        -------
        TensorNetwork
        """
        if isinstance(gloop, NetworkPatch):
            tids = gloop.tids
            excited = gloop.inds
        else:
            # excite every inner bond
            tids = gloop
            excited = None

        stn = self.tn._select_tids(tids, virtual=False)

        for ix, stids in tuple(stn.ind_map.items()):
            if (ix in stn._inner_inds) and (
                (excited is None) or (ix in excited)
            ):
                # insert inner excitation projector
                tidl, tidr = stids
                ml = self.messages[ix, tidl]
                mr = self.messages[ix, tidr]
                # form outer product
                p0 = ar.do("einsum", "i,j->ij", ml, mr)
                # subtract from identity
                pe = ar.do("eye", ar.do("shape", p0)[0]) - p0
                # absorb into one of tensors
                stn.tensor_map[tidr].gate_(pe, ix)
            else:
                # messages cut an unexcited inner bond like a boundary bond
                for tid in tuple(stids):
                    t = stn.tensor_map[tid]
                    t.vector_reduce_(ix, self.messages[ix, tid])

        return stn

    def contract_loop_series_expansion(
        self,
        gloops=None,
        multi_excitation_correct=True,
        tol_correction=1e-12,
        maxiter_correction=100,
        strip_exponent=False,
        optimize="auto-hq",
        **contract_opts,
    ):
        """Contract the tensor network using the same procedure as
        in https://arxiv.org/abs/2409.03108 - "Loop Series Expansions for
        Tensor Networks".

        Parameters
        ----------
        gloops : None, int, "min" or iterable, optional
            Loops or regions to use. An integer generates all loops up to that
            size. ``None`` and ``"min"`` use an automatic size. An iterable
            can contain explicit regions of ``tids`` or ``NetworkPatch``
            objects.
        multi_excitation_correct : bool, optional
            Whether to use the multi-excitation correction. If ``True``, then
            the free energy is refined iteratively until self consistent.
        tol_correction : float, optional
            The tolerance for the multi-excitation correction.
        maxiter_correction : int, optional
            The maximum number of iterations for the multi-excitation
            correction.
        strip_exponent : bool, optional
            Whether to strip the exponent from the final result. If ``True``
            then the returned result is ``(mantissa, exponent)``.
        optimize : str or PathOptimizer, optional
            The path optimizer to use when contracting the messages.
        contract_opts
            Other options supplied to ``TensorNetwork.contract``.
        """
        self.normalize_message_pairs()
        # accrues BP estimate into self.sign and self.exponent
        self.normalize_tensors()

        gloops = parse_gloops_edge_induced(self.tn, gloops)

        weights = {}
        for gloop in gloops:
            etn = self.get_cluster_excited(gloop)
            w = etn.contract(optimize=optimize, **contract_opts)
            # loops with the same tensor support use one suppression factor
            key = tuple(sorted(gloop.tids))
            weights[key] = weights.get(key, 0.0) + w

        return process_loop_series_expansion_weights(
            weights,
            num_tensors=self.tn.num_tensors,
            mantissa=self.sign,
            exponent=self.exponent,
            multi_excitation_correct=multi_excitation_correct,
            tol_correction=tol_correction,
            maxiter_correction=maxiter_correction,
            strip_exponent=strip_exponent,
        )

    def local_tensor_contract(self, tid):
        """Contract the messages around tensor ``tid``."""
        t = self.tn.tensor_map[tid]

        coo = parse_coo(t.data)
        if coo is not None:
            # perform optimized sparse contraction
            return contract_tensor_messages_coo(
                coo, [self.messages[ix, tid] for ix in t.inds]
            )

        arrays = [t.data]
        inputs = [tuple(range(t.ndim))]
        for i, ix in enumerate(t.inds):
            m = self.messages[ix, tid]
            arrays.append(m)
            inputs.append((i,))

        return array_contract(
            arrays=arrays,
            inputs=inputs,
            output=(),
        )

    def local_message_contract(self, ix):
        """Contract the messages at index ``ix``."""
        tids = self.tn.ind_map[ix]
        if len(tids) != 2:
            return None
        tida, tidb = tids
        return self.messages[ix, tida] @ self.messages[ix, tidb]

    def contract(
        self,
        strip_exponent=False,
        check_zero=True,
        **kwargs,
    ):
        """Contract the target tensor network via BP using the current
        messages.
        """

        zvals = [
            (self.local_tensor_contract(tid), 1) for tid in self.tn.tensor_map
        ] + [(self.local_message_contract(ix), -1) for ix in self.tn.ind_map]

        return combine_local_contractions(
            zvals,
            backend=self.backend,
            strip_exponent=strip_exponent,
            check_zero=check_zero,
            mantissa=self.sign,
            exponent=self.exponent,
            **kwargs,
        )

    def contract_with_loops(
        self,
        max_loop_length=None,
        min_loop_length=1,
        optimize="auto-hq",
        strip_exponent=False,
        check_zero=True,
        **contract_opts,
    ):
        """Estimate the contraction of the tensor network, including loop
        corrections.
        """
        self.normalize_message_pairs()
        self.normalize_tensors()

        zvals = []

        for loop in self.tn.gen_paths_loops(max_loop_length=max_loop_length):
            if len(loop) < min_loop_length:
                continue

            # get the loop local patch
            ltn = self.tn.select_path(loop)

            # attach boundary messages

            for ix, tids in tuple(ltn.ind_map.items()):
                if ix in loop:
                    continue

                elif len(tids) == 1:
                    # outer index -> cap it with messages
                    (tid,) = tids
                    ltn |= Tensor(self.messages[ix, tid], [ix])

                else:
                    # non-loop internal index -> cut it with messages
                    tida, tidb = tids
                    ma = self.messages[ix, tida]
                    mb = self.messages[ix, tidb]
                    lix = rand_uuid()
                    rix = rand_uuid()
                    ltn._cut_between_tids(tida, tidb, lix, rix)
                    ltn |= Tensor(ma, [lix])
                    ltn |= Tensor(mb, [rix])

            zvals.append((ltn.contract(optimize=optimize, **contract_opts), 1))

        return combine_local_contractions(
            zvals,
            backend=self.backend,
            strip_exponent=strip_exponent,
            check_zero=check_zero,
            mantissa=self.sign,
            exponent=self.exponent,
        )

    def contract_gloop_expand(
        self,
        gloops=None,
        autocomplete=True,
        autoreduce=True,
        strip_exponent=False,
        check_zero=True,
        optimize="auto-hq",
        combine="prod",
        info=None,
        progbar=False,
        **contract_opts,
    ):
        """Contract the tensor network using generalized loop cluster
        expansion.

        Parameters
        ----------
        gloops : None, int, "min" or iterable of tuples, optional
            The generalized loops to use, an integer to generate all loops up
            to that size, or ``None``/``"min"`` for the automatic size, see
            :func:`~quimb.tensor.networking.gen_gloops`.
        autocomplete : bool, optional
            Whether to add intersecting regions required to complete the
            region graph.
        autoreduce : bool, optional
            Whether to remove dangling tensors from each region. Use this
            option only at a BP fixed point.
        strip_exponent : bool, optional
            Whether to return the mantissa and base-10 exponent separately.
        check_zero : bool, optional
            Whether to return zero early when combining a product containing
            a zero contraction.
        optimize : str or PathOptimizer, optional
            The contraction path optimizer to use.
        combine : {'prod', 'sum'}, optional
            Whether to combine region contractions as a product or sum.
        info : dict, optional
            A cache for normalized scalar contractions and the tensor-neighbor
            map. Reuse it only while the tensor network and BP messages remain
            unchanged.
        progbar : bool, optional
            Whether to show a progress bar.
        contract_opts
            These options configure :meth:`TensorNetwork.contract`.

        Returns
        -------
        scalar or (scalar, float)
            The generalized loop expansion estimate. The method can return
            the base-10 exponent separately.
        """
        from quimb.tensor.tnag.core import gloop_remove_dangling

        from .regions import gen_region_counts

        if isinstance(gloops, (int, str)):
            max_size = gloops
            gloops = None
        else:
            max_size = None

        if gloops is None:
            gloops = tuple(self.tn.gen_gloops(max_size=max_size))
        else:
            gloops = tuple(gloops)

        # normalize boundary overlaps and local tensor contractions to one
        self.normalize_message_pairs()
        tn, sign, exponent = self.get_normalized_tn()

        if info is None:
            info = {}
        contractions = info.setdefault("contractions", {})

        if autoreduce:
            try:
                neighbors = info["neighbors"]
            except KeyError:
                neighbors = info["neighbors"] = self.tn.get_tid_neighbor_map()
        else:
            neighbors = None

        region_counts = gen_region_counts(
            itertools.chain(gloops, ((tid,) for tid in self.tn.tensor_map)),
            autocomplete=autocomplete,
        )

        if progbar:
            import tqdm

            region_counts = tqdm.tqdm(region_counts)

        zvals = []
        for region, counting_factor in region_counts:
            if autoreduce:
                region = gloop_remove_dangling(region, neighbors)
            else:
                region = frozenset(region)

            if len(region) <= 1:
                # region has been trivially reduced to normalized local BP
                if combine == "sum":
                    zvals.append((1.0, counting_factor))
                continue

            try:
                zr = contractions[region]
            except KeyError:
                tnr = self.get_cluster(region, tn=tn)
                zr = tnr.contract(optimize=optimize, **contract_opts)
                contractions[region] = zr

            zvals.append((zr, counting_factor))

        if combine == "sum":
            mantissa = sign * sum(zr * cr for zr, cr in zvals)
            if strip_exponent:
                return mantissa, exponent
            return mantissa * 10**exponent

        return combine_local_contractions(
            zvals,
            backend=self.backend,
            strip_exponent=strip_exponent,
            check_zero=check_zero,
            mantissa=sign,
            exponent=exponent,
        )


def contract_d1bp(
    tn,
    *,
    max_iterations=1000,
    tol=5e-6,
    damping=0.0,
    diis=False,
    update="sequential",
    normalize=None,
    distance=None,
    tol_abs=None,
    tol_rolling_diff=None,
    local_convergence=True,
    strip_exponent=False,
    check_zero=True,
    info=None,
    progbar=False,
    **contract_opts,
):
    """Estimate the contraction of standard tensor network ``tn`` using dense
    1-norm belief propagation.

    Parameters
    ----------
    tn : TensorNetwork
        The tensor network to contract, it should have no dangling or hyper
        indices.
    max_iterations : int, optional
        The maximum number of iterations to perform.
    tol : float, optional
        The convergence tolerance for messages.
    damping : float, optional
        The damping parameter to use, defaults to no damping.
    diis : bool or dict, optional
        Whether to use direct inversion in the iterative subspace to
        help converge the messages by extrapolating to low error guesses.
        If a dict, should contain options for the DIIS algorithm. The
        relevant options are {`max_history`, `beta`, `rcond`}.
    update : {'sequential', 'parallel'}, optional
        Whether to update messages sequentially or in parallel.
    normalize : {'L1', 'L2', 'L2phased', 'Linf', callable}, optional
        Norm to use after each update. With None, choose automatically.
        Callables should take a message and return its normalized form.
        'L2phased' also normalizes the phase, and is the default for complex
        dtypes.
    distance : {'L1', 'L2', 'L2phased', 'Linf', 'cosine', callable}, optional
        Distance between messages to check convergence. With None, choose
        automatically. Callables should take two messages and return their
        distance. 'L2phased' normalizes their phases before computing the L2
        distance. It is the default for complex dtypes when normalization
        does not already fix the phase.
    tol_abs : float, optional
        The absolute convergence tolerance for maximum message update
        distance, if not given then taken as ``tol``.
    tol_rolling_diff : float, optional
        The rolling mean convergence tolerance for maximum message update
        distance, if not given then taken as ``tol``. This is used to stop
        running when the messages are just bouncing around the same level,
        without any overall upward or downward trends, roughly speaking.
    local_convergence : bool, optional
        Stop updating messages whose input messages have converged.
    strip_exponent : bool, optional
        Whether to return the mantissa and exponent separately.
    check_zero : bool, optional
        Whether to check for zero values and return zero early.
    info : dict, optional
        If supplied, the following information will be added to it:
        ``converged`` (bool), ``iterations`` (int), ``max_mdiff`` (float),
        ``rolling_abs_mean_diff`` (float).
    progbar : bool, optional
        Whether to show a progress bar.
    """
    bp = D1BP(
        tn,
        damping=damping,
        local_convergence=local_convergence,
        update=update,
        normalize=normalize,
        distance=distance,
        **contract_opts,
    )
    bp.run(
        max_iterations=max_iterations,
        diis=diis,
        tol=tol,
        tol_abs=tol_abs,
        tol_rolling_diff=tol_rolling_diff,
        info=info,
        progbar=progbar,
    )
    return bp.contract(
        strip_exponent=strip_exponent,
        check_zero=check_zero,
    )
