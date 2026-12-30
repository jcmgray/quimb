import warnings

import numpy as np
from autoray import get_namespace

from quimb.tensor import Tensor, TensorNetwork, tensor_contract
from quimb.tensor.array_ops import isblocksparse
from quimb.tensor.belief_propagation import (
    RegionGraph,
    combine_local_contractions,
)
from quimb.tensor.belief_propagation.bp_common import (
    BeliefPropagationCommon,
    auto_add_indices,
    update_max_mdiff,
)
from quimb.utils import check_opt


def _message_inverse(x, cutoff=None):
    """Invert supported entries, treating forbidden states as zero."""
    if isblocksparse(x):
        y = x.copy()
        y.apply_to_arrays(lambda block: _message_inverse(block, cutoff))
        return y

    xp = get_namespace(x)
    if cutoff is None:
        # noise from cancelling terms can grow far above eps
        try:
            cutoff = xp.finfo(x.dtype).eps ** 0.5
        except (ImportError, TypeError, ValueError):
            # lazy arrays may have no concrete dtype
            cutoff = np.finfo(float).eps ** 0.5

    # mask before division too, since both branches of where are evaluated
    keep = xp.abs(x) > cutoff
    return xp.where(keep, 1 / xp.where(keep, x, 1.0), 0.0)


def _region_key(region):
    """Order regions by size, breaking ties independently of string hashes."""
    tids = sorted(x for x in region if isinstance(x, int))
    inds = sorted(x for x in region if not isinstance(x, int))
    return len(region), tids, inds


def _get_message_inds(tn, rg):
    """Find the minimal indices of each message, smallest children first."""
    inds = {}
    consumers = {}
    for child in sorted(rg.regions, key=_region_key):
        for parent in sorted(rg.get_parents(child), key=_region_key):
            pair = parent, child
            factors, mul, div = rg.get_message_parts(pair)
            # seed each message with the child indices on its own factors
            inds[pair] = {
                ix
                for tid in factors
                if isinstance(tid, int)
                for ix in tn.tensor_map[tid].inds
                if ix in child
            }
            for dep in mul | div:
                consumers.setdefault(dep, []).append(pair)

    # incoming messages can supply further indices, even around cycles
    # propagate each (pair, index) only once, until no message grows
    pending = [(pair, ix) for pair, ixs in inds.items() for ix in ixs]
    while pending:
        pair, ix = pending.pop()
        for dest in consumers.get(pair, ()):
            if ix in dest[1] and ix not in inds[dest]:
                inds[dest].add(ix)
                pending.append((dest, ix))

    return {pair: tuple(sorted(ixs)) for pair, ixs in inds.items()}


class HD1GBP(BeliefPropagationCommon):
    """Generalized belief propagation for hyper tensor networks.

    Parameters
    ----------
    tn : TensorNetwork
        The hyper tensor network to run GBP on.
    regions : sequence[sequence[int | str]]
        Sets of tids and indices. Every tid must appear in at least one
        region. With ``autocomplete=False``, each region must also include
        all indices of its tids.
    messages : dict or callable, optional
        Initial tensors keyed by (parent, child), with the indices of
        the corresponding update in any order. Missing messages are
        filled in place with normalized uniform tensors. Unknown keys
        trigger a warning and are ignored. Alternatively, supply a function
        called once per message at construction with its final shape,
        returning an array in sorted index order. For block-sparse arrays,
        supply all messages with their symmetry information.
    autocomplete : bool, optional
        Add each tensor's indices and all nonempty region intersections.
        If disabled, provide a connected, balanced set of regions for each
        tid and index.
    autoprune : bool, optional
        Remove zero-count regions whose ancestors already enforce agreement.
    damping : float or callable, optional
        Mix message arrays as ``damping * old + (1 - damping) * new``,
        defaulting to 1/2, or supply a function of ``(old, new)``.
    update : {'sequential'}, optional
        Update smaller children first. Denominators use fresh, undamped
        messages and numerators use the previous sweep's messages.
    cutoff : float, optional
        Treat denominator entries of absolute value at or below this
        threshold as forbidden states, setting their inverse to zero.
        Defaults to the square root of the machine epsilon of each message
        dtype, about 1.5e-8 in double and 3.5e-4 in single precision.
        Set to zero to exclude only exact zeros.
    optimize : str, optional
        The contraction path optimization strategy to use.
    """

    def __init__(
        self,
        tn: TensorNetwork,
        regions,
        *,
        messages=None,
        autocomplete=True,
        autoprune=True,
        damping=1 / 2,
        update="sequential",
        cutoff=None,
        optimize="auto-hq",
        **kwargs,
    ):
        check_opt("update", update, ("sequential",))
        if cutoff is not None and cutoff < 0:
            raise ValueError("cutoff must be nonnegative.")
        self.cutoff = cutoff
        super().__init__(
            tn,
            damping=damping,
            update=update,
            **kwargs,
        )

        if autocomplete:
            regions = auto_add_indices(tn, regions)

        self.rg = RegionGraph(
            regions,
            autocomplete=autocomplete,
            autoprune=autoprune,
        )

        missing = tn.tensor_map.keys() - self.rg.lookup.keys()
        if missing:
            raise ValueError(f"Regions do not cover tids {missing}.")

        if not autocomplete:
            for tid, t in tn.tensor_map.items():
                for r in self.rg.lookup[tid]:
                    if not r.issuperset(t.inds):
                        raise ValueError(
                            f"Region {r} is missing indices of tid {tid}."
                        )
            if not self.rg.isbalanced(check_connected=True):
                raise ValueError(
                    "Regions containing each tid and index must be "
                    "connected and have total count 1."
                )

        if callable(messages):
            init = messages
            self.messages = {}
        else:
            self.messages = {} if messages is None else messages
            xp = self.tn.get_namespace()

            def init(shape):
                return self._normalize_fn(xp.ones(shape))

        self._message_inds = _get_message_inds(self.tn, self.rg)
        unknown = self.messages.keys() - self._message_inds.keys()
        if unknown:
            warnings.warn(
                f"Unknown message keys will be ignored: {unknown}",
                stacklevel=2,
            )
        sizes = self.tn.ind_sizes()
        for pair, inds in self._message_inds.items():
            shape = tuple(sizes[ix] for ix in inds)
            if pair in self.messages:
                m = self.messages[pair]
                if m.inds != inds:
                    m = m.transpose(*inds)
            else:
                m = Tensor(init(shape), inds=inds)
            if m.shape != shape:
                raise ValueError(
                    f"Expected shape {shape} for message {pair}, got {m.shape}."
                )
            self.messages[pair] = m

        if unknown:
            # keep unrelated entries out of DIIS without deleting caller data
            self.messages = {p: self.messages[p] for p in self._message_inds}

        self.new_messages = {}
        self.contract_opts = {
            "optimize": optimize,
            "drop_tags": True,
        }

    def get_message_tensors(self, source, target):
        """Get all message tensors needed to compute the message from
        ``source`` to ``target``.
        """
        factors, mul, div = self.rg.get_message_parts((source, target))
        ts = [
            self.tn.tensor_map[tid] for tid in factors if isinstance(tid, int)
        ]
        ts.extend(self.messages[pair] for pair in mul)
        # denominators use the undamped updates from the current sweep
        for pair in div:
            m = self.new_messages.get(pair, self.messages[pair])
            ts.append(Tensor(_message_inverse(m.data, self.cutoff), m.inds))
        return ts

    def compute_message(
        self,
        source,
        target,
        **contract_opts,
    ):
        """Compute the message from source to target region.

        Parameters
        ----------
        source : Region
            The source region.
        target : Region
            The target region.
        contract_opts
            Supplied to :func:`~quimb.tensor.tensor_contract`.
        """
        contract_opts = {**self.contract_opts, **contract_opts}

        ts = self.get_message_tensors(source, target)

        if ts:
            m = tensor_contract(
                *ts,
                output_inds=self._message_inds[source, target],
                preserve_tensor=True,
                **contract_opts,
            )
        else:
            m = Tensor(self.tn.get_namespace().ones(()))

        # normalize
        m.modify(apply=self._normalize_fn)

        return m

    def iterate(self, tol=5e-6):
        # nan prevents convergence based on skipped distance checks
        max_mdiff = float("nan") if tol == 0.0 else 0.0
        nconv = 0

        # smaller children first so their updates are ready for denominators
        for pair in self._message_inds:
            m = self.compute_message(*pair)
            self.new_messages[pair] = m
            if tol != 0.0:
                # skip redundant distance (e.g. for traced arrays)
                mdiff = self._distance_fn(self.messages[pair].data, m.data)
                max_mdiff = update_max_mdiff(max_mdiff, mdiff)
                if mdiff < tol:
                    nconv += 1

        # delay damping so all numerators use the previous sweep's messages
        for pair, m in self.new_messages.items():
            m.modify(data=self._damping_fn(self.messages[pair].data, m.data))
            self.messages[pair] = m
        self.new_messages.clear()

        return {
            "nconv": nconv,
            "ncheck": len(self._message_inds),
            "max_mdiff": max_mdiff,
        }

    def get_belief_tensors(self, region):
        """Get the (uncontracted) tensors for the belief of ``region``."""
        ts = [
            self.tn.tensor_map[tid] for tid in region if isinstance(tid, int)
        ]
        ts.extend(self.messages[p] for p in self.rg.get_coparent_pairs(region))
        return ts

    def contract(
        self,
        strip_exponent=False,
        check_zero=True,
        *,
        optimize=None,
        **kwargs,
    ):
        """Contract this tensor network via GBP using the current messages.

        Parameters
        ----------
        strip_exponent : bool, optional
            Whether to strip the exponent from the final result. If ``True``
            then the returned result is ``(mantissa, exponent)``.
        check_zero : bool, optional
            Check for zero local contractions.
        optimize : str or PathOptimizer, optional
            Override the contraction optimizer for this call only.
        kwargs
            Additional options for ``combine_local_contractions``.

        Returns
        -------
        result : float or (float, float)
            The combined value, or the mantissa and exponent separately.
        """
        zvals = []
        contract_opts = self.contract_opts
        if optimize is not None:
            contract_opts = {**contract_opts, "optimize": optimize}

        for r in self.rg.regions:
            c = self.rg.get_count(r)
            if c == 0:
                # this region only enforces consistency between beliefs
                continue
            ts = self.get_belief_tensors(r)
            if ts:
                zr = tensor_contract(*ts, output_inds=(), **contract_opts)
                zvals.append((zr, c))

        return combine_local_contractions(
            zvals,
            backend=self.backend,
            strip_exponent=strip_exponent,
            check_zero=check_zero,
            mantissa=self.sign,
            exponent=self.exponent,
            **kwargs,
        )

    def draw(self, rhighlight=None, zfactor=2):
        from quimb.schematic import Drawing

        tid2site = {}
        for site in self.tn.sites:
            (tid,) = self.tn._get_tids_from_tags(site)
            tid2site[tid] = site

        def region_to_site(region):
            z = self.rg.get_level(region) * zfactor + np.random.uniform(0, 0.2)
            tids = []
            for x in region:
                if isinstance(x, int):
                    tids.append(x)
                else:
                    tids.extend(self.tn.ind_map[x])

            sites = [tid2site[tid] for tid in tids]
            xs, ys = zip(*sites)
            xmean = sum(xs) / len(sites)
            ymean = sum(ys) / len(sites)
            return xmean, ymean, z

        def ind_to_pos(ind):
            tids = self.tn.ind_map[ind]
            sites = [tid2site[tid] for tid in tids]
            xs, ys = zip(*sites)
            xmean = sum(xs) / len(sites)
            ymean = sum(ys) / len(sites)
            return xmean, ymean

        def region_to_pos(region):
            z = self.rg.get_level(region) * zfactor + np.random.uniform(0, 0.2)
            poss = []
            for x in region:
                if isinstance(x, int):
                    poss.append(tid2site[x])
                else:
                    poss.append(ind_to_pos(x))
            return tuple((*pos, z) for pos in poss)

        d = Drawing(figsize=(10, 10))

        if rhighlight == "random":
            import random

            rhighlight = random.choice(self.rg.regions)

        if rhighlight is not None:
            rchildren = self.rg.get_children(rhighlight)
            rdescendents = self.rg.get_descendents(rhighlight)
            rparents = self.rg.get_parents(rhighlight)
            rcoparents = [x[0] for x in self.rg.get_coparent_pairs(rhighlight)]
            rancestors = self.rg.get_ancestors(rhighlight)
        else:
            rchildren = rdescendents = rparents = rcoparents = rancestors = []

        for r in self.rg.regions:
            # color = hash_to_color(str(r))
            # color = "grey"

            if r == rhighlight:
                color = (1.0, 0.0, 0.0, 0.3)
            elif r in rchildren:
                color = (1.0, 0.5, 0.0, 0.3)
            elif r in rdescendents:
                color = (1.0, 1.0, 0.0, 0.3)
            elif r in rparents:
                color = (0.2, 0.5, 0.8, 0.3)
            elif r in rcoparents:
                color = (0.3, 0.7, 0.5, 0.3)
            elif r in rancestors:
                color = (0.3, 0.5, 0.2, 0.3)
            else:
                color = (0.5, 0.5, 0.5, 0.1)

            pos = region_to_site(r)
            d.circle(pos, radius=0.05, color=color)
            tids = [x for x in r if isinstance(x, int)]
            if tids:
                d.patch_around(
                    region_to_pos(r),
                    radius=0.05,
                    facecolor=color,
                )

            for rc in self.rg.get_children(r):
                posc = region_to_site(rc)
                d.line(
                    pos,
                    posc,
                    color=color,
                    # arrowhead=False,
                )

        return d.fig, d.ax
