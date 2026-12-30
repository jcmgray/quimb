import itertools

import autoray as ar
import numpy as np
import pytest

import quimb.tensor as qtn
import quimb.tensor.belief_propagation as qbp
from quimb.tensor.belief_propagation.bp_common import (
    create_lazy_community_edge_map,
    normalize_message_pair,
    update_max_mdiff,
)

from .. import found_jax


class TestLazyCommunityEdgeMap:
    @pytest.mark.parametrize("include_reverse", [False, True])
    def test_touch_map_chain(self, include_reverse):
        tn = qtn.TN_from_edges_rand(qtn.edges_1d_chain(3), 2, seed=42)
        *_, touch_map = create_lazy_community_edge_map(
            tn, include_reverse=include_reverse
        )
        expected = {("I1", "I2")}
        if include_reverse:
            expected.add(("I1", "I0"))
        assert set(touch_map["I0", "I1"]) == expected
        # the end site has no other neighbors
        expected = {("I0", "I1")} if include_reverse else set()
        assert set(touch_map["I1", "I0"]) == expected

    @pytest.mark.parametrize("include_reverse", [False, True])
    def test_touch_map_loop(self, include_reverse):
        edges = qtn.edges_1d_chain(4, cyclic=True)
        tn = qtn.TN_from_edges_rand(edges, 2, seed=42)
        *_, touch_map = create_lazy_community_edge_map(
            tn, include_reverse=include_reverse
        )
        assert len(touch_map) == 8
        for (i, j), touched in touch_map.items():
            assert all(a == j for a, _ in touched)
            assert ((j, i) in touched) == include_reverse
            assert len(touched) == (2 if include_reverse else 1)

    @pytest.mark.parametrize("include_reverse", [False, True])
    def test_parallel_bonds(self, include_reverse):
        # two columns as sites, joined by one bond per row
        tn = qtn.TN2D_rand(3, 2, 2, seed=42)
        edges, neighbors, _, touch_map = create_lazy_community_edge_map(
            tn, site_tags=["Y0", "Y1"], include_reverse=include_reverse
        )
        assert len(edges["Y0", "Y1"]) == 3
        assert neighbors == {"Y0": ["Y1"], "Y1": ["Y0"]}
        expected = (("Y1", "Y0"),) if include_reverse else ()
        assert touch_map["Y0", "Y1"] == expected


class TestSweepOrder:
    @pytest.mark.parametrize("cls", ["D1BP", "D2BP", "L1BP", "L2BP"])
    def test_tree_converges_in_two_sweeps(self, cls):
        # first site is in the middle of a chain with shuffled tensor order
        edges = [
            *((i, i + 1) for i in range(5)),
            (0, 6),
            *((i, i + 1) for i in range(6, 10)),
        ]
        phys_dim = 2 if cls in ("D2BP", "L2BP") else None
        tn = qtn.TN_from_edges_rand(
            edges, 3, phys_dim=phys_dim, dist="normal", loc=1.0, seed=42
        )
        order = [3, 8, 0, 5, 10, 1, 7, 4, 9, 2, 6]
        tn = qtn.TensorNetwork([tn[i] for i in order]).view_like_(tn)
        bp = getattr(qbp, cls)(tn)
        assert bp.sweeper.alternate
        info = {}
        bp.run(max_iterations=100, tol=1e-10, info=info)
        assert info["converged"]
        # two sweeps give exact messages with no pending updates
        assert info["iterations"] == 2

    @pytest.mark.parametrize("cls", ["D1BP", "D2BP", "L1BP", "L2BP"])
    def test_loops_use_fixed_order(self, cls):
        edges = qtn.edges_1d_chain(6, cyclic=True)
        phys_dim = 2 if cls in ("D2BP", "L2BP") else None
        tn = qtn.TN_from_edges_rand(
            edges, 2, phys_dim=phys_dim, dist="normal", loc=1.0, seed=42
        )
        bp = getattr(qbp, cls)(tn)
        assert not bp.sweeper.alternate
        with pytest.raises(ValueError):
            getattr(qbp, cls)(tn, sweep_order="bfs")

    def test_local_restart_crosses_tree_in_one_sweep(self):
        edges = qtn.edges_1d_chain(12)
        psi = qtn.TN_from_edges_rand(
            edges, 3, phys_dim=2, dist="normal", loc=1.0, seed=42
        )
        bp = qbp.D2BP(psi)
        bp.run(max_iterations=100, tol=1e-12)
        # project a middle site, then restart from its messages
        psi.isel_({psi.site_ind(6): 0})
        bp_local = qbp.D2BP(psi, messages=dict(bp.messages))
        bp_local.update_touched_from_tids(*psi._get_tids_from_tags("I6"))
        info = {}
        bp_local.run(max_iterations=100, tol=1e-10, info=info)
        assert info["converged"]
        assert info["iterations"] == 1
        bp_full = qbp.D2BP(psi)
        bp_full.run(max_iterations=100, tol=1e-12)
        assert bp_local.contract() == pytest.approx(bp_full.contract())


class TestNormalizeMessagePairs:
    @pytest.mark.parametrize("phase", [1.0, -1.0, 1j, np.exp(2.5j)])
    @pytest.mark.parametrize("as_tensor", [False, True])
    def test_pair_overlap_includes_phase(self, phase, as_tensor):
        mi = phase * np.array([1.0, 2.0, 3.0])
        mj = np.array([0.5, 0.1, 0.7])
        if as_tensor:
            mi, mj = qtn.Tensor(mi, ["a"]), qtn.Tensor(mj, ["a"])
        ni, nj = normalize_message_pair(mi, mj)
        assert ni @ nj == pytest.approx(1.0)
        if as_tensor:
            ni, nj = ni.data, nj.data
        assert np.linalg.norm(ni) == pytest.approx(np.linalg.norm(nj))

    def test_complex_message_with_zero_self_overlap(self):
        # here mi @ mi = 0 without a conjugate
        mi, mj = np.array([1.0, 1.0j]), np.array([1.0, 2.0])
        ni, nj = normalize_message_pair(mi, mj)
        assert ni @ nj == pytest.approx(1.0)
        assert np.linalg.norm(ni) == pytest.approx(np.linalg.norm(nj))

    @pytest.mark.parametrize("cls", ["D1BP", "D2BP", "L1BP", "L2BP"])
    @pytest.mark.parametrize("dtype", ["float64", "complex128"])
    def test_all_bonds(self, cls, dtype):
        phys_dim = 2 if cls in ("D2BP", "L2BP") else None
        tn = qtn.TN_from_edges_rand(
            qtn.edges_2d_square(3, 3),
            2,
            phys_dim=phys_dim,
            seed=6,
            dist="uniform",
            loc=-0.2,
            dtype=dtype,
        )
        bp = getattr(qbp, cls)(tn)
        bp.run(tol=1e-10, max_iterations=1000)
        assert bp.converged
        z = bp.contract()
        bp.normalize_message_pairs()
        # rescaling messages does not change the BP value
        assert bp.contract() == pytest.approx(z)
        if cls in ("L1BP", "L2BP"):
            pairs = [(key, key[::-1]) for key in bp.edges]
        else:
            pairs = [
                [(ix, tid) for tid in tids]
                for ix, tids in tn.ind_map.items()
                if len(tids) == 2
            ]
        assert len(pairs) == 12
        for ki, kj in pairs:
            mi, mj = bp.messages[ki], bp.messages[kj]
            if cls == "D2BP":
                mi, mj = mi.reshape(-1), mj.reshape(-1)
            assert mi @ mj == pytest.approx(1.0)


class TestDamping:
    @pytest.mark.parametrize("update", ["sequential", "parallel"])
    @pytest.mark.parametrize("cls", ["D1BP", "D2BP", "L1BP", "L2BP"])
    def test_tree_reaches_fixed_point(self, cls, update):
        tn = qtn.TN_from_edges_rand(
            qtn.edges_1d_chain(6), 2, seed=42, dist="uniform"
        )
        bp = getattr(qbp, cls)(tn, damping=0.3, update=update)
        bp.run(max_iterations=200, tol=1e-8)
        assert bp.converged
        # nothing is pending, so this rechecks every message
        assert bp.iterate(tol=1e-8)["max_mdiff"] < 1e-7

    @pytest.mark.parametrize("update", ["sequential", "parallel"])
    @pytest.mark.parametrize("cls", ["D1BP", "D2BP"])
    def test_restart_reaches_fixed_point(self, cls, update):
        tn = qtn.TN_from_edges_rand(
            qtn.edges_1d_chain(6), 2, seed=42, dist="uniform"
        )
        bp = getattr(qbp, cls)(tn)
        bp.run(tol=1e-12)
        # only messages moving away from the changed tensor are out of date
        t = tn.tensor_map[0]
        t.modify(data=t.data**3)
        bp = getattr(qbp, cls)(
            tn, messages=dict(bp.messages), damping=0.3, update=update
        )
        bp.run(max_iterations=200, tol=1e-8)
        assert bp.converged
        assert bp.iterate(tol=1e-8)["max_mdiff"] < 1e-7

    @pytest.mark.parametrize("cls", ["D1BP", "D2BP", "L1BP", "L2BP"])
    def test_zero_tol_updates_every_message(self, cls):
        tn = qtn.TN_from_edges_rand(
            qtn.edges_1d_chain(6), 2, seed=42, dist="uniform"
        )
        bp = getattr(qbp, cls)(tn, damping=0.3, update="parallel")
        bp.run(max_iterations=60, tol=0.0)
        bp.sweeper.touched.clear()
        assert bp.iterate(tol=1e-8)["max_mdiff"] < 1e-8


class TestNanDistance:
    def test_update_max_mdiff(self):
        nan = float("nan")
        assert update_max_mdiff(0.1, 0.2) == 0.2
        assert update_max_mdiff(0.2, 0.1) == 0.2
        for a, b in [(nan, 0.1), (0.1, nan), (nan, nan)]:
            assert np.isnan(update_max_mdiff(a, b))

    # the position in the chain matters, as messages flow outwards from it
    @pytest.mark.parametrize("tree,tid", [(False, 0), (True, 0), (True, 3)])
    @pytest.mark.parametrize(
        "cls,update",
        [
            *itertools.product(
                ["D1BP", "D2BP", "L1BP", "L2BP", "HD1BP"],
                ["sequential", "parallel"],
            ),
            ("HV1BP", "parallel"),
        ],
    )
    def test_nan_messages_never_converge(self, cls, update, tree, tid):
        if tree:
            tn = qtn.TN_from_edges_rand(qtn.edges_1d_chain(4), 2, seed=42)
        else:
            tn = qtn.TN2D_rand(3, 3, 2, seed=42, dist="uniform")
        t = tn.tensor_map[tid]
        t.modify(data=t.data * np.nan)
        bp = getattr(qbp, cls)(tn, update=update)
        with pytest.warns(UserWarning, match="did not converge"):
            bp.run(max_iterations=20)
        assert not bp.converged
        assert bp.n == 20
        assert np.isnan(bp.mdiff)

    @pytest.mark.parametrize("update", ["sequential", "parallel"])
    @pytest.mark.parametrize("damping", [0.0, 0.1])
    @pytest.mark.parametrize("cls", ["D1BP", "D2BP", "L1BP", "L2BP", "HD1BP"])
    def test_lazy_trace(self, cls, damping, update):
        tn = qtn.TN2D_rand(3, 3, 2, seed=42, dist="uniform")
        opts = {"damping": damping, "update": update}

        def run(tn):
            bp = getattr(qbp, cls)(tn, **opts)
            # zero tolerance skips distances, which can't be made concrete
            bp.run(max_iterations=4, tol=0.0)
            assert not bp.converged
            assert bp.n == 4
            return bp.contract(check_zero=False)

        lazy_tn = tn.copy()
        lazy_tn.apply_to_arrays(ar.lazy.array)
        z = run(lazy_tn)
        assert isinstance(z, ar.lazy.LazyArray)
        assert z.compute() == pytest.approx(run(tn))

    @pytest.mark.parametrize("cls", ["D1BP", "D2BP", "L1BP", "L2BP"])
    def test_nan_distance_does_not_stop_early(self, cls):
        tn = qtn.TN2D_rand(3, 3, 2, seed=42, dist="uniform")
        bp = getattr(qbp, cls)(tn, distance=lambda x, y: float("nan"))
        with pytest.warns(UserWarning, match="did not converge"):
            bp.run(max_iterations=4)
        assert bp.n == 4

    @pytest.mark.parametrize("update", ["sequential", "parallel"])
    @pytest.mark.parametrize("cls", ["D1BP", "D2BP", "L1BP", "L2BP"])
    def test_partial_nan_distance(self, cls, update):
        # only the bond of size 3 has an unknown distance
        tn = qtn.MPS_rand_state(3, 3, phys_dim=1, seed=42)
        for i in range(3):
            tn[i].squeeze_()
        tn.isel_({tn.bond(1, 2): slice(0, 2)})

        def distance(x, y):
            return float("nan") if 3 in x.shape else 0.0

        bp = getattr(qbp, cls)(tn, update=update, distance=distance)
        with pytest.warns(UserWarning, match="did not converge"):
            bp.run(max_iterations=5)
        assert bp.n == 5

    @pytest.mark.parametrize(
        "cls", ["D1BP", "D2BP", "L1BP", "L2BP", "HD1BP", "HV1BP"]
    )
    def test_zero_tol_turns_off_checks(self, cls):
        # trees reach a fixed point, with no updates pending, in two sweeps
        tn = qtn.TN_from_edges_rand(qtn.edges_1d_chain(4), 2, seed=42)
        bp = getattr(qbp, cls)(tn)
        bp.run(max_iterations=20, tol=0.0)
        assert bp.n == 20
        assert not bp.converged

    @pytest.mark.skipif(not found_jax, reason="jax not installed")
    @pytest.mark.parametrize("dtype", ["float32", "complex64"])
    @pytest.mark.parametrize("cls", ["D1BP", "D2BP", "L1BP", "L2BP", "HD1BP"])
    def test_jax_jit(self, cls, dtype):
        import jax

        tn = qtn.TN2D_rand(3, 3, 2, seed=42, dist="uniform", dtype=dtype)
        params, skeleton = qtn.pack(tn)

        def run(params):
            # the default normalization of complex messages is not traceable
            bp = getattr(qbp, cls)(
                qtn.unpack(params, skeleton), normalize="L2"
            )
            bp.run(max_iterations=4, tol=0.0)
            return bp.contract(check_zero=False)

        assert complex(jax.jit(run)(params)) == pytest.approx(
            complex(run(params)), rel=1e-4
        )
