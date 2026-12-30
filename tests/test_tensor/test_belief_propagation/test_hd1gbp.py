import autoray as ar
import numpy as np
import pytest

import quimb.tensor as qtn
from quimb.experimental.belief_propagation.hd1gbp import (
    HD1GBP,
    _message_inverse,
)
from quimb.tensor.belief_propagation import HD1BP
from quimb.tensor.tn2d.core import gen_2d_plaquettes

from .. import jax_case, pytorch_case, requires_symmray


def make_network(*indices):
    return qtn.TensorNetwork(
        qtn.Tensor(np.ones((2,) * len(inds)), inds=tuple(inds))
        for inds in indices
    )


def pinned_grid(model):
    """Build a 4x4 constraint network with overlapping square regions."""
    if model == "hardcore":
        edge = np.array([[1.0, 1.0], [1.0, 0.0]])
        pins = {"11": 1, "33": 1}
    else:
        edge = 1.0 - np.eye(3)
        pins = {"00": 0, "11": 0, "22": 1, "12": 2}

    ts = [
        qtn.Tensor(edge, inds=(f"{i}{j}", f"{k}{l}"))
        for (i, j), (k, l) in qtn.gen_2d_bonds(4, 4)
    ]
    squares = [
        {f"{i}{j}" for i, j in square}
        for square in gen_2d_plaquettes(4, 4, "full")
    ]
    rng = np.random.default_rng(0)
    for ix, value in pins.items():
        pin = np.eye(len(edge))[value]
        if model == "cancelling":
            # hide the zero entries until two signed factors contract
            hidden = "h" + ix
            a = rng.normal(size=edge.shape)
            ts.append(qtn.Tensor(a, inds=(ix, hidden)))
            ts.append(qtn.Tensor(np.linalg.solve(a, pin), inds=(hidden,)))
            next(s for s in squares if ix in s).add(hidden)
        else:
            ts.append(qtn.Tensor(pin, inds=(ix,)))

    tn = qtn.TensorNetwork(ts)
    regions = [
        {tid for tid, t in tn.tensor_map.items() if set(t.inds) <= square}
        for square in squares
    ]
    return tn, regions


class TestHD1GBP:
    def test_shared_index(self):
        tn = make_network("xab", "xbc", "xac")
        bp = HD1GBP(tn, [{0}, {1}, {2}])
        bp.run()
        assert bp.contract() == pytest.approx(tn.contract(output_inds=()))

    def test_message_indices_at_initialization(self):
        tn = make_network("xabc", "xabd", "xacd", "xbcd")
        shapes = []

        def fill(shape):
            shapes.append(shape)
            return np.ones(shape)

        bp = HD1GBP(tn, [{0}, {1}, {2}, {3}], messages=fill)
        # reaching the four messages into x takes two hops from the factors
        assert sorted(shapes) == [(2,)] * 4 + [(2, 2)] * 12 + [(2, 2, 2)] * 12
        for _ in range(3):
            for (_, child), m in bp.messages.items():
                assert m.inds == tuple(sorted(child))
            bp.iterate()
        assert len(shapes) == 28

    @pytest.mark.parametrize("dtype", ["float64", "complex128"])
    def test_minimal_message_indices(self, dtype):
        tn = make_network("x", "xy", "y").astype(dtype)
        tn.tensor_map[0].data[0] = -0.25 if dtype == "float64" else 0.25j
        bp = HD1GBP(tn, [{0, 1}, {1, 2}])
        # the shared tensor has both indices, but each side only supplies one
        assert len(bp.messages) == 2
        for (parent, _), m in bp.messages.items():
            assert m.inds == (("x",) if 0 in parent else ("y",))
        bp.run(tol=1e-10, tol_rolling_diff=0)
        assert bp.converged
        assert bp.contract() == pytest.approx(tn.contract(output_inds=()))

    @pytest.mark.parametrize("backend", ["numpy", jax_case, pytorch_case])
    def test_initial_contraction(self, backend):
        tn = make_network("x", "x")
        tn.apply_to_arrays(
            lambda x: ar.do("array", x.astype("float32"), like=backend)
        )
        bp = HD1GBP(tn, [{0}, {1}], contract_every=1)
        for m in bp.messages.values():
            assert m.backend == tn.backend
            assert m.dtype_name == tn.dtype_name
        bp.run()
        assert float(bp.zvals[0]) == pytest.approx(2.0)

    def test_distance(self):
        tn = make_network("x", "x")

        def distance(old, new):
            assert old.shape == new.shape == (2,)
            return 0.125

        bp = HD1GBP(tn, [{0}, {1}], distance=distance)
        assert bp.iterate()["max_mdiff"] == 0.125

    @pytest.mark.parametrize("single_region", [False, True])
    def test_diis(self, single_region):
        tn = make_network("xab", "xbc", "xac")
        tn.tensor_map[0].data[0] = 2.0
        regions = [{0, 1, 2}] if single_region else [{0}, {1}, {2}]
        bp = HD1GBP(tn, regions, diis=True)
        bp.run(tol=1e-10, tol_rolling_diff=0)
        assert bp.converged
        assert bp.contract() == pytest.approx(tn.contract(output_inds=()))

    def test_partial_initial_messages(self):
        tn = make_network("xy", "xy")
        pair = frozenset({0, "x", "y"}), frozenset({"x", "y"})
        m = qtn.Tensor(np.arange(1.0, 5.0).reshape(2, 2), inds=("y", "x"))
        messages = {pair: m}
        bp = HD1GBP(tn, [{0}, {1}], messages=messages)
        assert bp.messages is messages
        assert len(messages) == 2
        assert messages[pair].inds == ("x", "y")
        assert messages[pair].data == pytest.approx(m.data.T)
        assert bp.contract() == pytest.approx(4.0)

    def test_invalid_initial_shape(self):
        tn = make_network("x", "x")
        with pytest.raises(ValueError, match="Expected shape"):
            HD1GBP(tn, [{0}, {1}], messages=lambda shape: np.ones(3))

    def test_undamped_denominator(self):
        tn = make_network("xab", "xbc", "xac")
        parent = frozenset({0, "x", "a", "b"})
        xa = frozenset({"x", "a"})
        xb = frozenset({"x", "b"})
        # supply the larger messages first, in reverse sweep order
        messages = {
            (parent, xa): qtn.Tensor(np.full((2, 2), 0.5), inds=("a", "x")),
            (parent, xb): qtn.Tensor(
                np.array([[2.0, 1.0]] * 2), inds=("b", "x")
            ),
        }
        bp = HD1GBP(tn, [{0}, {1}, {2}], messages=messages, damping=0.5)
        bp.iterate()
        # xb -> x has ratio 2:1, so dividing by it gives 1:2 before damping
        raw = np.array([[1.0, 2.0]] * 2) / np.sqrt(10)
        assert messages[parent, xa].data == pytest.approx((0.5 + raw) / 2)

    @pytest.mark.parametrize("autoprune", [False, True])
    def test_zero_count_separator(self, autoprune):
        tn = make_network("xab", "xbc", "xac", "x")
        tn.tensor_map[3].data[0] = 2.0
        bp = HD1GBP(tn, [{0}, {1}, {2}, {3}], autoprune=autoprune)
        bp.run(tol=1e-10, tol_rolling_diff=0)
        assert bp.converged
        # the contraction alone is correct even if the unary factor is isolated
        for r in bp.rg.get_maximal_regions():
            m = qtn.tensor_contract(
                *bp.get_belief_tensors(r), output_inds=("x",)
            )
            assert m.data / m.data.sum() == pytest.approx([2 / 3, 1 / 3])

    def test_explicit_bethe_graph(self):
        tn = make_network("xy", "xy")
        rng = np.random.default_rng(5)
        tn.apply_to_arrays(lambda a: rng.uniform(0.25, 1.5, a.shape))
        regions = [{0, "x", "y"}, {1, "x", "y"}, {"x"}, {"y"}]
        gbp = HD1GBP(tn, regions, autocomplete=False)
        bp = HD1BP(tn)
        for solver in (bp, gbp):
            solver.run(tol=1e-10, tol_rolling_diff=0)
            assert solver.converged
        assert gbp.contract() == pytest.approx(bp.contract(), rel=1e-9)

    def test_uncovered_tensor(self):
        tn = make_network("x", "xy", "y")
        with pytest.raises(ValueError, match="tids.*2"):
            HD1GBP(tn, [{0}, {1}])

    def test_invalid_explicit_regions(self):
        tn = make_network("x", "x")
        with pytest.raises(ValueError, match="indices of tid 0"):
            HD1GBP(tn, [{0}, {1, "x"}], autocomplete=False)
        with pytest.raises(ValueError, match="total count"):
            HD1GBP(tn, [{0, "x"}, {1, "x"}], autocomplete=False)

    @pytest.mark.parametrize("model", ["colouring", "hardcore", "cancelling"])
    @pytest.mark.parametrize("dtype", ["float32", "float64"])
    def test_pinned_grid(self, model, dtype):
        tn, regions = pinned_grid(model)
        exact = tn.contract(output_inds=(), optimize="greedy")
        bp = HD1GBP(tn.astype(dtype), regions, optimize="greedy")
        with np.errstate(divide="raise", invalid="raise", over="raise"):
            bp.run(max_iterations=200, tol=5e-6, tol_rolling_diff=0)
            assert bp.converged
            tol = 2e-5 if dtype == "float32" else 1e-10
            assert bp.contract() == pytest.approx(exact, rel=tol)

    @pytest.mark.parametrize("dtype", ["float32", "float64"])
    def test_cancelling_noise(self, dtype):
        tn, regions = pinned_grid("cancelling")
        tn = tn.astype(dtype)
        exact = tn.contract(output_inds=(), optimize="greedy")
        rng = np.random.default_rng(42)
        eps = np.finfo(dtype).eps
        tol = 2e-5 if dtype == "float32" else 1e-10
        for _ in range(10):
            # mimic the rounding differences between platforms
            noisy = tn.copy()
            for t in noisy:
                if t.ndim == 1:
                    kick = eps * rng.integers(-1, 2, size=t.shape)
                    t.modify(data=(t.data * (1 + kick)).astype(dtype))
            bp = HD1GBP(noisy, regions, optimize="greedy")
            bp.run(max_iterations=200, tol=5e-6, tol_rolling_diff=0)
            assert bp.converged
            assert bp.contract() == pytest.approx(exact, rel=tol)

    @pytest.mark.parametrize("backend", ["numpy", jax_case, pytorch_case])
    def test_zero_denominator(self, backend):
        tn = make_network("xab", "xbc", "xac")
        tn.tensor_map[0].data[0] = 0.0
        tn.apply_to_arrays(
            lambda a: ar.do("array", a.astype("float32"), like=backend)
        )
        bp = HD1GBP(tn, [{0}, {1}, {2}], damping=0.0)
        bp.run(max_iterations=30, tol_rolling_diff=0)
        assert bp.converged
        assert float(bp.contract()) == pytest.approx(8.0, rel=1e-5)

    @pytest.mark.parametrize(
        "dtype", ["float32", "float64", "complex64", "complex128"]
    )
    def test_cutoff(self, dtype):
        tiny = np.finfo(dtype).eps ** 0.5
        z = 2j if np.issubdtype(dtype, np.complexfloating) else 2.0
        x = np.array([0, tiny, -2 * tiny, z], dtype=dtype)
        with np.errstate(divide="raise", invalid="raise"):
            inv = _message_inverse(x)
            assert inv.dtype == x.dtype
            assert inv == pytest.approx([0, 0, -0.5 / tiny, 1 / z])
            assert _message_inverse(x, 0)[1] == pytest.approx(1 / tiny)

    @requires_symmray
    def test_blocksparse_inverse(self):
        import symmray as sr

        x = sr.Z2Array.from_dense(
            np.diag([0.0, 1e-7, -2.0]).astype("float32"),
            index_maps=[[0, 0, 1]] * 2,
            duals=[False, True],
        )
        y = _message_inverse(x)
        assert y.indices == x.indices
        assert y.to_dense() == pytest.approx(np.diag([0, 0, -0.5]))
        assert x.to_dense()[2, 2] == -2.0

    def test_nan_messages_never_converge(self):
        tn = make_network("xab", "xbc", "xac")
        tn.tensor_map[0].data[0] = np.nan
        bp = HD1GBP(tn, [{0}, {1}, {2}])
        with pytest.warns(UserWarning, match="did not converge"):
            bp.run(max_iterations=20)
        assert bp.n == 20
        assert np.isnan(bp.mdiff)

    def test_lazy_trace(self):
        tn = make_network("xab", "xbc", "xac")
        tn.tensor_map[0].data[0] = 2.0
        regions = [{0}, {1}, {2}]

        def run(tn):
            bp = HD1GBP(tn, regions)
            # zero tolerance skips distances, which can't be made concrete
            bp.run(max_iterations=4, tol=0.0)
            assert bp.n == 4
            return bp.contract(check_zero=False)

        lazy_tn = tn.copy()
        lazy_tn.apply_to_arrays(ar.lazy.array)
        z = run(lazy_tn)
        assert isinstance(z, ar.lazy.LazyArray)
        assert z.compute() == pytest.approx(run(tn))

    def test_negative_cutoff(self):
        tn = make_network("x", "x")
        with pytest.raises(ValueError, match="cutoff"):
            HD1GBP(tn, [{0}, {1}], cutoff=-1.0)

    def test_seeded_initializer(self):
        tn = make_network("xab", "xbc", "xac")
        regions = [{0}, {1}, {2}]
        rng = np.random.default_rng(42)
        bp = HD1GBP(tn, regions, messages=rng.random)
        rng = np.random.default_rng(42)
        other = HD1GBP(tn, reversed(regions), messages=rng.random)
        # break ties between parents by tid, even with mixed region labels
        assert [
            next(x for x in p if isinstance(x, int))
            for p, c in bp.messages
            if c == {"a", "x"}
        ] == [0, 2]
        for pair, m in bp.messages.items():
            np.testing.assert_array_equal(m.data, other.messages[pair].data)

    @pytest.mark.parametrize("update", ["parallel", "nonsense"])
    def test_update(self, update):
        tn = make_network("x", "x")
        with pytest.raises(ValueError, match="update"):
            HD1GBP(tn, [{0}, {1}], update=update)

    def test_damping(self):
        def damp(old, new):
            assert isinstance(old, np.ndarray)
            assert isinstance(new, np.ndarray)
            return old

        tn = make_network("x", "x")
        tn.tensor_map[0].data[0] = 2.0
        bp = HD1GBP(tn, [{0}, {1}], damping=damp)
        bp.iterate()
        for m in bp.messages.values():
            assert m.data == pytest.approx(np.full(2, 2**-0.5))

    def test_unknown_message(self):
        tn = make_network("x", "x")
        messages = {("a", "b"): qtn.Tensor(np.ones(2), inds=("x",))}
        with pytest.warns(UserWarning, match="Unknown message"):
            bp = HD1GBP(tn, [{0}, {1}], messages=messages)
        assert ("a", "b") in messages
        assert ("a", "b") not in bp.messages
        assert bp.contract() == pytest.approx(2.0)

    def test_optimizer_override(self):
        # use three tensors so contraction actually needs a path
        tn = make_network("x", "x", "x")
        bp = HD1GBP(tn, [{0, 1, 2}], optimize="invalid")
        assert bp.contract(optimize="greedy") == pytest.approx(2.0)
        assert bp.contract_opts["optimize"] == "invalid"
