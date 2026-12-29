import numpy as np
import pytest

import quimb.tensor as qtn
from quimb.experimental.belief_propagation.hd1gbp import HD1GBP
from quimb.tensor.belief_propagation import HD1BP


def make_network(*indices):
    return qtn.TensorNetwork(
        qtn.Tensor(np.ones((2,) * len(inds)), inds=tuple(inds))
        for inds in indices
    )


def test_shared_index():
    tn = make_network("xab", "xbc", "xac")
    bp = HD1GBP(tn, [{0}, {1}, {2}])
    bp.run()
    assert bp.contract() == pytest.approx(tn.contract(output_inds=()))


@pytest.mark.parametrize("autoprune", [False, True])
def test_zero_count_separator(autoprune):
    tn = make_network("xab", "xbc", "xac", "x")
    tn.tensor_map[3].data[0] = 2.0
    bp = HD1GBP(tn, [{0}, {1}, {2}, {3}], autoprune=autoprune)
    bp.run(tol=1e-10, tol_rolling_diff=0)
    assert bp.converged
    # the contraction alone is correct even if the unary factor is isolated
    for r in bp.rg.get_maximal_regions():
        m = qtn.tensor_contract(*bp.get_belief_tensors(r), output_inds=("x",))
        assert m.data / m.data.sum() == pytest.approx([2 / 3, 1 / 3])


def test_explicit_bethe_graph():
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


def test_uncovered_tensor():
    tn = make_network("x", "xy", "y")
    with pytest.raises(ValueError, match="tids.*2"):
        HD1GBP(tn, [{0}, {1}])


def test_invalid_explicit_regions():
    tn = make_network("x", "x")
    with pytest.raises(ValueError, match="indices of tid 0"):
        HD1GBP(tn, [{0}, {1, "x"}], autocomplete=False)
    with pytest.raises(ValueError, match="total count"):
        HD1GBP(tn, [{0, "x"}, {1, "x"}], autocomplete=False)
