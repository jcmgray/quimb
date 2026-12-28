import pytest

import quimb as qu
import quimb.tensor as qtn
import quimb.tensor.belief_propagation as qbp


@pytest.mark.parametrize("damping", [0.0, 0.1])
def test_contract_hyper(damping):
    htn = qtn.HTN_random_ksat(3, 50, alpha=2.0, seed=42, mode="dense")
    info = {}
    num_solutions = qbp.contract_hd1bp(
        htn, damping=damping, info=info, progbar=True
    )
    assert info["converged"]
    assert num_solutions == pytest.approx(309273226, rel=0.1)


@pytest.mark.parametrize("normalize", ["L1", "L2", "Linf"])
def test_contract_tree_exact(normalize):
    tn = qtn.TN_rand_tree(20, 3)
    Z = tn.contract()
    info = {}
    Z_bp = qbp.contract_hd1bp(
        tn,
        info=info,
        normalize=normalize,
        progbar=True,
    )
    assert info["converged"]
    assert Z == pytest.approx(Z_bp, rel=1e-10)


@pytest.mark.parametrize("dtype", ["float32", "complex64"])
def test_contract_with_exponent(dtype):
    tn = qtn.TN_rand_tree(10, 3, max_degree=4, seed=42, dtype=dtype)
    Zex = tn.contract()
    tn.equalize_norms_(1.7)
    assert tn.exponent
    bp = qbp.HD1BP(tn)
    bp.run()
    assert bp.contract() == pytest.approx(Zex, rel=1e-5)


def test_gloop_expand_default_gloops_use_the_automatic_size():
    # the default `gloops=None` means generate them, not an empty supply
    tn = qtn.TN2D_from_fill_fn(
        lambda s: qu.randn(s, dist="uniform", loc=0.5), 3, 3, 2
    )
    bp = qbp.HD1BP(tn)
    bp.run(tol=1e-12)
    z_auto = bp.contract_gloop_expand()
    # every site is in a plaquette, so covering agrees with the smallest size
    assert z_auto == pytest.approx(bp.contract_gloop_expand(gloops="min"))
    assert z_auto == pytest.approx(bp.contract_gloop_expand(gloops=4))


class TestGloopExpand:
    @pytest.mark.parametrize("loc", [0.5, -0.2])
    @pytest.mark.parametrize("dtype", ["float64", "complex128"])
    def test_matches_d1bp(self, loc, dtype):
        # with loc=-0.2 some message overlaps are negative or complex
        tn = qtn.TN2D_rand(
            3, 3, D=2, seed=6, dist="uniform", loc=loc, dtype=dtype
        )
        zs = []
        for cls in (qbp.HD1BP, qbp.D1BP):
            bp = cls(tn)
            bp.run(tol=1e-12, max_iterations=1000)
            assert bp.converged
            zs.append(bp.contract_gloop_expand(4))
        assert zs[0] == pytest.approx(zs[1], rel=1e-6)
        assert zs[0] == pytest.approx(tn.contract(), rel=1e-2)

    def test_no_gloops_matches_bp_hyper(self):
        htn = qtn.HTN_random_ksat(3, 20, alpha=2.0, seed=42, mode="dense")
        bp = qbp.HD1BP(htn)
        bp.run(tol=1e-12)
        assert bp.converged
        z = bp.contract()
        assert bp.contract_gloop_expand(gloops=()) == pytest.approx(z)

    def test_normalize_negative_overlap(self):
        a = qtn.Tensor([1.0, -2.0], ["x"])
        b = qtn.Tensor([1.0, 1.0], ["x"])
        tn = a | b
        bp = qbp.HD1BP(tn)
        bp.run()
        z = bp.contract()
        assert z == pytest.approx(-1.0)
        bp.normalize_messages()
        ma, mb = (bp.messages[tid, "x"] for tid in tn.ind_map["x"])
        assert ma @ mb == pytest.approx(1.0)
        assert bp.contract() == pytest.approx(z)


@pytest.mark.parametrize("damping", [0.0, 0.1])
@pytest.mark.parametrize("diis", [False, True])
def test_contract_normal(damping, diis):
    tn = qtn.TN2D_from_fill_fn(lambda s: qu.randn(s, dist="uniform"), 6, 6, 2)
    Z = tn.contract()
    info = {}
    Z_bp = qbp.contract_hd1bp(
        tn, damping=damping, diis=diis, info=info, progbar=True
    )
    assert info["converged"]
    assert Z == pytest.approx(Z_bp, rel=1e-1)


@pytest.mark.parametrize("damping", [0.0, 0.1])
def test_sample(damping):
    nvars = 20
    htn = qtn.HTN_random_ksat(3, nvars, alpha=2.0, seed=42, mode="dense")
    config, tn_config, omega = qbp.sample_hd1bp(
        htn, damping=damping, seed=42, progbar=True
    )
    assert len(config) == nvars
    assert tn_config.num_indices == 0
    assert tn_config.contract() == pytest.approx(1.0)
    assert 0.0 < omega < 1.0


def test_get_gauged_tn():
    tn = qtn.TN2D_from_fill_fn(lambda s: qu.randn(s, dist="uniform"), 6, 6, 2)
    Z = tn.contract()
    bp = qbp.HD1BP(tn)
    bp.run()
    Zbp = bp.contract()
    assert Z == pytest.approx(Zbp, rel=1e-1)
    tn_gauged = bp.get_gauged_tn()
    Zg = qu.prod(array.item(0) for array in tn_gauged.arrays)
    assert Z == pytest.approx(Zg, rel=1e-1)
