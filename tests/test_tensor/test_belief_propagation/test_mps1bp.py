import numpy as np
import pytest

import quimb.tensor as qtn
from quimb.experimental.belief_propagation.mps1bp import MPS1BP
from quimb.tensor.belief_propagation import L1BP


class TestMPS1BP:
    @pytest.mark.parametrize("update", ["sequential", "parallel"])
    @pytest.mark.parametrize(
        "opts",
        [
            {},
            {"fit_messages": False},
            {"method": "dm"},
            {"method": "fit"},
        ],
    )
    def test_exact_on_chain_of_rows(self, opts, update):
        tn = qtn.TN2D_rand(4, 5, 2, seed=42, dist="uniform")
        bp = MPS1BP(
            tn,
            max_bond=8,
            layer_tags=[tn.y_tag(j) for j in range(tn.Ly)],
            site_tags=[tn.x_tag(i) for i in range(tn.Lx)],
            update=update,
            **opts,
        )
        bp.run()
        assert bp.converged
        assert bp.contract() == pytest.approx(tn.contract(), rel=1e-6)

    def test_matches_l1bp_on_loops(self):
        # a ring of sites, with enough bond dimension to be exact otherwise
        tn = qtn.TN3D_rand(2, 2, 3, 2, seed=42, dist="uniform")
        site_tags = []
        for i in range(2):
            for j in range(2):
                site_tags.append(f"S{i},{j}")
                for k in range(3):
                    tn[i, j, k].add_tag(site_tags[-1])
        bp = MPS1BP(
            tn,
            max_bond=8,
            layer_tags=[tn.z_tag(k) for k in range(tn.Lz)],
            site_tags=site_tags,
        )
        bp.run()
        assert bp.converged
        bp_lazy = L1BP(tn, site_tags=site_tags)
        bp_lazy.run()
        assert bp.contract() == pytest.approx(bp_lazy.contract(), rel=1e-5)

    @pytest.mark.parametrize("update", ["sequential", "parallel"])
    def test_nan_messages_never_converge(self, update):
        tn = qtn.TN2D_rand(4, 3, 2, seed=42, dist="uniform")
        bp = MPS1BP(
            tn,
            max_bond=4,
            layer_tags=[tn.y_tag(j) for j in range(tn.Ly)],
            site_tags=[tn.x_tag(i) for i in range(tn.Lx)],
            update=update,
            # don't use the nan message as a guess, which would raise
            fit_messages=False,
        )
        compute_message = bp.compute_message

        def compute_message_nan(a, b):
            # only the end of the chain receives this message
            m = compute_message(a, b)
            return m * np.nan if (a, b) == ("X2", "X3") else m

        bp.compute_message = compute_message_nan
        with pytest.warns(UserWarning, match="did not converge"):
            bp.run(max_iterations=10)
        assert bp.n == 10
        assert np.isnan(bp.mdiff)

    def test_zero_tol_turns_off_checks(self):
        tn = qtn.TN2D_rand(3, 3, 2, seed=42, dist="uniform")
        bp = MPS1BP(
            tn,
            max_bond=4,
            layer_tags=[tn.y_tag(j) for j in range(tn.Ly)],
            site_tags=[tn.x_tag(i) for i in range(tn.Lx)],
        )
        bp.run(max_iterations=5, tol=0.0)
        assert bp.n == 5
        assert not bp.converged
        assert bp.contract() == pytest.approx(tn.contract(), rel=1e-6)
