import importlib.util

import autoray as ar
import numpy as np
import pytest
from numpy.testing import assert_allclose

import quimb as qu
from quimb.tensor.decomp import (
    _compute_number_svals_to_keep_numba,
    array_split,
    parse_split_opts,
)

from . import (
    jax_case,
    pytorch_case,
    requires_symmray,
    tensorflow_case,
)


def test_parse_split_opts():
    method, opts = parse_split_opts()
    assert method == "svd"
    assert opts["absorb"] == 0
    assert opts["cutoff"] == 1e-10
    assert opts["cutoff_mode"] == 2
    assert opts["max_bond"] == -1

    method, opts = parse_split_opts("svd:rand", max_bond=4)
    assert method == "svd:rand"
    assert opts["cutoff"] == 0.0
    assert opts["cutoff_mode"] == 2

    method, opts = parse_split_opts("svd:rand", max_bond=4, cutoff=1e-6)
    assert method == "svd:rand"
    assert opts["cutoff"] == 1e-6
    assert opts["cutoff_mode"] == 2

    method, opts = parse_split_opts("qr", "auto", max_bond=None, cutoff=0.0)
    assert method == "qr"
    assert opts["absorb"] == 1

    method, opts = parse_split_opts("auto", "right", max_bond=None, cutoff=0.0)
    assert method == "qr"
    assert opts["absorb"] == 1

    method, opts = parse_split_opts("lq", "auto", max_bond=None, cutoff=0.0)
    assert method == "qr"
    assert opts["absorb"] == -1

    method, opts = parse_split_opts("auto", "left", max_bond=None, cutoff=0.0)
    assert method == "qr"
    assert opts["absorb"] == -1

    method, opts = parse_split_opts(
        "lq:cholesky", "auto", max_bond=None, cutoff=0.0
    )
    assert method == "qr:cholesky"
    assert opts["absorb"] == -1


def test_default_cutoff_mode_is_rel():
    x = np.diag([1.0, 1e-7])

    _, s_default, _ = array_split(x, absorb=None)
    _, s_rel, _ = array_split(x, absorb=None, cutoff=1e-10, cutoff_mode="rel")
    _, s_rsum2, _ = array_split(
        x, absorb=None, cutoff=1e-10, cutoff_mode="rsum2"
    )

    assert s_default.shape == s_rel.shape == (2,)
    assert s_rsum2.shape == (1,)


@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize("cutoff_mode", ["abs", "rel"])
@pytest.mark.parametrize("renorm", [True, 1, 2])
def test_non_cumulative_renorm(batch, cutoff_mode, renorm):
    x = np.diag([3.0, 2.0, 1.0])
    if batch:
        x = np.stack([x, 2 * x, np.zeros_like(x)])
    _, s, _ = array_split(
        x,
        absorb=None,
        max_bond=1,
        cutoff=0.1,
        cutoff_mode=cutoff_mode,
        renorm=renorm,
    )
    power = 2 if renorm is True else renorm
    expected = np.sum(
        np.abs(np.diagonal(x, axis1=-2, axis2=-1)) ** power, axis=-1
    )
    assert_allclose(np.sum(s**power, axis=-1), expected)


@pytest.mark.parametrize("cutoff_mode", ["sum1", "rsum1", "sum2", "rsum2"])
@pytest.mark.parametrize("power", [1, 2])
def test_cumulative_renorm_generic(cutoff_mode, power):
    from quimb.tensor.decomp import (
        _CUTOFF_MODE_MAP,
        _trim_and_renorm_svd_result,
    )

    spectrum = np.array([3.0, 2.0, 1.0])
    _, s, _ = _trim_and_renorm_svd_result(
        np.eye(3),
        spectrum.copy(),
        np.eye(3),
        cutoff=0.01,
        cutoff_mode=_CUTOFF_MODE_MAP[cutoff_mode],
        max_bond=2,
        absorb=None,
        renorm=power,
    )
    assert s.shape == (2,)
    assert_allclose(np.sum(s**power), np.sum(spectrum**power))


def test_randomized_mps_default_cutoff_mode():
    import quimb.tensor as qtn
    from quimb.tensor.tn1d.core import set_default_compress_mode

    opts = {}
    set_default_compress_mode(opts)
    assert opts["cutoff_mode"] == "rsum2"
    psi = qtn.MPS_rand_state(5, 6, seed=42)
    psi.compress(max_bond=3, method="svd:rand")
    assert psi.max_bond() <= 3
    with pytest.raises(ValueError, match="Cumulative cutoff modes"):
        psi.compress(
            max_bond=2, method="svd:rand", cutoff=1e-10, cutoff_mode="rsum2"
        )


@pytest.mark.parametrize("right,absorb", [(True, "right"), (False, "left")])
def test_randomized_reduced_cutoff_disables_shortcut(right, absorb):
    x = np.diag([10.0, 1.0, 0.1, 0.01])
    left, _, right_factor = array_split(
        x,
        method="svd:rand",
        max_bond=3,
        oversample=0,
        absorb=absorb,
        right=right,
        seed=42,
        reduced_opts={"cutoff": 0.2, "cutoff_mode": "rel"},
    )
    assert left.shape == (4, 1)
    assert right_factor.shape == (1, 4)


def test_randomized_reduced_auto_cutoff_uses_exact_default(monkeypatch):
    from quimb.tensor import decomp

    original = decomp.array_split
    methods = []

    def record(x, *args, **kwargs):
        methods.append(kwargs.get("method"))
        return original(x, *args, **kwargs)

    monkeypatch.setattr(decomp, "array_split", record)
    decomp.svd_rand_truncated(
        np.eye(5),
        max_bond=2,
        absorb="right",
        oversample=0,
        num_iterations=0,
        seed=42,
        reduced_opts={"cutoff": "auto"},
    )
    assert methods == ["qr", "svd"]


def test_low_level_default_cutoff_mode_is_rel():
    from quimb.tensor.decomp import svd_truncated

    x = np.diag([1.0, 0.1, 0.001])
    _, s_default, _ = svd_truncated(x, cutoff=0.01, absorb=None)
    _, s_rel, _ = svd_truncated(x, cutoff=0.01, cutoff_mode="rel", absorb=None)
    _, s_rsum2, _ = svd_truncated(
        x, cutoff=0.01, cutoff_mode="rsum2", absorb=None
    )

    assert_allclose(s_default, s_rel)
    assert s_default.shape == (2,)
    assert s_rsum2.shape == (1,)


def test_trim_singular_vals():
    s = np.array([3.0, 2.0, 1.0, 0.1])
    assert _compute_number_svals_to_keep_numba(s, 0.5, 1) == 3
    assert _compute_number_svals_to_keep_numba(s, 0.5, 2) == 2
    assert _compute_number_svals_to_keep_numba(s, 2, 3) == 2
    assert _compute_number_svals_to_keep_numba(s, 5.02, 3) == 1


class TestCumulativeCutoff:
    @pytest.mark.parametrize(
        "backend", ["numpy", jax_case, tensorflow_case, pytorch_case]
    )
    @pytest.mark.parametrize("method", ["svd", "eigh"])
    @pytest.mark.parametrize(
        "cutoff_mode, spectrum, cutoff, expected_len",
        [
            ("rsum2", [1.0, 1e-4, 1e-6], 1e-10, 2),
            ("sum2", [10.0, 1e-4, 1e-6], 1e-10, 2),
            ("rsum2", [10.0, 1e-4, 1e-6], 2e-10, 1),
            ("sum2", [10.0, 1e-4, 1e-6], 2e-10, 2),
            ("rsum1", [1.0, 1e-8, 1e-12], 1e-10, 2),
            ("sum1", [10.0, 1e-8, 1e-12], 1e-10, 2),
            ("rsum1", [10.0, 1e-8, 1e-12], 2e-9, 1),
            ("sum1", [10.0, 1e-8, 1e-12], 2e-9, 2),
        ],
    )
    def test_small_cutoff_single_precision(
        self, backend, method, cutoff_mode, spectrum, cutoff, expected_len
    ):
        xp = ar.get_namespace(backend)
        a = xp.asarray(np.diag(np.array(spectrum, dtype=np.float32)))
        _, s, _ = array_split(
            a,
            method=method,
            absorb=None,
            cutoff=cutoff,
            cutoff_mode=cutoff_mode,
        )
        s_np = ar.to_numpy(s)
        assert s_np.shape == (expected_len,)
        assert s_np == pytest.approx(
            np.array(spectrum[:expected_len], dtype=np.float32)
        )

    @pytest.mark.parametrize(
        "backend", ["numpy", jax_case, tensorflow_case, pytorch_case]
    )
    @pytest.mark.parametrize("cutoff_mode", ["rsum2", "sum2"])
    def test_tail_accumulation_single_precision(self, backend, cutoff_mode):
        # each tail weight is 2**-28, well below float32 eps relative to 1.0
        xp = ar.get_namespace(backend)
        spectrum = np.array([1.0] + [2.0**-14] * 16, dtype=np.float32)
        a = xp.asarray(np.diag(spectrum))
        _, s, _ = array_split(
            a,
            method="svd",
            absorb=None,
            cutoff=5.5 * 2.0**-28,
            cutoff_mode=cutoff_mode,
        )
        # 5 tail values sum to 5 * 2**-28 < cutoff; 6th crosses it -> keep 12
        assert ar.to_numpy(s).shape == (12,)

    @pytest.mark.parametrize("dtype", ["float32", "float64"])
    @pytest.mark.parametrize("cutoff_mode", ["rsum2", "sum2", "rsum1", "sum1"])
    @pytest.mark.parametrize("renorm", [0, 1, 2])
    def test_generic_matches_numba(self, dtype, cutoff_mode, renorm):
        from quimb.tensor.decomp import (
            _CUTOFF_MODE_MAP,
            _trim_and_renorm_svd_result,
            _trim_and_renorm_svd_result_numba,
        )

        mode = _CUTOFF_MODE_MAP[cutoff_mode]
        cases = [
            ([1.0, 1e-4, 1e-6], 1e-10, -1, False),
            ([1.0, 1e-8, 1e-12], 1e-10, -1, False),
            ([1.0] + [2.0**-14] * 16, 5.5 * 2.0**-28, -1, False),
            ([3.0, 2.0, 1.0], 1.0, -1, False),
            ([3.0, 2.0, 1.0], 100.0, -1, False),
            ([3.0, 2.0, 1.0], 0.01, 2, False),
            ([3.0, 2.0, 1.0], 0.0, 2, False),
            ([3.0, 2.0, 1.0], -1.0, 2, False),
            ([3.0, 2.0, 0.0], 0.0, -1, False),
            ([0.0, 0.0, 0.0], 1e-10, -1, False),
            ([-3.0, 2.0, -1.0], 0.01, 2, True),
            ([1.0, -1e-4, 1e-6], 1e-10, -1, True),
        ]
        if dtype == "float64":
            cases.append(([1.0, 1e-9, 1e-11], 1e-20, -1, False))

        for spectrum, cutoff, max_bond, use_abs in cases:
            s = np.array(spectrum, dtype=dtype)
            eye = np.eye(s.size, dtype=dtype)
            info = {}
            _, s_gen, _ = _trim_and_renorm_svd_result(
                eye,
                s.copy(),
                eye,
                cutoff=cutoff,
                cutoff_mode=mode,
                max_bond=max_bond,
                absorb=None,
                renorm=renorm,
                use_abs=use_abs,
                info=info,
            )
            _, s_nb, _, err_nb = _trim_and_renorm_svd_result_numba(
                eye,
                s.copy(),
                eye,
                cutoff=cutoff,
                cutoff_mode=mode,
                max_bond=max_bond,
                absorb=None,
                renorm=renorm,
                use_abs=use_abs,
                calc_error=True,
            )
            assert s_gen.shape == s_nb.shape
            assert s_gen == pytest.approx(s_nb, rel=1e-6, abs=0.0)
            assert float(info["error"]) == pytest.approx(
                float(err_nb), rel=1e-6, abs=0.0
            )

    @pytest.mark.parametrize(
        "backend", ["numpy", jax_case, tensorflow_case, pytorch_case]
    )
    @pytest.mark.parametrize("cutoff_mode", ["rsum2", "rsum1"])
    @pytest.mark.parametrize("scale", [1e-20, 1.0, 1e20])
    def test_relative_extreme_scales(self, backend, cutoff_mode, scale):
        xp = ar.get_namespace(backend)
        spectrum = (
            np.array([1.0, 1e-4, 1e-6], dtype=np.float32)
            if cutoff_mode == "rsum2"
            else np.array([1.0, 1e-8, 1e-12], dtype=np.float32)
        ) * np.float32(scale)
        a = xp.asarray(np.diag(spectrum))
        info = {}
        _, s, _ = array_split(
            a,
            method="svd",
            absorb=None,
            cutoff=1e-10,
            cutoff_mode=cutoff_mode,
            info=info,
        )
        assert ar.to_numpy(s).shape == (2,)
        assert ar.to_numpy(s) == pytest.approx(spectrum[:2], rel=1e-5, abs=0.0)
        assert float(ar.to_numpy(info["error"])) == pytest.approx(
            float(spectrum[2]), rel=1e-5, abs=0.0
        )

    @pytest.mark.parametrize(
        "backend", ["numpy", jax_case, tensorflow_case, pytorch_case]
    )
    @pytest.mark.parametrize("scale", [1e-25, 1.0, 1e25])
    def test_renorm_and_error_extreme_scales(self, backend, scale):
        xp = ar.get_namespace(backend)
        base = np.array([3.0, 2.0, 1.0], dtype=np.float32)
        spectrum = base * np.float32(scale)
        a = xp.asarray(np.diag(spectrum))
        info = {}
        _, s, _ = array_split(
            a,
            method="svd",
            absorb=None,
            cutoff=0.0,
            max_bond=2,
            renorm=2,
            info=info,
        )
        expected_s = base[:2] * np.sqrt(14.0 / 13.0) * np.float32(scale)
        assert ar.to_numpy(s) == pytest.approx(expected_s, rel=1e-5, abs=0.0)
        assert float(ar.to_numpy(info["error"])) == pytest.approx(
            float(spectrum[2]), rel=1e-5, abs=0.0
        )

    @pytest.mark.parametrize("backend", ["numpy", jax_case, pytorch_case])
    @pytest.mark.parametrize("cutoff_mode", ["rsum2", "sum2", "rsum1", "sum1"])
    def test_eigh_negative_eigenvalues(self, backend, cutoff_mode):
        xp = ar.get_namespace(backend)
        spectrum = (
            np.array([-1.0, 1e-4, -1e-6], dtype=np.float32)
            if cutoff_mode in ("rsum2", "sum2")
            else np.array([-1.0, 1e-8, -1e-12], dtype=np.float32)
        )
        a = xp.asarray(np.diag(spectrum))
        _, s, _ = array_split(
            a,
            method="eigh",
            absorb=None,
            cutoff=1e-10,
            cutoff_mode=cutoff_mode,
        )
        s_np = ar.to_numpy(s)
        assert s_np.shape == (2,)
        assert s_np == pytest.approx(spectrum[:2], rel=1e-5, abs=0.0)

    @pytest.mark.parametrize(
        "backend", ["numpy", jax_case, tensorflow_case, pytorch_case]
    )
    @pytest.mark.parametrize("cutoff_mode", ["rsum2", "sum2", "rsum1", "sum1"])
    @pytest.mark.parametrize("renorm", [True, 1, 2])
    def test_cumulative_renorm_backends(self, backend, cutoff_mode, renorm):
        xp = ar.get_namespace(backend)
        spectrum = np.array([3.0, 2.0, 1.0], dtype=np.float32)
        a = xp.asarray(np.diag(spectrum))
        _, s, _ = array_split(
            a,
            method="svd",
            absorb=None,
            cutoff=0.01,
            cutoff_mode=cutoff_mode,
            max_bond=2,
            renorm=renorm,
        )
        power = (
            (1 if cutoff_mode in ("sum1", "rsum1") else 2)
            if renorm is True
            else renorm
        )
        s_np = ar.to_numpy(s)
        assert s_np.shape == (2,)
        assert s_np.dtype == np.float32
        assert np.sum(s_np**power) == pytest.approx(
            np.sum(spectrum**power), rel=1e-5
        )

    @pytest.mark.parametrize("backend", [jax_case])
    def test_jax_traced_and_grad_renorm(self, backend):
        import jax
        import jax.numpy as jnp

        x = jnp.diag(jnp.array([3.0, 2.0, 1.0], dtype=jnp.float32))

        def split_static(a):
            info = {}
            _, s, _ = array_split(
                a,
                method="svd",
                max_bond=2,
                cutoff=0.0,
                absorb=None,
                renorm=2,
                info=info,
            )
            return s, info["error"]

        s, err = jax.jit(split_static)(x)
        expected_s = np.array([3.0, 2.0], dtype=np.float32) * np.sqrt(
            14.0 / 13.0
        )
        assert ar.to_numpy(s) == pytest.approx(expected_s, rel=1e-5)
        assert float(err) == pytest.approx(1.0, rel=1e-5)

        sb, errb = jax.jit(jax.vmap(split_static))(jnp.stack([x, 2.0 * x]))
        assert ar.to_numpy(sb) == pytest.approx(
            np.stack([expected_s, 2.0 * expected_s]), rel=1e-5
        )
        assert ar.to_numpy(errb) == pytest.approx([1.0, 2.0], rel=1e-5)

        grad = jax.jit(jax.grad(lambda a: jnp.sum(split_static(a)[0] ** 2)))(x)
        assert ar.to_numpy(jnp.diag(grad)) == pytest.approx(
            [6.0, 4.0, 2.0], rel=1e-5
        )

    @pytest.mark.parametrize("backend", [pytorch_case])
    def test_torch_traced_and_grad_renorm(self, backend):
        import torch

        # eager autograd with dynamic cumulative cutoff and renorm
        x = torch.diag(
            torch.tensor([3.0, 2.0, 1.0], dtype=torch.float32)
        ).requires_grad_(True)
        _, s, _ = array_split(
            x,
            method="svd",
            cutoff=0.1,
            cutoff_mode="rsum2",
            absorb=None,
            renorm=2,
        )
        (s**2).sum().backward()
        assert x.grad.diag().detach().numpy() == pytest.approx(
            [6.0, 4.0, 2.0], rel=1e-5
        )

        # traced func.grad and func.vmap with static max_bond and renorm
        def split_static(a):
            info = {}
            _, s_out, _ = array_split(
                a,
                method="svd",
                max_bond=2,
                cutoff=0.0,
                absorb=None,
                renorm=2,
                info=info,
            )
            return s_out, info["error"]

        x0 = x.detach()
        grad = torch.func.grad(lambda a: (split_static(a)[0] ** 2).sum())(x0)
        assert grad.diag().numpy() == pytest.approx([6.0, 4.0, 2.0], rel=1e-5)

        sb, errb = torch.func.vmap(split_static)(torch.stack([x0, 2.0 * x0]))
        expected_s = np.array([3.0, 2.0], dtype=np.float32) * np.sqrt(
            14.0 / 13.0
        )
        assert sb.numpy() == pytest.approx(
            np.stack([expected_s, 2.0 * expected_s]), rel=1e-5
        )
        assert errb.numpy() == pytest.approx([1.0, 2.0], rel=1e-5)

    @pytest.mark.parametrize(
        "backend", ["numpy", jax_case, tensorflow_case, pytorch_case]
    )
    @pytest.mark.parametrize(
        "cutoff_mode", ["rel", "abs", "rsum2", "sum2", "rsum1", "sum1"]
    )
    @pytest.mark.parametrize("cutoff", [0.0, -1.0])
    @pytest.mark.parametrize("renorm", [1, 2])
    def test_nonpositive_cutoff_keeps_exact_zeros_with_renorm(
        self, backend, cutoff_mode, cutoff, renorm
    ):
        xp = ar.get_namespace(backend)
        spectrum = np.array([3.0, 2.0, 0.0], dtype=np.float32)
        a = xp.asarray(np.diag(spectrum))
        _, s, _ = array_split(
            a,
            method="svd",
            absorb=None,
            cutoff=cutoff,
            cutoff_mode=cutoff_mode,
            max_bond=None,
            renorm=renorm,
        )
        s_np = ar.to_numpy(s)
        assert s_np.shape == (3,)
        assert s_np == pytest.approx(spectrum, rel=1e-6, abs=0.0)

    @pytest.mark.parametrize(
        "backend", ["numpy", jax_case, tensorflow_case, pytorch_case]
    )
    def test_compress_1d_direct_single_precision(self, backend):
        import quimb.tensor as qtn

        xp = ar.get_namespace(backend)
        # two-site state |00> + 1e-4 |11> has singular values [1.0, 1e-4]
        ket = np.zeros((2, 2), dtype=np.float32)
        ket[0, 0] = 1.0
        ket[1, 1] = 1e-4
        mps = qtn.MatrixProductState.from_dense(ket, [2, 2])
        mps.apply_to_arrays(xp.asarray)

        mps_c = qtn.tensor_network_1d_compress(
            mps, method="direct", inplace=False
        )
        assert mps_c.max_bond() == 2


class TestConjNeeded:
    @pytest.mark.parametrize(
        "backend", ["numpy", jax_case, tensorflow_case, pytorch_case]
    )
    @pytest.mark.parametrize("complex_first", [False, True])
    def test_dtype_not_cached(self, backend, complex_first):
        from quimb.tensor.array_ops import is_conj_needed

        xp = ar.get_namespace(backend)
        for cplx in (complex_first, not complex_first, complex_first):
            dtype = "complex64" if cplx else "float32"
            x = xp.zeros((2, 3), dtype=dtype)
            assert is_conj_needed(x) is cplx

    def test_lazy(self):
        from quimb.tensor.array_ops import is_conj_needed

        x = ar.lazy.Variable((2, 3), backend="numpy")
        assert is_conj_needed(x) is True
        assert is_conj_needed(ar.lazy.array(np.ones((2, 3)))) is True

    @requires_symmray
    @pytest.mark.parametrize("fermionic", [False, True])
    def test_block_sparse(self, fermionic):
        import symmray as sr

        from quimb.tensor.array_ops import is_conj_needed

        cls = sr.Z2FermionicArray if fermionic else sr.Z2Array
        inds = [sr.BlockIndex({0: 2, 1: 2}, dual=d) for d in (False, True)]
        x = cls.random(inds, dtype="float64", seed=42)
        assert is_conj_needed(x) is True

    @pytest.mark.parametrize(
        "x, expected", [(1.0, False), (1, False), (True, False), (1j, True)]
    )
    def test_scalars(self, x, expected):
        from quimb.tensor.array_ops import is_conj_needed

        assert is_conj_needed(x) is expected


class TestSafeInverse:
    def test_matches_exact_inverse_away_from_zero(self):
        from quimb.tensor.decomp import safe_inverse

        x = np.array([3.0, 1.0, 1e-3])
        assert_allclose(safe_inverse(x), 1 / x, rtol=1e-14)
        assert_allclose(safe_inverse(x, power=0.5), x**-0.5, rtol=1e-14)

    def test_zeros_map_to_zero(self):
        from quimb.tensor.decomp import safe_inverse

        x = np.array([2.0, 0.0, 0.0])
        assert_allclose(safe_inverse(x), [0.5, 0.0, 0.0])
        assert_allclose(safe_inverse(x, power=0.5), [2**-0.5, 0.0, 0.0])
        # all zero, no scale to normalize by
        assert_allclose(safe_inverse(np.zeros(3)), np.zeros(3))
        assert_allclose(safe_inverse(np.zeros(3), power=0.5), np.zeros(3))

    @pytest.mark.parametrize("dtype", ["float32", "float64"])
    @pytest.mark.parametrize("scale", [1e-20, 1.0, 1e20])
    def test_no_overflow_at_extreme_scales(self, dtype, scale):
        # squaring x directly over- or underflows at these scales
        from quimb.tensor.decomp import safe_inverse

        x = np.array([1.0, 1e-3, 0.0], dtype=dtype) * scale
        xinv = safe_inverse(x)
        assert np.isfinite(xinv).all()
        assert_allclose(xinv[:2], 1 / x[:2], rtol=1e-5)
        xisqrt = safe_inverse(x, power=0.5)
        assert np.isfinite(xisqrt).all()
        assert_allclose(xisqrt[:2], x[:2] ** -0.5, rtol=1e-5)

    def test_batched_damps_per_vector(self):
        from quimb.tensor.decomp import safe_inverse

        # second row is tiny only relative to the first, not to itself
        x = np.array([[1.0, 1e-30], [1e-30, 1e-60]])
        xinv = safe_inverse(x)
        # damped rather than 1e30, and bounded by 1 / (2 * eps)
        assert xinv[0, 1] < 0.5 / np.finfo(x.dtype).eps
        assert xinv[1, 0] == pytest.approx(1e30)

    @pytest.mark.parametrize("cutoff", [None, 1e-8])
    def test_numba_matches_generic(self, cutoff):
        from quimb.tensor.decomp import safe_inverse, safe_inverse_numba

        rng = np.random.default_rng(42)
        x = np.sort(rng.uniform(size=(3, 4, 5)))[..., ::-1]
        x[1, 2, 3:] = 0.0
        assert_allclose(safe_inverse_numba(x, cutoff), safe_inverse(x, cutoff))

    @pytest.mark.parametrize(
        "backend", ["numpy", jax_case, tensorflow_case, pytorch_case]
    )
    def test_backends(self, backend):
        from quimb.tensor.decomp import safe_inverse

        xp = ar.get_namespace(backend)
        x = xp.asarray(np.array([2.0, 1e-3, 0.0]))
        assert_allclose(ar.to_numpy(safe_inverse(x)), [0.5, 1e3, 0.0])
        assert_allclose(
            ar.to_numpy(safe_inverse(x, power=0.5)),
            [2**-0.5, 1e3**0.5, 0.0],
            rtol=1e-5,
        )

    @pytest.mark.parametrize("backend", [pytorch_case])
    def test_backend_specific_dtype(self, backend):
        # numpy has no bfloat16, the cutoff must come from torch's finfo
        from quimb.tensor.decomp import safe_inverse

        xp = ar.get_namespace(backend)
        eps = xp.finfo(xp.bfloat16).eps
        x = xp.asarray([1.0, eps], dtype=xp.bfloat16)
        # the entry right at the cutoff is damped to half its inverse
        xinv = ar.to_numpy(safe_inverse(x).to(xp.float32))
        assert xinv[1] == pytest.approx(0.5 / eps, rel=0.05)

    def test_lazy(self):
        # lazy arrays have neither `finfo` nor `keepdims`
        from quimb.tensor.decomp import safe_inverse

        x = ar.lazy.array(np.array([2.0, 1e-3, 0.0]))
        assert_allclose(safe_inverse(x).compute(), [0.5, 1e3, 0.0])

    @pytest.mark.skipif(
        importlib.util.find_spec("symmray") is None,
        reason="symmray not installed",
    )
    @pytest.mark.parametrize("power", [1.0, 0.5])
    def test_block_sparse(self, power):
        # block sparse: one vector, no axis aware max, expand_dims or where
        import symmray as sr

        from quimb.tensor.decomp import safe_inverse

        inds = [sr.BlockIndex({0: 2, 1: 3}, dual=d) for d in (0, 1)]
        x = sr.Z2Array.random(inds, seed=42)
        _u, s, _vh = ar.do("linalg.svd", x)

        sinv = safe_inverse(s, power=power)
        assert_allclose(
            ar.to_numpy(sinv.to_dense()),
            safe_inverse(ar.to_numpy(s.to_dense()), power=power),
        )


@pytest.mark.parametrize("absorb", ["both", None, "left", "right"])
def test_oblique_projectors_exactly_low_rank(absorb):
    # with cutoff=0.0 the zero singular values are kept, so must not blow up
    from quimb.tensor.decomp import compute_oblique_projectors

    rng = np.random.default_rng(0)
    d, rank = 12, 5
    Rl = np.hstack([rng.standard_normal((d, rank)), np.zeros((d, d - rank))])
    Rr = np.vstack([rng.standard_normal((rank, d)), np.zeros((d - rank, d))])

    out = compute_oblique_projectors(
        Rl, Rr, max_bond=None, cutoff=0.0, absorb=absorb
    )
    if absorb is None:
        Pl, s, Pr = out
        P = (Pl * s) @ Pr
    else:
        Pl, Pr = out
        P = Pl @ Pr

    assert np.isfinite(P).all()
    # inserting the projectors should be the identity on the non-null space
    assert_allclose(Rl @ P @ Rr, Rl @ Rr, atol=1e-12)


@pytest.mark.parametrize("absorb", ["both", None, "left", "right"])
def test_oblique_projectors_unfused_bond(absorb):
    from quimb.tensor.decomp import compute_oblique_projectors

    rng = np.random.default_rng(1)
    Rl = rng.standard_normal((5, 3, 4))
    Rr = rng.standard_normal((3, 4, 6))
    opts = {"max_bond": 4, "cutoff": 0.0, "absorb": absorb}

    fused = compute_oblique_projectors(
        Rl.reshape(5, 12), Rr.reshape(12, 6), **opts
    )
    unfused = compute_oblique_projectors(Rl, Rr, **opts)

    assert unfused[0].shape == (3, 4, 4)
    assert unfused[-1].shape == (4, 3, 4)
    assert_allclose(unfused[0].reshape(12, 4), fused[0])
    assert_allclose(unfused[-1].reshape(4, 12), fused[-1])


@requires_symmray
def test_oblique_projectors_unfused_bond_mismatched_blocks():
    # the two sides hold different blocks, so fusing each would not match
    import symmray as sr

    from quimb.tensor.decomp import compute_oblique_projectors

    a = sr.BlockIndex({0: 2, 1: 3}, dual=False)
    b = sr.BlockIndex({0: 1, 1: 2}, dual=False)
    k = sr.BlockIndex({0: 3, 1: 4, 2: 3}, dual=True)
    Rl = sr.U1Array.random([k, a, b], seed=2)
    Rr = sr.U1Array.random([a.conj(), b.conj(), k.conj()], seed=3)
    Rl.del_block(next(s for s in Rl.sectors if s[1:] == (0, 1)))

    Pl, Pr = compute_oblique_projectors(Rl, Rr, cutoff=0.0)
    P = ar.do("tensordot", Pl, Pr, ((2,), (0,)))

    # at full rank inserting the projectors changes nothing
    RlP = ar.do("tensordot", Rl, P, ((1, 2), (0, 1)))
    actual = ar.do("tensordot", RlP, Rr, ((1, 2), (0, 1)))
    expected = ar.do("tensordot", Rl, Rr, ((1, 2), (0, 1)))
    assert_allclose(actual.to_dense(), expected.to_dense(), atol=1e-12)


def test_sgn_convention():
    from quimb.tensor.decomp import sgn

    assert sgn(1) == 1
    assert sgn(2.0) == 1
    assert sgn(-1) == -1
    assert sgn(-2.0) == -1
    assert sgn(0) == 1
    assert sgn(0.0) == 1
    assert sgn(0.0 + 0.0j) == 1
    assert sgn(1.0 + 2.0j) != 1
    assert sgn(1.0 + 2.0j) != -1
    assert abs(sgn(1.0 + 2.0j)) == pytest.approx(1)


@pytest.mark.parametrize(
    "backend", ["numpy", jax_case, tensorflow_case, pytorch_case]
)
@pytest.mark.parametrize("shape", [(8, 5), (5, 5), (5, 8)])
@pytest.mark.parametrize("stabilized", [True, False])
@pytest.mark.parametrize(
    "method, absorb",
    [
        ("qr", "right"),
        ("qr", "lorthog"),
        ("qr", "rfactor"),
        ("lq", "left"),
        ("lq", "lfactor"),
        ("lq", "rorthog"),
    ],
)
@pytest.mark.parametrize("dtype", ["complex128", "float32"])
def test_qr_lq_stabilized(backend, shape, stabilized, method, absorb, dtype):
    xp = ar.get_namespace(backend)
    rng = xp.random.default_rng(0)
    a = rng.uniform(size=shape)
    a = xp.astype(a, dtype)
    left, _, right = array_split(
        a, method=method, stabilized=stabilized, absorb=absorb
    )

    is_qr = method == "qr"
    orthog = left if is_qr else right
    factor = right if is_qr else left
    no_orthog = absorb in ("rfactor", "lfactor")
    no_factor = absorb in ("lorthog", "rorthog")

    if not no_orthog:
        assert orthog is not None
        if is_qr:
            assert orthog.shape == (shape[0], min(shape))
            assert_allclose(
                xp.conj(xp.swapaxes(orthog, -2, -1)) @ orthog,
                xp.eye(min(shape)),
                rtol=1e-6,
                atol=1e-6,
            )
        else:
            assert orthog.shape == (min(shape), shape[1])
            assert_allclose(
                orthog @ xp.conj(xp.swapaxes(orthog, -2, -1)),
                xp.eye(min(shape)),
                rtol=1e-6,
                atol=1e-6,
            )
    else:
        assert orthog is None

    if not no_factor:
        assert factor is not None
        if is_qr:
            assert factor.shape == (min(shape), shape[1])
        else:
            assert factor.shape == (shape[0], min(shape))
        if stabilized:
            assert_allclose(
                xp.sgn(xp.diag(factor)),
                xp.array(1.0, dtype=factor.dtype),
                rtol=1e-6,
                atol=1e-6,
            )
    else:
        assert factor is None

    if absorb == "both":
        assert_allclose(left @ right, a, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize(
    "dtype", ["float64", "float32", "complex128", "complex64"]
)
def test_qr_stabilized_sign_bug(dtype):
    from quimb.tensor.decomp import qr_stabilized

    for _ in range(10):
        Q = qu.rand_uni(4, dtype=dtype)
        R = qu.rand_matrix(4, dtype=dtype)

        # make R strictly upper triangular
        ii, jj = np.indices(R.shape)
        R[ii >= jj] = 0.0

        X = Q @ R
        Q2, _, R2 = qr_stabilized(X)

        assert abs(np.linalg.norm((Q2 @ R2) - X)) < (
            1e-12 if dtype in ("float64", "complex128") else 1e-6
        )


@pytest.mark.parametrize("da", [5, 7])
@pytest.mark.parametrize("db", [5, 7])
@pytest.mark.parametrize("k", [-1, 6, 8])
@pytest.mark.parametrize(
    "absorb", ["U", "s", "VH", "Us", "sVH", "U,s,VH", "U,sVH", "Us,VH"]
)
@pytest.mark.parametrize("descending", [True, False])
@pytest.mark.parametrize("dtype", ["float64", "complex128"])
def test_decomp_svd_via_eig(
    da,
    db,
    k,
    absorb,
    descending,
    dtype,
):
    from quimb.tensor.decomp import svd_via_eig

    # turn test-case into reproducible seed
    seed = qu.utils.hash_kwargs_to_int(
        da=da, db=db, k=k, absorb=absorb, descending=descending
    )

    rng = np.random.default_rng(seed)
    x = rng.uniform(size=(da, db))
    if dtype == "complex128":
        x = x + 1j * rng.uniform(size=(da, db))
    x /= np.linalg.norm(x)

    Ux, sx, VHx = np.linalg.svd(x, full_matrices=False)

    U, s, VH = svd_via_eig(x, max_bond=k, absorb=absorb, descending=descending)
    if 0 < k < min(da, db):
        sx = sx[:k]
        Ux = Ux[:, :k]
        VHx = VHx[:k, :]
    if not descending:
        sx = sx[::-1]
        Ux = Ux[:, ::-1]
        VHx = VHx[::-1, :]

    if absorb in ("U", "U,s,VH", "U,sVH"):
        assert U is not None
        assert U.shape == (da, min(da, db, k) if k > 0 else min(da, db))
        Udag = np.conj(np.transpose(U))
        assert_allclose(Udag @ U, np.eye(U.shape[1]), atol=1e-9)
        assert_allclose(np.abs(Udag @ Ux), np.eye(U.shape[1]), atol=1e-9)

    if absorb in ("s", "U,s,VH"):
        assert s is not None
        assert s.shape == (min(da, db, k) if k > 0 else min(da, db),)
        assert_allclose(s, sx, atol=1e-9)
        if descending:
            assert np.all(s[:-1] >= s[1:])
        else:
            assert np.all(s[:-1] <= s[1:])

    if absorb in ("VH", "Us,VH", "U,s,VH"):
        assert VH is not None
        assert VH.shape == (min(da, db, k) if k > 0 else min(da, db), db)
        V = np.conj(np.transpose(VH))
        assert_allclose(VH @ V, np.eye(VH.shape[0]), atol=1e-9)
        assert_allclose(np.abs(VHx @ V), np.eye(VH.shape[0]), atol=1e-9)

    if absorb in ("Us", "Us,VH"):
        assert_allclose((U.conj().T @ U), np.diag(sx**2), atol=1e-9)

    if absorb in ("sVH", "U,sVH"):
        assert_allclose((VH @ VH.conj().T), np.diag(sx**2), atol=1e-9)

    if absorb in ("Us,VH", "U,sVH", "U,s,VH"):
        if absorb == "U,s,VH":
            U = U @ np.diag(s)
        if k > min(da, db):
            assert_allclose(U @ VH, x, atol=1e-9)
        else:
            # low rank approx
            assert np.linalg.norm(x - (U @ VH)) < 0.2


class TestSvdViaEigZero:
    @pytest.mark.parametrize(
        "backend", ["numpy", jax_case, tensorflow_case, pytorch_case]
    )
    @pytest.mark.parametrize("shape", [(4, 4), (6, 4), (4, 6)])
    @pytest.mark.parametrize(
        "absorb",
        [
            None,
            "both",
            "left",
            "right",
            "lorthog",
            "rorthog",
            "lfactor",
            "rfactor",
            "lsqrt",
            "rsqrt",
            "s",
        ],
    )
    @pytest.mark.parametrize("cutoff", [0.0, 1e-10])
    def test_zero_matrix(self, backend, shape, absorb, cutoff):
        xp = ar.get_namespace(backend)
        x = xp.asarray(np.zeros(shape, dtype=np.float32))
        U, s, VH = array_split(
            x, method="svd:eig", absorb=absorb, cutoff=cutoff
        )
        for arr in (U, s, VH):
            if arr is not None:
                arr_np = ar.to_numpy(arr)
                assert np.isfinite(arr_np).all()
                assert arr_np.dtype == np.float32
        if s is not None:
            assert np.all(ar.to_numpy(s) == 0.0)

    @pytest.mark.parametrize("shape", [(4, 4), (6, 4), (4, 6)])
    @pytest.mark.parametrize("descending", [True, False])
    @pytest.mark.parametrize("absorb", [None, "both", "left", "right"])
    @pytest.mark.parametrize("dtype", ["float32", "complex64"])
    def test_zero_matrix_generic_direct(
        self, shape, descending, absorb, dtype
    ):
        from quimb.tensor.decomp import svd_via_eig

        x = np.zeros(shape, dtype=dtype)
        U, s, VH = svd_via_eig(x, absorb=absorb, descending=descending)
        for arr in (U, s, VH):
            if arr is not None:
                assert np.isfinite(arr).all()
        if s is not None:
            assert np.all(s == 0.0)

    @pytest.mark.parametrize(
        "backend", ["numpy", jax_case, tensorflow_case, pytorch_case]
    )
    @pytest.mark.parametrize("shape", [(6, 4), (4, 6)])
    @pytest.mark.parametrize("absorb", [None, "both", "left", "right"])
    def test_batch_with_zero_slice(self, backend, shape, absorb):
        xp = ar.get_namespace(backend)
        rng = np.random.default_rng(42)
        nz = rng.standard_normal(shape).astype(np.float32)
        z = np.zeros(shape, dtype=np.float32)
        x = xp.asarray(np.stack([nz, z]))

        U, s, VH = array_split(x, method="svd:eig", absorb=absorb, cutoff=0.0)
        for arr in (U, s, VH):
            if arr is not None:
                assert np.isfinite(ar.to_numpy(arr)).all()

        U_np = ar.to_numpy(U)
        VH_np = ar.to_numpy(VH)
        if absorb is None:
            s_np = ar.to_numpy(s)
            assert np.all(s_np[1] == 0.0)
            recon = (U_np * s_np[:, None, :]) @ VH_np
        else:
            recon = U_np @ VH_np

        assert recon[0] == pytest.approx(nz, abs=1e-4)
        assert np.all(recon[1] == 0.0)

    @pytest.mark.parametrize("backend", ["numpy", jax_case, pytorch_case])
    @pytest.mark.parametrize("shape", [(6, 4), (4, 6)])
    def test_gram_underflow_tiny_float32(self, backend, shape):
        xp = ar.get_namespace(backend)
        x = xp.asarray(np.eye(*shape, dtype=np.float32) * np.float32(1e-25))
        U, s, VH = array_split(x, method="svd:eig", absorb=None, cutoff=0.0)
        assert np.isfinite(ar.to_numpy(U)).all()
        assert np.isfinite(ar.to_numpy(VH)).all()
        assert np.all(ar.to_numpy(s) == 0.0)


@pytest.mark.parametrize("da", [5, 7])
@pytest.mark.parametrize("db", [5, 7])
@pytest.mark.parametrize("k", [-1, 4])
@pytest.mark.parametrize(
    "absorb", ["U,s,VH", "U,sVH", "Us,VH", "U", "VH", "Us", "sVH", "s"]
)
@pytest.mark.parametrize("dtype", ["float64", "complex128"])
def test_svd_rand(da, db, k, absorb, dtype):
    from quimb.tensor.decomp import svd_rand_truncated

    seed = qu.utils.hash_kwargs_to_int(da=da, db=db, k=k, absorb=absorb)
    rng = np.random.default_rng(seed)
    x = rng.uniform(size=(da, db))
    if dtype == "complex128":
        x = x + 1j * rng.uniform(size=(da, db))
    x /= np.linalg.norm(x)

    rank = min(da, db) if k < 0 else min(da, db, k)

    U, s, VH = svd_rand_truncated(x, absorb=absorb, max_bond=k, seed=seed + 1)

    # left isometric factor (U is column-orthonormal)
    if absorb in ("U,s,VH", "U,sVH", "U"):
        assert U is not None
        assert U.shape == (da, rank)
        assert_allclose(U.conj().T @ U, np.eye(rank), atol=1e-9)

    # right isometric factor (VH is row-orthonormal)
    if absorb in ("U,s,VH", "Us,VH", "VH"):
        assert VH is not None
        assert VH.shape == (rank, db)
        assert_allclose(VH @ VH.conj().T, np.eye(rank), atol=1e-9)

    # singular values present and non-negative, descending
    if absorb in ("U,s,VH", "s"):
        assert s is not None
        assert s.shape == (rank,)
        assert np.all(s >= 0)
        if rank > 1:
            assert np.all(s[:-1] >= s[1:])

    # shape-only: s absorbed into left, right not returned
    if absorb == "Us":
        assert U is not None and U.shape == (da, rank)
        assert s is None and VH is None

    # shape-only: s absorbed into right, left not returned
    if absorb == "sVH":
        assert VH is not None and VH.shape == (rank, db)
        assert s is None and U is None

    # absorbed-s factor shapes (non-isometric side)
    if absorb == "Us,VH":
        assert U is not None and U.shape == (da, rank)
    if absorb == "U,sVH":
        assert VH is not None and VH.shape == (rank, db)

    # reconstruction
    if absorb == "U,s,VH":
        assert np.linalg.norm(x - U @ np.diag(s) @ VH) < 0.5
    if absorb in ("Us,VH", "U,sVH"):
        assert U is not None and VH is not None
        assert np.linalg.norm(x - U @ VH) < 0.5


def test_svd_rand_seed_reproducible():
    from quimb.tensor.decomp import svd_rand_truncated

    rng = np.random.default_rng(0)
    x = rng.normal(size=(6, 8))
    x /= np.linalg.norm(x)

    # same seed -> identical outputs
    U1, s1, VH1 = svd_rand_truncated(x, absorb=None, max_bond=4, seed=42)
    U2, s2, VH2 = svd_rand_truncated(x, absorb=None, max_bond=4, seed=42)
    assert_allclose(s1, s2)
    assert_allclose(U1, U2)
    assert_allclose(VH1, VH2)

    # different seeds -> different sketch -> different U/VH (no power iterations)
    U3, _, _ = svd_rand_truncated(
        x, absorb=None, max_bond=4, seed=42, num_iterations=0
    )
    U4, _, _ = svd_rand_truncated(
        x, absorb=None, max_bond=4, seed=99, num_iterations=0
    )
    assert not np.allclose(U3, U4)


@pytest.mark.parametrize("right", [True, False])
def test_svd_rand_noise_dist(right):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(7, 6))

    def compute_approx(noise_dist=None):
        kwargs = {}
        if noise_dist is not None:
            kwargs["noise_dist"] = noise_dist
        U, s, VH = array_split(
            x,
            method="svd:rand",
            absorb=None,
            max_bond=2,
            oversample=0,
            num_iterations=0,
            right=right,
            seed=42,
            **kwargs,
        )
        return U @ np.diag(s) @ VH

    default = compute_approx()
    normal = compute_approx("normal")
    rademacher = compute_approx("rademacher")

    assert_allclose(default, normal)
    assert not np.allclose(normal, rademacher)


@pytest.mark.parametrize("da,db", [(4, 8), (8, 4), (6, 6)])
@pytest.mark.parametrize("right", [True, False, None])
def test_svd_rand_right_param(right, da, db):
    from quimb.tensor.decomp import svd_rand_truncated

    seed = qu.utils.hash_kwargs_to_int(right=right, da=da, db=db)
    rng = np.random.default_rng(seed)
    x = rng.uniform(size=(da, db))
    x /= np.linalg.norm(x)

    rank = 3
    U, s, VH = svd_rand_truncated(
        x, absorb=None, max_bond=rank, right=right, seed=seed + 1
    )

    assert U.shape == (da, rank)
    assert s.shape == (rank,)
    assert VH.shape == (rank, db)
    assert np.all(s >= 0)
    assert_allclose(U.conj().T @ U, np.eye(rank), atol=1e-9)
    assert_allclose(VH @ VH.conj().T, np.eye(rank), atol=1e-9)
    assert np.linalg.norm(x - U @ np.diag(s) @ VH) < 0.5


@pytest.mark.parametrize("right", [True, False])
@pytest.mark.parametrize(
    "cutoff,cutoff_mode",
    [
        (2.0, "abs"),
        (0.2, "rel"),
    ],
)
def test_svd_rand_cutoff(right, cutoff, cutoff_mode):
    x = np.diag([10.0, 4.0, 1.0, 0.1, 0.0, 0.0])

    U, s, VH = array_split(
        x,
        method="svd:rand",
        absorb=None,
        max_bond=3,
        cutoff=cutoff,
        cutoff_mode=cutoff_mode,
        oversample=2,
        right=right,
        seed=42,
    )

    assert U.shape == (6, 2)
    assert s.shape == (2,)
    assert VH.shape == (2, 6)
    assert_allclose(s, [10.0, 4.0])


@pytest.mark.parametrize("cutoff_mode", ["sum1", "sum2", "rsum1", "rsum2"])
def test_svd_rand_rejects_cumulative_cutoff(cutoff_mode):
    x = np.diag([3.0, 2.0, 1.0])

    with pytest.raises(ValueError, match="Cumulative cutoff modes"):
        array_split(
            x,
            method="svd:rand",
            max_bond=2,
            cutoff=0.1,
            cutoff_mode=cutoff_mode,
        )

    # a disabled cutoff preserves static truncation behavior
    _, s, _ = array_split(
        x,
        method="svd:rand",
        absorb=None,
        max_bond=2,
        cutoff=0.0,
        cutoff_mode=cutoff_mode,
        seed=42,
    )
    assert s.shape == (2,)


def test_svd_rand_truncated_warns():
    from quimb.tensor.decomp import svd_rand_truncated

    rng = np.random.default_rng(0)
    x = rng.uniform(size=(6, 6))
    with pytest.warns(UserWarning, match="inefficient"):
        svd_rand_truncated(x, max_bond=None)


QR_METHODS = (
    "auto",
    "qr",
    "lq",
    "qr:cholesky",
    "qr:auto",
    "svd",
    "svd:eig",
    "svd:rand",
)
LQ_METHODS = (
    "auto",
    "lq",
    "qr",
    "lq:cholesky",
    "lq:auto",
    "svd",
    "svd:eig",
    "svd:rand",
)


@pytest.mark.parametrize(
    "methods, absorb",
    [
        (QR_METHODS, "right"),
        (LQ_METHODS, "left"),
    ],
)
@pytest.mark.parametrize("m, n", [(8, 5), (5, 5), (5, 8)])
@pytest.mark.parametrize("dtype", ["float64", "complex128"])
def test_qr_lq_methods(methods, absorb, m, n, dtype):
    for method in methods:
        if "cholesky" in method:
            if absorb == "right" and m < n:
                continue
            if absorb == "left" and m > n:
                continue

        rng = np.random.default_rng(42)
        x = rng.standard_normal((m, n))
        if dtype == "complex128":
            x = x + 1j * rng.standard_normal((m, n))

        k = min(m, n)
        opts = {}
        if "rand" in method:
            opts["max_bond"] = k

        left, _, right = array_split(x, method=method, absorb=absorb, **opts)

        assert left.shape == (m, k)
        assert right.shape == (k, n)
        assert_allclose(left @ right, x, atol=1e-10)

        if absorb == "right":
            assert_allclose(left.conj().T @ left, np.eye(k), atol=1e-10)
        else:
            assert_allclose(right @ right.conj().T, np.eye(k), atol=1e-10)


@pytest.mark.parametrize("method", QR_METHODS + LQ_METHODS)
@pytest.mark.parametrize("absorb", ["left", "right"])
def test_qr_lq_methods_truncated(method, absorb):
    if "qr" in method or "lq" in method:
        pytest.skip("no truncation support")

    rng = np.random.default_rng(42)
    x = rng.standard_normal((8, 6))

    max_bond = 4
    opts = {"max_bond": max_bond}

    if "rand" in method:
        opts["oversample"] = 10
        opts["num_iterations"] = 2

    left, _, right = array_split(x, method=method, absorb=absorb, **opts)

    if absorb == "right":
        assert left.shape == (8, max_bond)
        assert right.shape == (max_bond, 6)
        assert_allclose(left.conj().T @ left, np.eye(max_bond), atol=1e-10)
    else:
        assert left.shape == (8, max_bond)
        assert right.shape == (max_bond, 6)
        assert_allclose(right @ right.conj().T, np.eye(max_bond), atol=1e-10)

    assert np.linalg.norm(x - left @ right) < 2.0


_BASE_METHODS = ["auto", "qr", "lq", "svd", "svd:eig", "svd:rand"]

_PARTIAL_ABSORB_CONFIG = {
    # absorb: (extra_methods, cholesky_skip_condition, null_side, check_orthog)
    #   null_side: "left" means left output is None
    #   cholesky_skip: "m<n" or "m>n"
    "rfactor": (
        ["qr:cholesky", "qr:auto"],
        "m<n",
        "left",
        False,
    ),
    "lfactor": (
        ["qr:cholesky", "lq:cholesky", "lq:auto"],
        "m>n",
        "right",
        False,
    ),
    "rorthog": (
        ["qr:cholesky", "lq:cholesky", "lq:auto"],
        "m>n",
        "left",
        True,
    ),
    "lorthog": (
        ["qr:cholesky", "qr:auto"],
        "m<n",
        "right",
        True,
    ),
}


@pytest.mark.parametrize(
    "absorb", ["rfactor", "lfactor", "rorthog", "lorthog"]
)
@pytest.mark.parametrize("m, n", [(8, 5), (5, 5), (5, 8)])
@pytest.mark.parametrize("dtype", ["float64", "complex128"])
def test_partial_factor_methods(absorb, m, n, dtype):
    extra_methods, chol_skip, null_side, check_orthog = _PARTIAL_ABSORB_CONFIG[
        absorb
    ]
    methods = _BASE_METHODS + extra_methods

    for method in methods:
        if "cholesky" in method:
            if chol_skip == "m<n" and m < n:
                continue
            if chol_skip == "m>n" and m > n:
                continue

        rng = np.random.default_rng(42)
        x = rng.standard_normal((m, n))
        if dtype == "complex128":
            x = x + 1j * rng.standard_normal((m, n))

        k = min(m, n)
        opts = {}
        if "rand" in method:
            opts["max_bond"] = k

        left, _, right = array_split(x, method=method, absorb=absorb, **opts)

        if null_side == "left":
            assert left is None
            assert right.shape == (k, n)
            if check_orthog:
                assert_allclose(right @ right.conj().T, np.eye(k), atol=1e-10)
        else:
            assert right is None
            assert left.shape == (m, k)
            if check_orthog:
                assert_allclose(left.conj().T @ left, np.eye(k), atol=1e-10)


def rand_with_cond(m, n, cond, dtype="float64", rank=None, seed=42):
    """Build random matrices of shape ``(m, n)``. ``m`` must be at least ``n``.
    Space singular values logarithmically from 1 to ``1 / cond``. If ``rank``
    is given, set remaining values to zero before forming the matrix.
    """
    rng = np.random.default_rng(seed)
    u = rng.standard_normal((m, n))
    v = rng.standard_normal((n, n))
    if dtype == "complex128":
        u = u + 1j * rng.standard_normal((m, n))
        v = v + 1j * rng.standard_normal((n, n))
    u, _ = np.linalg.qr(u)
    v, _ = np.linalg.qr(v)
    s = np.logspace(0, -np.log10(cond), n)
    if rank is not None:
        s[rank:] = 0.0
    return (u * s) @ v.conj().T


class TestCholeskyQR:
    @pytest.mark.parametrize(
        "passes, error",
        [
            (0, ValueError),
            (-1, ValueError),
            (np.int64(0), ValueError),
            (1.5, TypeError),
            (None, TypeError),
            ("2", TypeError),
        ],
    )
    def test_invalid_passes(self, passes, error):
        with pytest.raises(error, match="passes must be"):
            array_split(np.eye(2), method="qr:cholesky", passes=passes)

    def test_numpy_integer_passes(self):
        q, _, r = array_split(
            np.eye(2), method="qr:cholesky", passes=np.int64(2)
        )
        assert q @ r == pytest.approx(np.eye(2))

    @pytest.mark.parametrize("absorb", ["right", "left"])
    @pytest.mark.parametrize("dtype", ["float64", "complex128"])
    def test_lazy(self, absorb, dtype):
        x = rand_with_cond(40, 4, 1e2, dtype=dtype)
        if absorb == "left":
            x = x.T
        left, _, right = array_split(
            ar.lazy.array(x),
            method="qr:cholesky",
            absorb=absorb,
            shift=False,
            solve_triangular=False,
        )
        left, right = left.compute(), right.compute()
        assert left @ right == pytest.approx(x, abs=1e-12)
        q = left if absorb == "right" else right.conj().T
        assert q.conj().T @ q == pytest.approx(np.eye(4), abs=1e-10)

    @pytest.mark.parametrize("absorb", ["right", "left"])
    @pytest.mark.parametrize("dtype", ["float64", "complex128"])
    @pytest.mark.parametrize(
        "passes, cond, rank, tol",
        [
            (1, 1e2, None, 1e-10),
            (2, 1e7, None, 1e-12),
            (3, 1e14, None, 1e-12),
            (3, 1e2, 10, 1e-9),
        ],
    )
    def test_passes(self, absorb, dtype, passes, cond, rank, tol):
        from quimb.tensor.decomp import qr_via_cholesky

        x = rand_with_cond(500, 20, cond, dtype, rank=rank)
        if absorb == "left":
            x = x.T
        left, s, right = qr_via_cholesky(x, absorb=absorb, passes=passes)
        assert s is None
        assert_allclose(left @ right, x, atol=1e-12)
        if absorb == "right":
            q, r = left, right
        else:
            q, r = right.conj().T, left.conj().T
        assert_allclose(q.conj().T @ q, np.eye(20), atol=tol)
        assert np.all(np.diag(r).real > 0)
        assert_allclose(np.diag(r).imag, 0.0, atol=1e-12)

    @pytest.mark.parametrize("absorb", ["rfactor", "lfactor"])
    def test_passes_factor_only(self, absorb):
        x = rand_with_cond(500, 20, 1e7)
        if absorb == "lfactor":
            x = x.T
        expected = array_split(x, method="qr", absorb=absorb)
        result = array_split(x, method="qr:cholesky", absorb=absorb, passes=2)
        for a, b in zip(expected, result):
            if a is None:
                assert b is None
            else:
                assert_allclose(a, b, atol=1e-10)

    def test_orthog_tol(self):
        from quimb.tensor.decomp import qr_via_cholesky

        x = rand_with_cond(500, 20, 1e12)
        with pytest.raises(ValueError, match="lost orthogonality"):
            qr_via_cholesky(x, absorb="right", passes=2, tol_orthog=1e-3)

    @pytest.mark.parametrize("absorb", ["right", "left"])
    @pytest.mark.parametrize("dtype", ["float64", "complex128"])
    @pytest.mark.parametrize(
        "cond, rank, uses_cholesky",
        [
            (1e2, None, True),
            (1e6, None, True),
            (1e12, None, False),
            (1e2, 10, False),
        ],
    )
    def test_qr_auto(
        self, monkeypatch, absorb, dtype, cond, rank, uses_cholesky
    ):
        from quimb.tensor import decomp

        calls = []
        qr_stabilized = decomp.qr_stabilized

        def record(*args, **kwargs):
            calls.append(None)
            return qr_stabilized(*args, **kwargs)

        monkeypatch.setattr(decomp, "qr_stabilized", record)

        x = rand_with_cond(4000, 20, cond, dtype, rank=rank)
        if absorb == "left":
            x = x.T
        left, _, right = array_split(x, method="qr:auto", absorb=absorb)
        assert (not calls) == uses_cholesky
        assert_allclose(left @ right, x, atol=1e-12)
        q = left if absorb == "right" else right.conj().T
        assert_allclose(q.conj().T @ q, np.eye(20), atol=1e-12)

    def test_qr_auto_small_uses_qr(self, monkeypatch):
        from quimb.tensor import decomp

        calls = []
        qr_via_cholesky = decomp.qr_via_cholesky

        def record(*args, **kwargs):
            calls.append(None)
            return qr_via_cholesky(*args, **kwargs)

        monkeypatch.setattr(decomp, "qr_via_cholesky", record)
        x = rand_with_cond(100, 20, 1e2)
        left, _, right = array_split(x, method="qr:auto", absorb="right")
        assert not calls
        assert_allclose(left @ right, x, atol=1e-12)


@pytest.mark.parametrize(
    "backend", ["numpy", jax_case, tensorflow_case, pytorch_case]
)
@pytest.mark.parametrize("method", ["svd", "svd:eig", "svd:rand"])
@pytest.mark.parametrize("max_bond", [None, 4])
@pytest.mark.parametrize("absorb", ["both", "left", "right", None])
def test_batch_svd(backend, method, max_bond, absorb):
    xp = ar.get_namespace(backend)
    rng = xp.random.default_rng(42)
    x = rng.uniform(size=(3, 5, 7))

    kwargs = {
        "method": method,
        "max_bond": max_bond,
        "absorb": absorb,
    }
    if method == "svd:rand":
        kwargs["seed"] = rng

    left, s, right = array_split(x, **kwargs)

    if max_bond is None:
        k = 5
    else:
        k = 4

    assert left is None or left.shape == (3, 5, k)
    assert s is None or s.shape == (3, k)
    assert right is None or right.shape == (3, k, 7)


@pytest.mark.parametrize(
    "backend", ["numpy", jax_case, tensorflow_case, pytorch_case]
)
@pytest.mark.parametrize("method", ["svd", "svd:eig", "svd:rand"])
def test_batch_svd_relative_cutoff_uses_global_scale(backend, method):
    xp = ar.get_namespace(backend)
    x = xp.asarray(
        np.stack(
            [
                np.diag([10.0, 1.0, 0.1]),
                np.diag([1.0, 0.9, 0.8]),
            ]
        )
    )

    kwargs = {}
    if method == "svd:rand":
        kwargs["seed"] = 42

    left, s, right = array_split(
        x,
        method=method,
        absorb=None,
        max_bond=3,
        cutoff=0.2,
        cutoff_mode="rel",
        **kwargs,
    )

    assert left.shape == (2, 3, 1)
    assert s.shape == (2, 1)
    assert right.shape == (2, 1, 3)
    assert_allclose(ar.to_numpy(s[:, 0]), [10.0, 1.0], rtol=1e-5)


def test_batch_svd_absolute_cutoff_uses_common_rank():
    x = np.stack(
        [
            np.diag([10.0, 1.0, 0.1]),
            np.diag([1.0, 0.9, 0.8]),
        ]
    )

    left, s, right = array_split(
        x,
        method="svd",
        absorb=None,
        cutoff=0.5,
        cutoff_mode="abs",
    )

    assert left.shape == (2, 3, 3)
    assert s.shape == (2, 3)
    assert right.shape == (2, 3, 3)


@pytest.mark.parametrize("cutoff_mode", ["sum1", "sum2", "rsum1", "rsum2"])
def test_batch_svd_rejects_cumulative_cutoff(cutoff_mode):
    x = np.stack([np.eye(3), np.eye(3)])

    with pytest.raises(ValueError, match="Cumulative cutoff modes"):
        array_split(
            x,
            method="svd",
            cutoff=0.1,
            cutoff_mode=cutoff_mode,
        )


@pytest.mark.parametrize(
    "backend", ["numpy", jax_case, tensorflow_case, pytorch_case]
)
@pytest.mark.parametrize("dtype", ["float32", "complex64"])
def test_svd_rand_sketch_matches_dtype_and_device(backend, dtype):
    # the random sketch must match `x`, a raw generator call gives a real
    # float array on the default device, which torch refuses to contract
    xp = ar.get_namespace(backend, dtype=dtype)
    x = xp.random.array((6, 5), rng=42)
    expected = ar.infer_backend_device_dtype(x)

    U, _, VH = array_split(x, method="svd:rand", max_bond=5, absorb="both")

    assert ar.infer_backend_device_dtype(U) == expected
    assert ar.infer_backend_device_dtype(VH) == expected
    # loose, the sketch is single precision and the point here is the dtype
    assert_allclose(ar.to_numpy(U @ VH), ar.to_numpy(x), rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize(
    "backend",
    [
        "numpy",
        "autoray.lazy",
        jax_case,
        tensorflow_case,
        pytorch_case,
    ],
)
@pytest.mark.parametrize(
    "method, shape, expected_shapes",
    [
        ("qr", (3, 7, 5), ((3, 7, 5), (3, 5), (3, 5, 5))),
        ("qr:cholesky", (3, 7, 5), ((3, 7, 5), (3, 5), (3, 5, 5))),
        ("lq", (3, 5, 7), ((3, 5, 5), (3, 5), (3, 5, 7))),
        ("lq:cholesky", (3, 5, 7), ((3, 5, 5), (3, 5), (3, 5, 7))),
        ("qr:auto", (3, 7, 5), ((3, 7, 5), (3, 5), (3, 5, 5))),
        ("lq:auto", (3, 5, 7), ((3, 5, 5), (3, 5), (3, 5, 7))),
    ],
)
def test_batch_qr_lq(backend, method, shape, expected_shapes):
    if backend == "autoray.lazy":
        backend = "numpy"
    xp = ar.get_namespace(backend)
    rng = xp.random.default_rng(42)
    x = rng.uniform(size=shape)

    left, s, right = array_split(x, method)
    left_shape, s_shape, right_shape = expected_shapes
    assert left is None or left.shape == left_shape
    assert s is None or s.shape == s_shape
    assert right is None or right.shape == right_shape


@pytest.mark.parametrize(
    "backend", ["numpy", jax_case, tensorflow_case, pytorch_case]
)
@pytest.mark.parametrize("max_bond", [None, 4])
@pytest.mark.parametrize("absorb", ["both", "left", "right", None])
def test_batch_eigh(backend, max_bond, absorb):
    xp = ar.get_namespace(backend)
    rng = xp.random.default_rng(42)
    # build a batch of symmetric (hermitian) matrices: x @ x.T
    a = rng.uniform(size=(3, 6, 6))
    x = a @ xp.swapaxes(a, -2, -1)

    left, s, right = array_split(
        x, method="eigh", max_bond=max_bond, absorb=absorb
    )

    k = 4 if max_bond is not None else 6

    assert left is None or left.shape == (3, 6, k)
    assert s is None or s.shape == (3, k)
    assert right is None or right.shape == (3, k, 6)


def test_eigh_shift():
    x = np.diag([4.0, 1.0, 0.0])
    trace = np.trace(x)

    _, s0, _ = array_split(
        x,
        method="eigh",
        absorb="s",
        cutoff=0.0,
        positive=1,
    )
    _, s_false, _ = array_split(
        x,
        method="eigh",
        absorb="s",
        cutoff=0.0,
        positive=1,
        shift=False,
    )
    _, s_float, _ = array_split(
        x,
        method="eigh",
        absorb="s",
        cutoff=0.0,
        positive=1,
        shift=0.1,
    )
    _, s_true, _ = array_split(
        x,
        method="eigh",
        absorb="s",
        cutoff=0.0,
        positive=1,
        shift=True,
    )

    assert_allclose(s_false, s0)
    assert_allclose(s_float, s0 + 0.1 * trace)
    assert_allclose(s_true, s0 + np.finfo(x.dtype).eps * trace)
