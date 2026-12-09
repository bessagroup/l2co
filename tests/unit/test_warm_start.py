"""The warm-start variants for a switch into L-BFGS (``docs/adr/0030``).

These tests pin the l2co half: the names, the validation a row goes
through, which incoming optimizers a variant reaches, the schedule-name
suffix, and the two pure helpers. One class per variant, plus the
configuration.
"""

#                                                                       Modules
# =============================================================================

# Third-party
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from l2co_optimizers import OptimizationStep

# Local
from l2co.optimizers import (
    DEFAULT_WARM_START,
    DEFAULT_WARM_START_M,
    WARM_START_TARGETS,
    WARM_STARTS,
    top_m_population,
    validate_warm_start,
    warm_start_for,
    warm_start_point,
    warm_start_suffix,
)

#                                                          Authorship & Credits
# =============================================================================
__author__ = "Martin van der Schelling (M.P.vanderSchelling@tudelft.nl)"
__credits__ = ["Martin van der Schelling"]
__status__ = "Experimental"
# =============================================================================


class TestConfiguration:
    def test_names_are_pinned(self):
        # Append-only: sweeps and schedule names spell these.
        assert WARM_STARTS == (
            "best",
            "mean",
            "top_m",
            "sigma_step",
            "diag_step",
        )
        assert DEFAULT_WARM_START == "best"
        assert DEFAULT_WARM_START_M == 4
        assert WARM_START_TARGETS == frozenset({"lbfgs"})

    @pytest.mark.parametrize("variant", WARM_STARTS)
    def test_every_variant_is_valid_under_full(self, variant):
        assert validate_warm_start(variant) == variant
        assert validate_warm_start(variant, "full", 2) == variant

    def test_unknown_variant_raises(self):
        with pytest.raises(ValueError, match="one of"):
            validate_warm_start("centroid")

    def test_non_str_variant_raises(self):
        with pytest.raises(TypeError):
            validate_warm_start(1)

    @pytest.mark.parametrize("m", [0, -3])
    def test_m_below_one_raises(self, m):
        with pytest.raises(ValueError, match="at least 1"):
            validate_warm_start("top_m", m=m)

    @pytest.mark.parametrize("m", [True, 2.0, "4"])
    def test_non_int_m_raises(self, m):
        with pytest.raises(TypeError):
            validate_warm_start("best", m=m)

    @pytest.mark.parametrize("mode", ["cold", "warm"])
    def test_cold_and_warm_switches_accept_only_best(self, mode):
        assert validate_warm_start("best", mode) == "best"
        for variant in WARM_STARTS[1:]:
            with pytest.raises(ValueError, match="transfer_mode='full'"):
                validate_warm_start(variant, mode)

    def test_the_deprecated_none_is_cold(self):
        with pytest.warns(DeprecationWarning):
            assert validate_warm_start("best", "none") == "best"
        with (
            pytest.warns(DeprecationWarning),
            pytest.raises(ValueError, match="a cold switch"),
        ):
            validate_warm_start("mean", "none")

    def test_unknown_transfer_mode_raises(self):
        with pytest.raises(ValueError):
            validate_warm_start("best", "hot")

    @pytest.mark.parametrize("variant", WARM_STARTS)
    def test_applies_to_lbfgs_only(self, variant):
        assert warm_start_for("lbfgs", variant) == variant
        step = OptimizationStep(optimizer="lbfgs")
        assert warm_start_for(step, variant) == variant
        for other in ("adam", "sepcmaes", "bfgs", "unregistered"):
            assert warm_start_for(other, variant) == DEFAULT_WARM_START

    def test_warm_start_for_validates(self):
        with pytest.raises(ValueError):
            warm_start_for("lbfgs", "centroid")

    def test_suffixes(self):
        # The default keeps every existing schedule name unchanged.
        assert warm_start_suffix("best") == ""
        assert warm_start_suffix("mean") == "_ws-mean"
        assert warm_start_suffix("top_m") == "_ws-top4"
        assert warm_start_suffix("top_m", m=8) == "_ws-top8"
        assert warm_start_suffix("sigma_step") == "_ws-sigma_step"
        assert warm_start_suffix("diag_step") == "_ws-diag_step"

    def test_suffixes_are_distinct(self):
        names = [warm_start_suffix(v) for v in WARM_STARTS]
        assert len(set(names)) == len(names)


class TestMean:
    def test_finite_mean_is_used(self):
        best = jnp.array([1.0, 2.0])
        mean = jnp.array([0.5, -0.5])
        np.testing.assert_array_equal(warm_start_point(best, mean), mean)

    @pytest.mark.parametrize("bad", [jnp.nan, jnp.inf])
    def test_non_finite_mean_falls_back_to_best(self, bad):
        best = jnp.array([1.0, 2.0])
        mean = jnp.array([0.5, bad])
        np.testing.assert_array_equal(warm_start_point(best, mean), best)

    def test_pytree_falls_back_as_a_whole(self):
        # One bad leaf means the mean is unusable: mixing leaves of the
        # mean and the best point would be a point nobody proposed.
        best = {"a": jnp.ones(2), "b": jnp.zeros(3)}
        mean = {"a": jnp.full(2, 5.0), "b": jnp.array([1.0, jnp.nan, 1.0])}
        out = warm_start_point(best, mean)
        np.testing.assert_array_equal(out["a"], best["a"])
        np.testing.assert_array_equal(out["b"], best["b"])

    def test_jits(self):
        best = jnp.array([1.0, 2.0])
        mean = jnp.array([0.5, -0.5])
        out = jax.jit(warm_start_point)(best, mean)
        np.testing.assert_array_equal(out, mean)


class TestTopM:
    def test_m_best_in_ascending_order(self):
        population = jnp.arange(10.0).reshape(5, 2)
        fitness = jnp.array([3.0, 1.0, 4.0, 0.5, 9.0])
        out = top_m_population(population, fitness, 3)
        np.testing.assert_array_equal(out, population[jnp.array([3, 1, 0])])

    def test_nan_padding_ranks_last(self):
        population = jnp.array([[0.0], [1.0], [jnp.nan], [jnp.nan]])
        fitness = jnp.array([2.0, 1.0, jnp.nan, jnp.nan])
        out = top_m_population(population, fitness, 2)
        np.testing.assert_array_equal(out, jnp.array([[1.0], [0.0]]))

    def test_ties_keep_order(self):
        population = jnp.arange(4.0)[:, None]
        fitness = jnp.array([1.0, 0.0, 1.0, 0.0])
        out = top_m_population(population, fitness, 4)
        np.testing.assert_array_equal(out[:, 0], jnp.array([1, 3, 0, 2]))

    def test_pytree_rows_stay_together(self):
        population = {"a": jnp.arange(3.0), "b": jnp.arange(6.0).reshape(3, 2)}
        fitness = jnp.array([2.0, 0.0, 1.0])
        out = top_m_population(population, fitness, 2)
        np.testing.assert_array_equal(out["a"], jnp.array([1.0, 2.0]))
        np.testing.assert_array_equal(
            out["b"], jnp.array([[2.0, 3.0], [4.0, 5.0]])
        )

    @pytest.mark.parametrize("m", [0, 6])
    def test_m_out_of_range_raises(self, m):
        with pytest.raises(ValueError, match="1 <= m"):
            top_m_population(jnp.zeros((5, 2)), jnp.zeros(5), m)

    def test_jits_with_static_m(self):
        population = jnp.arange(10.0).reshape(5, 2)
        fitness = jnp.array([3.0, 1.0, 4.0, 0.5, 9.0])
        out = jax.jit(top_m_population, static_argnums=2)(
            population, fitness, 2
        )
        np.testing.assert_array_equal(out, population[jnp.array([3, 1])])


class TestScaledStep:
    # The scaled first step changes L-BFGS itself, so its behaviour is
    # tested in l2co-optimizers. Here only the configuration side.
    @pytest.mark.parametrize("variant", ["sigma_step", "diag_step"])
    def test_selectable_for_lbfgs_only(self, variant):
        assert warm_start_for("lbfgs", variant) == variant
        assert warm_start_for("adam", variant) == "best"
