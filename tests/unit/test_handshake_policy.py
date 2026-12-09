"""The shared handshake policy table (``docs/adr/0009``).

The table says which handshake variants an optimizer needs when control
passes to it. It lives in l2co so the rl2co environment and both
deployment wrappers resolve from one source instead of three; these
tests pin the table's contents, the fallback, and the propagation into
``SubOpt.opt_state_handshake`` that lets the wrappers act on it.
"""

#                                                                       Modules
# =============================================================================

# Third-party
import jax.numpy as jnp
import pytest

# Local
from l2co_optimizers import (
    OptimizationStep,
    normalize_key,
    optimizer_mapping,
)

from l2co._src.switching.handshake_policy import (
    OPT_STATE_VARIANTS,
    POPULATION_VARIANTS,
)
from l2co.optimizers import (
    DEFAULT_HANDSHAKE_POLICY,
    DEFAULT_TRANSFER_MODE,
    DEPRECATED_TRANSFER_MODES,
    HANDSHAKE_POLICY,
    TRANSFER_MODES,
    HandshakePolicy,
    handshake_policy_for,
    optstep_to_subopt,
    transfer_mode_index,
    validate_transfer_mode,
)

from .toy_problems import rastrigin_problem

#                                                          Authorship & Credits
# =============================================================================
__author__ = "Martin van der Schelling (M.P.vanderSchelling@tudelft.nl)"
__credits__ = ["Martin van der Schelling"]
__status__ = "Stable"
# =============================================================================


@pytest.fixture(scope="module")
def problem():
    return rastrigin_problem(6)


class TestTable:
    def test_every_entry_names_a_known_variant(self):
        for name, policy in HANDSHAKE_POLICY.items():
            assert policy.population in POPULATION_VARIANTS, name
            assert policy.opt_state in OPT_STATE_VARIANTS, name

    def test_reset_entries_are_lbfgs_and_the_self_evaluating_solvers(self):
        # The whole reason the table exists: L-BFGS curvature and
        # line-search state describe the neighbourhood of an iterate the
        # handshake jumps away from. The solvers that evaluate the
        # objective themselves also keep the iterate itself in their
        # state (l2co-optimizers ADR 0011).
        resets = {
            name
            for name, policy in HANDSHAKE_POLICY.items()
            if policy.opt_state == "reset"
        }
        assert resets == {
            "lbfgs",
            "bfgs",
            "dfp",
            "nonlinearcg",
            "neldermead",
            "lbfgsb",
            "slsqp",
            "trustconstr",
            "ipopt",
        }
        for name in resets:
            assert HANDSHAKE_POLICY[name].population == "best", name

    def test_every_entry_names_a_registered_optimizer(self):
        # Lookup is by exact name, so a row whose name the registry
        # does not know can never apply -- and a misspelt ``reset`` row
        # silently falls back to ``continue``.
        for name in HANDSHAKE_POLICY:
            assert normalize_key(name) == name, name
            optimizer_mapping(name)

    def test_gradient_optimizers_take_best_and_continue(self):
        for name in ("adam", "sgd"):
            assert HANDSHAKE_POLICY[name] == HandshakePolicy(
                "best", "continue"
            )

    def test_population_optimizers_take_best_one_and_continue(self):
        for name in ("sepcmaes", "cmaes", "pso", "shade"):
            assert HANDSHAKE_POLICY[name] == HandshakePolicy(
                "best_one", "continue"
            )


class TestResolution:
    def test_resolves_by_name_or_optimization_step(self):
        assert handshake_policy_for("lbfgs") is HANDSHAKE_POLICY["lbfgs"]
        assert (
            handshake_policy_for(OptimizationStep(optimizer="lbfgs"))
            is HANDSHAKE_POLICY["lbfgs"]
        )

    def test_hyperparameters_do_not_affect_resolution(self):
        # The policy is a property of the algorithm, not its tuning.
        assert (
            handshake_policy_for(
                OptimizationStep(
                    optimizer="adam", hyperparameters={"learning_rate": 10.0}
                )
            )
            is HANDSHAKE_POLICY["adam"]
        )

    @pytest.mark.parametrize("name", ["adamw", "snes"])
    def test_untabulated_optimizer_falls_back(self, name):
        # Both are in the registry but not the table; the registry is
        # extensible, so absence must not raise.
        assert name not in HANDSHAKE_POLICY
        assert handshake_policy_for(name) is DEFAULT_HANDSHAKE_POLICY

    def test_default_is_the_conservative_pair(self):
        assert DEFAULT_HANDSHAKE_POLICY == HandshakePolicy(
            "best_one", "continue"
        )


class TestSubOptPropagation:
    """The wrappers read the policy off ``SubOpt``, not off the name."""

    def test_optstep_to_subopt_carries_the_policy(self, problem):
        lbfgs = optstep_to_subopt(
            OptimizationStep(optimizer="lbfgs"), **problem
        )
        assert lbfgs.opt_state_handshake == "reset"

        cmaes = optstep_to_subopt(
            OptimizationStep(optimizer="sepcmaes"), **problem
        )
        assert cmaes.opt_state_handshake == "continue"

    def test_untabulated_subopt_defaults_to_continue(self, problem):
        snes = optstep_to_subopt(OptimizationStep(optimizer="snes"), **problem)
        assert snes.opt_state_handshake == "continue"

    def test_field_is_static(self, problem):
        # Must contribute no array leaves: the wrappers branch on it at
        # Python trace time.
        import jax

        sub = optstep_to_subopt(OptimizationStep(optimizer="lbfgs"), **problem)
        assert jax.tree.leaves(sub) == []


class TestTransferModes:
    def test_modes_are_full_cold_and_warm(self):
        # Switch-level transfer mode (issue #117, ADR 0031): ``full`` is
        # today's handshake, ``cold`` a cold start of the incoming
        # optimizer, ``warm`` the richer transfer state.
        assert TRANSFER_MODES == ("full", "cold", "warm")

    @pytest.mark.parametrize("mode", ["Full", "", "sigma", "COLD"])
    def test_unknown_mode_is_rejected_naming_the_valid_ones(self, mode):
        with pytest.raises(ValueError, match=r"'full'.*'cold'.*'warm'"):
            validate_transfer_mode(mode)

    @pytest.mark.parametrize("mode", TRANSFER_MODES)
    def test_a_current_name_validates_to_itself(self, mode):
        assert validate_transfer_mode(mode) == mode

    def test_none_is_a_deprecated_alias_of_cold(self):
        # Stored rows and saved configurations name the cold mode
        # ``none``: they still load, for one release, with a warning.
        assert DEPRECATED_TRANSFER_MODES == {"none": "cold"}
        with pytest.warns(DeprecationWarning, match="'none'.*'cold'"):
            assert validate_transfer_mode("none") == "cold"

    def test_default_mode_is_full(self):
        # ``full`` is today's behaviour; every caller that accepts a
        # mode defaults to it so existing trajectories are unchanged.
        assert DEFAULT_TRANSFER_MODE == "full"

    def test_mode_index_is_the_position_in_the_enum(self):
        # The rl2co env carries the mode as a traced per-switch int; the
        # code is the mode's position in TRANSFER_MODES, so new modes
        # append and never renumber existing ones: ``cold`` keeps the
        # code ``none`` had.
        assert transfer_mode_index("full") == 0
        assert transfer_mode_index("cold") == 1
        assert transfer_mode_index("warm") == 2
        assert [transfer_mode_index(m) for m in TRANSFER_MODES] == list(
            range(len(TRANSFER_MODES))
        )

    def test_mode_index_of_the_deprecated_alias_is_colds(self):
        with pytest.warns(DeprecationWarning):
            assert transfer_mode_index("none") == 1

    def test_mode_index_rejects_unknown_names(self):
        with pytest.raises(ValueError, match=r"'full'.*'cold'"):
            transfer_mode_index("hot")

    def test_non_string_mode_is_a_type_error_pointing_at_the_index(self):
        # A traced/array mode is an int code, not a name: say so instead
        # of reporting it as an unknown name.
        with pytest.raises(TypeError, match="transfer_mode_index"):
            validate_transfer_mode(jnp.int32(1))
