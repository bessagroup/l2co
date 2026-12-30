"""``optstep_to_subopt``: an optimizer's parts plus its handshake.

The name dispatch, popsize, family and transfer ports are
``l2co_optimizers.optimizer_parts``' job and are tested there. What is
l2co's (ADR 0019) is the wrapping: the parts arrive in a ``SubOpt``
unchanged, the handshake comes from :data:`HANDSHAKE_POLICY`, and the
gradient adapter's ``step_fn`` drives a line-search transform.
"""

#                                                                       Modules
# =============================================================================

# Third-party
import jax
import jax.numpy as jnp
import jax.random as jr
import l2co_optimizers
import pytest
from l2co_optimizers import OptimizationStep, optimizer_parts

# Local
import l2co.optimizers
from l2co._src.switching.sub_optimizer import per_member_reader
from l2co.optimizers import (
    CONF_ABSENT,
    CONF_ESTIMATED,
    CONF_EXACT,
    HANDSHAKE_POLICY,
    SubOpt,
    grad_sub_optimizer,
    handshake_policy_for,
    optstep_to_subopt,
    pop_sub_optimizer,
)

from .toy_problems import sphere_problem

#                                                          Authorship & Credits
# =============================================================================
__author__ = "Martin van der Schelling (M.P.vanderSchelling@tudelft.nl)"
__credits__ = ["Martin van der Schelling"]
__status__ = "Stable"
# =============================================================================


@pytest.fixture(scope="module")
def problem():
    return sphere_problem(4)


def _step(name: str, **hyperparameters) -> OptimizationStep:
    return OptimizationStep(optimizer=name, hyperparameters=hyperparameters)


class TestOwnedByL2CO:
    """The switching layer is l2co's, not a re-export (ADR 0019)."""

    @pytest.mark.parametrize(
        "name",
        [
            "SubOpt",
            "optstep_to_subopt",
            "grad_sub_optimizer",
            "pop_sub_optimizer",
            "menu_loss_and_grad",
            "HandshakePolicy",
            "HANDSHAKE_POLICY",
            "handshake_policy_for",
            "population_best",
        ],
    )
    def test_defined_in_switching(self, name):
        assert not hasattr(l2co_optimizers, name)
        obj = getattr(l2co.optimizers, name)
        module = getattr(obj, "__module__", None)
        if module is not None and not isinstance(obj, dict):
            assert module.startswith("l2co._src.switching.")


def test_write_first_step_is_re_exported():
    """rl2co reads the L-BFGS first-step write off the facade."""
    assert l2co.optimizers.write_first_step is l2co_optimizers.write_first_step
    assert "write_first_step" in l2co.optimizers.__all__


class TestGradientWrapping:
    """Gradient parts become a gradient ``SubOpt``."""

    def test_lbfgs(self, problem):
        step = _step("lbfgs", max_linesearch_steps=7)
        sub = optstep_to_subopt(step, **problem)
        parts = optimizer_parts(step, **problem)
        assert isinstance(sub, SubOpt)
        assert sub.is_pop is False
        assert sub.popsize == 1
        assert sub.tell_fn is None
        assert sub.name_hash == parts.name_hash
        assert sub.family == parts.family
        assert sub.max_fevals_per_step == 8
        assert sub.fevals_bound == 8

    def test_step_takes_a_line_searched_step(self, problem):
        # The line search needs the value/grad/value_fn extra args; a
        # plain step_fn call without them would TypeError. A successful
        # step on a quadratic must decrease the loss.
        sub = optstep_to_subopt(_step("lbfgs"), **problem)

        def value_fn(p):
            return jnp.sum(p**2)

        params = jnp.full((4,), 2.0)
        sub_state = sub.init_fn(params, jr.key(0))
        grads = jax.grad(value_fn)(params)
        update, new_state = sub.step_fn(
            grads,
            params,
            sub_state,
            jr.key(1),
            value=value_fn(params),
            grad=grads,
            value_fn=value_fn,
        )
        assert float(value_fn(params + update)) < float(value_fn(params))
        # Line-search transforms bill their true trial count.
        assert int(sub.bill_fevals(sub_state, new_state)) >= 1


class TestPopulationWrapping:
    """Population parts become a population ``SubOpt``."""

    @pytest.mark.parametrize("name", ["cmaes", "differentialevolution"])
    def test_parts_pass_through(self, name, problem):
        step = _step(name)
        sub = optstep_to_subopt(step, **problem)
        parts = optimizer_parts(step, **problem)
        assert sub.is_pop is True
        assert sub.popsize == parts.popsize
        assert sub.own_ask == parts.own_ask
        assert sub.family == parts.family
        assert sub.max_fevals_per_step is None
        params = problem["model"]
        state = sub.init_fn(params, jr.key(0))
        population, state = sub.step_fn(params, state, jr.key(1))
        assert population.shape == (sub.popsize, *params.shape)
        fitness = jax.vmap(problem["loss_fn"])(population)
        sub.tell_fn(state, population, fitness, jr.key(2))


class TestHandshakeAttached:
    """The handshake comes from the table, not from the parts."""

    @pytest.mark.parametrize("name", sorted(HANDSHAKE_POLICY))
    def test_matches_table(self, name, problem):
        hyperparameters = (
            {"learning_rate": 0.01}
            if name in l2co_optimizers.normalized_optax_normal
            else {}
        )
        step = _step(name, **hyperparameters)
        try:
            sub = optstep_to_subopt(step, **problem)
        except ValueError:
            pytest.skip(f"{name} cannot be unpacked into parts")
        policy = handshake_policy_for(step)
        assert sub.opt_state_handshake == policy.opt_state
        assert sub.population_handshake == policy.population


class TestUnresolvableName:
    def test_unregistered_name_raises(self, problem):
        with pytest.raises(ValueError, match="not recognized"):
            optstep_to_subopt(_step("no_such_optimizer"), **problem)


class TestWarmStartReader:
    """``SubOpt`` carries the parts' warm-start reader (ADR 0030)."""

    def test_hand_built_adapters_default_to_absent(self):
        grad = grad_sub_optimizer(
            l2co_optimizers.normalized_optax_normal["adam"](learning_rate=0.1),
            name_hash=0,
        )
        pop = pop_sub_optimizer(
            init_fn=None, ask_fn=None, tell_fn=None, popsize=4, name_hash=1
        )
        assert (
            grad.warm_start_read_fn is l2co_optimizers.read_warm_start_absent
        )
        assert pop.warm_start_read_fn is l2co_optimizers.read_warm_start_absent

    def test_shape_reader_is_copied_and_defaults_to_absent(self, problem):
        """The shape a ``warm`` switch carries (l2co-optimizers ADR 0018)."""
        absent = l2co_optimizers.read_shape_absent
        plain = pop_sub_optimizer(
            init_fn=None, ask_fn=None, tell_fn=None, popsize=4, name_hash=1
        )
        assert plain.shape_read_fn is absent
        for name in ("sepcmaes", "lbfgs"):
            sub = optstep_to_subopt(_step(name), **problem)
            assert sub.shape_read_fn is not absent
        # Parallel runs have a shape each, and a switch carries one.
        several = grad_sub_optimizer(
            l2co_optimizers.normalized_optax_normal["adam"](learning_rate=0.1),
            name_hash=0,
            popsize=2,
            shape_read_fn=lambda state, x: None,
        )
        assert several.shape_read_fn is absent

    def test_gradient_step_reports_absent(self, problem):
        step = _step("lbfgs")
        sub = optstep_to_subopt(step, **problem)
        parts = optimizer_parts(step, **problem)
        assert sub.warm_start_read_fn is parts.warm_start_read_fn

    def test_distribution_es_reads_its_mean_and_shape(self, problem):
        # The parts build a fresh reader per call, so compare what the
        # adapter's reader reports with what the parts' reader reports.
        step = _step("sepcmaes")
        sub = optstep_to_subopt(step, **problem)
        parts = optimizer_parts(step, **problem)
        assert (
            sub.warm_start_read_fn
            is not l2co_optimizers.read_warm_start_absent
        )
        x = problem["model"] + 0.25
        state = sub.init_fn(x, jr.key(0))
        population, state = sub.step_fn(x, state, jr.key(1))
        fitness = jax.vmap(problem["loss_fn"])(population)
        state = sub.tell_fn(state, population, fitness, jr.key(2))
        mean, diag = sub.warm_start_read_fn(state, x)
        want_mean, want_diag = parts.warm_start_read_fn(state, x)
        assert mean.shape == x.shape
        assert bool(jnp.all(jnp.isfinite(mean)))
        assert jnp.array_equal(mean, want_mean)
        assert jnp.array_equal(diag, want_diag)


class TestPerMemberGradient:
    """An ``lbfgs`` step with ``popsize`` m is a gradient ``SubOpt`` of m."""

    M = 3

    def test_popsize_comes_from_the_parts(self, problem):
        step = _step("lbfgs", popsize=self.M, max_linesearch_steps=7)
        sub = optstep_to_subopt(step, **problem)
        assert sub.is_pop is False
        assert sub.popsize == self.M
        assert sub.popsize == optimizer_parts(step, **problem).popsize
        # Every member runs its own line search.
        assert sub.fevals_bound == self.M * 8

    def test_members_step_independently(self, problem):
        sub = optstep_to_subopt(_step("lbfgs", popsize=self.M), **problem)

        def value_fn(p):
            return jnp.sum((p - 0.5) ** 2)

        params = jnp.stack([jnp.full((4,), v) for v in (2.0, -1.0, 0.75)])
        sub_state = sub.init_fn(params, jr.key(0))
        values = jax.vmap(value_fn)(params)
        grads = jax.vmap(jax.grad(value_fn))(params)
        update, new_state = sub.step_fn(
            grads,
            params,
            sub_state,
            jr.key(1),
            value=values,
            grad=grads,
            value_fn=value_fn,
        )
        assert update.shape == params.shape
        after = jax.vmap(value_fn)(params + update)
        assert bool(jnp.all(after < values))
        assert int(sub.bill_fevals(sub_state, new_state)) >= self.M

    def test_scale_reader_returns_scalars(self, problem):
        sub = optstep_to_subopt(_step("lbfgs", popsize=self.M), **problem)
        params = jnp.zeros((self.M, 4))
        sigma, conf = sub.transfer_read_fn(sub.init_fn(params, jr.key(0)))
        assert sigma.shape == ()
        assert conf.shape == ()

    def test_one_member_keeps_the_reader(self):
        def read(state):
            return state, CONF_EXACT

        sub = grad_sub_optimizer(
            l2co_optimizers.normalized_optax_normal["adam"](learning_rate=0.1),
            name_hash=0,
            transfer_read_fn=read,
        )
        assert sub.popsize == 1
        assert sub.transfer_read_fn is read

    def test_popsize_below_one_is_refused(self):
        with pytest.raises(ValueError, match="at least 1"):
            grad_sub_optimizer(
                l2co_optimizers.normalized_optax_normal["adam"](
                    learning_rate=0.1
                ),
                name_hash=0,
                popsize=0,
            )


class TestPerMemberReader:
    """The scale of m members: RMS of those reporting, lowest confidence."""

    @staticmethod
    def _reader():
        return per_member_reader(lambda s: (s["sigma"], s["conf"]))

    def test_rms_and_lowest_confidence_of_reporting_members(self):
        state = {
            "sigma": jnp.array([1.0, 3.0, jnp.nan, 5.0]),
            "conf": jnp.array(
                [CONF_EXACT, CONF_ESTIMATED, CONF_EXACT, CONF_ABSENT]
            ),
        }
        sigma, conf = self._reader()(state)
        assert sigma.shape == ()
        assert float(sigma) == pytest.approx(jnp.sqrt(5.0))
        assert float(conf) == CONF_ESTIMATED

    def test_no_reporting_member_is_absent(self):
        state = {
            "sigma": jnp.array([jnp.nan, 2.0]),
            "conf": jnp.array([CONF_EXACT, CONF_ABSENT]),
        }
        sigma, conf = self._reader()(state)
        assert float(sigma) == 0.0
        assert float(conf) == CONF_ABSENT

    def test_keeps_the_member_dtypes(self):
        state = {
            "sigma": jnp.ones(3, dtype=jnp.float32),
            "conf": jnp.full(3, CONF_EXACT, dtype=jnp.float32),
        }
        sigma, conf = self._reader()(state)
        assert sigma.dtype == jnp.float32
        assert conf.dtype == jnp.float32
