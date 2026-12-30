"""Unit tests for the L2CO strategy wrapper
(:func:`l2co.optimization.l2co_population_strategy`).

Three layers (see ``docs/adr/0002``):

* **Fire equivalence** — the construction-time stage-0 fire matches
  the eager ``predict_stage0``, and the in-graph stage-1 fire matches
  the eager ``predict_stage1`` on the identical trajectory (the
  permanent equivalence contract with the relocated eager driver in
  l2co_experiments).
* **Wrapper behaviour** — mirroring rl2co's ``test_evosax_wrapper``
  battery: evosax surface, init seeding, one generation, NaN
  padding, grads kwarg, plus the L2CO-specific single-fire /
  handshake / trajectory-buffer semantics.
* **Bridge** — ``l2co_population_based_fn``'s no-eval ``init_fn``
  and one real ask-eval-tell ``step_fn`` generation with the dynamic
  history hash.

Determinism trick: the stage-0 / stage-1 networks' final linear
layer is overwritten with zero weights and a one-hot bias, forcing
the argmax to a chosen menu index regardless of input.
"""

import dataclasses
import platform

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import optax
import pytest
from l2co_tasks import create_bbob_task

from l2co import (
    EquinoxStage0Model,
    EquinoxStage1Model,
    FeatureProcessor,
    L2COModel,
    MixedEmbedding,
    OptimizationStep,
)
from l2co._src.meta_optimizer import L2COUpdateClass
from l2co._src.meta_optimizer import l2co_population_based_fn
from l2co._src.strategy_wrapper import (
    State,
    _l2co_population_strategy,
    l2co_population_strategy,
)
from l2co.models import MLP, LSTM_Encoder
from l2co.optimizers import (
    CONF_ABSENT,
    WARM_ARCHIVE_MIN,
    TransferBundle,
    build_warm_bundle,
    grad_sub_optimizer,
    warm_handshake,
)
from l2co.sampling import normal_sampling

MAX_ITERATIONS = 8
T = 0.5  # switch generation = 4
# Synthetic per-generation losses must sit ABOVE the task's
# global_min (sphere seed 0: 602.75): traj_and_stair takes
# log(loss - global_min), so smaller values give NaN logits and
# argmax degenerates to slot 0 regardless of the forced bias.
LOSS_BASE = 700.0

SEPCMAES = OptimizationStep(optimizer="sepcmaes")
ADAM = OptimizationStep(
    optimizer="adam", hyperparameters={"learning_rate": 0.03}
)
MENU = (SEPCMAES, ADAM)
CMAES = OptimizationStep(optimizer="cma_es")
LBFGS = OptimizationStep(optimizer="lbfgs")
SIMPLE_GA = OptimizationStep(optimizer="simple_ga")


def _task():
    return create_bbob_task(fn_name="sphere", seed=0, dimensionality=2)


def _force_choice(mlp: MLP, idx: int) -> MLP:
    """Zero the final layer's weights and one-hot its bias.

    Makes ``argmax(logits)`` equal ``idx`` for every input, so tests
    control which menu entry a fire picks.
    """
    last = mlp.model.layers[-1]
    forced_weight = jnp.zeros_like(last.weight)
    forced_bias = jnp.zeros_like(last.bias).at[idx].set(10.0)
    return eqx.tree_at(
        lambda m: (m.model.layers[-1].weight, m.model.layers[-1].bias),
        mlp,
        (forced_weight, forced_bias),
    )


def _make_model(stage0_idx: int, stage1_idx: int, menu=MENU) -> L2COModel:
    """Build a tiny L2COModel whose two fires are forced to the
    given menu indices."""
    key = jr.key(7)
    k_s0, k_enc, k_task, k_opt, k_mlp = jr.split(key, 5)

    fp_task = FeatureProcessor.init(schema={"dimensionality": "continuous"})
    fp_opt = FeatureProcessor.init(
        schema={"optimizer": [step.name for step in menu]}
    )

    stage0_mlp = _force_choice(
        MLP.init(
            in_size=1, out_size=len(menu), width_size=8, depth=1, key=k_s0
        ),
        stage0_idx,
    )
    stage0 = EquinoxStage0Model.init(
        feature_processor_task=fp_task,
        model=stage0_mlp,
        optimizers=list(menu),
    )

    history_encoder = LSTM_Encoder(
        in_size=2, hidden_size=8, out_size=8, key=k_enc
    )
    me_task = MixedEmbedding.from_feature_processor(
        feature_processor=fp_task, embed_dim=4, output_dim=8, key=k_task
    )
    me_opt = MixedEmbedding.from_feature_processor(
        feature_processor=fp_opt, embed_dim=4, output_dim=8, key=k_opt
    )
    stage1_mlp = _force_choice(
        MLP.init(
            in_size=8 * 2 + 8,
            out_size=len(menu),
            width_size=8,
            depth=1,
            key=k_mlp,
        ),
        stage1_idx,
    )
    stage1 = EquinoxStage1Model(
        feature_processor_task=fp_task,
        feature_processor_optimizer=fp_opt,
        mixed_embedding_task=me_task,
        mixed_embedding_optimizer=me_opt,
        history_encoder=history_encoder,
        model=stage1_mlp,
        optimizers=list(menu),
    )
    return L2COModel(stage0_model=stage0, stage1_model=stage1)


def _make_strategy(stage0_idx=0, stage1_idx=0, t=T, task=None):
    task = task if task is not None else _task()
    return (
        l2co_population_strategy(
            model=_make_model(stage0_idx, stage1_idx),
            task=task,
            sampler=normal_sampling,
            t=t,
            max_iterations=MAX_ITERATIONS,
        ),
        task,
    )


def _initial_state(strategy, fitness=None):
    task = _task()
    template = eqx.filter(task.model, eqx.is_inexact_array)
    population = normal_sampling(jr.key(0), template, strategy.population_size)
    if fitness is None:
        fitness = jnp.full((strategy.population_size,), jnp.nan)
    return (
        population,
        strategy.init(jr.key(1), population, fitness, strategy.default_params),
    )


def _zero_grads(population):
    return jax.tree.map(jnp.zeros_like, population)


def _run_generations(
    strategy, state, fitness_per_gen, start_key=100, value_fn=None
):
    """Drive ``len(fitness_per_gen)`` ask/tell cycles with synthetic
    per-generation fitness vectors; returns the final state."""
    for g, fitness in enumerate(fitness_per_gen):
        key = jr.key(start_key + g)
        population, state = strategy.ask(key, state, strategy.default_params)
        state, _ = strategy.tell(
            jr.key(start_key + 50 + g),
            population,
            fitness,
            state,
            strategy.default_params,
            grads=_zero_grads(population),
            value_fn=value_fn,
        )
    return state


#                                                                 Construction
# =============================================================================


class TestConstruction:
    def test_exposes_evosax_surface(self):
        strategy, _ = _make_strategy()
        assert hasattr(strategy, "init")
        assert hasattr(strategy, "ask")
        assert hasattr(strategy, "tell")
        assert strategy.default_params is not None
        # sepcmaes popsize dominates adam's 1.
        assert strategy.population_size == strategy.sub_optimizers[0].popsize
        assert strategy.switch_generation == round(T * MAX_ITERATIONS)

    def test_stage0_fire_matches_eager_predict(self):
        for idx in (0, 1):
            strategy, task = _make_strategy(stage0_idx=idx)
            model = _make_model(idx, 0)
            expected = model.predict_stage0(task_features=task.tag)
            assert strategy.stage0_idx == MENU.index(expected) == idx

    def test_swapped_model_constructs(self):
        # The explicit swap_optimizers list of the "l2co" registry
        # path goes through L2COModel.swap_optimizers, which relies on
        # FeatureProcessor.swap_names (restored after being lost in
        # the module-structure refactor).
        model = _make_model(0, 0).swap_optimizers(list(MENU))
        strategy = l2co_population_strategy(
            model=model,
            task=_task(),
            sampler=normal_sampling,
            t=T,
            max_iterations=MAX_ITERATIONS,
        )
        assert strategy.population_size >= 1

    def test_requires_global_min(self):
        from l2co_tasks import Task

        task = _task()
        no_min = Task(
            model=task.model,
            loss_fn=task.loss_fn,
            global_min=None,
            pass_rng=task.pass_rng,
            has_aux=task.has_aux,
            dataset=task.dataset,
            tag=task.tag,
        )
        with pytest.raises(ValueError, match="global_min"):
            l2co_population_strategy(
                model=_make_model(0, 0),
                task=no_min,
                sampler=normal_sampling,
                t=T,
                max_iterations=MAX_ITERATIONS,
            )

    def test_rejects_zero_switch_generation(self):
        with pytest.raises(ValueError, match="switch generation"):
            _make_strategy(t=0.0)

    def test_rejects_stage0_choice_outside_menu(self):
        model = _make_model(0, 0)
        # Stage-0 predicts from its own list; make it disjoint from
        # the stage-1 menu.
        alien = OptimizationStep(optimizer="pso")
        stage0 = eqx.tree_at(
            lambda m: m.stage0_model.optimizers,
            model,
            [alien, alien],
            is_leaf=lambda x: isinstance(x, list),
        )
        with pytest.raises(ValueError, match="not in the stage-1 menu"):
            l2co_population_strategy(
                model=stage0,
                task=_task(),
                sampler=normal_sampling,
                t=T,
                max_iterations=MAX_ITERATIONS,
            )

    def test_rejects_gradient_entry_with_members(self):
        # The wrapper steps a gradient optimizer on row 0 only, so m
        # parallel L-BFGS runs (ADR 0030) are refused, not run wrong.
        members = OptimizationStep(
            optimizer="lbfgs", hyperparameters={"popsize": 3}
        )
        with pytest.raises(ValueError, match="popsize 3"):
            l2co_population_strategy(
                model=_make_model(0, 0, menu=(SEPCMAES, members)),
                task=_task(),
                sampler=normal_sampling,
                t=T,
                max_iterations=MAX_ITERATIONS,
            )

    def test_rejects_logit_head_menu_mismatch(self):
        model = _make_model(0, 0)
        wide_mlp = MLP.init(
            in_size=8 * 2 + 8,
            out_size=len(MENU) + 1,
            width_size=8,
            depth=1,
            key=jr.key(3),
        )
        bad = eqx.tree_at(lambda m: m.stage1_model.model, model, wide_mlp)
        with pytest.raises(ValueError, match="does not match the menu"):
            l2co_population_strategy(
                model=bad,
                task=_task(),
                sampler=normal_sampling,
                t=T,
                max_iterations=MAX_ITERATIONS,
            )

    def test_rejects_untraceable_stage1(self):
        import numpy as np

        model = _make_model(0, 0)

        class _EagerMLP(MLP):
            def __call__(self, x):
                # np.asarray on a tracer raises — stands in for any
                # non-traceable (e.g. sklearn-backed) stage-1 head.
                return jnp.asarray(np.asarray(x).sum(axis=-1, keepdims=True))

        eager = _EagerMLP(model=model.stage1_model.model.model)
        bad = eqx.tree_at(lambda m: m.stage1_model.model, model, eager)
        with pytest.raises(ValueError, match="not traceable"):
            l2co_population_strategy(
                model=bad,
                task=_task(),
                sampler=normal_sampling,
                t=T,
                max_iterations=MAX_ITERATIONS,
            )


#                                                             Init and ask/tell
# =============================================================================


class TestInitAskTell:
    def test_init_with_nan_fitness_seeds_inf_best(self):
        strategy, _ = _make_strategy()
        population, state = _initial_state(strategy)
        assert isinstance(state, State)
        assert int(state.generation_counter) == 0
        assert not bool(state.fired)
        assert jnp.isinf(state.best_fitness)
        # Sub-optimizers initialise around population[0] (old-path
        # semantics): the best candidate of an all-NaN fitness.
        slot0 = jax.tree.map(lambda x: x[0], population)
        assert jnp.allclose(
            jax.tree.leaves(state.best_solution)[0],
            jax.tree.leaves(slot0)[0],
        )

    def test_init_with_real_fitness_seeds_best(self):
        strategy, _ = _make_strategy()
        n = strategy.population_size
        fitness = jnp.arange(n, dtype=float) + 3.0
        _, state = _initial_state(strategy, fitness)
        assert float(state.best_fitness) == 3.0

    def test_init_rejects_wrong_leading_axis(self):
        strategy, _ = _make_strategy()
        task = _task()
        template = eqx.filter(task.model, eqx.is_inexact_array)
        population = normal_sampling(
            jr.key(0), template, strategy.population_size + 1
        )
        fitness = jnp.zeros((strategy.population_size + 1,))
        with pytest.raises(ValueError, match="leading axis"):
            strategy.init(
                jr.key(1), population, fitness, strategy.default_params
            )

    def test_one_generation_monotone_best(self):
        strategy, _ = _make_strategy()
        n = strategy.population_size
        _, state = _initial_state(strategy, jnp.arange(n, dtype=float))
        population, state = strategy.ask(
            jr.key(2), state, strategy.default_params
        )
        worse = jnp.full((n,), 1000.0)
        new_state, metrics = strategy.tell(
            jr.key(3),
            population,
            worse,
            state,
            strategy.default_params,
            grads=_zero_grads(population),
        )
        assert int(new_state.generation_counter) == 1
        assert float(new_state.best_fitness) <= float(state.best_fitness)
        assert int(metrics["active_opt_idx"]) == strategy.stage0_idx
        assert not bool(metrics["fired"])

    def test_grad_active_pads_population_with_nan(self):
        strategy, _ = _make_strategy(stage0_idx=1)  # adam active
        _, state = _initial_state(strategy)
        population, _ = strategy.ask(jr.key(2), state, strategy.default_params)
        leaf = jax.tree.leaves(population)[0]
        assert jnp.isfinite(leaf[0]).all()
        assert jnp.isnan(leaf[1:]).all()

    def test_grad_step_moves_iterate(self):
        strategy, _ = _make_strategy(stage0_idx=1)  # adam active
        n = strategy.population_size
        population0, state = _initial_state(strategy)
        population, state = strategy.ask(
            jr.key(2), state, strategy.default_params
        )
        fitness = jnp.full((n,), jnp.nan).at[0].set(5.0)
        grads = jax.tree.map(jnp.ones_like, population)
        new_state, _ = strategy.tell(
            jr.key(3),
            population,
            fitness,
            state,
            strategy.default_params,
            grads=grads,
        )
        old0 = jax.tree.leaves(population)[0][0]
        new0 = jax.tree.leaves(new_state.population)[0][0]
        assert jnp.isfinite(new0).all()
        assert not jnp.allclose(old0, new0)
        # Post-step fitness is all-NaN (point not re-evaluated).
        assert jnp.isnan(new_state.fitness).all()

    def test_grad_step_forwards_value_without_value_fn(self):
        # A solver that evaluates the objective itself reads the loss at
        # the iterate from ``value`` (l2co-optimizers ADR 0011), so the
        # grad branch forwards it even when no ``value_fn`` is given.
        strategy, _ = _make_strategy(stage0_idx=1)  # adam slot active

        def update(updates, state, params=None, *, value=None, grad=None, **_):
            if value is None or grad is None:
                raise ValueError("value/grad not forwarded")
            # Move by exactly -value, so the new point shows what arrived.
            return jax.tree.map(
                lambda g: jnp.full_like(g, -value), grad
            ), state

        probe = grad_sub_optimizer(
            optax.GradientTransformationExtraArgs(
                lambda _: optax.EmptyState(), update
            ),
            name_hash=strategy.sub_optimizers[1].name_hash,
        )
        strategy = dataclasses.replace(
            strategy, sub_optimizers=(strategy.sub_optimizers[0], probe)
        )
        n = strategy.population_size
        _, state = _initial_state(strategy)
        population, state = strategy.ask(
            jr.key(2), state, strategy.default_params
        )
        fitness = jnp.full((n,), jnp.nan).at[0].set(5.0)
        new_state, _ = strategy.tell(
            jr.key(3),
            population,
            fitness,
            state,
            strategy.default_params,
            grads=jax.tree.map(jnp.ones_like, population),
        )
        old0 = jax.tree.leaves(population)[0][0]
        new0 = jax.tree.leaves(new_state.population)[0][0]
        np.testing.assert_allclose(new0, old0 - 5.0)

    def test_tell_without_grads_raises_when_menu_has_grad_opt(self):
        strategy, _ = _make_strategy()
        n = strategy.population_size
        _, state = _initial_state(strategy)
        population, state = strategy.ask(
            jr.key(2), state, strategy.default_params
        )
        with pytest.raises(ValueError, match="grads"):
            strategy.tell(
                jr.key(3),
                population,
                jnp.zeros((n,)),
                state,
                strategy.default_params,
                grads=None,
            )


#                                                           Single-fire + fire
# =============================================================================


class TestStage1Fire:
    def _fitnesses(self, strategy, values):
        """Per-generation full-width fitness vectors from scalars.

        The active stage-0 optimizer here is sepcmaes with popsize ==
        population_size, so every slot is populated: candidate i of
        generation g gets ``values[g] + 0.1 * i``.
        """
        n = strategy.population_size
        return [v + 0.1 * jnp.arange(n, dtype=float) for v in values]

    def test_fire_matches_eager_predict_stage1(self):
        for stage1_idx in (0, 1):
            strategy, task = _make_strategy(
                stage0_idx=0, stage1_idx=stage1_idx
            )
            model = _make_model(0, stage1_idx)
            sg = strategy.switch_generation
            values = [LOSS_BASE + v for v in (10.0, 8.0, 9.0, 7.0)][:sg]
            assert len(values) == sg

            _, state = _initial_state(strategy)
            state = self._fire_state(strategy, state, values)

            # The wrapper recorded exactly the per-generation
            # aggregates the eager path would have computed.
            fits = self._fitnesses(strategy, values)
            expected_mean = jnp.array([f.mean() for f in fits])
            expected_min = jnp.array([f.min() for f in fits])
            assert jnp.allclose(state.traj_mean, expected_mean)
            assert jnp.allclose(state.traj_min, expected_min)

            # And the in-graph fire picked what the eager
            # predict_stage1 picks on the identical trajectory.
            expected_step = model.predict_stage1(
                task_features=task.tag,
                optimizer_features={"optimizer": MENU[0].name},
                x_output_mean=expected_mean,
                x_output_min=expected_min,
                global_min=task.global_min,
            )
            assert bool(state.fired)
            assert MENU[int(state.active_opt_idx)] == expected_step
            assert int(state.active_opt_idx) == stage1_idx

    def _fire_state(self, strategy, state, values):
        """Run ``switch_generation`` synthetic generations, then the
        firing ask; returns the post-fire state."""
        state = _run_generations(
            strategy, state, self._fitnesses(strategy, values)
        )
        assert int(state.generation_counter) == strategy.switch_generation
        assert not bool(state.fired)
        _, state = strategy.ask(jr.key(999), state, strategy.default_params)
        return state

    def test_switching_fire_emits_best_one_handshake_and_resets(self):
        # stage-0 = adam (idx 1), stage-1 forced to sepcmaes (idx 0).
        strategy, _ = _make_strategy(stage0_idx=1, stage1_idx=0)
        n = strategy.population_size
        _, state = _initial_state(strategy)
        # adam popsize 1: only slot 0 evaluated per generation.
        values = [LOSS_BASE + v for v in (5.0, 4.0, 6.0, 3.0)][
            : strategy.switch_generation
        ]
        fits = [jnp.full((n,), jnp.nan).at[0].set(v) for v in values]
        state = _run_generations(strategy, state, fits)
        old_sub_state_0 = state.sub_states[0]

        population, state = strategy.ask(
            jr.key(999), state, strategy.default_params
        )
        assert bool(state.fired)
        assert int(state.active_opt_idx) == 0
        # best_one: slot 0 is the best-so-far, remaining sepcmaes
        # slots are finite sampler draws.
        leaf = jax.tree.leaves(population)[0]
        best_leaf = jax.tree.leaves(state.best_solution)[0]
        assert jnp.allclose(leaf[0], best_leaf)
        assert jnp.isfinite(leaf[1:]).all()
        # reset_opt_state: the incoming sub-optimizer's state changed.
        changed = jax.tree.map(
            lambda a, b: not jnp.array_equal(a, b),
            jax.tree.leaves(old_sub_state_0),
            jax.tree.leaves(state.sub_states[0]),
        )
        assert any(jax.tree.leaves(changed))

    def test_same_optimizer_fire_continues_without_handshake(self):
        strategy, _ = _make_strategy(stage0_idx=0, stage1_idx=0)
        _, state = _initial_state(strategy)
        values = [LOSS_BASE + v for v in (5.0, 4.0, 6.0, 3.0)][
            : strategy.switch_generation
        ]
        state = self._fire_state(strategy, state, values)
        assert int(state.active_opt_idx) == 0
        # No handshake: the emitted population is the ES's own ask,
        # not best_one — checked via the *next* ask after the firing
        # one in the calling helper; here it suffices that the fire
        # left the active index unchanged and the state marked fired.

    def test_fire_happens_at_most_once(self):
        strategy, _ = _make_strategy(stage0_idx=0, stage1_idx=1)
        n = strategy.population_size
        _, state = _initial_state(strategy)
        values = [LOSS_BASE + v for v in (5.0, 4.0, 6.0, 3.0)][
            : strategy.switch_generation
        ]
        state = self._fire_state(strategy, state, values)
        assert int(state.active_opt_idx) == 1
        # Keep going: more asks must not re-fire or change the choice.
        for k in range(3):
            population, state = strategy.ask(
                jr.key(2000 + k), state, strategy.default_params
            )
            state, _ = strategy.tell(
                jr.key(3000 + k),
                population,
                jnp.full((n,), jnp.nan).at[0].set(LOSS_BASE + 1.0 + k),
                state,
                strategy.default_params,
                grads=_zero_grads(population),
            )
            assert int(state.active_opt_idx) == 1
            assert bool(state.fired)

    def test_trajectory_buffers_freeze_after_fire(self):
        strategy, _ = _make_strategy(stage0_idx=0, stage1_idx=1)
        n = strategy.population_size
        _, state = _initial_state(strategy)
        values = [LOSS_BASE + v for v in (5.0, 4.0, 6.0, 3.0)][
            : strategy.switch_generation
        ]
        state = self._fire_state(strategy, state, values)
        frozen_mean = state.traj_mean
        population, state = strategy.ask(
            jr.key(555), state, strategy.default_params
        )
        state, _ = strategy.tell(
            jr.key(556),
            population,
            jnp.full((n,), jnp.nan).at[0].set(LOSS_BASE + 0.5),
            state,
            strategy.default_params,
            grads=_zero_grads(population),
        )
        assert jnp.array_equal(state.traj_mean, frozen_mean)

    def test_t_one_never_fires_within_budget(self):
        strategy, _ = _make_strategy(stage0_idx=0, stage1_idx=1, t=1.0)
        assert strategy.switch_generation == MAX_ITERATIONS
        _, state = _initial_state(strategy)
        n = strategy.population_size
        fits = [
            10.0 - g + 0.1 * jnp.arange(n, dtype=float)
            for g in range(MAX_ITERATIONS)
        ]
        state = _run_generations(strategy, state, fits)
        assert not bool(state.fired)
        assert int(state.active_opt_idx) == 0


#                                                Evaluation budget (l2co#128)
# =============================================================================


def _make_eval_strategy(max_evaluations, t=T, stage0_idx=0, stage1_idx=1):
    """The strategy as the meta-optimizer builds it: switch by evaluations."""
    task = _task()
    strategy = _l2co_population_strategy(
        model=_make_model(stage0_idx, stage1_idx),
        task=task,
        sampler=normal_sampling,
        t=t,
        max_evaluations=max_evaluations,
    )
    return strategy, task


def _sep_fitness(strategy, value):
    """Full-width fitness for one sepcmaes generation (menu slot 0)."""
    n = strategy.population_size
    return value + 0.1 * jnp.arange(n, dtype=float)


class TestEvaluationBudget:
    def test_total_fevals_counts_each_generations_evaluations(self):
        strategy, _ = _make_eval_strategy(max_evaluations=1000)
        sep_popsize = strategy.sub_optimizers[0].popsize
        _, state = _initial_state(strategy)
        assert int(state.total_fevals) == 0
        state = _run_generations(
            strategy,
            state,
            [_sep_fitness(strategy, LOSS_BASE + g) for g in range(3)],
        )
        assert int(state.total_fevals) == 3 * sep_popsize

    def test_fires_at_first_ask_once_t_of_the_evaluations_are_spent(self):
        # B = 50, t = 0.5: stage-1 fires once 25 evaluations are spent,
        # not after round(t * B) = 25 generations.
        strategy, _ = _make_eval_strategy(max_evaluations=50, t=0.5)
        sep_popsize = strategy.sub_optimizers[0].popsize
        assert sep_popsize > 1
        generations_to_spend_25 = -(-25 // sep_popsize)
        _, state = _initial_state(strategy)
        for g in range(generations_to_spend_25):
            population, state = strategy.ask(
                jr.key(100 + g), state, strategy.default_params
            )
            assert not bool(state.fired)
            state, _ = strategy.tell(
                jr.key(150 + g),
                population,
                _sep_fitness(strategy, LOSS_BASE + 10.0 - g),
                state,
                strategy.default_params,
                grads=_zero_grads(population),
            )
        assert int(state.total_fevals) >= 25
        _, state = strategy.ask(jr.key(999), state, strategy.default_params)
        assert bool(state.fired)
        assert int(state.active_opt_idx) == 1

    def test_stage1_sees_the_training_grid_length_up_to_t(self):
        # Stage-1 was trained on histories nearest-resampled onto the
        # BUDGET_STEPS grid and cut at t (DataLoader.select_t). Under an
        # evaluation budget it sees that many points, whatever the
        # number of generations; the raw buffer holds round(t * B).
        import xarray as xr

        from l2co._src.databank.layout import BUDGET_STEPS
        from l2co._src.naming import BUDGET
        from l2co._src.validation import normalize_budget_grid

        grid = normalize_budget_grid(
            xr.Dataset({"v": (BUDGET, np.arange(50.0))}), BUDGET_STEPS
        )
        trained_length = grid.sel(
            {BUDGET: slice(grid[BUDGET][0].item(), 0.5)}
        ).sizes[BUDGET]

        seen = []

        class RecordingEncoder(eqx.Module):
            def __call__(self, x):
                jax.debug.callback(lambda v: seen.append(np.asarray(v)), x)
                return jnp.zeros(8)

        task = _task()
        model = _make_model(0, 1)
        model = eqx.tree_at(
            lambda m: m.stage1_model.history_encoder, model, RecordingEncoder()
        )
        strategy = _l2co_population_strategy(
            model=model,
            task=task,
            sampler=normal_sampling,
            t=0.5,
            max_evaluations=50,
        )
        _, state = _initial_state(strategy)
        assert state.traj_mean.shape == (25,)
        sep_popsize = strategy.sub_optimizers[0].popsize
        n_gens = -(-25 // sep_popsize)
        state = _run_generations(
            strategy,
            state,
            [
                _sep_fitness(strategy, LOSS_BASE + 10.0 - g)
                for g in range(n_gens)
            ],
        )
        _, state = strategy.ask(jr.key(999), state, strategy.default_params)
        assert bool(state.fired)
        (x_history,) = seen
        assert x_history.shape[0] == trained_length
        assert np.isfinite(x_history).all()
        # The losses fell every generation, so the resampled trajectory
        # runs from the first generation's value down to the last's.
        traj = x_history[:, 0]
        assert (np.diff(traj) <= 0).all()
        assert traj[0] > traj[-1]


#                                                                       Bridge
# =============================================================================


class TestBridge:
    def _bridge(self, stage0_idx=0, stage1_idx=1):
        task = _task()
        strategy = l2co_population_strategy(
            model=_make_model(stage0_idx, stage1_idx),
            task=task,
            sampler=normal_sampling,
            t=T,
            max_iterations=MAX_ITERATIONS,
        )
        _, static = eqx.partition(task.model, eqx.is_inexact_array)
        init_fn, step_fn = l2co_population_based_fn(
            strategy=strategy,
            static=static,
            loss_fn=task.loss_fn,
            bounded=(None, None),
            pass_rng=task.pass_rng,
        )
        return task, strategy, init_fn, step_fn

    def test_init_fn_does_not_evaluate(self):
        task, strategy, init_fn, _ = self._bridge()
        template = eqx.filter(task.model, eqx.is_inexact_array)
        population = normal_sampling(
            jr.key(0), template, strategy.population_size
        )
        state = init_fn(population, jr.key(1))
        assert jnp.isinf(state.best_fitness)
        assert jnp.isnan(state.fitness).all()

    def test_step_fn_generation_stamps_dynamic_hash(self):
        task, strategy, init_fn, step_fn = self._bridge()
        template = eqx.filter(task.model, eqx.is_inexact_array)
        population = normal_sampling(
            jr.key(0), template, strategy.population_size
        )
        state = init_fn(population, jr.key(1))
        carry = (population, state, jr.key(2))
        for _ in range(strategy.switch_generation + 1):
            carry, history = step_fn(carry, {})
        _, state, _ = carry
        # The generation after the fire carries the stage-1 choice's
        # hash and its popsize as the feval bill.
        active = int(state.active_opt_idx)
        assert bool(state.fired)
        assert int(history.update_step) == int(
            strategy.name_hashes_arr[active]
        )
        assert int(history.fevals) == strategy.sub_optimizers[active].popsize
        # Pre-fire generations billed the stage-0 optimizer.
        assert active == 1  # forced switch to adam

    def test_step_fn_bills_lbfgs_line_search_and_matches_total_fevals(self):
        # stage-0 = lbfgs, never left within these steps. Its line
        # search evaluates the loss more than once in a step; the history
        # records that cost, and the history and the strategy's running
        # count are the same number (l2co#128).
        task = _task()
        strategy = _l2co_population_strategy(
            model=_make_model(1, 1, menu=(SEPCMAES, LBFGS)),
            task=task,
            sampler=normal_sampling,
            t=T,
            max_evaluations=1000,
        )
        _, static = eqx.partition(task.model, eqx.is_inexact_array)
        init_fn, step_fn = l2co_population_based_fn(
            strategy=strategy,
            static=static,
            loss_fn=task.loss_fn,
            bounded=(None, None),
            pass_rng=task.pass_rng,
        )
        template = eqx.filter(task.model, eqx.is_inexact_array)
        population = normal_sampling(
            jr.key(0), template, strategy.population_size
        )
        carry = (population, init_fn(population, jr.key(1)), jr.key(2))
        billed = []
        for _ in range(4):
            carry, history = step_fn(carry, {})
            billed.append(int(history.fevals))
        _, state, _ = carry
        assert int(state.active_opt_idx) == 1
        assert max(billed) > 1
        assert sum(billed) == int(state.total_fevals)

    def test_l2co_update_registry_contract_via_factory(self):
        # The full disk-loading path is covered by the integration
        # test; here we check the classmethod's non-loading plumbing
        # by monkeypatching L2COModel.load.
        task = _task()
        model = _make_model(0, 1)
        import l2co._src.models.l2co_model as l2co_model_mod

        original = l2co_model_mod.L2COModel.load
        l2co_model_mod.L2COModel.load = classmethod(
            lambda cls, stage0_model, stage1_model: model
        )
        try:
            update_class = L2COUpdateClass.l2co_population_update(
                task=task,
                opt_hash=1234,
                # B = 8 evaluations: t * B = 4 (docs/adr/0029).
                budget_fn=lambda *, task: 8,
                stage0_model="unused",
                stage1_model="unused",
                t=T,
                sampler=normal_sampling,
            )
        finally:
            l2co_model_mod.L2COModel.load = original
        assert update_class.popsize == max(
            _resolved_popsize(step, task) for step in MENU
        )
        assert update_class.hash == 1234

    @staticmethod
    def _factory(task, budget_fn, stop_fn=None, **hyperparameters):
        import l2co._src.models.l2co_model as l2co_model_mod

        model = _make_model(0, 1)
        original = l2co_model_mod.L2COModel.load
        l2co_model_mod.L2COModel.load = classmethod(
            lambda cls, stage0_model, stage1_model: model
        )
        try:
            return L2COUpdateClass.l2co_population_update(
                task=task,
                opt_hash=1234,
                budget_fn=budget_fn,
                stage0_model="unused",
                stage1_model="unused",
                t=T,
                sampler=normal_sampling,
                stop_fn=stop_fn,
                **hyperparameters,
            )
        finally:
            l2co_model_mod.L2COModel.load = original

    @staticmethod
    def _state_at(update_class, task, total_fevals):
        template = eqx.filter(task.model, eqx.is_inexact_array)
        population = normal_sampling(jr.key(0), template, update_class.popsize)
        state = update_class.init_fn(population, jr.key(1))
        return eqx.tree_at(
            lambda s: s.total_fevals,
            state,
            jnp.asarray(total_fevals, dtype=state.total_fevals.dtype),
        )

    @pytest.mark.parametrize("user_fires", [None, False, True])
    def test_factory_stop_fn_stops_at_b_or_the_users_stop(self, user_fires):
        # The factory's stop_fn is (total_fevals >= B) OR the step's own
        # stopping criteria (l2co#128): the B-stop never replaces the
        # user's stop, and the user's stop never masks the B-stop.
        task = _task()
        b = 8
        user_stop = (
            None
            if user_fires is None
            else (lambda recent, state: jnp.asarray(user_fires))
        )
        update_class = self._factory(
            task, budget_fn=lambda *, task: b, stop_fn=user_stop
        )
        user = bool(user_fires)
        for spent, b_reached in ((0, False), (b - 1, False), (b, True)):
            state = self._state_at(update_class, task, spent)
            assert bool(update_class.stop_fn(None, state)) == (
                b_reached or user
            ), (spent, user_fires)

    def test_factory_b_matches_the_runs_scan_length(self):
        # Dataset generation sizes the run's scan with
        # budget_fn(task=task, optimizer=update_class); the factory reads
        # B from budget_fn(task=task). With the schedule budget function
        # the two agree, so the scan has room for every step B can buy
        # and the stop sits at the same B (l2co#128).
        from functools import partial

        from l2co.budget import evaluation_budget

        task = _task()
        budget_fn = partial(evaluation_budget, evaluations_per_dimension=4)
        update_class = self._factory(task, budget_fn=budget_fn)
        b = budget_fn(task=task)
        assert b == 4 * task.dimensionality
        assert budget_fn(task=task, optimizer=update_class) == b
        assert not bool(
            update_class.stop_fn(
                None, self._state_at(update_class, task, b - 1)
            )
        )
        assert bool(
            update_class.stop_fn(None, self._state_at(update_class, task, b))
        )

    @pytest.mark.parametrize(
        ("hyperparameters", "expected"),
        [
            ({}, "legacy_reset"),
            ({"opt_state_handshake": "bundle"}, "bundle"),
            ({"opt_state_handshake": "per_optimizer"}, "per_optimizer"),
        ],
    )
    def test_factory_forwards_opt_state_handshake(
        self, monkeypatch, hyperparameters, expected
    ):
        # A step's hyperparameters reach the factory as keyword
        # arguments (the registry call in init_run_state). The handshake
        # mode among them must reach the strategy, not vanish into
        # **hyperparameters; without one the default stays legacy_reset.
        import l2co._src.meta_optimizer as meta_mod

        built = []
        original = meta_mod._l2co_population_strategy

        def spy(*args, **kwargs):
            strategy = original(*args, **kwargs)
            built.append(strategy)
            return strategy

        monkeypatch.setattr(meta_mod, "_l2co_population_strategy", spy)
        self._factory(_task(), budget_fn=lambda *, task: 8, **hyperparameters)
        assert len(built) == 1
        assert built[0].opt_state_handshake == expected

    def test_factory_rejects_unknown_opt_state_handshake(self):
        # An unknown mode is refused by the strategy's own validation,
        # not silently dropped.
        with pytest.raises(ValueError, match="opt_state_handshake"):
            self._factory(
                _task(),
                budget_fn=lambda *, task: 8,
                opt_state_handshake="reset_everything",
            )


def _resolved_popsize(step: OptimizationStep, task) -> int:
    from l2co_optimizers import optimizer_parts

    return optimizer_parts(
        step,
        model=task.model,
        loss_fn=task.loss_fn,
        pass_rng=task.pass_rng,
    ).popsize


#                                                  opt_state handshake gating
# =============================================================================


class TestOptStateHandshakeGate:
    """``legacy_reset`` vs ``per_optimizer`` (``docs/adr/0009``).

    The unconditional reset reproduces the published semantics of the former
    ``reset_from_stage0``, so it stays the default; honouring the shared
    ``HANDSHAKE_POLICY`` table (as the rl2co env does) is opt-in because
    it changes results. ``MENU`` is (sepcmaes, adam) and both say
    ``continue``, so under ``per_optimizer`` a switching fire resets
    nothing.
    """

    def test_default_is_legacy_reset(self):
        strategy, _ = _make_strategy()
        assert strategy.opt_state_handshake == "legacy_reset"

    def test_rejects_unknown_variant(self):
        with pytest.raises(ValueError, match="opt_state_handshake"):
            l2co_population_strategy(
                model=_make_model(0, 0),
                task=_task(),
                sampler=normal_sampling,
                t=T,
                max_iterations=MAX_ITERATIONS,
                opt_state_handshake="reset_everything",
            )

    @pytest.mark.parametrize("mode", ["cold", "none"])
    def test_cold_transfer_mode_is_refused(self, mode):
        # A cold switch (issue #117) is implemented in the rl2co env
        # only; this wrapper must refuse it rather than silently run a
        # full handshake. The deprecated name ``none`` is refused too.
        with pytest.raises(NotImplementedError, match="transfer_mode='cold'"):
            l2co_population_strategy(
                model=_make_model(0, 0),
                task=_task(),
                sampler=normal_sampling,
                t=T,
                max_iterations=MAX_ITERATIONS,
                transfer_mode=mode,
            )

    def test_unknown_transfer_mode_is_rejected(self):
        with pytest.raises(ValueError, match="transfer mode"):
            l2co_population_strategy(
                model=_make_model(0, 0),
                task=_task(),
                sampler=normal_sampling,
                t=T,
                max_iterations=MAX_ITERATIONS,
                transfer_mode="hot",
            )

    def _switching_fire(self, opt_state_handshake):
        """Fire stage-1 from adam (idx 1) onto sepcmaes (idx 0).

        ``best_solution`` is displaced before the firing ask. Without
        that, this harness feeds zero grads, so adam's iterate — and
        hence ``best_solution`` — never leaves the point every
        sub-state was initialised at, and ``init_fn(best_solution)``
        reproduces the construction state exactly: the reset becomes a
        no-op and neither variant is observable. Displacing it is the
        situation the handshake exists for.
        """
        strategy = l2co_population_strategy(
            model=_make_model(1, 0),
            task=_task(),
            sampler=normal_sampling,
            t=T,
            max_iterations=MAX_ITERATIONS,
            opt_state_handshake=opt_state_handshake,
        )
        n = strategy.population_size
        _, state = _initial_state(strategy)
        values = [LOSS_BASE + v for v in (5.0, 4.0, 6.0, 3.0)][
            : strategy.switch_generation
        ]
        fits = [jnp.full((n,), jnp.nan).at[0].set(v) for v in values]
        state = _run_generations(strategy, state, fits)
        state = eqx.tree_at(
            lambda s: s.best_solution,
            state,
            jax.tree.map(lambda x: x + 5.0, state.best_solution),
        )
        before = jax.tree.leaves(state.sub_states[0])
        population, state = strategy.ask(
            jr.key(999), state, strategy.default_params
        )
        assert bool(state.fired)
        assert int(state.active_opt_idx) == 0
        return population, before, jax.tree.leaves(state.sub_states[0]), state

    @staticmethod
    def _leaves_equal(before, after) -> bool:
        """Leafwise equality treating same-position NaNs as equal.

        ``jnp.array_equal`` reports NaN != NaN, and these ES sub-states
        carry NaN fitness placeholders, so a plain comparison would call
        an untouched state "changed".
        """
        try:
            for a, b in zip(after, before, strict=True):
                np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
        except AssertionError:
            return False
        return True

    def test_per_optimizer_preserves_continue_substate(self):
        _, before, after, _ = self._switching_fire("per_optimizer")
        assert self._leaves_equal(before, after)

    def test_legacy_reset_still_resets_the_same_substate(self):
        # The contrast case: identical trajectory, only the flag differs.
        _, before, after, _ = self._switching_fire("legacy_reset")
        assert not self._leaves_equal(before, after)

    def test_the_two_variants_are_observably_different(self):
        # Guards the pair above against both collapsing to a no-op: the
        # post-fire sub-state must actually depend on the flag.
        _, _, legacy, _ = self._switching_fire("legacy_reset")
        _, _, per_opt, _ = self._switching_fire("per_optimizer")
        assert not self._leaves_equal(per_opt, legacy)

    def test_population_handshake_is_unaffected_by_the_flag(self):
        # Only the ``opt_state`` half is gated; ``best_one`` still emits
        # ``[best_solution, *sampler_draws]`` either way.
        for variant in ("legacy_reset", "per_optimizer"):
            population, _, _, state = self._switching_fire(variant)
            leaf = jax.tree.leaves(population)[0]
            best_leaf = jax.tree.leaves(state.best_solution)[0]
            assert jnp.allclose(leaf[0], best_leaf), variant
            assert jnp.isfinite(leaf[1:]).all(), variant


#                                              opt_state_handshake="bundle"
# =============================================================================


def _bundle_fire(
    stage0_idx,
    stage1_idx,
    menu=MENU,
    mode="bundle",
    prep=None,
    edit_strategy=None,
):
    """Drive a strategy up to its stage-1 fire and run the firing ``ask``.

    ``best_solution`` is displaced before the firing ask (see
    :meth:`TestOptStateHandshakeGate._switching_fire`); ``prep`` may
    edit the pre-fire state further. Returns the strategy, the pre-fire
    state, the emitted population, the post-ask state and the key the
    firing ``ask`` got.
    """
    strategy = l2co_population_strategy(
        model=_make_model(stage0_idx, stage1_idx, menu),
        task=_task(),
        sampler=normal_sampling,
        t=T,
        max_iterations=MAX_ITERATIONS,
        opt_state_handshake=mode,
    )
    if edit_strategy is not None:
        strategy = edit_strategy(strategy)
    n = strategy.population_size
    _, state = _initial_state(strategy)
    values = [LOSS_BASE + v for v in (5.0, 4.0, 6.0, 3.0)][
        : strategy.switch_generation
    ]
    fits = [jnp.full((n,), jnp.nan).at[0].set(v) for v in values]
    # A line-search menu entry (lbfgs) needs a value_fn in every tell.
    state = _run_generations(
        strategy, state, fits, value_fn=lambda p: jnp.sum(p**2)
    )
    state = eqx.tree_at(
        lambda s: s.best_solution,
        state,
        jax.tree.map(lambda x: x + 5.0, state.best_solution),
    )
    if prep is not None:
        state = prep(state)
    key = jr.key(999)
    population, after = strategy.ask(key, state, strategy.default_params)
    assert bool(after.fired)
    assert int(after.active_opt_idx) == stage1_idx
    return strategy, state, population, after, key


def _outgoing_bundle(strategy, before, out_idx):
    """The bundle read off the outgoing (stage-0) optimizer."""
    sigma, conf = strategy.sub_optimizers[out_idx].transfer_read_fn(
        before.sub_states[out_idx]
    )
    return TransferBundle(
        x=before.best_solution,
        f=before.best_fitness,
        sigma=sigma,
        conf_sigma=conf,
    )


def _trees_equal(a, b) -> bool:
    return TestOptStateHandshakeGate._leaves_equal(
        jax.tree.leaves(a), jax.tree.leaves(b)
    )


class TestBundleHandshake:
    """``opt_state_handshake="bundle"``: rl2co's three steps at the fire.

    Expected values are composed by hand from the sub-optimizers' own
    ports in rl2co's order -- read the outgoing scale, reset-or-continue
    the incoming state, write the scale, then the incoming optimizer's
    own ``ask`` or the canonical layout, NaN-padded (l2co#120).
    """

    def test_es_continues_with_the_carried_scale_and_asks_for_itself(self):
        # cma_es (1) -> sepcmaes (0): continue, rescale, own ask. (This
        # harness feeds adam zero grads, so adam would carry no scale.)
        strategy, before, population, after, key = _bundle_fire(
            1, 0, menu=(SEPCMAES, CMAES)
        )
        _, key_ask = jr.split(key)
        incoming = strategy.sub_optimizers[0]
        bundle = _outgoing_bundle(strategy, before, 1)
        assert float(bundle.conf_sigma) > CONF_ABSENT

        written = incoming.transfer_write_fn(bundle, before.sub_states[0])
        rows, expected = incoming.step_fn(None, written, key_ask)

        assert not _trees_equal(written, before.sub_states[0])
        assert _trees_equal(after.sub_states[0], expected)
        assert _trees_equal(population, rows)

    def test_layout_population_is_nan_padded_to_the_generation_width(self):
        # sepcmaes (0) -> adam (1): no own ask, so the canonical layout
        # at best_solution, one row for adam and NaN past it.
        strategy, before, population, after, key = _bundle_fire(0, 1)
        _, key_ask = jr.split(key)
        incoming = strategy.sub_optimizers[1]
        bundle = _outgoing_bundle(strategy, before, 0)
        assert incoming.popsize == 1 < strategy.population_size

        leaf = jax.tree.leaves(population)[0]
        rows = incoming.handshake_population(
            before.best_solution, normal_sampling, key_ask
        )
        np.testing.assert_array_equal(
            np.asarray(leaf[:1]), np.asarray(jax.tree.leaves(rows)[0])
        )
        np.testing.assert_array_equal(
            np.asarray(leaf[0]),
            np.asarray(jax.tree.leaves(before.best_solution)[0]),
        )
        assert jnp.isnan(leaf[1:]).all()
        # adam's writer is a no-op here, so its state half is covered by
        # the simple_ga test below, not by this one.

    def test_layout_puts_the_best_solution_last_and_writes_the_scale(self):
        # sepcmaes (0) -> simple_ga (1): no own ask and popsize > 1, so
        # the canonical best_one layout (draws first, best LAST -- not
        # the legacy slot 0) and a writer that acts on the carried scale.
        strategy, before, population, after, key = _bundle_fire(
            0, 1, menu=(SEPCMAES, SIMPLE_GA)
        )
        _, key_ask = jr.split(key)
        incoming = strategy.sub_optimizers[1]
        assert not incoming.own_ask
        assert incoming.opt_state_handshake == "continue"
        assert incoming.popsize > 1
        bundle = _outgoing_bundle(strategy, before, 0)

        leaf = jax.tree.leaves(population)[0]
        best = np.asarray(jax.tree.leaves(before.best_solution)[0])
        np.testing.assert_array_equal(np.asarray(leaf[-1]), best)
        assert not np.array_equal(np.asarray(leaf[0]), best)
        rows = incoming.handshake_population(
            before.best_solution, normal_sampling, key_ask
        )
        n = incoming.popsize
        assert _trees_equal(jax.tree.map(lambda a: a[:n], population), rows)

        written = incoming.transfer_write_fn(bundle, before.sub_states[1])
        assert not _trees_equal(written, before.sub_states[1])
        assert _trees_equal(after.sub_states[1], written)

    def test_lbfgs_is_reset_around_the_best_solution(self):
        # sepcmaes (0) -> lbfgs (1). lbfgs's state never moves while it
        # is inactive, so perturb it: a reset is then observable.
        def perturb_lbfgs(state):
            bumped = jax.tree.map(
                lambda a: a + 1 if jnp.issubdtype(a.dtype, jnp.number) else a,
                state.sub_states[1],
            )
            return eqx.tree_at(lambda s: s.sub_states[1], state, bumped)

        strategy, before, population, after, key = _bundle_fire(
            0, 1, menu=(SEPCMAES, LBFGS), prep=perturb_lbfgs
        )
        key_reset, _ = jr.split(key)
        incoming = strategy.sub_optimizers[1]
        assert incoming.opt_state_handshake == "reset"
        bundle = _outgoing_bundle(strategy, before, 0)

        expected = incoming.transfer_write_fn(
            bundle, incoming.init_fn(before.best_solution, key_reset)
        )
        assert _trees_equal(after.sub_states[1], expected)
        assert not _trees_equal(after.sub_states[1], before.sub_states[1])
        leaf = jax.tree.leaves(population)[0]
        np.testing.assert_array_equal(
            np.asarray(leaf[0]),
            np.asarray(jax.tree.leaves(before.best_solution)[0]),
        )
        assert jnp.isnan(leaf[1:]).all()

    def test_reselecting_stage0_is_the_plain_ask(self):
        # A fire that keeps sepcmaes hands nothing over: identical to
        # the legacy mode, which also skips the handshake here.
        _, _, bundle_pop, bundle_state, _ = _bundle_fire(0, 0)
        _, _, legacy_pop, legacy_state, _ = _bundle_fire(
            0, 0, mode="legacy_reset"
        )
        assert _trees_equal(bundle_pop, legacy_pop)
        assert _trees_equal(bundle_state, legacy_state)

    def test_an_outgoing_optimizer_without_a_reader_carries_no_scale(self):
        # cma_es (1) -> sepcmaes (0) with cma_es's reader removed: the
        # bundle carries location only (CONF_ABSENT): sepcmaes's writer
        # still re-centres on x but folds in no scale, unlike with the
        # reader in place.
        readers = {}

        def drop_reader(strategy):
            readers["cma_es"] = strategy.sub_optimizers[1].transfer_read_fn
            return eqx.tree_at(
                lambda s: s.sub_optimizers[1],
                strategy,
                dataclasses.replace(
                    strategy.sub_optimizers[1], transfer_read_fn=None
                ),
            )

        strategy, before, population, after, key = _bundle_fire(
            1, 0, menu=(SEPCMAES, CMAES), edit_strategy=drop_reader
        )
        _, key_ask = jr.split(key)
        incoming = strategy.sub_optimizers[0]

        absent = TransferBundle.absent(
            before.best_solution, before.best_fitness
        )
        assert float(absent.conf_sigma) == CONF_ABSENT
        rows, expected = incoming.step_fn(
            None,
            incoming.transfer_write_fn(absent, before.sub_states[0]),
            key_ask,
        )
        assert _trees_equal(after.sub_states[0], expected)
        assert _trees_equal(population, rows)

        # Non-vacuous: the scale cma_es would have carried changes it.
        sigma, conf = readers["cma_es"](before.sub_states[1])
        assert float(conf) > CONF_ABSENT
        carried = incoming.transfer_write_fn(
            TransferBundle(
                x=before.best_solution,
                f=before.best_fitness,
                sigma=sigma,
                conf_sigma=conf,
            ),
            before.sub_states[0],
        )
        _, with_scale = incoming.step_fn(None, carried, key_ask)
        assert not _trees_equal(expected, with_scale)


#                                             Transfer modes (docs/adr/0031)
# =============================================================================

DE = OptimizationStep(optimizer="differential_evolution")


def _bridge_run(
    stage0_idx,
    stage1_idx,
    opt_state_handshake="legacy_reset",
    menu=MENU,
    generations=MAX_ITERATIONS,
    **mode,
):
    """Run the bridge's ask-eval-tell loop on the real task, jitted.

    Returns the strategy, the final carry and the stacked history.
    """
    task = _task()
    strategy = l2co_population_strategy(
        model=_make_model(stage0_idx, stage1_idx, menu),
        task=task,
        sampler=normal_sampling,
        t=T,
        max_iterations=generations,
        opt_state_handshake=opt_state_handshake,
        **mode,
    )
    _, static = eqx.partition(task.model, eqx.is_inexact_array)
    init_fn, step_fn = l2co_population_based_fn(
        strategy=strategy,
        static=static,
        loss_fn=task.loss_fn,
        bounded=(None, None),
        pass_rng=task.pass_rng,
    )
    template = eqx.filter(task.model, eqx.is_inexact_array)
    population = normal_sampling(jr.key(0), template, strategy.population_size)
    state = init_fn(population, jr.key(1))
    carry, history = jax.lax.scan(
        lambda c, _: step_fn(c, {}),
        (population, state, jr.key(2)),
        None,
        length=generations,
    )
    return strategy, carry, history


def _digest(carry, history) -> str:
    import hashlib

    digest = hashlib.sha256()
    leaves = jax.tree.leaves(
        (carry[0], carry[1], history.loss, history.params)
    )
    for leaf in leaves:
        array = np.asarray(leaf)
        digest.update(str(array.dtype).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()[:16]


class TestFullIsByteIdentical:
    """``full`` reproduces the trajectories from before ``warm`` existed.

    The digests hash every leaf of the final carry and the history of an
    eight-generation bridge run. They were taken from commit 2d495d3,
    the parent of the ``warm`` change, with the locked jax (0.8.0) on
    x86-64 CPU. A jax upgrade that changes the numbers needs new
    digests from that commit, not from this one.

    The digests hold on that platform only: XLA on another CPU (the
    macOS arm64 runners, for one) rounds differently, so the test skips
    there.
    """

    @pytest.mark.skipif(
        (platform.system(), platform.machine()) != ("Linux", "x86_64"),
        reason="the digests were taken on Linux x86-64",
    )
    @pytest.mark.parametrize(
        "stage0_idx,stage1_idx,handshake,digest",
        [
            (0, 1, "legacy_reset", "d394b796aa3e42b5"),
            (1, 0, "legacy_reset", "f006abc1d78622d7"),
            (1, 0, "per_optimizer", "59e83ab1039adfa5"),
            (1, 0, "bundle", "e9581a81e72a38ec"),
        ],
    )
    def test_full_matches_the_pre_warm_digest(
        self, stage0_idx, stage1_idx, handshake, digest
    ):
        _, carry, history = _bridge_run(stage0_idx, stage1_idx, handshake)
        assert _digest(carry, history) == digest
        _, carry, history = _bridge_run(
            stage0_idx, stage1_idx, handshake, transfer_mode="full"
        )
        assert _digest(carry, history) == digest

    def test_a_full_state_has_no_warm_leaves(self):
        strategy, (_, state, _), _ = _bridge_run(1, 0)
        assert strategy.transfer_mode == "full"
        assert state.warm_record is None and state.warm_s0 is None


class TestWarmTransferMode:
    def test_warm_is_accepted_and_the_state_carries_the_record(self):
        strategy, (_, state, _), _ = _bridge_run(1, 0, transfer_mode="warm")
        assert strategy.transfer_mode == "warm"
        # K = the largest popsize of (sepcmaes, adam), at least the
        # minimum; no SHADE.
        assert strategy.warm_archive_size == max(
            WARM_ARCHIVE_MIN, strategy.population_size
        )
        assert state.warm_s0.shape == (strategy.n_opt,)
        assert bool(jnp.all(jnp.isfinite(state.warm_s0)))
        assert int(jnp.sum(jnp.isfinite(state.warm_record.window_f))) > 0

    def test_gradient_generations_fill_g_best_and_the_secant_pair(self):
        # Stage 0 is adam (index 1) for the first four generations;
        # t = 1 keeps it running, so the record holds adam's run only.
        task = _task()
        strategy = l2co_population_strategy(
            model=_make_model(1, 0),
            task=task,
            sampler=normal_sampling,
            t=1.0,
            max_iterations=4,
            transfer_mode="warm",
        )
        n = strategy.population_size
        _, state = _initial_state(strategy)
        for g in range(3):
            population, state = strategy.ask(
                jr.key(10 + g), state, strategy.default_params
            )
            point = jax.tree.map(lambda x: x[0], population)
            loss, grad = jax.value_and_grad(lambda p: jnp.sum((p - 1.0) ** 2))(
                point
            )
            fitness = jnp.full((n,), jnp.nan).at[0].set(LOSS_BASE + loss)
            grads = jax.tree.map(
                lambda g_: jnp.zeros((n, *g_.shape)).at[0].set(g_), grad
            )
            state, _ = strategy.tell(
                jr.key(20 + g),
                population,
                fitness,
                state,
                strategy.default_params,
                grads=grads,
            )
        record = state.warm_record
        assert bool(jnp.all(jnp.isfinite(record.g_best)))
        s, y = record.secant_pair()
        assert bool(jnp.all(jnp.isfinite(s))) and bool(
            jnp.all(jnp.isfinite(y))
        )
        # Only row 0 of each gradient generation is an evaluation.
        assert int(jnp.sum(jnp.isfinite(record.window_f))) == 3

    def test_population_generations_leave_g_best_absent(self):
        _, (_, state, _), _ = _bridge_run(0, 0, transfer_mode="warm")
        assert bool(jnp.all(jnp.isnan(state.warm_record.g_best)))

    def test_the_fire_seeds_de_from_the_last_point_and_the_archive(self):
        # sepcmaes (0) -> differential evolution (1).
        menu = (SEPCMAES, DE)
        strategy, before, population, after, key = _bundle_fire(
            0, 1, menu=menu, mode="per_optimizer", edit_strategy=_warm
        )
        key_reset, key_ask = jr.split(key)
        incoming = strategy.sub_optimizers[1]
        bundle = build_warm_bundle(
            _outgoing_bundle(strategy, before, 0), before.warm_record
        )
        expected_state, expected_rows = warm_handshake(
            incoming,
            before.sub_states[1],
            bundle,
            before.warm_s0[1],
            normal_sampling,
            key_reset,
            key_ask,
        )
        rows = population[: incoming.popsize]
        # The firing ask compiles its branches, the hand-built call does
        # not: fill rows can differ in the last bit.
        _assert_trees_close(rows, expected_rows)
        _assert_trees_close(after.sub_states[1], expected_state)
        # The harness displaced the best point; the last one leads.
        np.testing.assert_array_equal(rows[0], before.warm_record.last_x)
        assert not bool(jnp.any(jnp.all(rows == before.best_solution, axis=1)))
        assert bool(jnp.all(jnp.isnan(population[incoming.popsize :])))

    @pytest.mark.parametrize("stage0_idx", [0, 1])
    def test_a_distribution_starts_at_the_mean_of_a_distribution(
        self, stage0_idx
    ):
        # sepcmaes (0) or adam (1) -> cma-es (2). Adam has no mean, so
        # cma-es starts at its last point.
        menu = (SEPCMAES, ADAM, OptimizationStep("cma_es"))
        _, before, _, after, _ = _bundle_fire(
            stage0_idx, 2, menu=menu, mode="per_optimizer", edit_strategy=_warm
        )
        last = before.warm_record.last_x
        mean = before.sub_states[0].mean if stage0_idx == 0 else last
        np.testing.assert_allclose(
            np.ravel(after.sub_states[2].mean), np.ravel(mean), rtol=1e-6
        )
        assert stage0_idx == 1 or not np.allclose(mean, last)

    @pytest.mark.parametrize("stage0_idx,row", [(0, 2), (1, 0)])
    def test_after_a_stall_the_incoming_starts_at_the_last_point(
        self, stage0_idx, row
    ):
        # sepcmaes (0) hands over the best row of its last generation,
        # adam (1) its last evaluated iterate.
        strategy, state, last, population = _stalled_fire(stage0_idx, row)
        np.testing.assert_array_equal(population[0], last[row])
        assert not np.array_equal(population[0], state.best_solution)

    @pytest.mark.parametrize("bad", [jnp.nan, jnp.inf])
    def test_a_non_finite_last_loss_starts_at_the_best_point(self, bad):
        _, state, _, population = _stalled_fire(1, 0, last_loss=bad)
        np.testing.assert_array_equal(population[0], state.best_solution)

    def test_the_reported_best_does_not_go_up_at_the_switch(self):
        strategy, state, _, population = _stalled_fire(1, 0)
        before = float(state.best_fitness)
        _, after = strategy.ask(jr.key(999), state, strategy.default_params)
        fitness = jnp.full((strategy.population_size,), jnp.nan)
        after, metrics = strategy.tell(
            jr.key(1),
            population,
            fitness.at[0].set(before + 50.0),
            after,
            strategy.default_params,
            grads=_zero_grads(population),
        )
        assert float(after.best_fitness) == before
        assert float(metrics["best_fitness"]) == before
        assert _trees_equal(after.best_solution, state.best_solution)

    def test_legacy_reset_resets_a_continue_receiver(self):
        # adam (1) -> sepcmaes (0): sepcmaes continues under its policy,
        # and only legacy_reset re-initialises it around the best point.
        def nudge(state):
            # Give sepcmaes a state of its own, which only a reset
            # replaces: its never-run init state equals a fresh one.
            sub_states = list(state.sub_states)
            sub_states[0] = jax.tree.map(
                lambda x: (
                    x + 0.25 if jnp.issubdtype(x.dtype, jnp.floating) else x
                ),
                sub_states[0],
            )
            return eqx.tree_at(
                lambda s: s.sub_states, state, tuple(sub_states)
            )

        def fire(mode):
            return _bundle_fire(
                1, 0, mode=mode, prep=nudge, edit_strategy=_warm
            )

        strategy, before, _, after, key = fire("legacy_reset")
        key_reset, key_ask = jr.split(key)
        bundle = build_warm_bundle(
            _outgoing_bundle(strategy, before, 1), before.warm_record
        )
        expected, _ = warm_handshake(
            strategy.sub_optimizers[0],
            before.sub_states[0],
            bundle,
            before.warm_s0[0],
            normal_sampling,
            key_reset,
            key_ask,
            force_reset=True,
        )
        assert _trees_equal(after.sub_states[0], expected)
        _, _, _, per_optimizer, _ = fire("per_optimizer")
        assert not _trees_equal(per_optimizer.sub_states[0], expected)

    def test_reselecting_stage0_is_the_plain_ask(self):
        # No switch, no handover: the same population and states as
        # under full.
        _, _, warm_population_, warm_after, _ = _bundle_fire(
            0, 0, mode="per_optimizer", edit_strategy=_warm
        )
        _, _, full_population, full_after, _ = _bundle_fire(
            0, 0, mode="per_optimizer"
        )
        assert _trees_equal(warm_population_, full_population)
        assert _trees_equal(warm_after.sub_states, full_after.sub_states)

    def test_the_warm_bridge_runs_to_finite_losses(self):
        _, (_, state, _), history = _bridge_run(
            1, 0, "bundle", transfer_mode="warm"
        )
        assert bool(state.fired)
        assert bool(jnp.isfinite(state.best_fitness))
        assert int(jnp.sum(jnp.isfinite(history.loss))) > 0


def _stalled_fire(stage0_idx, row, last_loss=None):
    """A ``warm`` fire into sgd after a run whose first loss was its best.

    Every later generation is worse, and its best row is ``row``.
    Returns the strategy, the state before the firing ``ask``, the last
    evaluated population and the population the switch emits.
    """
    sgd = OptimizationStep("sgd", hyperparameters={"learning_rate": 0.1})
    menu = (SEPCMAES, ADAM, sgd)
    strategy = l2co_population_strategy(
        model=_make_model(stage0_idx, 2, menu),
        task=_task(),
        sampler=normal_sampling,
        t=T,
        max_iterations=MAX_ITERATIONS,
        opt_state_handshake="per_optimizer",
        transfer_mode="warm",
    )
    n = strategy.population_size
    _, state = _initial_state(strategy)
    generations = strategy.switch_generation
    for g in range(generations):
        population, state = strategy.ask(
            jr.key(100 + g), state, strategy.default_params
        )
        loss = LOSS_BASE + 1.0 + 2.0 * g
        if last_loss is not None and g == generations - 1:
            loss = last_loss
        fitness = jnp.full((n,), jnp.nan).at[row].set(loss)
        if stage0_idx == 0:
            fitness = fitness.at[row + 1].set(loss + 1.0)
        state, _ = strategy.tell(
            jr.key(200 + g),
            population,
            fitness,
            state,
            strategy.default_params,
            grads=jax.tree.map(jnp.ones_like, population),
        )
    assert float(state.best_fitness) == LOSS_BASE + 1.0
    emitted, after = strategy.ask(jr.key(999), state, strategy.default_params)
    assert bool(after.fired) and int(after.active_opt_idx) == 2
    return strategy, state, population, emitted


def _warm(strategy):
    """Rebuild a strategy under ``transfer_mode="warm"``."""
    return dataclasses.replace(strategy, transfer_mode="warm")


def _assert_trees_close(a, b):
    for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
        x, y = np.asarray(x), np.asarray(y)
        if np.issubdtype(x.dtype, np.inexact):
            np.testing.assert_allclose(x, y, rtol=1e-6, atol=1e-12)
        else:
            np.testing.assert_array_equal(x, y)


class TestMetaOptimizerGuardsTheMode:
    @pytest.mark.parametrize("mode", ["cold", "warm", "none"])
    def test_any_mode_but_full_raises(self, mode):
        # The factory used to drop transfer_mode with the rest of the
        # unknown hyperparameters and run full without a word.
        current = "cold" if mode == "none" else mode
        with pytest.raises(NotImplementedError, match=repr(current)):
            TestBridge._factory(
                _task(), budget_fn=lambda *, task: 8, transfer_mode=mode
            )

    def test_full_is_accepted(self):
        update_class = TestBridge._factory(
            _task(), budget_fn=lambda *, task: 8, transfer_mode="full"
        )
        assert update_class.hash == 1234

    def test_an_unknown_mode_is_a_value_error(self):
        with pytest.raises(ValueError, match="transfer mode"):
            TestBridge._factory(
                _task(), budget_fn=lambda *, task: 8, transfer_mode="hot"
            )
