"""The ``warm`` transfer mode: run-filled slots, builder and applier.

ADR 0031. The record (:class:`WarmRecord`) is checked against small
hand-made generations, the builder against the record, and the applier
(:func:`warm_handshake`) against the optimizer's own ports composed in
the documented order, as ``test_switching_handshake`` does for ``full``.
"""

#                                                                       Modules
# =============================================================================

# Third-party
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import optax
import pytest
from l2co_optimizers import sanitize_warm_bundle, warm_population

# Local
from l2co import OptimizationStep
from l2co.optimizers import (
    CONF_ESTIMATED,
    CONF_EXACT,
    WARM_ARCHIVE_MIN,
    WARM_WINDOW_FACTOR,
    TransferBundle,
    WarmRecord,
    build_warm_bundle,
    grad_sub_optimizer,
    optstep_to_subopt,
    outgoing_mean,
    outgoing_shape,
    sampler_scale,
    warm_archive_size,
    warm_handshake,
    warm_scale,
)
from l2co.sampling import constant_sampling, normal_sampling

from .toy_problems import sphere_problem

#                                                          Authorship & Credits
# =============================================================================
__author__ = "Martin van der Schelling (M.P.vanderSchelling@tudelft.nl)"
__credits__ = ["Martin van der Schelling"]
__status__ = "Experimental"
# =============================================================================

D = 3
NAN = jnp.nan
KEY_RESET = jr.key(21)
KEY_ASK = jr.key(22)


def _equal(a, b) -> bool:
    try:
        for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
            np.testing.assert_array_equal(np.asarray(x), np.asarray(y))
    except AssertionError:
        return False
    return True


def _all_nan(tree) -> bool:
    return all(bool(jnp.all(jnp.isnan(x))) for x in jax.tree.leaves(tree))


def _record(k=2):
    return WarmRecord.init(jnp.zeros(D), archive_size=k)


def _rows(*values):
    """One row per value, every coordinate equal to it."""
    return jnp.stack([jnp.full((D,), v, dtype=float) for v in values])


def _tell(record, xs, fs, grads=None, improved=False, best_index=0, **kw):
    return record.tell(
        xs,
        jnp.asarray(fs, dtype=float),
        grads,
        improved=jnp.asarray(improved),
        best_index=jnp.asarray(best_index),
        **kw,
    )


#                                                             The archive size
# =============================================================================


class TestArchiveSize:
    def test_k_is_the_largest_popsize(self):
        menu = ["sepcmaes", "lbfgs", "pso"]
        assert warm_archive_size(menu, [8, 1, 15]) == 15

    def test_shade_doubles_k(self):
        # Plan section 3: K = 2 * max NP with SHADE in the menu.
        menu = [OptimizationStep(optimizer="SHADE"), "sepcmaes"]
        assert warm_archive_size(menu, [15, 8]) == 30

    def test_a_gradient_only_menu_gets_the_minimum(self):
        assert WARM_ARCHIVE_MIN == 10
        assert warm_archive_size(["lbfgs", "adam"], [1, 1]) == 10

    @pytest.mark.parametrize(
        "menu,sizes,expected",
        [
            (["sepcmaes", "lbfgs"], [9, 1], 10),
            (["sepcmaes", "lbfgs"], [10, 1], 10),
            (["sepcmaes", "lbfgs"], [11, 1], 11),
            # The minimum applies after the doubling for SHADE.
            (["shade", "lbfgs"], [4, 1], 10),
            (["shade", "lbfgs"], [6, 1], 12),
        ],
    )
    def test_the_minimum_applies_last(self, menu, sizes, expected):
        assert warm_archive_size(menu, sizes) == expected

    def test_a_gradient_run_hands_over_ten_rows_with_gradients(self):
        record = _record(warm_archive_size(["lbfgs", "adam"], [1, 1]))
        for i in range(12):
            x = jnp.full((1, D), 12.0 - i)
            record = record.tell(
                x,
                jnp.sum(x**2, axis=1),
                2.0 * x,
                improved=jnp.asarray(True),
                best_index=jnp.asarray(0),
            )
        archive_x, archive_f, archive_g, _ = record.archive()
        # The best ten of twelve points, best first.
        np.testing.assert_array_equal(archive_x[:, 0], jnp.arange(1.0, 11.0))
        np.testing.assert_array_equal(archive_f, D * archive_x[:, 0] ** 2)
        np.testing.assert_array_equal(archive_g, 2.0 * archive_x)

    @pytest.mark.parametrize("menu,sizes", [([], []), (["pso"], [8, 8])])
    def test_mismatched_or_empty_menus_raise(self, menu, sizes):
        with pytest.raises(ValueError, match="one population size"):
            warm_archive_size(menu, sizes)


#                                                                  The record
# =============================================================================


class TestRecordInit:
    def test_every_slot_is_absent(self):
        record = _record(k=3)
        assert record.archive_size == 3
        assert record.window_size == WARM_WINDOW_FACTOR * 3
        assert _all_nan(record.g_best)
        assert _all_nan(record.window_x)
        assert _all_nan(record.window_f)
        s, y = record.secant_pair()
        assert _all_nan(s) and _all_nan(y)

    def test_archive_size_below_one_raises(self):
        with pytest.raises(ValueError, match="at least 1"):
            WarmRecord.init(jnp.zeros(D), archive_size=0)


class TestRecordTell:
    def test_only_finite_rows_enter_the_window(self):
        # NaN padding past the active popsize is not an evaluation, and
        # a row with a non-finite point or loss is never inserted.
        xs = _rows(1.0, 2.0, 3.0, 4.0).at[2, 0].set(jnp.inf)
        record = _tell(_record(), xs, [5.0, NAN, 7.0, 8.0])
        assert int(record.window_next) == 2
        np.testing.assert_array_equal(record.window_f[:2], [5.0, 8.0])
        np.testing.assert_array_equal(record.window_x[1], _rows(4.0)[0])
        assert _all_nan(record.window_f[2:])

    def test_the_ring_keeps_the_last_w_evaluations(self):
        record = _record(k=1)  # W = 4
        record = _tell(record, _rows(1, 2, 3), [1.0, 2.0, 3.0])
        record = _tell(record, _rows(4, 5, 6), [4.0, 5.0, 6.0])
        # 6 evaluations into 4 slots: 1 and 2 are overwritten.
        assert sorted(np.asarray(record.window_f).tolist()) == [3, 4, 5, 6]
        assert int(record.window_next) == 2

    def test_more_valid_rows_than_the_window_keeps_the_last_ones(self):
        record = _tell(_record(k=1), _rows(*range(6)), list(range(6)))
        assert sorted(np.asarray(record.window_f).tolist()) == [2, 3, 4, 5]

    def test_g_best_is_saved_on_an_improvement_with_a_gradient(self):
        xs = _rows(1.0, 2.0)
        grads = _rows(0.1, 0.2)
        record = _tell(
            _record(), xs, [3.0, 1.0], grads, improved=True, best_index=1
        )
        np.testing.assert_array_equal(record.g_best, grads[1])
        np.testing.assert_array_equal(record.window_g[1], grads[1])

    def test_g_best_is_nan_when_a_population_step_improves(self):
        record = _tell(_record(), _rows(1.0), [3.0], _rows(0.1), improved=True)
        record = _tell(record, _rows(2.0), [1.0], None, improved=True)
        assert _all_nan(record.g_best)

    def test_g_best_stays_without_an_improvement(self):
        record = _tell(_record(), _rows(1.0), [3.0], _rows(0.1), improved=True)
        record = _tell(record, _rows(2.0), [9.0], _rows(0.5), improved=False)
        np.testing.assert_array_equal(record.g_best, _rows(0.1)[0])

    def test_the_last_point_of_a_population_step_is_its_best_row(self):
        record = _tell(
            _record(), _rows(1.0, 2.0), [3.0, 1.0], improved=True, best_index=1
        )
        # A stalled generation: worse than the best, still the last one.
        record = _tell(record, _rows(5.0, 6.0), [8.0, 9.0], best_index=0)
        np.testing.assert_array_equal(record.last_x, _rows(5.0)[0])
        assert float(record.last_f) == 8.0
        assert _all_nan(record.last_g)

    def test_the_last_point_of_a_gradient_step_is_its_iterate(self):
        # Row 1 is a better draw around the iterate; row 0 is the point.
        record = _tell(
            _record(),
            _rows(1.0, 2.0),
            [3.0, 1.0],
            _rows(0.1, 0.2),
            improved=True,
            best_index=1,
            last_index=0,
        )
        np.testing.assert_array_equal(record.last_x, _rows(1.0)[0])
        assert float(record.last_f) == 3.0
        np.testing.assert_array_equal(record.last_g, _rows(0.1)[0])
        np.testing.assert_array_equal(record.g_best, _rows(0.2)[0])

    def test_tell_traces_under_jit(self):
        record = jax.jit(_tell, static_argnames=())(
            _record(), _rows(1.0, 2.0), [2.0, 1.0]
        )
        assert int(record.window_next) == 2


class TestArchive:
    def test_best_k_distinct_rows_best_first_nan_padded(self):
        record = _tell(
            _record(k=3), _rows(5.0, 1.0, 5.0, 2.0), [5.0, 1.0, 4.0, 2.0]
        )
        archive_x, archive_f, archive_g, archive_order = record.archive()
        # The two rows at 5.0 are one point: only the better one stays.
        np.testing.assert_array_equal(archive_f, [1.0, 2.0, 4.0])
        np.testing.assert_array_equal(archive_x, _rows(1.0, 2.0, 5.0))
        assert _all_nan(archive_g)
        np.testing.assert_array_equal(
            jnp.argsort(archive_order), [0, 2, 1]
        )  # 1.0, then 5.0 again, then 2.0

    def test_the_order_is_that_of_the_evaluations(self):
        record = _record(k=2)  # W = 8
        for i in range(11):
            # The ring wraps; the losses are not in the order of time.
            record = _tell(record, _rows(i), [(i * 5) % 11])
        archive_x, _, _, archive_order = record.archive()
        points = np.asarray(archive_x)[:, 0]
        # The window holds 3 to 10, so its oldest row is 3.
        np.testing.assert_array_equal(archive_order, points - 3)
        bundle = build_warm_bundle(self._best(), record)
        np.testing.assert_array_equal(bundle.archive_order, archive_order)

    def _best(self):
        return TransferBundle(
            x=_rows(9.0)[0],
            f=jnp.asarray(1.0),
            sigma=jnp.asarray(0.3),
            conf_sigma=jnp.asarray(CONF_EXACT),
        )

    def test_unfilled_rows_are_nan(self):
        archive_x, archive_f, _, archive_order = _tell(
            _record(k=3), _rows(1.0), [1.0]
        ).archive()
        assert archive_f[0] == 1.0
        assert _all_nan(archive_order[1:]) and archive_order[0] >= 0
        assert _all_nan(archive_f[1:]) and _all_nan(archive_x[1:])

    def test_distinct_is_bitwise(self):
        # 0.0 and -0.0 compare equal as floats but differ in bits.
        xs = jnp.stack([jnp.zeros(D), -jnp.zeros(D)])
        _, archive_f, _, _ = _tell(_record(k=2), xs, [1.0, 2.0]).archive()
        np.testing.assert_array_equal(archive_f, [1.0, 2.0])


class TestSecantPair:
    def test_two_gradient_steps_give_the_pair(self):
        record = _record().move_centre(_rows(1.0)[0], _rows(0.5)[0])
        record = record.move_centre(_rows(3.0)[0], _rows(1.5)[0])
        s, y = record.secant_pair()
        np.testing.assert_array_equal(s, _rows(2.0)[0])
        np.testing.assert_array_equal(y, _rows(1.0)[0])

    def test_a_population_step_in_between_drops_the_pair(self):
        record = _record().move_centre(_rows(1.0)[0], _rows(0.5)[0])
        record = record.move_centre(_rows(2.0)[0])
        record = record.move_centre(_rows(3.0)[0], _rows(1.5)[0])
        s, y = record.secant_pair()
        assert _all_nan(s) and _all_nan(y)


#                                                                  The builder
# =============================================================================


class TestBuildWarmBundle:
    def test_carries_the_full_bundle_and_fills_the_slots(self):
        record = _record(k=2)
        record = _tell(
            record,
            _rows(1.0, 2.0),
            [2.0, 1.0],
            _rows(0.1, 0.2),
            improved=True,
            best_index=1,
        )
        record = record.move_centre(_rows(1.0)[0], _rows(0.1)[0])
        record = record.move_centre(_rows(2.0)[0], _rows(0.2)[0])
        full = TransferBundle(
            x=_rows(2.0)[0],
            f=jnp.asarray(1.0),
            sigma=jnp.asarray(0.3),
            conf_sigma=jnp.asarray(CONF_ESTIMATED),
        )
        bundle = build_warm_bundle(full, record)
        for name in ("x", "f", "sigma", "conf_sigma", "moves_iterate"):
            assert _equal(getattr(bundle, name), getattr(full, name))
        np.testing.assert_array_equal(bundle.g_best, _rows(0.2)[0])
        np.testing.assert_array_equal(bundle.archive_f, [1.0, 2.0])
        np.testing.assert_array_equal(bundle.archive_g, _rows(0.2, 0.1))
        np.testing.assert_allclose(bundle.last_step, _rows(1.0)[0])
        np.testing.assert_allclose(bundle.last_grad_change, _rows(0.1)[0])
        assert not bool(bundle.shape.has_diagonal)

    def test_the_shape_of_the_outgoing_search_passes_through(self):
        subs = [_sub("adam", learning_rate=0.1)[0], _sub("sepcmaes")[0]]
        x = jnp.full(6, 0.5)
        states = [
            sub.init_fn(x, k)
            for sub, k in zip(subs, jr.split(jr.key(0)), strict=True)
        ]
        wide = jnp.geomspace(1.0, 100.0, 6)
        states[1] = states[1].replace(C=wide, generation_counter=10_000)
        read = jax.jit(lambda i: outgoing_shape(subs, states, i, x))
        # Adam learns no shape, and a negative index is clamped.
        assert not bool(read(0).has_diagonal)
        assert not bool(read(-1).has_diagonal)
        shape = read(1)
        assert bool(shape.has_diagonal)
        np.testing.assert_allclose(
            (shape.diagonal / shape.diagonal[0]) ** 2, wide, rtol=1e-4
        )
        full = TransferBundle(
            x=x,
            f=jnp.asarray(1.0),
            sigma=jnp.asarray(0.3),
            conf_sigma=jnp.asarray(CONF_ESTIMATED),
            shape=shape,
        )
        got = build_warm_bundle(full, WarmRecord.init(x, 2)).shape
        for a, b in zip(
            jax.tree.leaves(got), jax.tree.leaves(shape), strict=True
        ):
            np.testing.assert_array_equal(a, b)

    def test_the_mean_of_the_outgoing_search_passes_through(self):
        subs = [
            _sub("adam", learning_rate=0.1)[0],
            _sub("sepcmaes")[0],
            _sub("pso")[0],
        ]
        x = _rows(5.0)[0]
        states = [sub.init_fn(x, jr.key(0)) for sub in subs]
        states[1] = states[1].replace(mean=_rows(4.5)[0])
        read = jax.jit(lambda i: outgoing_mean(subs, states, i, x))
        # Adam and PSO sample around no mean; a negative index is clamped.
        assert _all_nan(read(0)) and _all_nan(read(2)) and _all_nan(read(-1))
        np.testing.assert_array_equal(read(1), _rows(4.5)[0])

        best, record = self._stalled()
        best = eqx.tree_at(lambda b: b.mean, best, read(1))
        bundle = build_warm_bundle(best, record)
        np.testing.assert_array_equal(bundle.mean, _rows(4.5)[0])
        # The mean does not replace the last point.
        np.testing.assert_array_equal(bundle.x, x)
        assert float(bundle.f) == 9.0
        # Without a usable last point both the point and the mean go.
        best, record = self._stalled(last_f=NAN)
        best = eqx.tree_at(lambda b: b.mean, best, read(1))
        assert _all_nan(build_warm_bundle(best, record).mean)

    def _stalled(self, last_x=5.0, last_f=9.0):
        """Best at 1.0 with loss 1, then a worse gradient step."""
        record = _tell(_record(), _rows(1.0), [1.0], _rows(0.1), improved=True)
        record = _tell(record, _rows(last_x), [last_f], _rows(0.5))
        best = TransferBundle(
            x=_rows(1.0)[0],
            f=jnp.asarray(1.0),
            sigma=jnp.asarray(0.3),
            conf_sigma=jnp.asarray(CONF_EXACT),
            moves_iterate=jnp.asarray(False),
        )
        return best, record

    def test_after_a_stall_the_point_is_the_last_one(self):
        best, record = self._stalled()
        bundle = build_warm_bundle(best, record)
        np.testing.assert_array_equal(bundle.x, _rows(5.0)[0])
        assert float(bundle.f) == 9.0
        np.testing.assert_array_equal(bundle.g_best, _rows(0.5)[0])
        # The receiver holds the best point, but not this one.
        assert bool(bundle.moves_iterate)

    @pytest.mark.parametrize(
        "last", [{"last_f": NAN}, {"last_f": jnp.inf}, {"last_x": NAN}]
    )
    def test_a_non_finite_last_point_falls_back_to_the_best(self, last):
        best, record = self._stalled(**last)
        bundle = build_warm_bundle(best, record)
        np.testing.assert_array_equal(bundle.x, best.x)
        assert float(bundle.f) == 1.0
        np.testing.assert_array_equal(bundle.g_best, _rows(0.1)[0])
        assert not bool(bundle.moves_iterate)

    def test_an_improving_gradient_run_hands_over_its_best_point(self):
        record = _record()
        for x, f in ((3.0, 9.0), (2.0, 4.0), (1.0, 1.0)):
            record = _tell(record, _rows(x), [f], _rows(2 * x), improved=True)
            record = record.move_centre(_rows(x)[0], _rows(2 * x)[0])
            best = TransferBundle(
                x=_rows(x)[0],
                f=jnp.asarray(f),
                sigma=jnp.asarray(0.3),
                conf_sigma=jnp.asarray(CONF_EXACT),
            )
            bundle = build_warm_bundle(best, record)
            for name in ("x", "f", "sigma", "conf_sigma", "moves_iterate"):
                assert _equal(getattr(bundle, name), getattr(best, name))
            assert _equal(bundle.g_best, record.g_best)


#                                                                    The scale
# =============================================================================


class TestScale:
    def test_sampler_scale_of_a_normal_sampler_is_about_one(self):
        scale = sampler_scale(normal_sampling, jr.key(0), jnp.zeros(4), 512)
        assert 0.9 < float(scale) < 1.1

    def test_a_sampler_without_spread_gives_one(self):
        scale = sampler_scale(constant_sampling, jr.key(0), jnp.zeros(4))
        assert float(scale) == 1.0

    def test_s0_is_the_receivers_own_init_scale(self):
        problem = sphere_problem(D)
        sub = optstep_to_subopt(
            OptimizationStep(optimizer="sepcmaes"), **problem
        )
        state = sub.init_fn(problem["model"], jr.key(0))
        own, _ = sub.transfer_read_fn(state)
        assert float(warm_scale(sub, state, 7.0)) == pytest.approx(float(own))

    def test_s0_falls_back_to_the_sampler_scale(self):
        # L-BFGS's reader reports nothing on a fresh state.
        problem = sphere_problem(D)
        sub = optstep_to_subopt(OptimizationStep(optimizer="lbfgs"), **problem)
        state = sub.init_fn(problem["model"], jr.key(0))
        assert float(warm_scale(sub, state, 7.0)) == 7.0


#                                                                  The applier
# =============================================================================


def _sub(name, **hyperparameters):
    problem = sphere_problem(D)
    step = OptimizationStep(optimizer=name, hyperparameters=hyperparameters)
    sub = optstep_to_subopt(step, **problem)
    return sub, sub.init_fn(problem["model"], jr.key(0))


def _warm_bundle(x_value=2.0, sigma=0.3, f=1.0):
    record = _tell(
        _record(k=4),
        _rows(1.5, 2.5, 3.0),
        [3.0, 2.0, 4.0],
    )
    # The last point is also the best one, unless it is not finite.
    record = _tell(record, _rows(x_value), [f], improved=True)
    full = TransferBundle(
        x=jnp.full((D,), x_value, dtype=float),
        f=jnp.asarray(f),
        sigma=jnp.asarray(sigma),
        conf_sigma=jnp.asarray(CONF_ESTIMATED),
    )
    return build_warm_bundle(full, record)


S0 = jnp.asarray(0.5)


class TestWarmHandshake:
    def test_optstep_to_subopt_carries_the_warm_writer(self):
        sub, _ = _sub("pso")
        assert sub.warm_write_fn is not None

    @pytest.mark.parametrize(
        "name", ["differential_evolution", "shade", "pso"]
    )
    def test_seeded_receivers_evaluate_the_rows_their_writer_stores(
        self, name
    ):
        sub, state = _sub(name)
        bundle = _warm_bundle()

        @jax.jit
        def handover(state, bundle):
            return warm_handshake(
                sub, state, bundle, S0, normal_sampling, KEY_RESET, KEY_ASK
            )

        new_state, population = handover(state, bundle)
        # Under jit, as every wrapper runs it, the evaluated rows are
        # the stored rows bit for bit.
        np.testing.assert_array_equal(new_state.population, population)
        rows, _, seeded = warm_population(bundle, sub.popsize, KEY_ASK, S0)
        # x and the three archive rows lead, best first, exactly. The
        # fill rows match the eager draw up to rounding.
        assert int(jnp.sum(seeded)) == 4
        np.testing.assert_array_equal(population[:4], rows[:4])
        np.testing.assert_allclose(population, rows, rtol=1e-6)
        np.testing.assert_array_equal(population[0], bundle.x)

    def test_an_own_ask_receiver_asks_from_the_written_state(self):
        sub, state = _sub("sepcmaes")
        bundle = _warm_bundle()
        new_state, population = warm_handshake(
            sub, state, bundle, S0, normal_sampling, KEY_RESET, KEY_ASK
        )
        written = sub.warm_write_fn(
            sanitize_warm_bundle(bundle, S0), state, KEY_ASK, S0
        )
        expected_rows, expected_state = sub.step_fn(None, written, KEY_ASK)
        assert _equal(population, expected_rows)
        assert _equal(new_state, expected_state)

    def test_a_reset_receiver_is_reset_around_x_then_written(self):
        sub, state = _sub("lbfgs")
        bundle = _warm_bundle()
        new_state, population = warm_handshake(
            sub, state, bundle, S0, normal_sampling, KEY_RESET, KEY_ASK
        )
        clean = sanitize_warm_bundle(bundle, S0)
        expected = sub.warm_write_fn(
            clean, sub.init_fn(bundle.x, KEY_RESET), KEY_ASK, S0
        )
        assert _equal(new_state, expected)
        np.testing.assert_array_equal(population, bundle.x[None])

    def test_the_sigma_is_clamped_to_s0(self):
        sub, state = _sub("sepcmaes")
        bundle = _warm_bundle(sigma=1e-9)
        new_state, _ = warm_handshake(
            sub, state, bundle, S0, normal_sampling, KEY_RESET, KEY_ASK
        )
        sigma, conf = sub.transfer_read_fn(new_state)
        assert float(conf) == CONF_EXACT or float(sigma) > 0.0
        assert float(sigma) == pytest.approx(float(S0) * 1e-6, rel=1e-5)

    def test_a_non_finite_best_point_returns_the_held_population(self):
        sub, state = _sub("lbfgs")
        held = jnp.full((1, D), 9.0)
        new_state, population = warm_handshake(
            sub,
            state,
            _warm_bundle(x_value=jnp.nan),
            S0,
            normal_sampling,
            KEY_RESET,
            KEY_ASK,
            held_population=held,
        )
        np.testing.assert_array_equal(population, held)
        # No reset: the receiver resumes its own state.
        assert _equal(
            jax.tree.leaves(new_state)[: len(jax.tree.leaves(state))],
            jax.tree.leaves(state),
        )

    def test_a_population_receiver_without_a_best_point_asks(self):
        sub, state = _sub("pso")
        new_state, population = warm_handshake(
            sub,
            state,
            _warm_bundle(x_value=jnp.nan),
            S0,
            normal_sampling,
            KEY_RESET,
            KEY_ASK,
        )
        assert population.shape == (sub.popsize, D)
        assert bool(jnp.all(jnp.isfinite(population)))

    def test_force_reset_resets_a_continue_receiver(self):
        sub, state = _sub("sepcmaes")
        assert sub.opt_state_handshake == "continue"
        bundle = _warm_bundle()
        new_state, _ = warm_handshake(
            sub,
            state,
            bundle,
            S0,
            normal_sampling,
            KEY_RESET,
            KEY_ASK,
            force_reset=True,
        )
        written = sub.warm_write_fn(
            sanitize_warm_bundle(bundle, S0),
            sub.init_fn(bundle.x, KEY_RESET),
            KEY_ASK,
            S0,
        )
        _, expected = sub.step_fn(None, written, KEY_ASK)
        assert _equal(new_state, expected)

    def test_without_a_warm_writer_the_full_writer_takes_the_clean_bundle(
        self,
    ):
        calls = []

        def write(bundle, state):
            calls.append(bundle)
            return state

        sub = grad_sub_optimizer(
            optax.sgd(0.1), name_hash=1, transfer_write_fn=write
        )
        state = sub.init_fn(jnp.zeros(D), KEY_RESET)
        warm_handshake(
            sub,
            state,
            _warm_bundle(sigma=1e9),
            S0,
            normal_sampling,
            KEY_RESET,
            KEY_ASK,
        )
        (seen,) = calls
        assert float(seen.sigma) == pytest.approx(100 * float(S0))
        assert float(seen.conf_sigma) == CONF_EXACT

    def test_traces_under_jit(self):
        sub, state = _sub("shade")
        bundle = _warm_bundle()

        @jax.jit
        def run(state, bundle):
            return warm_handshake(
                sub, state, bundle, S0, normal_sampling, KEY_RESET, KEY_ASK
            )

        _, population = run(state, bundle)
        assert population.shape == (sub.popsize, D)
