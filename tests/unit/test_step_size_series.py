"""The step-size series: export, the opt-in path and the databank (ADR 0030).

A run made with ``record_step_size`` carries ``HistoryState.step_size``
(l2co-optimizers); l2co exports it as the ``step_size`` variable and the
databank stores it. A run without it keeps its structure: no variable.
"""

from __future__ import annotations

from pathlib import Path

import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest
import xarray as xr
from l2co_optimizers import HistoryState
from l2co_tasks import create_bbob_task

from l2co._src.databank.reader import load_databank_dataset, load_loss_raw
from l2co._src.databank.verify import verify_databank
from l2co._src.databank.writer import (
    _dump_task_runs,
    _dump_template_runs,
    dump_databank_finalize,
)
from l2co.history import history_to_xarray, history_to_xarray_realizations
from l2co.naming import OUTPUT_MIN, STEP_SIZE
from l2co.optimization import OptimizationStep, RolloutWrapper
from l2co.optimization import init_run_state
from l2co.sampling import get_sampler

from .test_databank import (  # noqa: F401  (fixtures)
    make_loss_ds,
    steps,
    tasks,
)

pytestmark = pytest.mark.filterwarnings("ignore")

NAME = "bbob"
BS = 16


def _reduced(step_size=None, n=3) -> HistoryState:
    return HistoryState.from_reduced(
        jnp.arange(n, dtype=float),
        jnp.ones(n),
        jnp.zeros(n),
        jnp.ones(n, int),
        jnp.ones(n, int),
        jnp.ones(n, int),
        step_size=step_size,
    )


#                                                                    export
# =============================================================================


def test_export_without_the_series_has_no_variable():
    assert STEP_SIZE not in history_to_xarray(_reduced())


def test_export_carries_the_series():
    ds = history_to_xarray(_reduced(jnp.array([2.0, 1.0, 0.5])))
    np.testing.assert_array_equal(
        ds[STEP_SIZE].values.ravel(), [2.0, 1.0, 0.5]
    )
    assert ds[STEP_SIZE].dims == ds[OUTPUT_MIN].dims


def test_realization_export_carries_the_series():
    batched = HistoryState.from_reduced(
        *(
            jnp.stack([a, a])
            for a in (
                jnp.arange(3, dtype=float),
                jnp.ones(3),
                jnp.zeros(3),
                jnp.ones(3, int),
                jnp.ones(3, int),
                jnp.ones(3, int),
            )
        ),
        step_size=jnp.array([[2.0, 1.0, 0.5], [3.0, 2.0, 1.0]]),
    )
    batched = HistoryState(
        **{
            **{f: getattr(batched, f) for f in batched.__dataclass_fields__},
            "cursor": jnp.array([3, 3]),
        }
    )
    ds = history_to_xarray_realizations(batched)
    assert ds[STEP_SIZE].dims == ds[OUTPUT_MIN].dims
    np.testing.assert_array_equal(
        ds[STEP_SIZE].sel(realization=1).values.ravel(), [3.0, 2.0, 1.0]
    )


#                                                                   opt-in
# =============================================================================


def _task():
    return create_bbob_task(fn_name="sphere", dimensionality=3, seed=0)


SEP = OptimizationStep(
    optimizer="sepcmaes", hyperparameters={"popsize": 6, "std_init": 2.0}
)


def test_init_run_state_does_not_record_by_default():
    state = init_run_state(SEP, _task(), jr.key(0))
    assert not state.update_class.record_step_size


def test_init_run_state_records_on_request():
    state = init_run_state(SEP, _task(), jr.key(0), record_step_size=True)
    assert state.update_class.record_step_size


def test_rollout_export_carries_the_series_on_request():
    task = _task()
    sampler = get_sampler("normal")
    out = {}
    for record in (False, True):
        wrapper = RolloutWrapper.init(
            optimizer=SEP,
            task=task,
            sampler=sampler,
            key=jr.key(0),
            record_step_size=record,
        )
        _, _, history = wrapper.batch_evaluate(
            key=jr.key(0), n_iterations=5, n_realizations=2
        )
        out[record] = history_to_xarray_realizations(history)
    assert STEP_SIZE not in out[False]
    sigma = out[True][STEP_SIZE].values
    assert sigma.shape == out[True][OUTPUT_MIN].shape
    assert np.all(np.isfinite(sigma)) and np.all(sigma > 0)
    # Recording reads the state; it does not change the run.
    xr.testing.assert_identical(out[False], out[True].drop_vars(STEP_SIZE))


#                                                                  databank
# =============================================================================


def _runs(rundir: Path, task, steps, with_step_size) -> list:
    rundir.mkdir(parents=True, exist_ok=True)
    step_paths = {}
    for s in steps:
        ds = make_loss_ds(8, scale=10.0)
        if with_step_size(s):
            ds[STEP_SIZE] = xr.full_like(ds[OUTPUT_MIN], 0.25)
        p = rundir / f"{task.hash}_{s.hash}.nc"
        ds.to_netcdf(p)
        step_paths[s] = p
    return [(task, step_paths)]


def _dump(root: Path, runs, mode="error") -> Path:
    plan = _dump_template_runs(
        runs,
        root,
        NAME,
        mode=mode,
        easiest_quantile=0.75,
        taskset=None,
        budget_steps=BS,
    )
    return dump_databank_finalize(_dump_task_runs(runs, plan), plan)


def test_the_store_holds_the_series_and_verify_accepts_it(
    tmp_path, tasks, steps
):
    runs = [
        *_runs(tmp_path / "r0", tasks[0], steps, lambda s: True),
        *_runs(tmp_path / "r1", tasks[1], steps, lambda s: True),
    ]
    _dump(tmp_path, runs)
    ds = load_databank_dataset(NAME, [s.name for s in steps], tmp_path)
    assert STEP_SIZE in ds
    np.testing.assert_allclose(ds[STEP_SIZE].values, 0.25)
    raw = load_loss_raw(NAME, tmp_path, tasks[0].hash, steps[0].hash)
    np.testing.assert_allclose(raw[STEP_SIZE].values, 0.25)
    report = verify_databank(tmp_path, NAME)
    assert not [f for f in report.findings if STEP_SIZE in str(f)]


def test_a_store_without_the_series_is_unchanged(tmp_path, tasks, steps):
    _dump(tmp_path, _runs(tmp_path / "r", tasks[0], steps, lambda s: False))
    assert STEP_SIZE not in load_databank_dataset(
        NAME, [s.name for s in steps], tmp_path
    )


def test_a_task_whose_schedules_disagree_is_refused(tmp_path, tasks, steps):
    runs = _runs(tmp_path / "r", tasks[0], steps, lambda s: s is steps[0])
    with pytest.raises(ValueError, match="step-size series"):
        _dump(tmp_path, runs)


def test_a_task_that_does_not_match_the_store_is_refused(
    tmp_path, tasks, steps
):
    runs = [
        *_runs(tmp_path / "r0", tasks[0], steps, lambda s: True),
        *_runs(tmp_path / "r1", tasks[1], steps, lambda s: False),
    ]
    with pytest.raises(ValueError, match="store has the step-size"):
        _dump(tmp_path, runs)


def test_append_refuses_runs_with_another_setting(tmp_path, tasks, steps):
    _dump(tmp_path, _runs(tmp_path / "r0", tasks[0], steps, lambda s: False))
    runs = _runs(tmp_path / "r1", tasks[1], steps, lambda s: True)
    with pytest.raises(ValueError, match=STEP_SIZE):
        _dump(tmp_path, runs, mode="append")
