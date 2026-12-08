# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**L2CO (Learning to Choose Optimizers)** is a research framework that learns to *select* from a set of static optimizers (Adam, SGD, CMA-ES, etc.) based on problem features and optimization history, rather than designing a new optimizer from scratch. Built on JAX/Equinox. Supports Python 3.12 and 3.13.

The package uses a **src layout** (`src/l2co/`) and is managed with `uv` (see `uv.lock`). It depends on four sibling editable packages declared under `[tool.uv.sources]`: `l2co-tasks` (task definitions, exposes `Task` and `create_*_task` factories), `l2co-optimizers` (the bare optimizers — registry, `UpdateClass`, `OptimizationStep`, state transfer, `optimizer_parts`; see below), `f3dasm`, and `bessaplots`.

## Commands

```bash
# Install / sync the environment (uv-managed)
uv sync

# Run all tests (unit + integration; slow rollouts are marked)
make test            # → uv run pytest
uv run pytest -m "not slow"           # exclude full JAX rollouts
uv run pytest tests/integration/test_run_optimization.py -k "test_pde"

# Lint
make lint            # → uv run ruff check
uv run ruff check --fix

# Build docs / package
make docs            # → uv run mkdocs build → site/
make build           # → uv build
```

**Ruff config** (`pyproject.toml`): line length 79. Lint excludes `tests/`, `experiments/*`, `notebooks/`, `docs/source`. Selects E, W, F, I, B, UP. Ignores E226, E402, E721, E3, E731, C901, F722. `notebooks/` and `docs/*.ipynb` are also globally excluded via `extend-exclude`.

**Pytest marker**: `slow` — tests that exercise full JAX rollouts. Excluded from default PR runs via `-m "not slow"`.

## Architecture

### Public facade vs. `_src/`

`src/l2co/` is a **stable public facade**: top-level modules (`data.py`, `models.py`, `optimization.py`, `features.py`, `history.py`, `optimizers.py`, `plotting.py`, `sampling.py`, `validation.py`, `budget.py`, `naming.py`) re-export from the private `src/l2co/_src/` implementation. **All external users — including `experiments/` — must import only from the facade**, never from `l2co._src.*`. `tests/unit/test_experiments_no_private_imports.py` enforces this via AST walk and will fail CI if violated.

Inside the package every import is absolute (`from l2co._src.data import DataLoader`, never `from .data import ...`); ruff's `TID252` with `ban-relative-imports = "all"` enforces this.

When adding a new public symbol: implement in `_src/`, then add to the matching facade module (`l2co.<area>`) **and** to `src/l2co/__init__.py` if it should be importable as `l2co.X`.

### Two-Stage Optimizer Selection

```
Stage 0 (ScikitStage0Model / EquinoxStage0Model — both subclass Stage0Model)
  Input:  Task features only
  Output: Initial optimizer logits

Stage 1 (EquinoxStage1Model — subclasses Stage1Model)
  Input:  Task features + optimizer features + optimization history
  Output: Per-step optimizer selection logits
  Key components:
    - LSTM_Encoder: encodes optimization trajectory
    - MixedEmbedding: handles categorical + continuous features
    - MLP: final classification head
```

`L2COModel` combines both stages and is the main inference entry point. `Stage0Loader` / `Stage1Loader` handle (de)serialization. All of these are importable as `l2co.<name>` or `l2co.models.<name>`.

### Core Data Flow

1. **Dataset creation** (`experiments/create_optimization_dataset/`) — run an algorithm portfolio on benchmark problems (BBOB, CEC2005, PDE) via `RunOptimization` (a `DataGenerator`), collect RTD trajectories as xarray `Dataset`s.
2. **Data loading** (`l2co.data`, backed by `l2co._src.data/` and `l2co._src.optimization_dynamics`) — a single `DataLoader` holds both the loss trajectories and the ERT performance metrics and owns all the operations (selection, feature extraction, `to_traj_and_stair`, `ertd_profile`, `expected_runtime`, `to_params`, `report`). It loads xarray data **lazily** (zarr-backed; operations stay lazy w.r.t. the heavy `loss_history` variables), extracts features via `FeatureProcessor`, and splits train/val. `OptimizationDynamics` is the learning dataset `to_params` produces.
3. **Training** — Stage 0 (`experiments/l2co_train_stage0/`) trains sklearn regressors or Equinox MLPs; Stage 1 (`experiments/l2co_train_stage1/`) trains LSTM+MLP with MSE loss (`mse_loss` / `train_equinox` in `l2co.models`).
4. **Inference** (`l2co.optimization`) — `RolloutWrapper` applies model predictions, calls the selected optimizer via `UpdateClass`, accumulates `HistoryState` / `OptHistory`.

See `experiments/README.md` for full pipeline documentation including Hydra configuration.

### Public surface (`l2co.<module>`)

| Facade module | Re-exports | Backed by |
|---|---|---|
| `l2co.models` | `AbstractModel`, `Stage0Model`, `ScikitStage0Model`, `EquinoxStage0Model`, `Stage1Model`, `EquinoxStage1Model`, `L2COModel`, `LSTM_Encoder`, `MLP`, `Stage0Loader`, `Stage1Loader`, `mse_loss`, `train_equinox` | `_src/models/` (split into `base`, `components`, `stage0`, `stage1`, `l2co_model`, `training`) |
| `l2co.data` | `DataLoader`, `create_combined_odata`, `performance_profile`, `scoring_loss` | `_src/data/` (`loader`, `baselines`, `report_helpers`) + `_src/data_validation` + `_src/performance` (`performance_profile` and `DataLoader.expected_runtime`, `docs/adr/0021`; `calculate_ert`'s `evaluation_budget=B` ignores points with `fevals > B` and charges a missed run at most B, `docs/adr/0027`; `scoring_loss`, `docs/adr/0024`: the one rule for which loss series a score reads — a noisy task's noise-free `output_min_true` where the task has it, `output_min` otherwise; a task with it on some runs only (from combining sources: an overlay read, `DataLoader.join` / `+`) raises. `shift_to_quality_value` applies it, so targets (with the random-search anchor), ERT and the dump's breach record all follow; `DataLoader._performance` and the report's final-loss scores read it too. `to_traj_and_stair` stays on the observed series: it is the model's input) |
| `l2co.databank` | `dump_databank`, `dump_runs`, `check_run_settings`, `RunSettingsError`, `check_f_star`, `FStarError`, `load_databank`, `load_databank_dataset`, `load_databank_performance`, `load_loss_raw`, `load_taskset`, `save_taskset`, `loss_preprocess`, `populated_pairs`, `populated_iterations`, `verify_databank`, `DatabankVerificationReport`, `VerificationFinding`, `databank_root`, `zarr_store_path`, `BUDGET_STEPS`, `DATABANK_PROTOCOL`, `store_stamp`, `StoreProtocolError` | `_src/databank/` (`layout`, `schema`, `records`, `reader`, `writer`, `tasksets`, `verify`, `stamp`) — a consolidated-zarr databank: a whole dataset in one store (chunk per `(task, optimizer)`) for fast subset reads at scale. `loss_history` is pre-interpolated to `BUDGET_STEPS`; the raw variable-length histories live in a `loss_history_raw/` netCDF sidecar and named selections under `tasksets/`. **Every new store carries a protocol stamp** (`docs/adr/0025`): `l2co_stamp.json` inside the store, naming `DATABANK_PROTOCOL` (set by hand in `_src/databank/stamp.py`; bump it in any change after which new numbers are not comparable with stored ones). It is a plain file, not a zarr root attribute, because every `to_zarr(mode="a")` replaces those. `_open_store` (so every reader), `mode="append"` and `mode="replace"` refuse a store whose stamp is missing or different with `StoreProtocolError`, before anything is read, written or deleted; `verify_databank` audits it anyway and reports a `store.protocol` ERROR. A store without a stamp was written by l2co 1.8.x or earlier. **Stores hold gaps** (`docs/adr/0027`, protocol `dataset-paper-2026-11.1`): `records._build_task_records` computes the dump-time scores (targets, success/cost, breaches) from the losses, then `records.to_gap` subtracts f* (`global_min`) in float64 from `output_min` / `output_min_true` / `output_mean`; the per-task float64 `f_star` variable and the raw files' `f_star` / `value_kind` attributes record it, and `reader._add_f_star` (behind every `load_databank*`) and `load_loss_raw` add it back, so readers return float64 losses (a task without a finite f* is stored raw). `evaluation_budget=` (B per task hash) on `dump_databank` / `dump_runs` / `dump_databank_template` (the parallel path carries it in `DumpPlan.evaluation_budget`) checks every cell (`n*lambda <= B < (n+1)*lambda` for a fixed cost lambda read from `fevals`, `n == B` for a varying cost), cuts the scores at B and stores the per-task `evaluation_budget` variable; an append refuses a differing B or mixing budgeted and unbudgeted; without it nothing changes. `run_settings=` (plain JSON, opaque) goes into the stamp at creation and is compared on append; `check_run_settings(root, dataset_name, run_settings)` is the create step's check (`RunSettingsError`, a `StoreProtocolError`). An append refuses a task whose f\* differs from the stored `f_star` (exact float64, NaN equals NaN; `global_min` is not in `Task.hash` since l2co-tasks 0.5.0); `check_f_star(root, dataset_name, f_star_by_task)` is the create step's check (`FStarError`, a `ValueError`). A store has the noise-free series `output_min_true` exactly when it holds a noisy task, one with a `loss_fn_true` (`docs/adr/0024`): the template is sized from the first such task (no file read to choose it), a noise-free task's cells of it are never written (no chunk file, NaN on read), the dump refuses a task with the series on some schedules only, a `loss_fn_true` task without it, or the series on a task without `loss_fn_true`, append refuses noisy runs into a store without it, and `verify_databank` treats it as conditional. `records.py` holds the shared f3dasm/ERT pipeline (`_iter_task_runs`, `_build_task_records`, `loss_preprocess`). `dump_databank` is f3dasm bookkeeping (three `ExperimentData` tables -> a `runs` list) on top of `dump_runs`, which drives the three phases serially; a caller that already holds runs uses the latter |
| `l2co.optimization` | `RolloutWrapper`, `RunOptimization`, `RunState`, `UpdateClass`, `OptimizationStep`, `reset`, `run`, `evaluate`, `init_run_state`, `task_bounds`, `refuse_constraints`, `noise_free_loss` | `_src/rollout/` (`rollout_wrapper`, `dataset_generation`), `l2co_optimizers` (`UpdateClass` — whose methods are the run loop — `RunState`, `reset`, `run`, `evaluate` and `OptimizationStep`, re-exported; `docs/adr/0017`), `_src/task_bridge` (`init_run_state`; `docs/adr/0018`; `task_bounds` / `refuse_constraints`, `docs/adr/0020`; `noise_free_loss`, `docs/adr/0024`) |
| `l2co.features` | `FeatureProcessor`, `MixedEmbedding`, `preprocessing_factory`, `DERIVED_FEATURES` | `_src/task_features`, `_src/preprocessing`. `DERIVED_FEATURES` maps a feature name to a function of the task tag, for schema features that are *computed* rather than stored (currently `deterministic`, read off the `noise` tag). Deriving keeps `Task.hash` — and so every databank `taskID` — unchanged, letting an existing store gain a feature with no trajectory re-runs; a tag that already carries the key wins over the derivation |
| `l2co.history` | `HistoryState`, `OptHistory`, `BatchState`, `history_to_xarray`, `history_to_xarray_realizations`, `history_to_dataloader` | the three states are re-exported from `l2co_optimizers` (`docs/adr/0017`); the `history_to_*` exports live in `_src/history_state` because they need xarray, the ERT and `Task`. They add `output_min_true` only when the run recorded it (a noisy task; `docs/adr/0024`), so a noise-free run's dataset is unchanged, and `step_size` only for a run made with `record_step_size` (`init_run_state` / `RolloutWrapper.init` / `RunOptimization`; the optimizer's `transfer_read_fn` scale after each step, NaN where it has none; `docs/adr/0030`). A databank stores `step_size` when the runs carry it, and refuses a task or an append whose runs disagree with the store on it |
| `l2co.optimizers` | **The optimizer-authoring and switching surface** (`docs/adr/0007`). *Owned by l2co:* the *Task-level* registry (`optimizer_mapping`, `register_optimizer`, `meta_optimizers`; from `_src/task_bridge`, `docs/adr/0018` — the bare `optimizers` dict is imported from `l2co_optimizers`) and the **switching layer** (`_src/switching/`, `docs/adr/0019`): the sub-optimizer adapter (`SubOpt`, `grad_sub_optimizer`, `pop_sub_optimizer`, `optstep_to_subopt` — an optimizer's `optimizer_parts` plus its handshake), the handshake policy (`HandshakePolicy`, `HANDSHAKE_POLICY`, `DEFAULT_HANDSHAKE_POLICY`, `handshake_policy_for`, `population_best`, `population_best_one` — the single source of truth for which handshake an optimizer gets on a switch, shared with rl2co's env and wrappers; `docs/adr/0009`) and `menu_loss_and_grad` (the menu-dispatched evaluator that spends only the *active* optimizer's evaluation width instead of the menu-wide generation width, with branches deduplicated by `(kind, width)` — for compile time and introspection only, *not* runtime: XLA's CSE already collapses identical branch bodies, as `docs/adr/0011` records with measurements). *Re-exported from `l2co_optimizers`:* `UpdateClass`, contract types (`InitFunction`, `StepFunction`, `StopFunction`, `AskFunction`, `TransferReadFunction`, `TransferWriteFunction`, `InputParameters`, `OptState`, `SamplerFunction`, `PopSize`), loss helpers (`OptHistory`, `vmapped_loss*`), optimizer parts (`optimizer_parts`, `GradientParts`, `PopulationParts`), state transfer (`TransferBundle`, `build_transfer_fns`, the `FAMILY_*` / `CONF_*` constants — *what information* crosses a switch, as opposed to which population: one reader and one writer per optimizer rather than a pairwise table, carrying a search scale so a re-selected optimizer resumes at the current scale instead of its constructor's. `UpdateClass` carries `family` / `ask_fn` / `transfer_read_fn` / `transfer_write_fn` for it, and an optimizer whose `TransferSpec.own_ask` is set regenerates its own population through `ask_fn` rather than being handed one — every `'distribution'` algorithm plus the mutation GAs (`mr15ga`, `samrga`, `gesmrga`), because their next update reads state the handshake just wrote: cached draws for the former, the repaired `state.fitness` baseline for the latter. That repair *claims a measurement* about the handed-over point, and makes it unconditionally: whether a loss is deterministic is not something a handshake may read, and the bias it adds is one MR15-GA's own `(µ+λ)` selection already has; `docs/adr/0012`, `docs/adr/0013`, `docs/adr/0014`), built-ins (`normalized_optax_normal`, `shade_update`, `shade_popsize`), `create_schedules_experimentdata`, `register_schedule_namer`. Only what a sibling package uses, plus the bare-optimizer authoring surface, is public in `l2co-optimizers`; the per-library factories, `SHADE`, the L-BFGS building blocks, `resolve_popsize`, the `l2co_native_*` tables and the transfer tables are private there, so they are not re-exported here either | `_src/task_bridge` (registry), `_src/switching/` (`sub_optimizer`, `handshake_policy`, `menu_eval`), and re-exports of `l2co_optimizers` (`docs/adr/0016`) — the same objects, implemented in the sibling `l2co-optimizers` package (`../l2co-optimizers`, its own `CLAUDE.md`). Nothing *per-optimizer* is implemented in l2co: an optimizer's properties (factory, parts, transfer ports, `own_ask`) are `l2co-optimizers`'; deciding when and how to switch is l2co's. Downstream packages (rl2co, agentic-l2co) import from this facade or from `l2co_optimizers`, never `l2co._src.*` |
| `l2co.validation` | `validation_fn`, `normalize_budget_grid` | `_src/validation` |
| `l2co.naming` | xarray dimension/coord constants (`BUDGET`, `REALIZATION`, `PROBLEM`, `SCHEDULE`, `OPT_CHOICE`, …), variable names (`OUTPUT_MIN`, `OUTPUT_MIN_TRUE`, …) + typing aliases (`InputParameters`, `OptState`, `SamplerFunction`) | `_src/naming`, `_src/typing` |
| `l2co.budget` | `fixed_budget`, `based_on_dimensionality`, `evaluations_based_on_dimensionality`, `evaluation_budget` | `_src/budget`. A budget function returns a number of *iterations*. `RunOptimization` calls it as `budget_fn(task=task, optimizer=update_class)` after `RolloutWrapper.init`, with the run state's `UpdateClass`; the meta-optimizers (`meta_optimizer.py`, rl2co) still call `budget_fn(task=task)`. `fixed_budget` and `based_on_dimensionality` are iteration budgets and ignore `optimizer`. `evaluations_based_on_dimensionality` gives every run B = min(`evaluations_per_dimension`·d, `max_evaluations`) evaluations (defaults 1000 and 10⁵; d = `task.dimensionality`, the ambient dimension for an embedded task) and returns ⌊B/e⌋: e = `popsize`, or 1 when the optimizer sets `max_fevals_per_step` (L-BFGS, Nelder–Mead, which can pass B). An optimizer whose population shrinks (JDE21, MadDE, NL-SHADE-RSP) defines `generations_for_budget(B, d)` on its `UpdateClass` subclass; when present (looked up with `getattr`), its value is returned instead and wins over both rules for e (l2co#121). It raises `TypeError` without an `UpdateClass`, so it works in dataset generation only, and `ValueError` when B < e (0 iterations), or when `generations_for_budget` returns less than 1 (`docs/adr/0026`). `evaluation_budget(task, evaluations_per_dimension=1000, max_evaluations=100_000)` returns B itself, without needing an optimizer, for callers that must know the per-task evaluation budget. The `"l2co"` meta-optimizer reads `budget_fn(task=task)` as B evaluations: it switches once round(t·B) are spent and stops after the generation that reaches B (`docs/adr/0029`) |
| `l2co.sampling` | `random_sampling`, `grid_sampling`, `normal_sampling`, `xavier_sampling`, `constant_sampling`, `get_sampler` | re-exported from `l2co_optimizers` |
| `l2co.plotting` | `plot_ertd`, `plot_ertd_profile`, `plot_performance_profile`, `plot_metrics`, `plot_r2`, `plot_update_step`, `plot_2d/3d_loss_landscape*`, `generate_report`, `set_size`, `bbob`, `cec2005`, `get_schedule_styles`, … | `_src/visualize/` (`bbob_plot`, `cec2005_plot`, `colors`, `plotting`) |

### The l2co-optimizers boundary (`docs/adr/0016`)

l2co is the **bridge** between `l2co-tasks` and `l2co-optimizers`, which never import each other:
- **The task stops here** (`docs/adr/0018`). `l2co-optimizers` has no task type: bare factories take `model`, `loss_fn`, `pass_rng` as keywords. `_src/task_bridge.py` is the only place a `Task` meets an `OptimizationStep`: `optimizer_mapping(name)` returns a `task=`-taking factory (meta-optimizers as registered; bare ones wrapped to unpack the task), `register_optimizer` / `meta_optimizers` hold the meta-optimizers (raises on a bare name), and `init_run_state(optimizer, task, key)` resolves and builds the `RunState`. **Bounds come from the task** (`docs/adr/0020`): `task_bounds(task)` turns a task's `l2co_tasks.Box` into the `(lo, hi)` pair the factories' `bounded=` keyword takes, and raises for an `Inequality`, `Equality` or non-uniform box; `init_run_state` (the only place a factory is called from a task — `RolloutWrapper.init` builds its run state through it) fills `bounded=` from it; callers can't pass bounds. **So does a noisy task's noise-free loss** (`docs/adr/0024`): `noise_free_loss(task)` wraps `task.loss_fn_true` as the `UpdateClass.true_loss_fn` that makes the run record `HistoryState.output_min_true`; `init_run_state` attaches it only with `record_noise_free=True` (rl2co's environment appends histories with `HistoryState.add` and would change structure), and `RolloutWrapper.init` — so dataset generation — turns it on. A noisy task with a dataset raises (no batch channel); the whole-run scipy entries raise on their own. A path with no bounds channel calls `refuse_constraints(task, where)` — the public `l2co_population_strategy` does; the meta-optimizer uses the unchecked `_l2co_population_strategy` because it clips populations itself. Anything that holds a `Task` and needs an optimizer goes through these; `optstep_to_subopt` / `optimizer_parts` are called with `model=task.model, loss_fn=task.loss_fn, pass_rng=task.pass_rng`.
- **The run loop is in `l2co-optimizers`** (`docs/adr/0017`, superseding that half of 0016): `UpdateClass.init_state` / `step` / `run` / `batch_run`, plus `BatchState`, the `HistoryState` buffer and `Carry`. So is `RunState` with `reset` / `run` / `batch_run` / `batch_evaluate` and `evaluate`, which just call those methods; `RunState.init` takes a built `UpdateClass` plus `model`, `dataset`, `batch_size` (use `init_run_state` from a `Task`). `batch_run`'s driver choice (fused, or sequential for `sequential_realizations` and random search) is the optimizer's.
- **What stays here:** `RolloutWrapper` (which builds a `RunState` from a `Task` via `init_run_state`, with `record_noise_free=True`) and `HistoryState`'s exports (`history_to_xarray` / `history_to_xarray_realizations` / `history_to_dataloader`).
- **So does every meta-optimizer:** `strategy_wrapper`, `meta_optimizer`, the models.
- **So does the switching layer** (`docs/adr/0019`, superseding that part of 0016): `_src/switching/` holds `sub_optimizer` (`SubOpt` and its factories), `handshake_policy`, `menu_eval` and `warm_start` (the warm-start variants for a switch into L-BFGS, selected per row by `warm_start` / `warm_start_m`: names, validation and pure helpers only; rl2co's scripted wrapper applies them, `docs/adr/0030`; a `SubOpt` carries the parts' `warm_start_read_fn`, and an `lbfgs` step with `popsize` m > 1 is a gradient `SubOpt` of `popsize` m, which `menu_loss_and_grad` evaluates on m rows). The boundary: an optimizer knows how to describe its state as a `TransferBundle` and how to absorb one (`state_transfer`, in `l2co-optimizers`, built into every `UpdateClass`); l2co decides when to switch, which population the incoming optimizer sees and whether its state survives, and dispatches across the menu. `optstep_to_subopt` unpacks `l2co_optimizers.optimizer_parts` (the optimizer-specific half: name resolution, popsize, closures, feval bound, transfer ports) and attaches `handshake_policy_for(opt_step)`. Never re-implement the optimizer-specific half here — if a part is missing, add it to `GradientParts` / `PopulationParts` in `l2co-optimizers`.

Import optimizer-side names from the `l2co_optimizers` root only, never from its `_src`. When something l2co needs isn't exported there, export it in l2co-optimizers first.

Meta-optimizers register a **schedule namer** next to their factory, because `OptimizationStep.name` is a databank key and `hash` derives from it. `meta_optimizer.py` registers `"l2co"` (`l2co_schedule_name`), and rl2co registers `"rl2co"`.

`Task` is re-exported from `l2co` for convenience; the `create_*_task` factories (`create_bbob_task`, `create_cec2005_task`, `create_pde_task`, …) live in the sibling `l2co_tasks` package and must be imported from there directly.

`RunState` lives in `l2co_optimizers`; l2co's facade re-exports `RunState`, `reset`, `run` and `evaluate`. Inside the library, import `batch_reset` / `batch_evaluate` from the `l2co_optimizers` root (`batch_run` is private there; use `UpdateClass.batch_run`).

### JAX/Equinox Patterns

- All models are `eqx.Module` subclasses; configuration fields use `eqx.field(static=True)`.
- Batching via `eqx.filter_vmap()`; gradients via `eqx.filter_value_and_grad()`.
- Serialization uses `to_dict()` / `reconstruct()` pattern on models (see `Stage0Loader` / `Stage1Loader`). The `_src/models/` package keeps qualified paths like `l2co._src.models.L2COModel` stable so older pickles still load after the split.
- `l2co._src.tree_utils` contains helpers for JAX pytree operations used throughout (also re-exported as `l2co.tree_utils`). Its `vmapped_loss*` evaluators are re-exported from `l2co_optimizers`.
- When re-initializing a freshly constructed Equinox module's weights, reuse the *same* PRNG key the constructor used rather than splitting a new subkey.
- Default float dtype is `jnp.float32` and integer counters (`update_step`, `fevals`, `iterations`) use plain `int` / `jnp.int32` — keep dtypes consistent across modules to avoid silent JIT recompilations.

### Data Structures

xarray `Dataset`s with named dimensions defined in `l2co.naming` (e.g., `BUDGET`, `REALIZATION`, `PROBLEM`, `SCHEDULE`, `OPT_CHOICE`, `OPT_HISTORY`, `UPDATE_STEP`, `TRAJECTORY`) are the canonical data format for optimization trajectories. Avoid bare NumPy arrays when working with trajectory data. The standardized optimizer name for random search is `"randomsearch"` (no separator).

### Tests

`tests/` is split into `tests/unit/` (fast — dataloader/report helpers, databank round-trip, schedule namer, public-import guard, the switching layer (`test_sub_optimizer`, `test_handshake_policy`, `test_menu_loss_and_grad`, on the toy objectives in `tests/unit/toy_problems.py`); the bare-optimizer unit tests, and since ADR 0017 the run-loop and `HistoryState` buffer tests, live in `l2co-optimizers`) and `tests/integration/` (`test_run_optimization.py`, exercises full JAX rollouts; many cases carry `@pytest.mark.slow`).

## Related repositories

Part of the L2CO ecosystem (Bessa Research Group). These repositories work together:

- [l2co](https://github.com/bessagroup/L2CO) — Learning to Choose Optimizers: a meta-learner that selects an optimizer from problem features before any evaluations, then reassesses that choice from the observed optimization trajectory.
- [rl2co](https://github.com/bessagroup/rl2co) — Reinforcement Learning to Choose Optimizers: a JAX-based RL agent that dynamically switches between optimizers during a run.
- [l2co-tasks](https://github.com/bessagroup/l2co-tasks) — Optimization task definitions (BBOB, CEC 2005, PDE, spiral, …) compatible with the L2CO library.
- [l2co_experiments](https://github.com/bessagroup/l2co_experiments) — Hydra + f3dasm experiment pipelines (dataset creation, training, rollouts, figures) for the L2CO studies.
- [agentic-l2co](https://github.com/bessagroup/agentic-l2co) — An LLM-agent drop-in replacement for `l2co.L2COModel`, driving two-stage optimizer selection with an Ollama-hosted LLM.
- [bbob-jax](https://github.com/bessagroup/bbob-jax) — JAX implementations of the BBOB and CEC 2005 black-box optimization benchmark functions.
- [f3dasm](https://github.com/bessagroup/f3dasm) — Framework for Data-Driven Design and Analysis of Structures and Materials; provides `ExperimentData`, pipelines, and SLURM orchestration.
