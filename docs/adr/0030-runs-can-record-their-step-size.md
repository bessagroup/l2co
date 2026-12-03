---
status: accepted
---

# Runs can record their step size

The switch-dynamics study needs the step size of Sep-CMA-ES and
CR-FM-NES per generation in the stored runs. If the step size falls
under a threshold, one of its triggers switches. The study
evaluates that trigger offline, on stored pure runs. Before this
change, no stored record held a step size.

## Decision

A run can record the optimizer's search scale after every step. The
scale comes from the reader that a switch already uses: the optimizer's
`transfer_read_fn` (l2co-optimizers `core/state_transfer.py`, ADR 0013).
Recording is opt-in.

- l2co-optimizers: `HistoryState.step_size`, `None` by default, as
  `output_min_true` is. `UpdateClass.record_step_size` is a static flag,
  set with `with_record_step_size`. When it is set, `UpdateClass.run`
  and `batch_run_fused` read the advanced state after each step. The
  sequential driver maps `run`, so it records too.
- l2co: `init_run_state(record_step_size=...)`,
  `RolloutWrapper.init(record_step_size=...)` and
  `RunOptimization(record_step_size=...)` pass the flag on. If the run
  recorded the series, the exports `history_to_xarray` and
  `history_to_xarray_realizations` write the `step_size` variable
  (`l2co.naming.STEP_SIZE`). Otherwise they write no variable.
- If the runs carry `step_size`, the databank stores it in the
  interpolated store and in the raw files. It is not a gap variable: f*
  is not subtracted from it. `verify_databank` treats it as conditional,
  as it treats `output_min_true`.

## The unit

The value is the reader's unit, not the raw evosax `std`: the RMS
per-coordinate standard deviation of the sampling distribution for a
sampler, and the RMS step length for a stepper. For Sep-CMA-ES this is
`std * sqrt(mean(C))`, so it includes the diagonal covariance. For
CR-FM-NES it is `std * sqrt(mean(D^2 (1 + v^2)))`. A trigger threshold
on the stored series must be stated in this unit.

## NaN

The value is NaN in three cases:

- the reader reports no confidence (`CONF_ABSENT`)
- the optimizer has no reader, for example random search and the
  whole-run scipy entries
- the step was skipped after `stop_fn` fired.

So every run of a dataset made with the flag carries the
variable, and NaN means "no scale known at this step".

## One setting per store

A store's variables come from its template cell. A run with the series
can meet a store without the variable. A run without the series leaves
NaN, and that NaN reads as "no scale known". So the dump refuses three
things:

- a task whose schedules disagree on the series
- a task that does not match the store being written
- an append with the other setting (the existing identical-schema
  check)

Turn the flag on for a whole dataset or not at all.

## Why opt-in

Always on adds a variable to every dataset row and changes the schema
of every new store. The default keeps every existing path
byte-identical: without the flag, `step_size` is `None` and nothing is
read.

## Rejected

Replaying the pure run in the report to recover the step size. It
duplicates the runner's key handling, and a replay on the other driver
is not bit-identical (see `UpdateClass.batch_run_sequential`).
