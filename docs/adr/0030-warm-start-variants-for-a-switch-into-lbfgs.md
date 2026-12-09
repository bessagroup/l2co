---
status: accepted
---

# Warm-start variants for a switch into L-BFGS

A warm start is the starting state that a switch gives the incoming
optimizer. Today a switch into L-BFGS has one warm start: L-BFGS starts
at the best point seen and clears its memory (`HANDSHAKE_POLICY` says
`best` + `reset`, ADR 0009). Phase 2 of the switch-dynamics study asks
how much that choice changes the result at a fixed switch point. It
compares today's warm start with three others. A sweep must select the
variant with a configuration override. No part of a variant reads
task properties.

## Decision

A run configuration has a warm-start variant. The names are
`WARM_STARTS = ("best", "mean", "top_m", "sigma_step", "diag_step")` in
`l2co._src.switching.warm_start`, public through `l2co.optimizers`. The
order is append-only, like `TRANSFER_MODES` (ADR 0028).

| Variant | What L-BFGS gets on a switch |
|---|---|
| `best` (default) | Today's handshake: the best point seen, empty memory. |
| `mean` | The outgoing distribution's mean as its starting point, empty memory. If the mean is not finite, the best point. |
| `top_m` | `m` independent L-BFGS runs in parallel, one from each of the `m` best members of the outgoing optimizer's last generation (best first). Each step bills all `m` runs, so they share the remaining budget. `m` defaults to 4. |
| `sigma_step` | The best point, empty memory, and a first trial step of RMS length sigma along the negative gradient. Sigma is the outgoing optimizer's scale, as the transfer bundle reads it (ADR 0013). |
| `diag_step` | As `sigma_step`, but the first trial step is shaped per coordinate by the square root of the outgoing diagonal covariance, normalized to RMS 1. |

After the first step, every variant runs L-BFGS as today.

### Configuration

A row selects the variant with two hyperparameters, read like
`transfer_mode`:

- `warm_start`: one of `WARM_STARTS`. A row without it gets `best` and
  reproduces its old trajectories.
- `warm_start_m`: the `m` of `top_m`, an `int` of at least 1.

`validate_warm_start(warm_start, transfer_mode, m)` checks a row. It
refuses a variant other than `best` under `transfer_mode: cold` (called
`none` before ADR 0031), because a cold switch transfers nothing. It also
refuses one under `transfer_mode: warm`, which hands over its own
transfer state (ADR 0031).

The variant applies on every real switch into an optimizer in
`WARM_START_TARGETS`, which holds only `lbfgs`. Every other incoming
optimizer keeps the table's handshake: `warm_start_for(optimizer,
warm_start)` returns the variant a switch actually uses. Re-selecting
the running optimizer is not a switch (ADR 0028), so no variant applies
to it.

A non-default variant changes the run, so it must change the schedule
name and the databank key. `warm_start_suffix` gives the suffix:
`_ws-mean`, `_ws-top4`, `_ws-sigma_step`, `_ws-diag_step`. `best` adds
nothing, so no existing name changes.

### Where each part lives

The variant decides what the incoming optimizer sees. So it belongs to
the switching layer (ADR 0019), next to the handshake table and the
transfer modes. But an `rl2co-scripted` run does not hand over
through l2co's `switch_handshake`. It hands over in rl2co's
`_RL2COPopulationStrategy.ask` (`rl2co/_src/evosax_wrapper.py`), which
applies the reset, the scale write and the handshake population itself.
So the work is split over three repositories:

- **l2co (this change).** The names, the defaults, the validation,
  `warm_start_for`, `warm_start_suffix`, and two pure helpers:
  `warm_start_point(best, mean)` (the `mean` start, with the fallback to
  the best point) and `top_m_population(population, fitness, m)` (the
  `m` best rows, NaN fitness last, ties in their original order).
- **l2co-optimizers.** Three changes, each a property of an optimizer:
  1. `TransferBundle` gains the outgoing distribution's `mean`, with the
     structure of `x`. A reader without a mean fills it with NaN, which
     `warm_start_point` reads as "no mean".
  2. `TransferBundle` gains a per-coordinate `diag_scale`: the square
     root of the outgoing diagonal covariance, normalized to RMS 1. A
     reader without one fills it with ones, which makes `diag_step`
     equal to `sigma_step`. This is the only shape the bundle carries.
     ADR 0013 closed shape transfer for the general handshake, and it
     stays closed there: only `diag_step` reads this field.
  3. L-BFGS gains a first-step option: a per-coordinate first-step
     scale in its state. Zero, the default, is today's behaviour.
     Otherwise the first direction is
     `-sigma * (D * g) / rms(D * g)`, so the line search's first trial
     step has RMS length sigma. L-BFGS also needs a per-member form for
     `top_m`. Today an optax optimizer with `popsize > 1` keeps one
     shared state over the whole population. Independent runs need one
     state and one line search per member.
- **rl2co.** The scripted wrapper reads `warm_start` and
  `warm_start_m` from the row, makes sure that they are correct with
  `validate_warm_start`, applies the variant on a switch into L-BFGS,
  and adds `warm_start_suffix` to the schedule name. It writes the
  first-step scale after the reset, because the reset clears the state.

The l2co helpers do not depend on the other two changes. They have no
effect on a run until the rl2co change lands.

## Consequences

- No existing run changes: the default is `best`, and the default adds
  no name suffix.
- The variants do not yet change any run. The follow-up cards in
  l2co-optimizers and rl2co make them reachable, and the warm-start
  sweep (#31) waits for both.
- A new target optimizer needs its own implementation of each variant
  before it goes into `WARM_START_TARGETS`.
- The l2co strategy wrapper and the rl2co training environment do not
  read `warm_start`. They keep today's handshake.
- Update, 2026-12-03: l2co's switching layer now carries the parts the
  variants need, so rl2co needs no stand-ins for them. `SubOpt` has a
  `warm_start_read_fn`, copied from the optimizer's parts. An `lbfgs`
  step with `popsize` m > 1 is a gradient `SubOpt` with `popsize` m:
  its scale reader returns the RMS of the members that report a scale,
  with the lowest confidence among them. `menu_loss_and_grad` evaluates
  a gradient optimizer at its `popsize`, so each of the m members gets
  a loss and a gradient. `write_first_step` is on `l2co.optimizers`.
  Every menu without such a member keeps its graph. The l2co strategy
  wrapper refuses a gradient entry with m > 1, because it steps one
  iterate.

## Rejected

- Sequential restarts for `top_m` (each of `m` runs gets `1/m` of the
  remaining budget, one after another). It needs a budget split inside
  the wrapper, and the parallel form bills the same budget with no new
  bookkeeping.
- Seeding the L-BFGS memory with a prior inverse Hessian built from the
  covariance. It shapes the first `memory_size` steps and not only the
  first, which is a different question from the one the study asks.
- A variant per stage in `schedule_spec`. One row key is enough for the
  sweep and keeps the variant out of the schedule's compiled form.
