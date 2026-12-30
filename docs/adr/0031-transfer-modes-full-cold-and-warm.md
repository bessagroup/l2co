---
status: accepted
---

# Transfer modes `full`, `cold` and `warm`

A switch hands control from one optimizer to the next. ADR 0028 gave
each switch a transfer mode: `full` (the best point and the scale cross
the switch) or `none` (nothing crosses it). The plan
`plans/transfer-restart` (grilled 2026-12-08) adds a third mode that
hands over more than `full`, and lets a schedule restart the running
optimizer. This record holds the l2co half of that plan. It amends
ADR 0028.

## Decision

### Three modes

`TRANSFER_MODES = ("full", "cold", "warm")`.

| Mode | Meaning | Code |
|---|---|---|
| `full` | The handshake of ADR 0028: the best point and the outgoing scale. The default, and byte-identical to the runs before this record. | 0 |
| `cold` | ADR 0028's cold start, renamed from `none`. The incoming optimizer starts from its own `init` at a fresh sampler draw. Only the run's best-so-far and its budget stay. | 1 |
| `warm` | The last point of the outgoing optimizer with its loss and gradient, its mean if it samples around one, the outgoing scale, an archive of good points and the last secant pair (plan section 3, and the update of 2026-12-30 below). | 2 |

Codes are positions, and the tuple is append-only, so `cold` keeps the
code that `none` had. A traced per-switch mode in the rl2co environment
does not change.

### `none` is a deprecated alias

`validate_transfer_mode("none")` returns `"cold"` and emits a
`DeprecationWarning`. `transfer_mode_index("none")` is 1.
`DEPRECATED_TRANSFER_MODES` maps the old name to the new one. The alias
stays for one release, so that the l2co_experiments#84 rows and saved
configurations still load. `validate_transfer_mode` now returns the
current name, so a caller that compares the result with `"cold"` also
handles the old spelling.

`validate_warm_start` (ADR 0030) accepts only `best` under `cold`, as it
did under `none`. It also accepts only `best` under `warm`: the ADR 0030
variants are defined against the `full` handshake, and `warm` hands over
its own transfer state.

### A cold switch onto the running optimizer is a switch

ADR 0028 says that re-selecting the running optimizer is never a switch.
That now holds for `full` and `warm` only. Under `cold`, a decision that
selects the running optimizer restarts it: a same-optimizer restart, in
the IPOP style but with the configured population size. It counts as a
switch everywhere a switch is counted. The rl2co change of the plan
(section 2) implements it, because schedules with several switches act
there.

### Where `warm` is built and applied

One builder and one applier live in l2co's switching layer (ADR 0019).
The rl2co bridge, the rl2co environment and l2co's strategy wrapper all
call them, so they hand over the same state. The optimizer half (the bundle slots, the
checks, the sigma clamp and the writers) is l2co-optimizers ADR 0016.
The module `l2co._src.switching.warm` holds the l2co half:

- `WarmRecord`: the slots that the run fills while it runs. The last
  point has its loss and its gradient (`last_x`, `last_f`, `last_g`).
  `g_best`, the
  gradient at the best point, is saved each time the best point
  improves. If a population step made the improvement, it is NaN.
  A window of the last `4K` evaluations, rows of the run's every
  member, gives the archive. The current and the previous centre of a
  gradient step, with their gradients, give the secant pair.
- `warm_archive_size(menu, popsizes)`: `K` is the largest population
  size of the menu. If the menu holds SHADE, `K` is twice that size.
  `K` is at least 10 (`WARM_ARCHIVE_MIN`; see "Update 2026-12-30: `K` is
  at least 10" below).
- `build_warm_bundle(bundle, record)`: the `full` bundle from the
  outgoing reader, with `x`, `f` and the gradient moved to the last
  point, plus the archive (the best `K`
  bitwise-distinct rows of the window, best first, NaN-padded) and the
  pair `s`, `y`.
- `warm_scale(sub, init_state, sampler_scale)`: `s0`, the receiver's
  init scale. The receiver's own reader gives it on a fresh state. If
  that reader reports nothing, `s0` is the run's sampler scale.
- `warm_handshake(...)`: the applier. It sanitizes the bundle against
  `s0`. On a valid jump it resets the receiver as `HANDSHAKE_POLICY`
  says. It calls the receiver's `warm_write_fn`. Then it makes the
  population. A receiver with its own `ask` asks for itself. Any other
  population optimizer gets `x` and the archive rows, filled around `x`
  at sigma. These are the same rows that the DE, SHADE and PSO
  writers store. A gradient optimizer gets `x`.

`full` and `cold` keep their code paths. Nothing in them reads the new
module.

### Which paths take which mode

| Path | `full` | `cold` | `warm` |
|---|---|---|---|
| l2co strategy wrapper | yes | refuses | yes, through `warm_handshake` |
| `L2COUpdateClass.l2co_population_update` | yes | raises | raises |

`l2co_population_update` used to drop a `transfer_mode` hyperparameter
without a word. It now raises on any mode other than `full`. The rl2co
paths are rl2co ADR 0014.

## Update 2026-12-30: `warm` starts at the last point

`warm` first started the incoming optimizer at the best point of the
whole run. If the outgoing optimizer stalled or drifted, that point was
old, but the scale, the secant pair and the archive came from the recent
region. The parts did not belong together. `warm` now starts at the last
point of the outgoing optimizer. This replaces the old behavior, so
earlier `warm` results do not reproduce with this version. `full` and
`cold` do not change.

### The last point

The last point must have a measured loss, because several writers store
that loss with the point (MR15-GA, DE and TuRBO, for example).

- Gradient optimizer: the last evaluated iterate, row 0 of its
  generation. The next iterate has no loss yet.
- Population optimizer: the best row of its last generation. The mean of
  a distribution has no measured loss, and one random member is noisy.

A generation that a stop rule skipped evaluates nothing, so the point
before it stays the last one.

### The rule

- `x`, `f` and the gradient come from the same point. The bundle field
  for the gradient keeps the name `g_best` (l2co-optimizers ADR 0016).
- If the last point or its loss is not finite, all three come from the
  best point. The record keeps the gradient at the best point for this.
- With a usable last point, `moves_iterate` is true. The outgoing
  optimizer made that point, so the receiver does not know it. This
  holds also when the receiver has the best point of the run. Before, the
  rl2co environment did not move such a receiver.
- The run still tracks and reports its best point. No path makes an extra
  function evaluation.

`build_warm_bundle` holds the rule, so every caller gets it: the strategy
wrapper here, and the environment and the population bridge in rl2co.
The optax bridge of rl2co keeps no record (rl2co ADR 0014).

### Risk

The incoming optimizer can start at a worse loss than the best one. If
the outgoing optimizer ran far away and stayed finite, the incoming one
starts there. No run compared the two start points yet.

## Update 2026-12-30: the mean of a distribution optimizer

The rule above hands over the best sample of the last generation, because
the mean has no measured loss. But the outgoing distribution was centered
on its mean, and a sample is about half a width or more away from it. The
mean now crosses next to the last point and does not replace it.

- `outgoing_mean(sub_optimizers, sub_states, idx, x)` reads it, as
  `outgoing_shape` reads the shape. It is NaN for an optimizer without a
  mean. The strategy wrapper here, and the environment, the population
  bridge and the optax bridge in rl2co, put it in the bundle's `mean`.
- A receiver that samples around a mean starts there. Every other receiver
  starts at the last point. The writers of l2co-optimizers hold this rule
  (its ADR 0016).
- If the last point is not finite, the point, the loss and the gradient
  come from the best point, and `build_warm_bundle` drops the mean. It
  belongs to a region that gave no usable point.
- No path makes an extra function evaluation.

Risk: on a function with many local minima, the mean can lie in a worse
place than the samples. No run compared the two starts yet.

## Update 2026-12-30: the archive keeps its order in time

The archive rows are sorted by loss, and the order of their evaluation was
lost. `WarmRecord.archive()` now also returns `archive_order`, the age rank
of each row in the window, and `build_warm_bundle` passes it on. The
quasi-Newton receivers build their step pairs in that order
(l2co-optimizers ADR 0017). The choice of rows does not change: the best
`K` distinct rows, best first.

## Update 2026-12-30: `K` is at least 10

A receiver builds step pairs from neighboring archive rows, so it needs
at least two rows with a gradient (l2co-optimizers ADR 0017). A menu of
only gradient optimizers has populations of one point. It got `K = 1`,
and the only pair was the last one of the run.

`warm_archive_size` now never returns less than `WARM_ARCHIVE_MIN = 10`.
The minimum applies to every menu, after the doubling for SHADE. Ten is
the memory length of L-BFGS, and the value that vault card #366 measured.
Menus with a population of 10 or more keep their `K`. Earlier `warm`
results of smaller menus do not reproduce. `full` and `cold` build no
record, so they do not change.

### What it gives

Card #366 handed the state of a solver to a fresh copy of itself, at
`d = 10`. With `K = 10` instead of 1, the loss of the curvature matrix of
`trustconstr` fell from 0.56 to 0.22, and `dfp` improved a little. `bfgs`
and `nonlinearcg` did not change.

The stored field `Ym` of `ipopt` looked worse. That is a difference in
units, not lost information. IPOPT multiplies the loss by a factor `df`
that it fixes at its starting point, and it stores `Ym` in those units.
The receiver computes its own `df` at the point it gets, where the
gradient is often much smaller. With `K = 1` most rows of `Ym` stay zero,
which counts as a loss of 1. With `K = 10` they hold values in the other
unit. In a repeat of the measurement (44 states with a memory), the median
loss of `Ym` was 53, and 1.0 after division by `df`. The direction of
IPOPT does not depend on `df`. The median angle between its next step and
the step of the original went from 22 to 17 degrees. After 20 more steps,
`K = 10` had the lower loss in 19 of 79 states and the higher one in 21.
These numbers come from the code before the two updates above.

### What it costs

The record keeps `4K` points with their gradients: 40 rows instead of 4
for such a menu. The switch also compares all pairs of rows to find
equal points. For one run, in float32:

| `d` | Record, `K = 1` | Record, `K = 10` | Work space, `K = 1` | Work space, `K = 10` |
|---|---|---|---|---|
| 40 | 2.4 kB | 14 kB | 1.5 kB | 71 kB |
| 1000 | 60 kB | 348 kB | 32 kB | 1.8 MB |
| 100000 | 6 MB | 35 MB | 3.2 MB | 176 MB |

This is small for the benchmark functions. For a large `d` with many
parallel runs, multiply it by the number of runs.

## Consequences

- A caller that passes no mode, or `full`, gets the same trajectories as
  before, bit for bit.
- rl2co code that compares a mode with `"none"` keeps working while
  its configurations say `"none"`. If a configuration says `"cold"`
  before rl2co adopts the new name, that code runs `full`. The rl2co change of the plan
  (section 8, item 3) renames its comparisons.
- A third consumer of `warm` reuses the builder and the applier and gets
  the same handover.

## Rejected

- Renumbering the codes so that `warm` sits between `full` and `cold`.
  A stored traced mode then changes its meaning.
- Keeping `none` as a second current name. Two names for one mode leak
  into schedule names and databank keys.
