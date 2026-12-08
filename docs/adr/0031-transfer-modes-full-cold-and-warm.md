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
| `warm` | The `full` bundle plus the gradient at the best point, an archive of good points and the last secant pair (plan section 3). | 2 |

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

- `WarmRecord`: the slots that the run fills while it runs. `g_best`, the
  gradient at the best point, is saved each time the best point
  improves. If a population step made the improvement, it is NaN.
  A window of the last `4K` evaluations, rows of the run's every
  member, gives the archive. The current and the previous centre of a
  gradient step, with their gradients, give the secant pair.
- `warm_archive_size(menu, popsizes)`: `K` is the largest population
  size of the menu. If the menu holds SHADE, `K` is twice that size.
- `build_warm_bundle(bundle, record)`: the `full` bundle from the
  outgoing reader, plus `g_best`, the archive (the best `K`
  bitwise-distinct rows of the window, best first, NaN-padded) and the
  pair `s`, `y`.
- `warm_scale(sub, init_state, sampler_scale)`: `s0`, the receiver's
  init scale. The receiver's own reader gives it on a fresh state. If
  that reader reports nothing, `s0` is the run's sampler scale.
- `warm_handshake(...)`: the applier. It sanitizes the bundle against
  `s0`. On a valid jump it resets the receiver as `HANDSHAKE_POLICY`
  says. It calls the receiver's `warm_write_fn`. Then it makes the
  population. A receiver with its own `ask` asks for itself. Any other
  population optimizer gets the archive rows, filled around the best
  point at sigma. These are the same rows that the DE, SHADE and PSO
  writers store. A gradient optimizer gets the best point.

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
