"""The ``warm`` transfer mode: the run-filled slots, the builder, the applier.

A ``warm`` switch (``docs/adr/0031``) starts the incoming optimizer at
the *last* point of the outgoing one, with its loss and its gradient,
where ``full`` starts it at the run's best point. The run also hands
over an archive of recent good points and its last secant pair, so
everything in the bundle describes the same region. l2co-optimizers
defines the bundle slots, checks them and writes them into each
optimizer (its ADR 0016). This module is the l2co half (ADR 0019): one
record, one builder and one applier, which the rl2co bridge, the rl2co
environment and l2co's strategy wrapper all call.

* :class:`WarmRecord` -- the slots the *run* fills while it runs: the
  last point with its loss and gradient, the gradient at the best point
  (for the fallback), a window of recent evaluations for the
  archive, and the last two gradient centres for the secant pair.
* :func:`warm_archive_size` -- ``K``, the archive's number of rows.
* :func:`build_warm_bundle` -- the ``full`` bundle moved to the last
  point, plus the record's slots, as one
  :class:`~l2co_optimizers.TransferBundle`.
* :func:`outgoing_shape` and :func:`outgoing_mean` -- what the outgoing
  optimizer learned: the shape of its search, and the mean it samples
  around.
* :func:`warm_scale` and :func:`sampler_scale` -- ``s0``, the init scale
  that the sigma clamp is centred on.
* :func:`warm_handshake` -- the applier: reset or continue, the
  receiver's ``warm`` writer, the population.

``full`` and ``cold`` keep their own code paths and never call this
module, so their trajectories do not change.
"""

#                                                                       Modules
# =============================================================================

# Standard
from __future__ import annotations

from collections.abc import Callable, Sequence

# Third-party
import equinox as eqx
import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree
from jaxtyping import Array, Bool, Float, Int, PRNGKeyArray, PyTree
from l2co_optimizers import (
    OptimizationStep,
    Shape,
    TransferBundle,
    normalize_key,
    read_shape_absent,
    sanitize_warm_bundle,
    warm_init_scale,
    warm_population,
)

# Local
from l2co._src.switching.sub_optimizer import SubOpt

#                                                          Authorship & Credits
# =============================================================================
__author__ = "Martin van der Schelling (M.P.vanderSchelling@tudelft.nl)"
__credits__ = ["Martin van der Schelling"]
__status__ = "Experimental"
# =============================================================================

__all__ = [
    "WARM_ARCHIVE_MIN",
    "WARM_WINDOW_FACTOR",
    "WarmRecord",
    "build_warm_bundle",
    "outgoing_mean",
    "outgoing_shape",
    "sampler_scale",
    "warm_archive_size",
    "warm_handshake",
    "warm_scale",
]

WARM_WINDOW_FACTOR = 4
"""The archive is drawn from the last ``WARM_WINDOW_FACTOR * K`` evaluations.

Plan ``transfer-restart``, section 3: the best ``K`` bitwise-distinct
points among the last ``W = 4K`` evaluations of the run.
"""

WARM_ARCHIVE_MIN = 10
"""The smallest ``K`` that :func:`warm_archive_size` returns.

The receiver builds step pairs from the archive, so it needs several
rows. A menu of only gradient optimizers has populations of one point.
Ten is the memory length of L-BFGS (``docs/adr/0031``).
"""

_ARCHIVE_DOUBLING = frozenset({"shade"})
"""Menu entries whose presence doubles ``K`` (registry names, normalized).

SHADE keeps an external archive of its own, as large as its population,
so a SHADE receiver can take twice its population size in good points.
"""


#                                                                 Small helpers
# =============================================================================


def _as_float(tree: PyTree) -> PyTree:
    """Every leaf as an array of the default float dtype."""
    return jax.tree.map(lambda leaf: jnp.asarray(leaf, dtype=float), tree)


def _nan_tree(tree: PyTree, rows: int | None = None) -> PyTree:
    """All-NaN float leaves shaped as ``tree``, with ``rows`` leading."""
    lead = () if rows is None else (rows,)
    return jax.tree.map(
        lambda leaf: jnp.full((*lead, *jnp.shape(leaf)), jnp.nan, dtype=float),
        tree,
    )


def _tree_where(pred: Array, new: PyTree, old: PyTree) -> PyTree:
    """``jnp.where(pred, new, old)`` leaf by leaf, with a scalar ``pred``."""
    return jax.tree.map(lambda n, o: jnp.where(pred, n, o), new, old)


def _rows_finite(rows: PyTree, num_rows: int) -> Bool[Array, " n"]:
    """Whether every entry of each row is finite, over all leaves."""
    ok = jnp.ones((num_rows,), dtype=bool)
    for leaf in jax.tree.leaves(rows):
        flat = jnp.reshape(leaf, (num_rows, -1))
        ok = ok & jnp.all(jnp.isfinite(flat), axis=1)
    return ok


def _same_bits(rows: PyTree, num_rows: int) -> Bool[Array, "n n"]:
    """Pairwise "every bit equal" over the rows of every leaf.

    The comparison is on the bit patterns, so ``0.0`` and ``-0.0`` are
    distinct, as "bitwise-distinct" in the plan says.
    """
    same = jnp.ones((num_rows, num_rows), dtype=bool)
    for leaf in jax.tree.leaves(rows):
        flat = jnp.reshape(leaf, (num_rows, -1))
        width = jnp.dtype(flat.dtype).itemsize
        int_type = {2: jnp.int16, 4: jnp.int32, 8: jnp.int64}[width]
        bits = jax.lax.bitcast_convert_type(flat, int_type)
        same = same & jnp.all(bits[:, None, :] == bits[None, :, :], axis=-1)
    return same


#                                                              The archive size
# =============================================================================


def warm_archive_size(
    menu: Sequence[OptimizationStep | str],
    popsizes: Sequence[int],
) -> int:
    """``K``, the number of archive rows a ``warm`` switch hands over.

    ``K`` is the largest population size of the menu. If the menu holds
    SHADE, ``K`` is twice that size. The result is never below
    :data:`WARM_ARCHIVE_MIN`, so that a menu of only gradient optimizers
    still hands over step pairs. At ``d = 40`` with default
    population sizes this gives 30 with SHADE and 15 without (plan
    ``transfer-restart``, section 3).

    Parameters
    ----------
    menu : Sequence[OptimizationStep | str]
        The menu's optimizers, or their registry names.
    popsizes : Sequence[int]
        The resolved population size of each menu entry, for example
        ``[sub.popsize for sub in sub_optimizers]``.

    Returns
    -------
    int
        ``K``, at least :data:`WARM_ARCHIVE_MIN`.

    Raises
    ------
    ValueError
        If ``menu`` is empty or the two sequences differ in length.
    """
    if len(menu) == 0 or len(menu) != len(popsizes):
        raise ValueError(
            "warm_archive_size needs one population size per menu entry "
            f"and a non-empty menu; got {len(menu)} entries and "
            f"{len(popsizes)} sizes."
        )
    names = {
        normalize_key(
            step.optimizer if isinstance(step, OptimizationStep) else step
        )
        for step in menu
    }
    size = max(int(p) for p in popsizes)
    if names & _ARCHIVE_DOUBLING:
        size *= 2
    return max(WARM_ARCHIVE_MIN, size)


#                                                          The run-filled slots
# =============================================================================


class WarmRecord(eqx.Module):
    """The ``warm`` slots that the run fills while it runs.

    A run that may switch under ``warm`` keeps one record and updates it
    after every generation. :func:`build_warm_bundle` reads it at the
    switch. Every field is NaN until the run fills it, which reads as
    "absent" downstream.

    Attributes
    ----------
    g_best : PyTree
        The gradient at the run's best point, shaped as one solution.
        Saved each time the best point improves. If a population step
        made the improvement, it is NaN: that step has no gradient.
        Handed over only when the last point is not usable.
    last_x : PyTree
        The last point: the last evaluated iterate of a gradient step,
        or the best row of a population step's generation.
    last_f : Float[Array, ""]
        The loss measured at :attr:`last_x`.
    last_g : PyTree
        The gradient at :attr:`last_x`, NaN after a population step.
    window_x : PyTree
        The last ``W = 4K`` evaluated points of the run, in a ring
        buffer, with a leading axis of ``W``. An unfilled row is NaN.
    window_f : Float[Array, " W"]
        The loss of each row of :attr:`window_x`.
    window_g : PyTree
        The gradient of each row, or NaN where the step had none.
    window_next : Int[Array, ""]
        The ring buffer's next write position.
    centre : PyTree
        The point the last gradient step started from. NaN after a
        population step.
    centre_grad : PyTree
        The gradient at :attr:`centre`.
    previous_centre : PyTree
        The point the gradient step before that started from.
    previous_centre_grad : PyTree
        The gradient at :attr:`previous_centre`.
    archive_size : int
        Static. ``K``.
    """

    g_best: PyTree
    last_x: PyTree
    last_f: Float[Array, ""]
    last_g: PyTree
    window_x: PyTree
    window_f: Float[Array, " W"]
    window_g: PyTree
    window_next: Int[Array, ""]
    centre: PyTree
    centre_grad: PyTree
    previous_centre: PyTree
    previous_centre_grad: PyTree
    archive_size: int = eqx.field(static=True)

    @classmethod
    def init(cls, x: PyTree, archive_size: int) -> WarmRecord:
        """An empty record for solutions shaped as ``x``.

        Parameters
        ----------
        x : PyTree
            One solution; only its structure, shapes and the float dtype
            are used.
        archive_size : int
            ``K`` (:func:`warm_archive_size`). The window holds
            ``WARM_WINDOW_FACTOR * K`` evaluations.

        Returns
        -------
        WarmRecord
            A record with every slot absent.

        Raises
        ------
        ValueError
            If ``archive_size`` is below 1.
        """
        archive_size = int(archive_size)
        if archive_size < 1:
            raise ValueError(
                f"archive_size must be at least 1; got {archive_size}"
            )
        window = WARM_WINDOW_FACTOR * archive_size
        return cls(
            g_best=_nan_tree(x),
            last_x=_nan_tree(x),
            last_f=jnp.asarray(jnp.nan, dtype=float),
            last_g=_nan_tree(x),
            window_x=_nan_tree(x, rows=window),
            window_f=jnp.full((window,), jnp.nan, dtype=float),
            window_g=_nan_tree(x, rows=window),
            window_next=jnp.asarray(0, dtype=int),
            centre=_nan_tree(x),
            centre_grad=_nan_tree(x),
            previous_centre=_nan_tree(x),
            previous_centre_grad=_nan_tree(x),
            archive_size=archive_size,
        )

    @property
    def window_size(self) -> int:
        """``W``, the number of evaluations the window holds."""
        return int(self.window_f.shape[0])

    def tell(
        self,
        population: PyTree,
        fitness: Float[Array, " n"],
        grads: PyTree | None = None,
        *,
        improved: Bool[Array, ""],
        best_index: Int[Array, ""],
        last_index: Int[Array, ""] | None = None,
    ) -> WarmRecord:
        """Record one generation's evaluations.

        Every row with a finite point and a finite loss enters the
        window. A row with a non-finite entry is never inserted: NaN
        padding past the active optimizer's population size is not an
        evaluation. If more than ``W`` rows are valid, only the last
        ``W`` enter.

        The generation also sets the last point, finite or not:
        :func:`build_warm_bundle` decides whether it is usable.

        Parameters
        ----------
        population : PyTree
            The evaluated rows, leading axis ``n``.
        fitness : Float[Array, " n"]
            Their losses.
        grads : PyTree or None, optional
            Their gradients, shaped as ``population``, or ``None`` when
            the step had none (a population step). A caller whose
            gradient channel carries values for a population step masks
            them to NaN or passes ``None``.
        improved : Bool[Array, ""]
            Whether this generation improved the run's best point, by the
            caller's own rule. The caller's best point and this record's
            :attr:`g_best` must agree, so the record does not keep a best
            of its own.
        best_index : Int[Array, ""]
            The row with the lowest loss of this generation. It is the
            run's new best point when ``improved``.
        last_index : Int[Array, ""] or None, optional
            The row that is the last point. ``None`` (default) is
            ``best_index``, the rule for a population step. A gradient
            step passes 0: its iterate is row 0, and any other row is a
            draw around it.

        Returns
        -------
        WarmRecord
            The updated record.
        """
        fitness = jnp.asarray(fitness, dtype=float)
        num_rows = fitness.shape[0]
        population = _as_float(population)
        rows_grads = (
            _nan_tree(jax.tree.map(lambda p: p[0], population), num_rows)
            if grads is None
            else _as_float(grads)
        )

        valid = jnp.isfinite(fitness) & _rows_finite(population, num_rows)
        rank = jnp.cumsum(valid) - 1
        num_valid = jnp.sum(valid)
        window = self.window_size
        keep = valid & (rank >= num_valid - window)
        # Index ``window`` is out of bounds, so ``mode="drop"`` skips it.
        target = jnp.where(keep, (self.window_next + rank) % window, window)

        def _put(buffer: Array, rows: Array) -> Array:
            return buffer.at[target].set(rows, mode="drop")

        window_x = jax.tree.map(_put, self.window_x, population)
        window_g = jax.tree.map(_put, self.window_g, rows_grads)
        window_f = _put(self.window_f, fitness)
        window_next = (self.window_next + num_valid) % window

        best_grad = jax.tree.map(lambda g: g[best_index], rows_grads)
        g_best = _tree_where(improved, best_grad, self.g_best)
        last = best_index if last_index is None else last_index
        return eqx.tree_at(
            lambda r: (
                r.g_best,
                r.last_x,
                r.last_f,
                r.last_g,
                r.window_x,
                r.window_f,
                r.window_g,
                r.window_next,
            ),
            self,
            (
                g_best,
                jax.tree.map(lambda p: p[last], population),
                fitness[last],
                jax.tree.map(lambda g: g[last], rows_grads),
                window_x,
                window_f,
                window_g,
                window_next,
            ),
        )

    def move_centre(
        self, centre: PyTree, centre_grad: PyTree | None = None
    ) -> WarmRecord:
        """Record the point a step started from, for the secant pair.

        The current centre becomes the previous one. A gradient step
        passes its starting point and the gradient there. A population
        step passes ``centre_grad=None`` (or NaN): the pair is then
        absent until two gradient steps follow each other again, so a
        pair never spans a population step.

        Parameters
        ----------
        centre : PyTree
            The step's starting point, shaped as one solution.
        centre_grad : PyTree or None, optional
            The gradient at ``centre``; ``None`` for no gradient.

        Returns
        -------
        WarmRecord
            The updated record.
        """
        centre = _as_float(centre)
        if centre_grad is None:
            centre = _nan_tree(centre)
            centre_grad = _nan_tree(centre)
        else:
            centre_grad = _as_float(centre_grad)
        return eqx.tree_at(
            lambda r: (
                r.centre,
                r.centre_grad,
                r.previous_centre,
                r.previous_centre_grad,
            ),
            self,
            (centre, centre_grad, self.centre, self.centre_grad),
        )

    def archive(
        self,
    ) -> tuple[PyTree, Float[Array, " K"], PyTree, Float[Array, " K"]]:
        """The best ``K`` bitwise-distinct rows of the window, best first.

        Returns
        -------
        tuple[PyTree, Float[Array, " K"], PyTree, Float[Array, " K"]]
            ``(archive_x, archive_f, archive_g, archive_order)`` with a
            leading axis of ``K``. Rows past the number of distinct
            evaluations are NaN. Among bitwise-equal rows the one with
            the lowest loss stays (the first one in the window on a tie).
            ``archive_order`` is the age rank of the row in the window: 0
            is the oldest place and ``W - 1`` the newest. A point that
            was evaluated more than once has the rank of its last
            evaluation, because the run went on from there.
        """
        window = self.window_size
        k = self.archive_size
        valid = jnp.isfinite(self.window_f)
        order = jnp.argsort(
            jnp.where(valid, self.window_f, jnp.inf), stable=True
        )
        sorted_x = jax.tree.map(lambda leaf: leaf[order], self.window_x)
        sorted_valid = valid[order]
        same = _same_bits(sorted_x, window)
        earlier = jnp.tril(jnp.ones((window, window), dtype=bool), k=-1)
        duplicate = jnp.any(same & earlier & sorted_valid[None, :], axis=1)
        keep = sorted_valid & ~duplicate
        # Kept rows first, in loss order; then the rest.
        pick = jnp.argsort((~keep).astype(int), stable=True)[:k]
        kept = keep[pick]
        rows = order[pick]

        def _take(leaf: Array) -> Array:
            taken = leaf[rows]
            mask = jnp.reshape(kept, (k,) + (1,) * (taken.ndim - 1))
            return jnp.where(mask, taken, jnp.nan)

        archive_x = jax.tree.map(_take, self.window_x)
        archive_g = jax.tree.map(_take, self.window_g)
        archive_f = jnp.where(kept, self.window_f[rows], jnp.nan)
        # The ring's next write position holds its oldest row.
        age_rank = (jnp.arange(window) - self.window_next) % window
        last_seen = jnp.max(
            jnp.where(same & sorted_valid[None, :], age_rank[order], 0),
            axis=1,
        )
        archive_order = jnp.where(kept, last_seen[pick].astype(float), jnp.nan)
        return archive_x, archive_f, archive_g, archive_order

    def secant_pair(self) -> tuple[PyTree, PyTree]:
        """The last step ``s`` and its gradient change ``y``.

        Returns
        -------
        tuple[PyTree, PyTree]
            ``(s, y)``: ``centre - previous_centre`` and ``centre_grad -
            previous_centre_grad``. NaN unless the last two steps were
            gradient steps. l2co-optimizers' sanitizer also drops a pair
            with ``s = 0`` or ``s'y <= 0``.
        """
        s = jax.tree.map(jnp.subtract, self.centre, self.previous_centre)
        y = jax.tree.map(
            jnp.subtract, self.centre_grad, self.previous_centre_grad
        )
        return s, y


#                                                                   The builder
# =============================================================================


def build_warm_bundle(
    bundle: TransferBundle, record: WarmRecord
) -> TransferBundle:
    """The ``warm`` bundle: the last point plus the run-filled slots.

    The bundle's point, loss and gradient move together, from the run's
    best point to the last point of the outgoing optimizer
    (:attr:`WarmRecord.last_x`). If that point or its loss is not
    finite, all three stay at the best point, and the mean becomes
    absent: it belongs to the region that gave no usable point.

    Parameters
    ----------
    bundle : TransferBundle
        What a ``full`` switch hands over: the run's best point and loss,
        the outgoing optimizer's scale and ``moves_iterate``. The caller
        also fills ``mean`` (:func:`outgoing_mean`) and ``shape``
        (:func:`outgoing_shape`).
    record : WarmRecord
        The run's record.

    Returns
    -------
    TransferBundle
        ``bundle`` with ``x``, ``f`` and ``g_best`` (the gradient at
        ``x``) from the last point, and the archive
        (:meth:`WarmRecord.archive`) and the secant pair
        (:meth:`WarmRecord.secant_pair`) filled in. ``moves_iterate`` is
        true with a usable last point: the outgoing optimizer made that
        point, so the receiver does not know it, also when the receiver
        holds the run's best point. On the fallback it stays the
        caller's.
        Nothing is checked here: the receiver's writer and
        :func:`warm_handshake` sanitize the bundle against the receiver's
        ``s0``.
    """
    archive_x, archive_f, archive_g, archive_order = record.archive()
    last_step, last_grad_change = record.secant_pair()
    use_last = jnp.isfinite(record.last_f) & _rows_finite(
        jax.tree.map(lambda leaf: leaf[None], record.last_x), 1
    ).squeeze(0)
    return TransferBundle(
        x=jax.tree.map(
            lambda new, old: jnp.where(use_last, new, old).astype(
                jnp.asarray(old).dtype
            ),
            record.last_x,
            bundle.x,
        ),
        f=jnp.where(use_last, record.last_f, bundle.f),
        sigma=bundle.sigma,
        conf_sigma=bundle.conf_sigma,
        moves_iterate=use_last | jnp.asarray(bundle.moves_iterate),
        mean=jax.tree.map(
            lambda leaf: jnp.where(use_last, leaf, jnp.nan).astype(
                jnp.asarray(leaf).dtype
            ),
            bundle.mean,
        ),
        diag_scale=bundle.diag_scale,
        shape=bundle.shape,
        g_best=_tree_where(use_last, record.last_g, record.g_best),
        archive_x=archive_x,
        archive_f=archive_f,
        archive_g=archive_g,
        last_step=last_step,
        last_grad_change=last_grad_change,
        archive_order=archive_order,
    )


def outgoing_shape(
    sub_optimizers: Sequence[SubOpt],
    sub_states: Sequence[PyTree],
    idx: Array | int,
    x: PyTree,
) -> Shape:
    """The shape that the outgoing sub-optimizer learned.

    What a ``warm`` switch puts in the bundle's ``shape`` slot
    (l2co-optimizers ADR 0018). A sub-optimizer that has none, or that
    hardly adapted, reports a shape with no part present.

    Parameters
    ----------
    sub_optimizers : Sequence[SubOpt]
        The menu.
    sub_states : Sequence[PyTree]
        Their states, in the same order.
    idx : Array | int
        Index of the outgoing one; it may be traced. It is clamped to
        the menu, so a caller must discard the result before any run.
    x : PyTree
        One solution, for the structure.

    Returns
    -------
    Shape
        The same layout for every sub-optimizer.
    """
    layout = read_shape_absent(None, x)

    def make_branch(sub: SubOpt, sub_state: PyTree) -> Callable:
        return lambda _: jax.tree.map(
            lambda leaf, like: jnp.asarray(leaf, dtype=like.dtype),
            sub.shape_read_fn(sub_state, x),
            layout,
        )

    branches = [
        make_branch(sub, state)
        for sub, state in zip(sub_optimizers, sub_states, strict=True)
    ]
    return jax.lax.switch(jnp.clip(idx, 0, len(branches) - 1), branches, None)


def outgoing_mean(
    sub_optimizers: Sequence[SubOpt],
    sub_states: Sequence[PyTree],
    idx: Array | int,
    x: PyTree,
) -> PyTree:
    """The mean that the outgoing sub-optimizer samples around.

    What a ``warm`` switch puts in the bundle's ``mean`` slot
    (l2co-optimizers ADR 0016). A receiver that samples around a mean of
    its own starts there; every other receiver starts at the last point.

    Parameters
    ----------
    sub_optimizers : Sequence[SubOpt]
        The menu.
    sub_states : Sequence[PyTree]
        Their states, in the same order.
    idx : Array | int
        Index of the outgoing one; it may be traced. It is clamped to
        the menu, so a caller must discard the result before any run.
    x : PyTree
        One solution, for the structure.

    Returns
    -------
    PyTree
        The mean, shaped as ``x``. All NaN for a sub-optimizer without
        one: a gradient optimizer, or one whose population is its state.
    """

    def make_branch(sub: SubOpt, sub_state: PyTree) -> Callable:
        return lambda _: _as_float(sub.warm_start_read_fn(sub_state, x)[0])

    branches = [
        make_branch(sub, state)
        for sub, state in zip(sub_optimizers, sub_states, strict=True)
    ]
    return jax.lax.switch(jnp.clip(idx, 0, len(branches) - 1), branches, None)


#                                                                  The scale s0
# =============================================================================


def sampler_scale(
    sampler: Callable,
    key: PRNGKeyArray,
    x: PyTree,
    num_draws: int = 64,
) -> Float[Array, ""]:
    """The run's initial sampler scale, measured from draws.

    ``l2co.sampling`` functions do not report a scale, so this draws
    ``num_draws`` points and takes the RMS over coordinates of the
    per-coordinate standard deviation: the same "RMS per-coordinate
    standard deviation" that a scale reader reports (l2co-optimizers
    ADR 0013). A sampler that gives no spread (``constant_sampling``)
    gives 1.0, so that ``s0`` stays usable.

    Parameters
    ----------
    sampler : Callable
        Called as ``sampler(key, x, num_draws)``.
    key : PRNGKeyArray
        Key for the draws.
    x : PyTree
        One solution, for the shape and the dtype.
    num_draws : int, optional
        Number of draws. Default 64.

    Returns
    -------
    Float[Array, ""]
        The scale, finite and positive.
    """
    draws = sampler(key, x, num_draws)
    stds = jnp.concatenate(
        [
            jnp.ravel(jnp.std(jnp.asarray(leaf, dtype=float), axis=0))
            for leaf in jax.tree.leaves(draws)
        ]
    )
    scale = jnp.sqrt(jnp.mean(jnp.square(stds)))
    return jnp.where(jnp.isfinite(scale) & (scale > 0.0), scale, 1.0)


def warm_scale(
    sub: SubOpt,
    init_state: PyTree,
    run_sampler_scale: float | Array,
) -> Float[Array, ""]:
    """``s0``, the receiver's init scale, for the sigma clamp.

    It is what the receiver's own scale reader reports on a fresh state.
    If that reader reports nothing (L-BFGS, the solvers, the Adam family
    before their first update), ``s0`` is the run's sampler scale.

    Parameters
    ----------
    sub : SubOpt
        The receiver.
    init_state : PyTree
        A state fresh from ``sub.init_fn``.
    run_sampler_scale : float or Array
        The run's initial sampler scale (:func:`sampler_scale`).

    Returns
    -------
    Float[Array, ""]
        ``s0``.
    """
    return warm_init_scale(sub.transfer_read_fn, init_state, run_sampler_scale)


#                                                                   The applier
# =============================================================================


def warm_handshake(
    sub: SubOpt,
    sub_state: PyTree,
    bundle: TransferBundle,
    s0: Float[Array, ""],
    sampler: Callable,
    key_reset: PRNGKeyArray,
    key_ask: PRNGKeyArray,
    held_population: PyTree | None = None,
    *,
    force_reset: bool = False,
) -> tuple[PyTree, PyTree]:
    """Hand control to ``sub`` across a ``warm`` switch.

    The ``warm`` counterpart of
    :func:`~l2co._src.switching.handshake.switch_handshake`, in four
    steps:

    1. **Sanitize** the bundle against ``s0``
       (:func:`l2co_optimizers.sanitize_warm_bundle`): each rejected
       slot becomes absent, and the sigma is clamped to
       ``[1e-6 * s0, 100 * s0]``. A non-finite ``bundle.x`` turns
       ``moves_iterate`` off.
    2. **Reset or continue**, as the receiver's ``HANDSHAKE_POLICY``
       entry says (or always reset, with ``force_reset``). A reset
       re-initialises around ``bundle.x``, and only on a valid jump.
    3. **Write**: the receiver's ``warm_write_fn``, with ``key_ask`` as
       its key. A receiver without one gets its ``full`` writer on the
       sanitized bundle.
    4. **Produce the population**. A receiver with its own ``ask`` asks
       for itself, against the state just written. Any other population
       optimizer gets :func:`l2co_optimizers.warm_population` with
       ``key_ask``: ``bundle.x`` and the archive rows, distinct, best
       first, with the gap filled around ``bundle.x`` at sigma. These
       are the rows that the DE, SHADE and PSO writers store, so the
       evaluated population matches the stored one. Under ``jit`` the
       match is exact. Run op by op, the fill rows can differ in the
       last bit, because one of the two copies is compiled inside a
       ``lax.cond``. A gradient optimizer gets ``bundle.x``.

    Parameters
    ----------
    sub : SubOpt
        The incoming sub-optimizer.
    sub_state : PyTree
        Its internal state before the switch.
    bundle : TransferBundle
        From :func:`build_warm_bundle`.
    s0 : Float[Array, ""]
        The receiver's init scale (:func:`warm_scale`).
    sampler : Callable
        ``l2co.sampling`` function for a gradient receiver's layout, as
        in ``switch_handshake``.
    key_reset : PRNGKeyArray
        Key for a reset's ``init_fn``.
    key_ask : PRNGKeyArray
        Key for the writer, and for the own ``ask`` or the fill draws.
    held_population : PyTree or None, optional
        The ``popsize`` rows ``sub`` already holds, returned unchanged
        when the sanitized bundle does not move the iterate. ``None``
        (default) is for a caller that hands over only on a move: then a
        population optimizer without a usable ``bundle.x`` asks for
        itself, and a gradient optimizer gets the layout as under
        ``full``.
    force_reset : bool, optional
        Static. Reset every receiver, whatever its policy says: the l2co
        strategy wrapper's ``opt_state_handshake="legacy_reset"``.

    Returns
    -------
    tuple[PyTree, PyTree]
        ``(sub_state, population)``, the population with a leading axis
        of ``sub.popsize``. Padding it to a wider generation is the
        caller's concern.
    """
    bundle = sanitize_warm_bundle(bundle, s0)
    moves = bundle.moves_iterate

    if force_reset or sub.opt_state_handshake == "reset":
        sub_state = jax.lax.cond(
            moves,
            lambda s: sub.init_fn(bundle.x, key_reset),
            lambda s: s,
            sub_state,
        )
    if sub.warm_write_fn is not None:
        sub_state = sub.warm_write_fn(bundle, sub_state, key_ask, s0)
    elif sub.transfer_write_fn is not None:
        sub_state = sub.transfer_write_fn(bundle, sub_state)

    def _own_ask(s):
        rows, s = sub.step_fn(None, s, key_ask)
        return s, _as_float(rows)

    def _seeded(s):
        rows, _, _ = warm_population(bundle, sub.popsize, key_ask, s0)
        _, unravel = ravel_pytree(bundle.x)
        return s, _as_float(jax.vmap(unravel)(rows))

    def _arrive(s):
        if sub.own_ask:
            return _own_ask(s)
        if sub.is_pop:
            if held_population is not None:
                return _seeded(s)
            return jax.lax.cond(moves, _seeded, _own_ask, s)
        return s, sub.handshake_population(bundle.x, sampler, key_ask)

    if held_population is None:
        return _arrive(sub_state)
    return jax.lax.cond(
        moves, _arrive, lambda s: (s, held_population), sub_state
    )
