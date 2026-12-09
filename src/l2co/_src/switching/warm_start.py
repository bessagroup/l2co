"""Where L-BFGS starts after a switch: the warm-start variants.

A *warm start* is the choice of starting state that a switch gives an
incoming local optimizer. Today's handshake gives L-BFGS one choice: it
starts at the best point seen and clears its memory (``HANDSHAKE_POLICY``
says ``"best"`` + ``"reset"``). The switch-dynamics study asks how much
that choice matters, so this module names the alternatives and holds the
parts of them that do not depend on any one optimizer
(``docs/adr/0030``):

* ``"best"`` -- today's handshake, the default and the baseline.
* ``"mean"`` -- start at the outgoing distribution's mean.
* ``"top_m"`` -- ``m`` independent L-BFGS runs in parallel, one from
  each of the ``m`` best members of the outgoing optimizer's last
  generation. Each step bills all ``m`` runs, so they share the budget.
* ``"sigma_step"`` -- the first trial step has RMS length sigma, the
  outgoing optimizer's scale.
* ``"diag_step"`` -- as ``"sigma_step"``, shaped per coordinate by the
  square root of the outgoing diagonal covariance.

The variant is a property of the *run configuration*, like the transfer
mode (``docs/adr/0028``), and not of a task: nothing here reads a task.
It applies on every real switch into an optimizer in
:data:`WARM_START_TARGETS`; every other incoming optimizer keeps the
table's handshake.

The names, the validation and two pure helpers live here. The mean and
the diagonal covariance must be read off the outgoing optimizer, and the
scaled first step changes L-BFGS itself, so those parts belong to
``l2co-optimizers``. The wiring into a run belongs to rl2co's scripted
wrapper, which performs the handover for an ``rl2co-scripted`` row.
"""

#                                                                       Modules
# =============================================================================

# Standard
from __future__ import annotations

# Third-party
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PyTree
from l2co_optimizers import OptimizationStep

# Local
from l2co._src.switching.handshake_policy import (
    DEFAULT_TRANSFER_MODE,
    validate_transfer_mode,
)

#                                                          Authorship & Credits
# =============================================================================
__author__ = "Martin van der Schelling (M.P.vanderSchelling@tudelft.nl)"
__credits__ = ["Martin van der Schelling"]
__status__ = "Experimental"
# =============================================================================

__all__ = [
    "DEFAULT_WARM_START",
    "DEFAULT_WARM_START_M",
    "WARM_STARTS",
    "WARM_START_TARGETS",
    "top_m_population",
    "validate_warm_start",
    "warm_start_for",
    "warm_start_point",
    "warm_start_suffix",
]

WARM_STARTS = ("best", "mean", "top_m", "sigma_step", "diag_step")
"""The warm-start variants, spelled as a row's ``warm_start`` value.

Append-only, like :data:`~l2co.optimizers.TRANSFER_MODES`, so a later
variant is an addition and not a breaking change.
"""

DEFAULT_WARM_START = "best"
"""Today's handshake. A row without ``warm_start`` reproduces old runs."""

DEFAULT_WARM_START_M = 4
"""Number of parallel L-BFGS runs for ``"top_m"`` when a row names none."""

WARM_START_TARGETS = frozenset({"lbfgs"})
"""Incoming optimizers a warm-start variant applies to.

Every other incoming optimizer gets ``"best"``, which is the table's
handshake. Only L-BFGS is listed because it is the local optimizer of
the switch-dynamics study; a new entry needs its own implementation of
each variant first.
"""


def validate_warm_start(
    warm_start: str,
    transfer_mode: str = DEFAULT_TRANSFER_MODE,
    m: int = DEFAULT_WARM_START_M,
) -> str:
    """Check a row's warm-start configuration.

    Parameters
    ----------
    warm_start : str
        Candidate variant, spelled exactly as in :data:`WARM_STARTS`.
    transfer_mode : str, optional
        The row's transfer mode. A cold switch (``"cold"``, formerly
        ``"none"``) transfers nothing, so it accepts only ``"best"``,
        which then has no effect. A ``"warm"`` switch hands over its own
        transfer state (``docs/adr/0031``), so it too accepts only
        ``"best"``: the ADR 0030 variants are defined against ``"full"``.
    m : int, optional
        Number of parallel runs for ``"top_m"``. Checked for every
        variant, so a bad value fails when the row is read and not when
        a sweep first selects ``"top_m"``.

    Returns
    -------
    str
        ``warm_start`` unchanged, so a caller can validate inline.

    Raises
    ------
    TypeError
        If ``warm_start`` is not a ``str``, or ``m`` is not an ``int``
        (a ``bool`` is refused).
    ValueError
        If ``warm_start`` is not one of :data:`WARM_STARTS`, if ``m`` is
        below 1, if ``transfer_mode`` is unknown, or if a non-default
        variant meets a ``transfer_mode`` other than ``"full"``.
    """
    if not isinstance(warm_start, str):
        raise TypeError(
            "warm_start must be a str naming one of WARM_STARTS; got "
            f"{type(warm_start).__name__}."
        )
    if warm_start not in WARM_STARTS:
        valid = ", ".join(repr(w) for w in WARM_STARTS)
        raise ValueError(
            f"warm_start must be one of {valid}; got {warm_start!r}"
        )
    if isinstance(m, bool) or not isinstance(m, int):
        raise TypeError(
            f"warm_start_m must be an int; got {type(m).__name__}."
        )
    if m < 1:
        raise ValueError(f"warm_start_m must be at least 1; got {m}.")
    mode = validate_transfer_mode(transfer_mode)
    if mode == "cold" and warm_start != DEFAULT_WARM_START:
        raise ValueError(
            f"warm_start={warm_start!r} needs transfer_mode='full': a cold "
            "switch transfers nothing (docs/adr/0028), so there is no "
            "warm start to vary."
        )
    if mode == "warm" and warm_start != DEFAULT_WARM_START:
        raise ValueError(
            f"warm_start={warm_start!r} needs transfer_mode='full': a warm "
            "switch hands over its own transfer state (docs/adr/0031), "
            "and the warm-start variants (docs/adr/0030) are defined "
            "against the full handshake only."
        )
    return warm_start


def warm_start_for(optimizer: OptimizationStep | str, warm_start: str) -> str:
    """The variant a switch into ``optimizer`` actually uses.

    Parameters
    ----------
    optimizer : OptimizationStep | str
        The incoming optimizer, or its registry name.
    warm_start : str
        The row's variant.

    Returns
    -------
    str
        ``warm_start`` if ``optimizer`` is in :data:`WARM_START_TARGETS`,
        :data:`DEFAULT_WARM_START` otherwise.
    """
    validate_warm_start(warm_start)
    name = (
        optimizer.optimizer
        if isinstance(optimizer, OptimizationStep)
        else optimizer
    )
    return warm_start if name in WARM_START_TARGETS else DEFAULT_WARM_START


def warm_start_suffix(warm_start: str, m: int = DEFAULT_WARM_START_M) -> str:
    """Schedule-name suffix for a row's warm start.

    A non-default variant must not share a schedule name, and so a
    databank key, with its ``"best"`` twin. The default adds nothing, so
    existing names do not change.

    Parameters
    ----------
    warm_start : str
        The row's variant.
    m : int, optional
        Number of parallel runs; part of the name for ``"top_m"`` only.

    Returns
    -------
    str
        ``""`` for ``"best"``; ``"_ws-top<m>"`` for ``"top_m"``;
        ``"_ws-<variant>"`` otherwise, for example ``"_ws-mean"``.
    """
    validate_warm_start(warm_start, m=m)
    if warm_start == DEFAULT_WARM_START:
        return ""
    if warm_start == "top_m":
        return f"_ws-top{m}"
    return f"_ws-{warm_start}"


def _all_finite(tree: PyTree) -> Array:
    """Whether every leaf of ``tree`` is finite, as a scalar bool."""
    return jnp.all(
        jnp.stack(
            [jnp.all(jnp.isfinite(leaf)) for leaf in jax.tree.leaves(tree)]
        )
    )


def warm_start_point(best: PyTree, mean: PyTree) -> PyTree:
    """Starting point for the ``"mean"`` variant.

    Parameters
    ----------
    best : PyTree
        Best parameters seen so far, shaped as one solution.
    mean : PyTree
        The outgoing distribution's mean, with the same structure.
        An outgoing optimizer without a mean reports a non-finite one.

    Returns
    -------
    PyTree
        ``mean`` if every leaf is finite, ``best`` otherwise. The
        fallback keeps a switch out of a run with no distribution (or a
        diverged one) from starting L-BFGS at NaN.
    """
    usable = _all_finite(mean)
    return jax.tree.map(lambda m, b: jnp.where(usable, m, b), mean, best)


def top_m_population(
    population: PyTree,
    fitness: Float[Array, " n"],
    m: int,
) -> PyTree:
    """The ``m`` best members of a generation, best first.

    Parameters
    ----------
    population : PyTree
        The outgoing optimizer's last generation, leading axis ``n``.
        Rows past the optimizer's own population size may be NaN
        padding.
    fitness : Float[Array, " n"]
        Fitness of each row. A NaN (padding, or a failed evaluation)
        ranks after every finite value.
    m : int
        Number of rows to keep. Static.

    Returns
    -------
    PyTree
        Rows of ``population`` with a leading axis of ``m``, in
        ascending order of fitness, so slot 0 holds the best member.
        Ties keep their original order.

    Raises
    ------
    ValueError
        If ``m`` is below 1 or above ``n``.
    """
    n = jnp.shape(fitness)[0]
    if not 1 <= m <= n:
        raise ValueError(
            f"top-m needs 1 <= m <= generation size; got m={m}, size={n}."
        )
    key = jnp.where(jnp.isnan(fitness), jnp.inf, fitness)
    order = jnp.argsort(key, stable=True)[:m]
    return jax.tree.map(lambda leaf: jnp.take(leaf, order, axis=0), population)
