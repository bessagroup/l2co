"""The switching layer: what runs when control passes between optimizers.

* ``sub_optimizer`` -- the :class:`SubOpt` adapter a wrapper dispatches
  across with :func:`jax.lax.switch`, built from an optimizer's
  ``l2co_optimizers.optimizer_parts`` plus its handshake.
* ``handshake_policy`` -- which handshake each optimizer gets on a
  switch, and the canonical population layouts.
* ``handshake`` -- :func:`switch_handshake`, the three steps that hand
  control to one incoming ``SubOpt``: reset or continue, fold the
  carried scale in, produce the population.
* ``warm`` -- the ``warm`` transfer mode (ADR 0031): the run-filled
  slots (:class:`WarmRecord`), the bundle builder and the applier
  :func:`warm_handshake`.
* ``warm_start`` -- the warm-start variants for a switch into L-BFGS
  (ADR 0030): their names, validation and the shared helpers.
* ``menu_eval`` -- menu-dispatched loss evaluation that spends only the
  active optimizer's evaluation width (ADR 0011).

What each optimizer exposes to this layer (its transfer ports, its
parts) lives in ``l2co_optimizers``; deciding when and how to switch
lives here (ADR 0019). Public through :mod:`l2co.optimizers`.
"""

#                                                          Authorship & Credits
# =============================================================================
__author__ = "Martin van der Schelling (M.P.vanderSchelling@tudelft.nl)"
__credits__ = ["Martin van der Schelling"]
__status__ = "Stable"
# =============================================================================
