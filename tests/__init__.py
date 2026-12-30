from l2co import OptimizationStep
from l2co_optimizers import optimizers
from l2co_optimizers import normalized_optax_normal

OPTIMIZATION_STEPS = [
    OptimizationStep(
        optimizer="sepcmaes",
        stopping_criteria={"type": "covariance_matrix", "tol": 1e-12},
    ),
    OptimizationStep(
        optimizer="adam",
        hyperparameters={"learning_rate": 1e-3},
        stopping_criteria={
            "type": "combined",
            "grad_tol": 1e-3,
            "loss_tol": 1e-6,
        },
    ),
    OptimizationStep(
        optimizer="lbfgs",
        stopping_criteria={
            "type": "combined",
            "grad_tol": 1e-3,
            "loss_tol": 1e-6,
        },
    ),
    OptimizationStep(optimizer="pso"),
    OptimizationStep(
        optimizer="randomsearch",
        hyperparameters={"sampler": "normal", "popsize": 8},
    ),
]


# Ports that sample or clip to a finite box and read it from ``bounded``
# only. In a run, ``bounded`` comes from the task's ``Box``
# (``docs/adr/0020``), so these need a task that has one.
NEEDS_BOX = {"jde21", "jde21metabox", "mlsl"}
# Differential-evolution ports that plan their population-size reduction
# against the run's evaluation budget and refuse to build without it.
NEEDS_BUDGET = {
    "jde21",
    "jde21metabox",
    "madde",
    "maddemetabox",
    "nlshadersp",
    "nlshaderspmetabox",
}
MAX_FEVALS = 4000


def _default_hyperparameters(name: str) -> dict:
    """Hyperparameters required to construct each optimizer in
    ``optimizers``. Optax-normal optimizers need a ``learning_rate``, the
    ones in ``NEEDS_BUDGET`` need ``max_fevals``; everything else (L-BFGS,
    EvoSax algorithms, random search) is happy with the empty dict.
    """
    if name in normalized_optax_normal:
        return {"learning_rate": 1e-3}
    if name in NEEDS_BUDGET:
        return {"max_fevals": MAX_FEVALS}
    return {}


# Registry entries that cannot be constructed bare: "l2co" is a
# meta-optimizer whose hyperparameters must name trained artifacts
# (stage0_model, stage1_model, t, sampler, budget_fn), so a
# default-hyperparameter step has no meaning. Its registry path is
# covered end-to-end — with real fixture checkpoints — in
# tests/integration/test_strategy_wrapper_rollout.py.
_ARTIFACT_BACKED = {"l2co"}

ALL_OPTIMIZERS = [
    OptimizationStep(
        optimizer=name, hyperparameters=_default_hyperparameters(name)
    )
    for name in optimizers.keys()
    if name not in _ARTIFACT_BACKED
]
