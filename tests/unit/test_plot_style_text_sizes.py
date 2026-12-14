"""Text sizes in ``l2co.plotting`` follow the active matplotlib style.

Covers the smallest right-hand label size (``right_label_min_fontsize``):
the labels never shrink below it, a panel that does not fit raises an
error that names it, and leaving it unset keeps the old auto-fit. Also
covers that an ECDF panel drawn under the bessaplots ``dissertation``
style has no text below the style's 9 pt.
"""

import bessaplots  # noqa: F401 -- registers the bundled styles
import matplotlib
import numpy as np
import pytest
import xarray as xr

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.text import Text  # noqa: E402

from l2co._src.naming import SCHEDULE  # noqa: E402
from l2co.plotting import (  # noqa: E402
    RightLabelFitError,
    plot_ertd,
    plot_performance_profile,
)

#: The dissertation style with LaTeX off, so the tests need no TeX. The
#: sizes are the style's own.
DISSERTATION = ["dissertation", {"text.usetex": False}]

#: Smallest text size the dissertation style sets (tick labels, legend).
DISSERTATION_MIN_PT = 9.0

# =============================================================================


def _profile(names: list[str]) -> xr.DataArray:
    x = np.logspace(-1, 5, 50)
    n = len(names)
    return xr.DataArray(
        np.vstack([np.linspace(0.0, (i + 1) / n, x.size) for i in range(n)]),
        dims=(SCHEDULE, "cost_per_dim"),
        coords={SCHEDULE: names, "cost_per_dim": x},
    )


def _drawn_text_sizes(fig: plt.Figure) -> dict[str, float]:
    """Size of every visible, non-empty text in the drawn figure."""
    fig.canvas.draw()
    return {
        f"{text.get_text()!r}@{id(text)}": text.get_fontsize()
        for text in fig.findobj(Text)
        if text.get_visible() and text.get_text().strip()
    }


#                                                    right_label_min_fontsize
# =============================================================================


def test_labels_that_fit_keep_the_ambient_size_above_the_floor():
    fig, ax = plt.subplots(figsize=(5.0, 3.0))
    plot_ertd(
        ertd=_profile(["cmaes", "adam", "lbfgs"]),
        ax=ax,
        right_labels=True,
        right_label_min_fontsize=6.0,
    )
    sizes = {t.get_fontsize() for t in ax.texts}
    assert sizes == {plt.rcParams["font.size"]}
    plt.close(fig)


def test_too_many_labels_for_the_height_raise_and_name_the_panel():
    fig, ax = plt.subplots(figsize=(3.0, 1.0))
    names = [f"opt{i}" for i in range(60)]
    with pytest.raises(RightLabelFitError, match="'f4 5-D'.*taller"):
        plot_ertd(
            ertd=_profile(names),
            ax=ax,
            right_labels=True,
            right_label_min_fontsize=6.0,
            title_text="f4 5-D",
        )
    plt.close(fig)


def test_a_label_too_long_for_the_column_raises_and_names_it():
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    names = ["a_very_long_optimizer_name_indeed", "adam", "sgd"]
    with pytest.raises(RightLabelFitError, match="wider|widen") as info:
        plot_ertd(
            ertd=_profile(names),
            ax=ax,
            right_labels=True,
            right_label_min_fontsize=8.0,
            top_left_text="5-D",
        )
    assert "'5-D'" in str(info.value)
    assert "a_very_long_optimizer_name_indeed" in str(info.value)
    plt.close(fig)


def test_a_pinned_size_below_the_floor_is_refused():
    fig, ax = plt.subplots()
    with pytest.raises(RightLabelFitError, match="below"):
        plot_ertd(
            ertd=_profile(["adam", "sgd"]),
            ax=ax,
            right_labels=True,
            right_label_fontsize=5.0,
            right_label_min_fontsize=8.0,
        )
    plt.close(fig)


def test_without_a_floor_the_labels_still_shrink_and_warn():
    # The default keeps the old behaviour: shrink to fit, warn when the
    # result drops below MIN_RIGHT_LABEL_FONTSIZE.
    fig, ax = plt.subplots(figsize=(3.0, 1.0))
    names = [f"opt{i}" for i in range(60)]
    with pytest.warns(UserWarning, match="fewer schedules"):
        plot_ertd(ertd=_profile(names), ax=ax, right_labels=True)
    plt.close(fig)


def test_the_performance_profile_takes_the_floor_too():
    rho = xr.DataArray(
        np.tile(np.linspace(0.0, 1.0, 10), (60, 1)),
        dims=(SCHEDULE, "ratio"),
        coords={
            SCHEDULE: [f"opt{i}" for i in range(60)],
            "ratio": np.logspace(0, 2, 10),
        },
    )
    profile = xr.Dataset(
        {"rho": rho, "solve_rate": rho.isel(ratio=-1, drop=True)}
    )
    fig, ax = plt.subplots(figsize=(3.0, 1.0))
    with pytest.raises(RightLabelFitError):
        plot_performance_profile(
            profile, ax=ax, right_labels=True, right_label_min_fontsize=6.0
        )
    plt.close(fig)


#                                          Sizes from the dissertation style
# =============================================================================


@pytest.mark.parametrize("right_labels", [False, True])
@pytest.mark.parametrize("style_by", ["optimizer", "category"])
def test_an_ecdf_panel_in_the_dissertation_style_has_no_text_below_9pt(
    right_labels, style_by
):
    names = ["cmaes", "lbfgs", "adam", "randomsearch"]
    with plt.style.context(DISSERTATION):
        fig, ax = plt.subplots()
        plot_ertd(
            ertd=_profile(names),
            ax=ax,
            title_text="All tasks",
            top_left_text="5-D",
            show_legend=True,
            right_labels=right_labels,
            # The default band is sized for 8 pt labels; "Random search"
            # needs a wider one at 9 pt on a dissertation-width panel.
            right_label_band=0.45,
            right_label_min_fontsize=DISSERTATION_MIN_PT,
            style_by=style_by,
        )
        sizes = _drawn_text_sizes(fig)
    plt.close(fig)
    small = {k: v for k, v in sizes.items() if v < DISSERTATION_MIN_PT}
    assert sizes and not small, small


def test_a_floor_above_the_ambient_size_raises_the_labels_to_it():
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    with plt.rc_context({"font.size": 8.0}):
        plot_ertd(
            ertd=_profile(["adam", "sgd"]),
            ax=ax,
            right_labels=True,
            right_label_band=0.4,
            right_label_min_fontsize=9.0,
        )
    assert {t.get_fontsize() for t in ax.texts} == {9.0}
    plt.close(fig)
