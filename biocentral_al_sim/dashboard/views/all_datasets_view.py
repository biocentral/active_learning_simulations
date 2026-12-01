from __future__ import annotations

import polars as pl
import streamlit as st
from streamlit.delta_generator import DeltaGenerator

from ...dashboard_models import DashboardExperimentData
from ..frames import (
    collect_replicate_metrics,
    compute_miscalibration,
    get_metric_titles,
)
from ..plots import build_dataset_grid_chart, draw
from ..setups import DIMENSIONS, filter_by, get_values

_WIDTH_KEY = "main_area_width"
# Vega-Lite can't fit a faceted chart to its container, so the view measures the main area
# and sizes the chart to it. The width is sent 200 ms after resizing stops and only when it
# changed, as each one reruns the app.
_MEASURE_WIDTH_JS = """
export default function ({ data, parentElement, setStateValue }) {
    let timeout;
    const observer = new ResizeObserver(([entry]) => {
        const width = Math.floor(entry.contentRect.width);
        clearTimeout(timeout);
        if (width !== data) {
            timeout = setTimeout(() => setStateValue("width", width), 200);
        }
    });
    observer.observe(parentElement);
    return () => {
        clearTimeout(timeout);
        observer.disconnect();
    };
}
"""
_DEFAULT_WIDTH = 1200  # until the browser has sent the main area's width

_DEFAULT_METRICS = (
    "hit_rate",
    "best_label",
    "final_error",
    "miscalibration",
    "final_spearman",
)


def _build_dimension_frame(
    exps: list[DashboardExperimentData], columns: dict[str, str], error_metric: str
) -> pl.DataFrame:
    """A row per replicate and metric, with its dataset and, in each of `columns`, the value
    of the dimension named there."""
    return pl.DataFrame(
        [
            {
                "dataset": exp.dataset_id.name,
                **{
                    column: DIMENSIONS[name].get_value(exp)
                    for column, name in columns.items()
                },
                "metric": metric,
                "value": v,
            }
            for exp in exps
            for metric, values in (
                collect_replicate_metrics(exp, error_metric)
                | compute_miscalibration(exp)
            ).items()
            for v in values
            if v is not None
        ],
        schema={
            "dataset": pl.String,
            **{column: pl.String for column in columns},
            "metric": pl.String,
            "value": pl.Float64,
        },
    )


def render_all_datasets_view(
    experiments: list[DashboardExperimentData],
    setup_filters: DeltaGenerator,
    error_metric: str,
) -> None:
    """Final metrics of every dataset side by side, grouped along two dimensions picked
    here; `setup_filters` holds the filters of the other dimensions."""
    known_width = (st.session_state.get(_WIDTH_KEY) or {}).get("width")
    # Registered and mounted on each run, like any Streamlit element
    measure_width = st.components.v2.component(
        _WIDTH_KEY, js=_MEASURE_WIDTH_JS, isolate_styles=False
    )
    width = (
        measure_width(
            key=_WIDTH_KEY, data=known_width, on_width_change=lambda: None
        ).width
        or _DEFAULT_WIDTH
    )
    surrogates = [exp for exp in experiments if exp.model != "RANDOM"]
    varying = [name for name in DIMENSIONS if len(get_values(surrogates, name)) > 1]
    if len(varying) < 2:
        st.info(
            "The campaigns differ in fewer than two ways, so there is nothing to group."
        )
        return

    col_x, col_color, col_metrics, col_datasets = st.columns([1, 1, 2, 2])
    x = col_x.selectbox(
        "x axis", varying, index=varying.index("Encoder") if "Encoder" in varying else 0
    )
    colors = [name for name in varying if name != x]
    color = col_color.selectbox(
        "Bar color",
        colors,
        index=colors.index("Surrogate model") if "Surrogate model" in colors else 0,
    )

    all_datasets = sorted({exp.dataset_id.name for exp in experiments})
    datasets = col_datasets.multiselect("Datasets", all_datasets, default=all_datasets)
    if not datasets:
        st.info("Pick at least one dataset.")
        return
    experiments = [exp for exp in experiments if exp.dataset_id.name in datasets]
    surrogates = [exp for exp in experiments if exp.model != "RANDOM"]

    # Taken before filtering, so filtered out values keep an empty place
    x_order, color_order = get_values(surrogates, x), get_values(surrogates, color)
    with setup_filters:
        for name in DIMENSIONS:
            if name not in (x, color):
                experiments = filter_by(experiments, name)
    surrogates = [exp for exp in experiments if exp.model != "RANDOM"]
    random = [exp for exp in experiments if exp.model == "RANDOM"]

    replicates = _build_dimension_frame(
        surrogates, {"x": x, "color": color}, error_metric
    )
    runs = pl.DataFrame(
        [
            {
                "dataset": exp.dataset_id.name,
                "x": DIMENSIONS[x].get_value(exp),
                "color": DIMENSIONS[color].get_value(exp),
            }
            for exp in surrogates
        ],
        schema={"dataset": pl.String, "x": pl.String, "color": pl.String},
    )
    # The random model is drawn along x and color where it varies along them, and repeated
    # along the rest. Its uncertainty is a constant, so it has no miscalibration line.
    baselines = _build_dimension_frame(
        random,
        {
            column: name
            for column, name in (("x", x), ("color", color))
            if len(get_values(random, name)) > 1
        },
        error_metric,
    ).filter(pl.col("metric") != "miscalibration")
    titles = get_metric_titles(error_metric)
    present = [metric for metric in titles if metric in set(replicates["metric"])]
    metrics = col_metrics.multiselect(
        "Metrics",
        present,
        default=[metric for metric in _DEFAULT_METRICS if metric in present],
        format_func=titles.get,
    )
    if not metrics:
        st.info("Pick at least one metric.")
        return

    if runs.is_duplicated().any():
        st.warning(
            "Some bars pool the replicates of several campaigns, which differ in what the "
            "filters leave open, e.g. the split."
        )

    draw(
        build_dataset_grid_chart(
            replicates,
            baselines,
            runs,
            datasets,
            {metric: titles[metric] for metric in metrics},
            x_title=x,
            x_order=x_order,
            color_title=color,
            color_order=color_order,
            width=width,
        )
    )
    n_replicates = sorted({len(exp.per_sim_n_hits) for exp in surrogates})
    st.caption(
        f"Bars: mean over each campaign's {'/'.join(map(str, n_replicates))} replicates, "
        "dots: the replicates, whiskers: standard error. "
        + ("Dashed line: the random model. " if random else "")
        + "n/a: no bar, as the campaign didn't run or none of its replicates has a value; "
        "hover for which. "
        + "Best Label: the best among a campaign's chosen sequences. Prediction metrics "
        "and miscalibration as on the Campaigns and Ablations tabs, on the variants the "
        "final round's model scored. Each subplot has its own y axis. The campaign setups "
        "on neither the x axis nor the bar color follow the sidebar."
    )
