"""Altair charts of the dashboard, and how it draws them."""

from __future__ import annotations

from collections import Counter

import altair as alt
import numpy as np
import polars as pl
import streamlit as st

from ..plots import round_axis

# Thousands and up with an SI prefix, e.g. 2k; smaller values keep their default label
_AXIS_LABEL = "abs(datum.value) >= 1000 ? format(datum.value, '~s') : datum.label"


def _format_fields(*fields: str) -> dict[str, str]:
    """Calculations of `<field>_text` for tooltips:
    - three significant digits
    - from a thousand up with an SI prefix as on the axes, e.g. 7.35k
    - never in e notation."""
    return {
        # From 999.5, which three significant digits round to 1k
        f"{field}_text": f"abs(datum['{field}']) >= 999.5 "
        f"? format(datum['{field}'], '.3~s') : format(datum['{field}'], '.3~r')"
        for field in fields
    }


def draw(
    chart: alt.Chart | alt.LayerChart | alt.FacetChart | alt.ConcatChart, **kwargs
) -> None:
    """Draw an Altair chart with thousands abbreviated on its axes, and black axis, legend
    and facet text in the light theme."""
    axis = {"labelExpr": _AXIS_LABEL}
    # These replace any axis, legend or header config; the charts drawn here set none
    if st.context.theme.type == "light":
        axis |= {"labelColor": "black", "titleColor": "black"}
        chart = chart.configure_legend(
            labelColor="black", titleColor="black"
        ).configure_header(labelColor="black", titleColor="black")
    st.altair_chart(chart.configure_axis(**axis), **kwargs)


# Dashed reference lines (random model, perfect calibration), each with a legend entry
_DASHED = alt.StrokeDash(
    "series:N",
    title=None,
    scale=alt.Scale(range=[[6, 4]]),
    legend=alt.Legend(symbolType="stroke"),
)


_CAP_WIDTH = 10  # about half the bar width


def _summarize_replicates(replicates: pl.DataFrame, by: list[str]) -> pl.DataFrame:
    """Mean and standard error of each group's replicates, and the whisker ends."""
    return (
        replicates.group_by(by, maintain_order=True)
        .agg(
            mean=pl.col("value").mean(),
            # A single replicate has no standard error
            se=(pl.col("value").std() / pl.len().sqrt()).fill_null(0.0),
        )
        .with_columns(
            low=pl.col("mean") - pl.col("se"), high=pl.col("mean") + pl.col("se")
        )
    )


def _build_bar_layers(
    means: alt.Chart,
    replicates: alt.Chart,
    color: alt.Color,
    tooltip: list[alt.Tooltip],
    cap_width: float,
    y_axis: alt.Axis = alt.Undefined,
) -> list[alt.Chart]:
    """Bars of the means with standard error whiskers, and the replicates as dots, from
    charts that encode x and xOffset. `tooltip` names a bar's group."""
    means = means.transform_calculate(**_format_fields("mean", "se"))
    replicates = replicates.transform_calculate(**_format_fields("value"))
    return [
        means.mark_bar().encode(
            y=alt.Y("mean:Q", title=None, axis=y_axis),
            color=color,
            tooltip=[
                *tooltip,
                alt.Tooltip("mean_text:N", title="Mean"),
                alt.Tooltip("se_text:N", title="Standard error"),
            ],
        ),
        # Drawn as a rule and two caps, each offset like the bars
        means.mark_rule(color="black").encode(
            y=alt.Y("low:Q", title=None), y2="high:Q"
        ),
        means.mark_tick(color="black", size=cap_width, thickness=1.5).encode(y="low:Q"),
        means.mark_tick(color="black", size=cap_width, thickness=1.5).encode(
            y="high:Q"
        ),
        replicates.mark_circle(color="black", size=20, opacity=0.6).encode(
            y="value:Q",
            tooltip=[*tooltip, alt.Tooltip("value_text:N", title="Replicate")],
        ),
    ]


def _build_random_rule(chart: alt.Chart) -> alt.Chart:
    """The random model as a dashed grey line at `value`, from a chart with a series column."""
    return (
        chart.transform_calculate(**_format_fields("value"))
        .mark_rule(color="grey", strokeWidth=2)
        .encode(
            y="value:Q",
            strokeDash=_DASHED,
            tooltip=[alt.Tooltip("value_text:N", title="Random model")],
        )
    )


def build_grouped_metric_bars(
    replicates: pl.DataFrame,
    baselines: pl.DataFrame,
    titles: dict[str, str],
    encoder_order: list[str],
    columns: int = 2,
) -> alt.ConcatChart:
    """One subplot per metric. Per encoder, a bar per surrogate model with the mean over its
    replicates, standard error whiskers and the replicates as dots. Random model as dashed line.

    Args:
        replicates: Columns metric, encoder, model, value, a row per replicate.
        baselines: The random model's replicates, same columns; may be empty.
        titles: Subplot title by metric, in display order.
        encoder_order: Encoders in x axis order.
        columns: Subplots per row.
    """
    summary = _summarize_replicates(replicates, ["metric", "encoder", "model"])
    x = alt.X(
        "encoder:N",
        title="Encoder",
        sort=encoder_order,
        # Streamlit's chart theme otherwise hides labels whose boxes overlap
        axis=alt.Axis(labelAngle=-30, labelLimit=220, labelOverlap=False),
    )
    offset = alt.XOffset("model:N")
    tooltip = [
        alt.Tooltip("encoder:N", title="Encoder"),
        alt.Tooltip("model:N", title="Model"),
    ]
    subplots = []
    for metric, title in titles.items():
        layers = _build_bar_layers(
            alt.Chart(summary.filter(pl.col("metric") == metric)).encode(
                x=x, xOffset=offset
            ),
            alt.Chart(replicates.filter(pl.col("metric") == metric)).encode(
                x=x, xOffset=offset
            ),
            alt.Color("model:N", title="Surrogate model"),
            tooltip,
            _CAP_WIDTH,
        )
        baseline = baselines.filter(pl.col("metric") == metric)
        if not baseline.is_empty():
            layers.append(
                _build_random_rule(
                    alt.Chart(
                        pl.DataFrame(
                            {
                                "value": [baseline["value"].mean()],
                                "series": ["Random model"],
                            }
                        )
                    )
                )
            )
        subplots.append(
            alt.layer(*layers).properties(title=title, width=840 // columns, height=260)
        )
    return alt.concat(*subplots, columns=columns)


# Fixed sizes of the grid's y axes, gaps and metric titles, so that the subplot width that
# fills the screen follows from its width
_GRID_AXIS_EXTENT = 45
_GRID_SPACING = 12
_GRID_ROW_HEADER = 24  # the rotated metric titles in Streamlit, with a few px to spare


def build_dataset_grid_chart(
    replicates: pl.DataFrame,
    baselines: pl.DataFrame,
    runs: pl.DataFrame,
    datasets: list[str],
    titles: dict[str, str],
    x_title: str,
    x_order: list[str],
    color_title: str,
    color_order: list[str],
    width: int,
) -> alt.FacetChart:
    """A column per dataset and a row per metric. Own y axis for every subplot. Per x
    value, a bar per color value with the mean over its replicates, standard error whiskers
    and the replicates as dots. Random model as dashed line, across the subplot unless it
    varies along x. A slot without a bar reads n/a.

    Args:
        replicates: Columns dataset, metric, x, color, value, a row per replicate.
        baselines: The random model's replicates, columns dataset, metric, value, and x or
            color where the random model varies along them; may be empty.
        runs: Columns dataset, x, color, a row per campaign that ran.
        datasets: Datasets in column order, each shown even without campaigns.
        titles: Row title by metric, in display order.
        x_title: Title of the x axis.
        x_order: Values of x in axis order, each shown even without bars.
        color_title: Title of the color legend.
        color_order: Values of color in legend order, each given a place even without
            bars.
        width: Width in pixels the chart fills.
    """
    random_by = [column for column in ("x", "color") if column in baselines.columns]
    summary = _summarize_replicates(replicates, ["dataset", "metric", "x", "color"])
    # A slot without a bar either didn't run or has no replicate with a value
    slots = (
        pl.DataFrame({"dataset": datasets})
        .join(pl.DataFrame({"metric": list(titles)}), how="cross")
        .join(pl.DataFrame({"x": x_order}), how="cross")
        .join(pl.DataFrame({"color": color_order}), how="cross")
    )
    missing = (
        slots.join(summary, on=["dataset", "metric", "x", "color"], how="anti")
        .join(
            runs.unique().with_columns(ran=pl.lit(True)),
            on=["dataset", "x", "color"],
            how="left",
        )
        .select(
            "dataset",
            "metric",
            "x",
            "color",
            reason=pl.when(pl.col("ran"))
            .then(pl.lit("No replicate has a value"))
            .otherwise(pl.lit("Not run")),
        )
    )
    data = (
        pl.concat(
            [
                summary.with_columns(kind=pl.lit("summary")),
                replicates.with_columns(kind=pl.lit("replicate")),
                missing.with_columns(kind=pl.lit("missing")),
                baselines.group_by(["dataset", "metric", *random_by])
                .agg(pl.col("value").mean())
                .with_columns(kind=pl.lit("random"), series=pl.lit("Random model")),
            ],
            how="diagonal",
        )
        .filter(pl.col("metric").is_in(list(titles)))
        .with_columns(metric=pl.col("metric").replace_strict(titles))
    )
    n_datasets = len(datasets)
    # Each column takes a y axis, a subplot and spacing; Vega pads the chart by 5 px a side
    plots_width = width - _GRID_ROW_HEADER - 10 - (n_datasets - 1) * _GRID_SPACING
    # Narrower subplots can't show their bars, so the chart scrolls instead
    subplot_width = max(40, plots_width // n_datasets - _GRID_AXIS_EXTENT)
    # Caps no wider than half a bar's slot, so the outer ones stay inside their subplot
    cap_width = min(_CAP_WIDTH, subplot_width / (len(x_order) * len(color_order)) / 2)
    x = alt.X(
        "x:N",
        title=x_title,
        scale=alt.Scale(domain=x_order),
        # Streamlit's chart theme otherwise hides labels whose boxes overlap
        axis=alt.Axis(labelAngle=-30, labelLimit=220, labelOverlap=False),
    )
    color_scale = alt.Scale(domain=color_order)
    color = alt.Color(
        "color:N", title=color_title, scale=color_scale, legend=alt.Legend(orient="top")
    )
    bars = alt.Chart().encode(x=x, xOffset=alt.XOffset("color:N", scale=color_scale))
    layers = _build_bar_layers(
        bars.transform_filter(alt.datum.kind == "summary"),
        bars.transform_filter(alt.datum.kind == "replicate"),
        color,
        [
            alt.Tooltip("dataset:N", title="Dataset"),
            alt.Tooltip("x:N", title=x_title),
            alt.Tooltip("color:N", title=color_title),
        ],
        cap_width,
        y_axis=alt.Axis(minExtent=_GRID_AXIS_EXTENT, maxExtent=_GRID_AXIS_EXTENT),
    )
    layers.append(
        # Upright, so it fits the narrowest slot, and at the bottom edge, clear of the zero
        # and random model lines
        bars.transform_filter(alt.datum.kind == "missing")
        .mark_text(
            text="n/a",
            angle=270,
            align="left",
            baseline="middle",
            dx=3,
            fontSize=9,
            color="grey",
        )
        .encode(y=alt.value("height"), tooltip=[alt.Tooltip("reason:N", title="n/a")])
    )
    if not baselines.is_empty():
        # With the legend on top, like the colors'
        dashed = _DASHED.copy()
        dashed.legend = alt.Legend(symbolType="stroke", orient="top")
        random = _build_random_rule(
            alt.Chart().transform_filter(alt.datum.kind == "random")
        ).encode(strokeDash=dashed)
        if "x" in random_by:
            # Spans the x value's band rather than the subplot
            random = random.encode(
                x=alt.X("x:N", scale=alt.Scale(domain=x_order), bandPosition=0),
                x2=alt.X2("x:N", bandPosition=1),
            )
        if "color" in random_by:
            random = random.encode(color=color)
        layers.append(random)
    return (
        alt.layer(*layers, data=data)
        .properties(width=subplot_width, height=160)
        .facet(
            row=alt.Row("metric:N", title=None, sort=list(titles.values())),
            # Cut to the column's width so a longer name doesn't make it wider
            column=alt.Column(
                "dataset:N",
                title=None,
                sort=datasets,
                header=alt.Header(labelLimit=subplot_width + _GRID_AXIS_EXTENT),
            ),
            spacing=_GRID_SPACING,
        )
        .resolve_scale(y="independent")
    )


def _get_symlog_y(values: pl.Series) -> dict:
    """Scale and axis of a y axis that is linear from zero to the smallest positive value and
    logarithmic above it, with ticks at 1, 2 and 5 times powers of ten."""
    positive = values.fill_nan(None).drop_nulls()
    positive = positive.filter(positive > 0)
    if positive.is_empty():
        return {}
    low, high = positive.min(), positive.max()
    first_exponent = int(np.floor(np.log10(low)))
    # log10 rounds a value just below a power of ten up to it
    if 10.0**first_exponent > low:
        first_exponent -= 1
    exponents = range(first_exponent, int(np.ceil(np.log10(high))) + 1)
    steps = [(m, m * 10.0**e) for e in exponents for m in (1, 2, 5)]
    first = max(v for _, v in steps if v <= low)
    last = min(v for _, v in steps if v >= high)
    ticks = [(m, v) for m, v in steps if first <= v <= last]
    if len(ticks) > 8:
        # Too dense to read, so powers of ten only
        ticks = [(m, v) for m, v in ticks if m == 1]
    return {
        "scale": alt.Scale(type="symlog", constant=low, domain=[0, last], nice=False),
        "axis": alt.Axis(values=[0, *(v for _, v in ticks)], format=".3~r"),
    }


def build_replicate_rounds_chart(
    rounds: pl.DataFrame,
    y_title: str,
    mean_line: bool,
    target: float | None = None,
    log_y: bool = False,
) -> alt.LayerChart | alt.FacetChart:
    """Value per round of each replicate colored by seed. Panel column gives row of subplots per panel.

    Args:
        rounds: Columns seed, round, value and optionally panel.
        y_title: Title of the y axis.
        mean_line: Points per replicate and a line for their mean, instead of a line per
            replicate.
        target: Draw a dashed target line at this value; not with panels.
        log_y: Draw the y axis on a symmetric log scale, which includes zero.
    """
    seeds = list(dict.fromkeys(rounds["seed"]))
    n_rounds = max(rounds["round"], default=1)
    # keep replicates with equal values visible
    nudge = {seed: (k - (len(seeds) - 1) / 2) * 0.08 for k, seed in enumerate(seeds)}
    data = rounds.with_columns(
        x=pl.col("round")
        + pl.col("seed").replace_strict(nudge, return_dtype=pl.Float64),
        seed=pl.col("seed").cast(pl.String),
    )
    y_log = _get_symlog_y(rounds["value"]) if log_y else {}
    color = alt.Color("seed:N", title="Seed", sort=[str(seed) for seed in seeds])
    tooltip = [
        alt.Tooltip("seed:N", title="Seed"),
        alt.Tooltip("round:Q", title="Round"),
        alt.Tooltip("value_text:N", title=y_title),
    ]
    if mean_line:
        layers = [
            alt.Chart()
            .mark_point(filled=True, size=50)
            .encode(
                x=round_axis(n_rounds, field="x"),
                y=alt.Y("value:Q", title=y_title, **y_log),
                color=color,
                tooltip=tooltip,
            ),
            alt.Chart()
            .mark_line(color="black")
            .encode(
                x=round_axis(n_rounds),
                y=alt.Y("mean(value):Q", title=y_title, **y_log),
            ),
        ]
    else:
        layers = [
            alt.Chart()
            .mark_line(point=True)
            .encode(
                x=round_axis(n_rounds),
                y=alt.Y("value:Q", title=y_title, **y_log),
                color=color,
                tooltip=tooltip,
            )
        ]
    if "panel" in rounds.columns:
        return (
            alt.layer(*layers, data=data)
            .transform_calculate(**_format_fields("value"))
            .properties(width=600, height=220)
            .facet(
                row=alt.Row(
                    "panel:N", title=None, sort=list(dict.fromkeys(rounds["panel"]))
                )
            )
        )
    if target is not None:
        layers.append(
            alt.Chart(pl.DataFrame({"target": [target]}))
            .mark_rule(color="red", strokeDash=[6, 4], strokeWidth=2)
            .encode(y="target:Q")
        )
    return (
        alt.layer(*layers, data=data)
        .transform_calculate(**_format_fields("value"))
        .properties(height=320)
    )


def build_rounds_by_model_chart(
    rounds: pl.DataFrame,
    baseline: pl.DataFrame,
    y_title: str,
    encoder_order: list[str],
    log_y: bool = False,
    zero_line: bool = False,
) -> alt.FacetChart:
    """A subplot per surrogate model, and per panel if `rounds` has a panel column, with a line
    per encoder and the random model as a dashed line in each.

    Args:
        rounds: Columns model, encoder, round, value and optionally panel.
        baseline: The random model's rows, same columns; may be empty.
        y_title: Title of the y axis.
        encoder_order: Encoders in legend order.
        log_y: Draw the y axis on a symmetric log scale, which includes zero.
        zero_line: Mark zero with a black line, for changes.
    """
    panels = ["panel"] if "panel" in rounds.columns else []
    n_rounds = max(rounds["round"], default=1)
    y_log = (
        _get_symlog_y(pl.concat([rounds["value"], baseline["value"]])) if log_y else {}
    )
    base = alt.Chart().encode(
        x=round_axis(n_rounds), y=alt.Y("value:Q", title=y_title, **y_log)
    )
    layers = [
        base.transform_filter(alt.datum.series == "encoder")
        .mark_line(point=True)
        .encode(
            color=alt.Color("encoder:N", title="Encoder", sort=encoder_order),
            tooltip=[
                alt.Tooltip("encoder:N", title="Encoder"),
                alt.Tooltip("round:Q", title="Round"),
                alt.Tooltip("value_text:N", title=y_title),
            ],
        )
    ]
    data = rounds.with_columns(series=pl.lit("encoder"))
    if not baseline.is_empty():
        mean = baseline.group_by([*panels, "round"], maintain_order=True).agg(
            pl.col("value").mean()
        )
        # Repeated per surrogate model, so the baseline shows in every subplot
        data = pl.concat(
            [data]
            + [
                mean.with_columns(model=pl.lit(model), series=pl.lit("Random model"))
                for model in rounds["model"].unique(maintain_order=True)
            ],
            how="diagonal",
        )
        layers.append(
            base.transform_filter(alt.datum.series == "Random model")
            .mark_line(color="grey")
            .encode(
                strokeDash=_DASHED,
                tooltip=[
                    alt.Tooltip("round:Q", title="Round"),
                    alt.Tooltip("value_text:N", title="Random model"),
                ],
            )
        )
    if zero_line:
        layers.append(alt.Chart().mark_rule(color="black").encode(y=alt.datum(0)))
    facets = {"column": alt.Column("model:N", title=None)}
    if panels:
        facets["row"] = alt.Row(
            "panel:N", title=None, sort=list(dict.fromkeys(rounds["panel"]))
        )
    return (
        alt.layer(*layers, data=data)
        .transform_calculate(**_format_fields("value"))
        .properties(width=300, height=220)
        .facet(**facets)
    )


def build_calibration_chart(
    curves: pl.DataFrame, encoder_order: list[str]
) -> alt.FacetChart:
    """Observed against expected interval coverage, a subplot per surrogate model with a line
    per encoder and the diagonal for theoretical perfect calibration.

    Args:
        curves: Columns model, encoder, expected, observed.
        encoder_order: Encoders in legend order.
    """
    diagonal = pl.DataFrame({"expected": [0.0, 1.0], "observed": [0.0, 1.0]})
    data = pl.concat(
        [curves.with_columns(series=pl.lit("encoder"))]
        + [
            diagonal.with_columns(
                model=pl.lit(model), series=pl.lit("Perfect calibration")
            )
            for model in curves["model"].unique(maintain_order=True)
        ],
        how="diagonal",
    )
    scale, axis = alt.Scale(domain=[0, 1]), alt.Axis(format="%")
    base = alt.Chart().encode(
        x=alt.X("expected:Q", title="Expected coverage", scale=scale, axis=axis),
        y=alt.Y("observed:Q", title="Observed coverage", scale=scale, axis=axis),
    )
    lines = (
        base.transform_filter(alt.datum.series == "encoder")
        .mark_line(point=True)
        .encode(
            color=alt.Color("encoder:N", title="Encoder", sort=encoder_order),
            tooltip=[
                alt.Tooltip("encoder:N", title="Encoder"),
                alt.Tooltip("expected:Q", title="Expected", format=".0%"),
                alt.Tooltip("observed:Q", title="Observed", format=".1%"),
            ],
        )
    )
    reference = (
        base.transform_filter(alt.datum.series == "Perfect calibration")
        .mark_line(color="grey")
        .encode(strokeDash=_DASHED)
    )
    return (
        alt.layer(lines, reference, data=data)
        .properties(width=300, height=260)
        .facet(column=alt.Column("model:N", title=None))
    )


def _round_bin_edges(values: np.ndarray, max_bins: int = 30) -> np.ndarray:
    """Set histogram bin edges of multiples of 1, 2, 5 and a power of 10."""
    low, high = float(values.min()), float(values.max())
    if high == low:
        return np.array([low - 0.5, low + 0.5])
    magnitude = 10 ** np.floor(np.log10((high - low) / max_bins))
    width = next(
        step * magnitude
        for step in (1, 2, 5, 10)
        if step * magnitude * max_bins >= high - low
    )
    # Rounded first so floating-point noise doesn't add an empty bin at either end
    first = np.floor(np.round(low / width, 9))
    last = np.ceil(np.round(high / width, 9))
    decimals = max(0, int(-np.floor(np.log10(width))))
    return np.round(np.arange(first, last + 1) * width, decimals)


def build_label_distribution_chart(
    labels: list[str],
    threshold: float | None,
    maximize: bool,
    label_names: dict[str, str] | None = None,
) -> alt.Chart | alt.LayerChart:
    """Histogram of measured labels, with a dashed vertical rule for the hit threshold.

    With `label_names`, each label is a category drawn as one bar in label order, and the rule
    sits on the edge between the hit categories and the rest.
    """
    if label_names is None:
        # Bin it here so we don't give every label to Vega
        values = np.array([float(label) for label in labels])
        counts, edges = np.histogram(values, bins=_round_bin_edges(values))
        df = pl.DataFrame({"start": edges[:-1], "end": edges[1:], "count": counts})
        bars = (
            alt.Chart(df)
            .mark_bar(color="steelblue")
            .encode(
                x=alt.X("start:Q", bin="binned", title="Score"),
                x2="end:Q",
                y=alt.Y("count:Q", title="Sequences"),
                tooltip=[
                    alt.Tooltip("start:Q", title="From", format=".2f"),
                    alt.Tooltip("end:Q", title="To", format=".2f"),
                    alt.Tooltip("count:Q", title="Sequences"),
                ],
            )
        )
        rule_data, rule_x = {"threshold": [threshold]}, alt.X("threshold:Q")
    else:
        try:
            order = sorted(label_names, key=float)
        except ValueError:
            order = sorted(label_names)
        names = [label_names[label] for label in order]
        counts = Counter(labels)
        df = pl.DataFrame({"name": names, "count": [counts[label] for label in order]})
        bars = (
            alt.Chart(df)
            .mark_bar(color="steelblue")
            .encode(
                x=alt.X(
                    "name:N", sort=names, title="Score", axis=alt.Axis(labelAngle=0)
                ),
                y=alt.Y("count:Q", title="Sequences"),
                tooltip=[
                    alt.Tooltip("name:N", title="Label"),
                    alt.Tooltip("count:Q", title="Sequences"),
                ],
            )
        )
        if threshold is not None:
            hits = [
                label
                for label in order
                if (
                    float(label) >= threshold if maximize else float(label) <= threshold
                )
            ]
            edge = hits[0] if maximize else hits[-1]
            rule_data = {"name": [label_names[edge]]}
            rule_x = alt.X("name:N", sort=names, bandPosition=0 if maximize else 1)
    if threshold is None:
        return bars.properties(height=320)
    rule = (
        alt.Chart(pl.DataFrame(rule_data))
        .mark_rule(color="#d62728", strokeDash=[6, 4], strokeWidth=2)
        .encode(x=rule_x)
    )
    return alt.layer(bars, rule).properties(height=320)


def build_mutation_depth_chart(depths: dict[str, list[int]]) -> alt.Chart:
    """Histogram of mutational depth for entire pool and hits."""
    df = pl.DataFrame(
        [
            {"group": group, "depth": depth, "count": count}
            for group, values in depths.items()
            for depth, count in Counter(values).items()
        ]
    ).with_columns(share=pl.col("count") / pl.col("count").sum().over("group"))
    return (
        alt.Chart(df)
        .mark_bar()
        .encode(
            x=alt.X(
                "depth:O",
                title="Mutational depth",
                axis=alt.Axis(labelAngle=0),
            ),
            xOffset=alt.XOffset("group:N", sort=list(depths)),
            y=alt.Y("share:Q", title="Share of group", axis=alt.Axis(format="%")),
            color=alt.Color("group:N", sort=list(depths), title=None),
            tooltip=[
                alt.Tooltip("group:N", title="Group"),
                alt.Tooltip("depth:O", title="Mutational depth"),
                alt.Tooltip("count:Q", title="Variants"),
                alt.Tooltip("share:Q", title="Share", format=".1%"),
            ],
        )
        .properties(height=320)
    )
