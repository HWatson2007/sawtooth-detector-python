#!/usr/bin/env python3
"""Create a lightweight interactive HTML viewer for 200 ms Parquet bars."""

from __future__ import annotations

import argparse
import webbrowser
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pyarrow.parquet as pq
from plotly.subplots import make_subplots


@dataclass(frozen=True)
class RenderConfig:
    input_path: Path
    output_path: Path
    start: str | None = None
    load_seconds: float = 600.0
    initial_view_seconds: float = 20.0
    max_candles: int = 10_000
    title: str | None = None
    auto_open: bool = False


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be greater than zero")
    return parsed


def positive_float(value: str) -> float:
    parsed = float(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be greater than zero")
    return parsed


def parquet_interval_ms(path: Path) -> int:
    metadata = pq.read_metadata(path).metadata or {}
    raw_value = metadata.get(b"bar_interval_ms")
    if raw_value is not None:
        return int(raw_value)

    times = pq.read_table(path, columns=["open_time_ms"]).column(0)
    if len(times) < 2:
        raise ValueError("Cannot infer interval from fewer than two bars")
    values = times.slice(0, min(len(times), 100)).to_numpy()
    return int(np.median(np.diff(values)))


def available_time_range(path: Path) -> tuple[int, int]:
    parquet = pq.ParquetFile(path)
    column_index = parquet.schema_arrow.get_field_index("open_time_ms")
    if column_index < 0:
        raise ValueError("Parquet is missing required column: open_time_ms")

    minimums: list[int] = []
    maximums: list[int] = []
    for row_group_index in range(parquet.num_row_groups):
        statistics = (
            parquet.metadata.row_group(row_group_index).column(column_index).statistics
        )
        if statistics is None or not statistics.has_min_max:
            column = parquet.read_row_group(
                row_group_index, columns=["open_time_ms"]
            ).column(0)
            minimums.append(int(column[0].as_py()))
            maximums.append(int(column[-1].as_py()))
        else:
            minimums.append(int(statistics.min))
            maximums.append(int(statistics.max))
    return min(minimums), max(maximums)


def parse_start_ms(value: str | None, first_ms: int) -> int:
    if value is None:
        return first_ms
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize("UTC")
    else:
        timestamp = timestamp.tz_convert("UTC")
    return int(timestamp.timestamp() * 1_000)


def load_window(config: RenderConfig) -> tuple[pd.DataFrame, int]:
    if not config.input_path.is_file():
        raise FileNotFoundError(f"Input file does not exist: {config.input_path}")

    interval_ms = parquet_interval_ms(config.input_path)
    first_ms, last_ms = available_time_range(config.input_path)
    start_ms = parse_start_ms(config.start, first_ms)
    end_ms = start_ms + round(config.load_seconds * 1_000)

    if start_ms > last_ms or end_ms <= first_ms:
        first = pd.to_datetime(first_ms, unit="ms", utc=True).isoformat()
        last = pd.to_datetime(last_ms, unit="ms", utc=True).isoformat()
        raise ValueError(f"Requested window is outside UTC range {first} -> {last}")

    requested_candles = (end_ms - start_ms + interval_ms - 1) // interval_ms
    if requested_candles > config.max_candles:
        max_seconds = config.max_candles * interval_ms / 1_000
        raise ValueError(
            f"Window requests about {requested_candles:,} candles; "
            f"limit is {config.max_candles:,}. Use --load-seconds <= "
            f"{max_seconds:g}, or explicitly raise --max-candles."
        )

    columns = [
        "open_time_ms",
        "open",
        "high",
        "low",
        "close",
        "base_volume",
        "quote_volume",
        "trade_count",
        "taker_buy_base_volume",
        "taker_sell_base_volume",
        "has_trades",
    ]
    table = pq.read_table(
        config.input_path,
        columns=columns,
        filters=[
            ("open_time_ms", ">=", start_ms),
            ("open_time_ms", "<", end_ms),
        ],
    )
    bars = table.to_pandas()
    if bars.empty:
        raise ValueError("No bars exist in the requested time window")

    bars["open_time"] = pd.to_datetime(bars["open_time_ms"], unit="ms", utc=True)
    return bars, interval_ms


def build_figure(
    bars: pd.DataFrame, interval_ms: int, config: RenderConfig
) -> go.Figure:
    active = bars.loc[bars["has_trades"]].copy()
    if active.empty:
        raise ValueError("The requested window contains no trades")

    rising = active["close"].ge(active["open"])
    volume_colors = np.where(rising, "#26a69a", "#ef5350")

    figure = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.035,
        row_heights=[0.76, 0.24],
    )
    figure.add_trace(
        go.Candlestick(
            x=active["open_time"],
            open=active["open"],
            high=active["high"],
            low=active["low"],
            close=active["close"],
            increasing_line_color="#089981",
            increasing_fillcolor="#089981",
            decreasing_line_color="#f23645",
            decreasing_fillcolor="#f23645",
            name="OHLC",
            customdata=active[
                [
                    "trade_count",
                    "base_volume",
                    "quote_volume",
                    "taker_buy_base_volume",
                    "taker_sell_base_volume",
                ]
            ].to_numpy(),
            hovertemplate=(
                "%{x|%H:%M:%S.%L UTC}<br>"
                "Open: %{open}<br>"
                "High: %{high}<br>"
                "Low: %{low}<br>"
                "Close: %{close}<br>"
                "Trades: %{customdata[0]:,.0f}<br>"
                "Base volume: %{customdata[1]:,.4f}<br>"
                "Quote volume: %{customdata[2]:,.4f}<br>"
                "Taker buy: %{customdata[3]:,.4f}<br>"
                "Taker sell: %{customdata[4]:,.4f}"
                "<extra></extra>"
            ),
            xhoverformat="%H:%M:%S.%L UTC",
        ),
        row=1,
        col=1,
    )
    figure.add_trace(
        go.Bar(
            x=active["open_time"],
            y=active["base_volume"],
            marker_color=volume_colors,
            marker_line_width=0,
            name="Base volume",
            hovertemplate=(
                "%{x|%H:%M:%S.%L UTC}<br>Base volume: %{y:,.4f}<extra></extra>"
            ),
        ),
        row=2,
        col=1,
    )

    initial_start = bars["open_time"].iloc[0]
    initial_end = min(
        initial_start + pd.Timedelta(seconds=config.initial_view_seconds),
        bars["open_time"].iloc[-1] + pd.Timedelta(milliseconds=interval_ms),
    )
    default_title = f"{config.input_path.stem} · {interval_ms} ms candles · UTC"

    figure.update_layout(
        title={"text": config.title or default_title, "x": 0.01, "xanchor": "left"},
        template="plotly_white",
        height=820,
        margin={"l": 70, "r": 35, "t": 65, "b": 50},
        showlegend=False,
        hovermode="x",
        dragmode="pan",
        bargap=0.08,
        uirevision="keep-view",
    )
    figure.update_xaxes(
        range=[initial_start, initial_end],
        rangeslider_visible=False,
        showspikes=True,
        spikemode="across",
        spikesnap="cursor",
        spikethickness=1,
        spikecolor="#777",
        tickformat="%H:%M:%S.%L",
        row=2,
        col=1,
    )
    figure.update_yaxes(
        title_text="Price",
        fixedrange=False,
        showspikes=True,
        spikethickness=1,
        spikecolor="#777",
        row=1,
        col=1,
    )
    figure.update_yaxes(title_text="Base volume", fixedrange=False, row=2, col=1)
    figure.add_annotation(
        text=(
            "Mouse wheel: zoom · Drag: pan · Double-click: reset · "
            f"Loaded {len(bars):,} bars / {config.load_seconds:g}s"
        ),
        xref="paper",
        yref="paper",
        x=1,
        y=1.035,
        showarrow=False,
        xanchor="right",
        font={"size": 11, "color": "#666"},
    )
    return figure


def render(config: RenderConfig) -> pd.DataFrame:
    if config.initial_view_seconds > config.load_seconds:
        raise ValueError("--initial-view-seconds cannot exceed --load-seconds")

    bars, interval_ms = load_window(config)
    figure = build_figure(bars, interval_ms, config)
    config.output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.write_html(
        config.output_path,
        include_plotlyjs=True,
        full_html=True,
        config={
            "scrollZoom": True,
            "responsive": True,
            "displaylogo": False,
            "modeBarButtonsToRemove": ["lasso2d", "select2d"],
        },
    )
    if config.auto_open:
        webbrowser.open(config.output_path.resolve().as_uri())
    return bars


def parse_args() -> RenderConfig:
    parser = argparse.ArgumentParser(
        description=(
            "Create an interactive, zoomable HTML candlestick viewer from "
            "200 ms Parquet bars."
        )
    )
    parser.add_argument("input", type=Path, help="Parquet produced by the converter")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Output HTML (default: <parquet-name>-chart.html)",
    )
    parser.add_argument(
        "--start",
        help=(
            "Loaded-window start in UTC, e.g. '2026-07-22 12:30:00'. "
            "An explicit timezone offset is also accepted."
        ),
    )
    parser.add_argument(
        "--load-seconds",
        type=positive_float,
        default=600.0,
        help="Amount of data loaded into the HTML (default: 600)",
    )
    parser.add_argument(
        "--initial-view-seconds",
        type=positive_float,
        default=20.0,
        help="Initially visible interval (default: 20, i.e. 100 candles)",
    )
    parser.add_argument(
        "--max-candles",
        type=positive_int,
        default=10_000,
        help="Safety limit for bars loaded into one HTML file (default: 10000)",
    )
    parser.add_argument("--title", help="Optional custom chart title")
    parser.add_argument(
        "--open",
        action="store_true",
        help="Open the generated HTML in the default browser",
    )
    args = parser.parse_args()
    output = args.output or args.input.with_name(f"{args.input.stem}-chart.html")
    return RenderConfig(
        input_path=args.input,
        output_path=output,
        start=args.start,
        load_seconds=args.load_seconds,
        initial_view_seconds=args.initial_view_seconds,
        max_candles=args.max_candles,
        title=args.title,
        auto_open=args.open,
    )


def main() -> None:
    config = parse_args()
    bars = render(config)
    print(f"Wrote: {config.output_path.resolve()}")
    print(
        f"Loaded {len(bars):,} bars from {bars['open_time'].iloc[0].isoformat()} "
        f"to {bars['open_time'].iloc[-1].isoformat()}"
    )
    print(
        f"Initial view: {config.initial_view_seconds:g} seconds "
        f"(about {round(config.initial_view_seconds * 1_000 / parquet_interval_ms(config.input_path)):,} candles)"
    )


if __name__ == "__main__":
    main()
