#!/usr/bin/env python3
"""Render a lightweight candlestick PNG from the generated Parquet bars."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq


@dataclass(frozen=True)
class RenderConfig:
    input_path: Path
    output_path: Path
    start: str | None = None
    duration_seconds: float = 300.0
    max_candles: int = 5_000
    dpi: int = 140
    title: str | None = None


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
        raise ValueError("Cannot infer interval from a Parquet file with fewer than 2 bars")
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
        statistics = parquet.metadata.row_group(row_group_index).column(
            column_index
        ).statistics
        if statistics is None or not statistics.has_min_max:
            table = parquet.read_row_group(
                row_group_index, columns=["open_time_ms"]
            ).column(0)
            minimums.append(int(table[0].as_py()))
            maximums.append(int(table[-1].as_py()))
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
    end_ms = start_ms + round(config.duration_seconds * 1_000)

    if start_ms > last_ms or end_ms <= first_ms:
        first = pd.to_datetime(first_ms, unit="ms", utc=True).isoformat()
        last = pd.to_datetime(last_ms, unit="ms", utc=True).isoformat()
        raise ValueError(f"Requested window is outside available UTC range {first} -> {last}")

    requested_candles = (end_ms - start_ms + interval_ms - 1) // interval_ms
    if requested_candles > config.max_candles:
        max_seconds = config.max_candles * interval_ms / 1_000
        raise ValueError(
            f"Window requests about {requested_candles:,} candles; "
            f"limit is {config.max_candles:,}. Use <= {max_seconds:g} seconds "
            "or explicitly raise --max-candles."
        )

    columns = [
        "open_time_ms",
        "open",
        "high",
        "low",
        "close",
        "base_volume",
        "trade_count",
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


def render(config: RenderConfig) -> pd.DataFrame:
    bars, interval_ms = load_window(config)
    active_bars = bars.loc[bars["has_trades"]].copy()
    if active_bars.empty:
        raise ValueError("The requested window contains no trades")

    x = mdates.date2num(active_bars["open_time"].dt.to_pydatetime())
    interval_days = interval_ms / 86_400_000
    body_width = interval_days * 0.72

    rising = active_bars["close"].to_numpy() >= active_bars["open"].to_numpy()
    colors = np.where(rising, "#26a69a", "#ef5350")
    body_bottom = np.minimum(active_bars["open"], active_bars["close"])
    body_height = np.abs(active_bars["close"] - active_bars["open"])

    nonzero_heights = body_height[body_height > 0]
    minimum_body = (
        float(nonzero_heights.min()) * 0.35
        if not nonzero_heights.empty
        else max(float(active_bars["close"].median()) * 1e-6, 1e-12)
    )
    visible_height = np.maximum(body_height, minimum_body)
    visible_bottom = np.where(
        body_height > 0,
        body_bottom,
        active_bars["close"].to_numpy() - minimum_body / 2,
    )

    figure, (price_axis, volume_axis) = plt.subplots(
        2,
        1,
        figsize=(15, 8),
        dpi=config.dpi,
        sharex=True,
        gridspec_kw={"height_ratios": [4, 1], "hspace": 0.06},
    )

    price_axis.vlines(
        x,
        active_bars["low"],
        active_bars["high"],
        color=colors,
        linewidth=0.7,
        alpha=0.95,
    )
    price_axis.bar(
        x,
        visible_height,
        bottom=visible_bottom,
        width=body_width,
        color=colors,
        edgecolor=colors,
        linewidth=0.25,
        align="center",
    )
    volume_axis.bar(
        x,
        active_bars["base_volume"],
        width=body_width,
        color=colors,
        alpha=0.8,
        linewidth=0,
        align="center",
    )

    for axis in (price_axis, volume_axis):
        axis.grid(True, color="#d9d9d9", linewidth=0.5, alpha=0.55)
        axis.set_facecolor("#fafafa")
        axis.margins(x=0.005)

    default_title = (
        f"{config.input_path.stem} | {interval_ms} ms | "
        f"{bars['open_time'].iloc[0].strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]} UTC"
    )
    price_axis.set_title(config.title or default_title, loc="left", fontsize=11)
    price_axis.set_ylabel("Price")
    volume_axis.set_ylabel("Base volume")
    volume_axis.set_xlabel("Time (UTC)")

    locator = mdates.AutoDateLocator(minticks=5, maxticks=12)
    volume_axis.xaxis.set_major_locator(locator)
    volume_axis.xaxis.set_major_formatter(
        mdates.ConciseDateFormatter(locator, show_offset=False)
    )

    config.output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(config.output_path, bbox_inches="tight")
    plt.close(figure)
    return bars


def parse_args() -> RenderConfig:
    parser = argparse.ArgumentParser(
        description="Render a bounded window of Parquet OHLCV bars as a candlestick PNG."
    )
    parser.add_argument("input", type=Path, help="Parquet produced by the converter")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Output PNG (default: <parquet-name>-chart.png)",
    )
    parser.add_argument(
        "--start",
        help=(
            "Window start in UTC, e.g. '2026-07-22 12:30:00'. "
            "An explicit timezone offset is also accepted."
        ),
    )
    parser.add_argument(
        "--duration-seconds",
        type=positive_float,
        default=300.0,
        help="Window length in seconds (default: 300)",
    )
    parser.add_argument(
        "--max-candles",
        type=positive_int,
        default=5_000,
        help="Safety limit for rendered candles (default: 5000)",
    )
    parser.add_argument(
        "--dpi",
        type=positive_int,
        default=140,
        help="PNG resolution in dots per inch (default: 140)",
    )
    parser.add_argument("--title", help="Optional custom chart title")
    args = parser.parse_args()
    output = args.output or args.input.with_name(f"{args.input.stem}-chart.png")
    return RenderConfig(
        input_path=args.input,
        output_path=output,
        start=args.start,
        duration_seconds=args.duration_seconds,
        max_candles=args.max_candles,
        dpi=args.dpi,
        title=args.title,
    )


def main() -> None:
    config = parse_args()
    bars = render(config)
    print(f"Wrote: {config.output_path.resolve()}")
    print(
        f"Rendered {len(bars):,} candles from "
        f"{bars['open_time'].iloc[0].isoformat()} to "
        f"{bars['open_time'].iloc[-1].isoformat()}"
    )


if __name__ == "__main__":
    main()
