#!/usr/bin/env python3
"""Convert a Binance Futures daily trades ZIP/CSV into fixed-interval Parquet bars."""

from __future__ import annotations

import argparse
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Iterable

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


REQUIRED_COLUMNS: Final[tuple[str, ...]] = (
    "id",
    "price",
    "qty",
    "quote_qty",
    "time",
    "is_buyer_maker",
)


@dataclass(frozen=True)
class ConversionConfig:
    input_path: Path
    output_path: Path
    interval_ms: int = 200
    chunk_rows: int = 1_000_000
    fill_empty: bool = True
    compression: str | None = "zstd"


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be greater than zero")
    return parsed


def default_output_path(input_path: Path, interval_ms: int) -> Path:
    name = input_path.stem
    name = re.sub(r"-trades-", f"-klines-{interval_ms}ms-", name, count=1)
    if name == input_path.stem:
        name = f"{name}-klines-{interval_ms}ms"
    return input_path.with_name(f"{name}.parquet")


def validate_input(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Input file does not exist: {path}")
    if path.suffix.lower() not in {".zip", ".csv"}:
        raise ValueError("Input must be a Binance trades .zip or .csv file")
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive:
            csv_members = [
                item
                for item in archive.infolist()
                if not item.is_dir() and item.filename.lower().endswith(".csv")
            ]
        if len(csv_members) != 1:
            raise ValueError(
                f"Expected exactly one CSV inside the ZIP, found {len(csv_members)}"
            )


def read_trade_chunks(config: ConversionConfig) -> Iterable[pd.DataFrame]:
    return pd.read_csv(
        config.input_path,
        compression="zip" if config.input_path.suffix.lower() == ".zip" else None,
        usecols=list(REQUIRED_COLUMNS),
        dtype={
            "id": "uint64",
            "price": "float64",
            "qty": "float64",
            "quote_qty": "float64",
            "time": "int64",
            "is_buyer_maker": "boolean",
        },
        chunksize=config.chunk_rows,
    )


def aggregate_chunk(trades: pd.DataFrame, interval_ms: int) -> pd.DataFrame:
    if trades.empty:
        return pd.DataFrame()
    if not trades["time"].is_monotonic_increasing:
        raise ValueError(
            "Trades are not sorted by time; refusing to produce incorrect open/close values"
        )
    if trades[list(REQUIRED_COLUMNS)].isna().any().any():
        raise ValueError("Input contains missing values in required columns")

    frame = trades.copy()
    frame["open_time_ms"] = frame["time"] - (frame["time"] % interval_ms)

    # Binance: is_buyer_maker=True means the taker/aggressor was the seller.
    taker_buy = ~frame["is_buyer_maker"]
    frame["taker_buy_base_volume"] = frame["qty"].where(taker_buy, 0.0)
    frame["taker_buy_quote_volume"] = frame["quote_qty"].where(taker_buy, 0.0)
    frame["taker_sell_base_volume"] = frame["qty"].where(~taker_buy, 0.0)
    frame["taker_sell_quote_volume"] = frame["quote_qty"].where(~taker_buy, 0.0)

    return (
        frame.groupby("open_time_ms", sort=True, observed=True)
        .agg(
            open=("price", "first"),
            high=("price", "max"),
            low=("price", "min"),
            close=("price", "last"),
            base_volume=("qty", "sum"),
            quote_volume=("quote_qty", "sum"),
            trade_count=("id", "size"),
            taker_buy_base_volume=("taker_buy_base_volume", "sum"),
            taker_buy_quote_volume=("taker_buy_quote_volume", "sum"),
            taker_sell_base_volume=("taker_sell_base_volume", "sum"),
            taker_sell_quote_volume=("taker_sell_quote_volume", "sum"),
        )
        .reset_index()
    )


def merge_partial_bars(partials: list[pd.DataFrame]) -> pd.DataFrame:
    if not partials:
        raise ValueError("No trades were found in the input file")

    combined = pd.concat(partials, ignore_index=True)
    return (
        combined.groupby("open_time_ms", sort=True, observed=True)
        .agg(
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            base_volume=("base_volume", "sum"),
            quote_volume=("quote_volume", "sum"),
            trade_count=("trade_count", "sum"),
            taker_buy_base_volume=("taker_buy_base_volume", "sum"),
            taker_buy_quote_volume=("taker_buy_quote_volume", "sum"),
            taker_sell_base_volume=("taker_sell_base_volume", "sum"),
            taker_sell_quote_volume=("taker_sell_quote_volume", "sum"),
        )
        .reset_index()
    )


def fill_empty_bars(bars: pd.DataFrame, interval_ms: int) -> pd.DataFrame:
    full_index = pd.RangeIndex(
        start=int(bars["open_time_ms"].iloc[0]),
        stop=int(bars["open_time_ms"].iloc[-1]) + interval_ms,
        step=interval_ms,
        name="open_time_ms",
    )
    dense = bars.set_index("open_time_ms").reindex(full_index)
    previous_close = dense["close"].ffill()

    dense["open"] = dense["open"].fillna(previous_close)
    dense["high"] = dense["high"].fillna(previous_close)
    dense["low"] = dense["low"].fillna(previous_close)
    dense["close"] = dense["close"].fillna(previous_close)

    volume_columns = [
        "base_volume",
        "quote_volume",
        "taker_buy_base_volume",
        "taker_buy_quote_volume",
        "taker_sell_base_volume",
        "taker_sell_quote_volume",
    ]
    dense[volume_columns] = dense[volume_columns].fillna(0.0)
    dense["trade_count"] = dense["trade_count"].fillna(0)
    return dense.reset_index()


def finalize_schema(bars: pd.DataFrame) -> pd.DataFrame:
    result = bars.copy()
    result.insert(
        1,
        "open_time",
        pd.to_datetime(result["open_time_ms"], unit="ms", utc=True),
    )
    result["trade_count"] = result["trade_count"].astype("uint32")
    result["has_trades"] = result["trade_count"].gt(0)
    return result


def write_parquet(bars: pd.DataFrame, config: ConversionConfig) -> None:
    config.output_path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(bars, preserve_index=False)
    metadata = dict(table.schema.metadata or {})
    metadata.update(
        {
            b"source": b"Binance Futures daily trades",
            b"bar_interval_ms": str(config.interval_ms).encode(),
            b"timezone": b"UTC",
            b"empty_bars": b"previous-close OHLC, zero volume"
            if config.fill_empty
            else b"omitted",
        }
    )
    table = table.replace_schema_metadata(metadata)
    pq.write_table(
        table,
        config.output_path,
        compression=config.compression,
        use_dictionary=True,
        write_statistics=True,
    )


def convert(config: ConversionConfig) -> pd.DataFrame:
    validate_input(config.input_path)
    partials: list[pd.DataFrame] = []
    previous_last_time: int | None = None

    for chunk_number, trades in enumerate(read_trade_chunks(config), start=1):
        if trades.empty:
            continue
        first_time = int(trades["time"].iloc[0])
        if previous_last_time is not None and first_time < previous_last_time:
            raise ValueError("Trade timestamps move backwards between CSV chunks")
        previous_last_time = int(trades["time"].iloc[-1])
        partials.append(aggregate_chunk(trades, config.interval_ms))
        print(f"\rProcessed chunk {chunk_number:,}", end="", flush=True)

    print()
    bars = merge_partial_bars(partials)
    if config.fill_empty:
        bars = fill_empty_bars(bars, config.interval_ms)
    bars = finalize_schema(bars)
    write_parquet(bars, config)
    return bars


def parse_args() -> ConversionConfig:
    parser = argparse.ArgumentParser(
        description="Aggregate Binance Futures daily trades into fixed-time OHLCV Parquet bars."
    )
    parser.add_argument("input", type=Path, help="Binance trades ZIP or CSV")
    parser.add_argument("-o", "--output", type=Path, help="Output Parquet path")
    parser.add_argument(
        "--interval-ms",
        type=positive_int,
        default=200,
        help="Bar interval in milliseconds (default: 200)",
    )
    parser.add_argument(
        "--chunk-rows",
        type=positive_int,
        default=1_000_000,
        help="CSV rows processed per chunk (default: 1000000)",
    )
    parser.add_argument(
        "--sparse",
        action="store_true",
        help="Omit intervals with no trades instead of creating zero-volume bars",
    )
    parser.add_argument(
        "--compression",
        choices=("zstd", "snappy", "gzip", "none"),
        default="zstd",
        help="Parquet compression codec (default: zstd)",
    )
    args = parser.parse_args()
    output = args.output or default_output_path(args.input, args.interval_ms)
    return ConversionConfig(
        input_path=args.input,
        output_path=output,
        interval_ms=args.interval_ms,
        chunk_rows=args.chunk_rows,
        fill_empty=not args.sparse,
        compression=None if args.compression == "none" else args.compression,
    )


def main() -> None:
    config = parse_args()
    bars = convert(config)
    active_bars = int(bars["has_trades"].sum())
    print(f"Wrote: {config.output_path.resolve()}")
    print(
        f"Bars: {len(bars):,} total, {active_bars:,} with trades, "
        f"{len(bars) - active_bars:,} empty"
    )
    print(
        f"UTC range: {bars['open_time'].iloc[0].isoformat()} -> "
        f"{bars['open_time'].iloc[-1].isoformat()}"
    )


if __name__ == "__main__":
    main()
