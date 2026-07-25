from __future__ import annotations

from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import polars as pl


DATA_FILE = Path("data/DOGEUSDT-trades-2026-07-22.zip")
OUTPUT_DIR = Path("output")

COLUMNS = [
    "trade_id",
    "price",
    "quantity",
    "quote_quantity",
    "timestamp",
    "is_buyer_maker",
]


def read_binance_trades(zip_path: Path) -> pl.DataFrame:
    if not zip_path.exists():
        raise FileNotFoundError(f"Data file not found: {zip_path}")

    with ZipFile(zip_path) as archive:
        csv_files = [
            name for name in archive.namelist() if name.lower().endswith(".csv")
        ]

        if len(csv_files) != 1:
            raise ValueError(f"Expected exactly one CSV in ZIP, found: {csv_files}")

        raw_csv = archive.read(csv_files[0])

    # 部分文件可能有表头，部分没有。
    # 先检查第一行是否看起来像表头。
    first_line = raw_csv.splitlines()[0].decode("utf-8", errors="replace").lower()

    has_header = "price" in first_line and (
        "qty" in first_line or "quantity" in first_line
    )

    if has_header:
        frame = pl.read_csv(
            BytesIO(raw_csv),
            infer_schema_length=10_000,
        )

        # 统一不同文件中可能出现的列名写法
        rename_map = {
            "id": "trade_id",
            "qty": "quantity",
            # Binance 文件可能使用不同写法
            "quoteQty": "quote_quantity",
            "quote_qty": "quote_quantity",
            "time": "timestamp",
            "isBuyerMaker": "is_buyer_maker",
        }

        frame = frame.rename(
            {old: new for old, new in rename_map.items() if old in frame.columns}
        )
    else:
        frame = pl.read_csv(
            BytesIO(raw_csv),
            has_header=False,
            new_columns=COLUMNS,
            infer_schema_length=10_000,
        )

    required = set(COLUMNS)
    missing = required - set(frame.columns)

    if missing:
        raise ValueError(
            f"Missing columns: {sorted(missing)}. Actual columns: {frame.columns}"
        )

    frame = frame.select(COLUMNS).with_columns(
        pl.col("trade_id").cast(pl.Int64),
        pl.col("price").cast(pl.Float64),
        pl.col("quantity").cast(pl.Float64),
        pl.col("quote_quantity").cast(pl.Float64),
        pl.col("timestamp").cast(pl.Int64),
        pl.col("is_buyer_maker").cast(pl.Boolean),
    )

    # 通常期货时间戳是毫秒。
    # 此处也兼容可能出现的微秒时间戳。
    max_timestamp = frame.select(pl.col("timestamp").max()).item()

    time_unit = "us" if max_timestamp > 10_000_000_000_000 else "ms"

    return (
        frame.with_columns(
            pl.from_epoch(
                pl.col("timestamp"),
                time_unit=time_unit,
            ).alias("datetime"),
            # buyer 是 maker → 主动方是卖方
            pl.when(pl.col("is_buyer_maker"))
            .then(pl.lit(-1))
            .otherwise(pl.lit(1))
            .cast(pl.Int8)
            .alias("side"),
        )
        .with_columns((pl.col("quantity") * pl.col("side")).alias("signed_quantity"))
        .sort("datetime")
    )


def build_200ms_bars(trades: pl.DataFrame) -> pl.DataFrame:
    return (
        trades.group_by_dynamic(
            index_column="datetime",
            every="200ms",
            period="200ms",
            closed="left",
            label="left",
        )
        .agg(
            pl.col("price").first().alias("open"),
            pl.col("price").max().alias("high"),
            pl.col("price").min().alias("low"),
            pl.col("price").last().alias("close"),
            pl.col("quantity").sum().alias("volume"),
            pl.col("quote_quantity").sum().alias("quote_volume"),
            pl.col("signed_quantity").sum().alias("signed_volume"),
            pl.when(pl.col("side") == 1)
            .then(pl.col("quantity"))
            .otherwise(0.0)
            .sum()
            .alias("taker_buy_volume"),
            pl.when(pl.col("side") == -1)
            .then(pl.col("quantity"))
            .otherwise(0.0)
            .sum()
            .alias("taker_sell_volume"),
            pl.len().alias("trade_count"),
        )
        .sort("datetime")
    )


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)

    trades = read_binance_trades(DATA_FILE)
    bars = build_200ms_bars(trades)

    print("Trades:")
    print(trades.head())

    print("\n200 ms bars:")
    print(bars.head())

    print(f"\nTrade rows: {trades.height:,}")
    print(f"200 ms bars: {bars.height:,}")

    trades.write_parquet(OUTPUT_DIR / "DOGEUSDT-trades.parquet")
    bars.write_parquet(OUTPUT_DIR / "DOGEUSDT-bars-200ms.parquet")


if __name__ == "__main__":
    main()
