from __future__ import annotations

import argparse
from pathlib import Path

import databento as db
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


RAW_DIR = Path("data/raw")
OUTPUT_DIR = Path("data/model")

DATES = [
    "2026-08-03",
    "2026-08-04",
    "2026-08-05",
    "2026-08-06",
    "2026-08-07",
]

ES_TICK_SIZE = 0.25
NUMBER_OF_LEVELS = 10

# Keep this for compatibility with the existing Ridge and GBM scripts.
TARGET_HORIZON = 250

TARGET_HORIZONS = [
    250,
    500,
    1_000,
    2_500,
]

MAX_TARGET_HORIZON = max(TARGET_HORIZONS)

TIME_TARGET_SECONDS = [
    1,
    2,
    5,
    10,
]

NANOSECONDS_PER_SECOND = 1_000_000_000
MAX_TIME_TARGET_NS = (
    max(TIME_TARGET_SECONDS) * NANOSECONDS_PER_SECOND
)

LOOKBACK = 100

DEFAULT_CHUNK_SIZE = 100_000
DEFAULT_SAMPLE_EVERY = 50

FEATURE_COLUMNS = [
    "book_imbalance_l1",
    "book_imbalance_l10",
    "weighted_book_imbalance",
    "log_l1_depth",
    "log_l10_depth",
    "ofi_20",
    "ofi_100",
    "trade_imbalance_100",
    "return_10_ticks",
    "return_50_ticks",
    "volatility_100",
    "spread_ticks",
    "event_rate_100",
]

LEGACY_TARGET_COLUMNS = [
    "target_long_passive_gross_ticks",
    "target_short_passive_gross_ticks",
    "target_mid_change_ticks",
]

MULTI_HORIZON_TARGET_COLUMNS = [
    column
    for horizon in TARGET_HORIZONS
    for column in [
        f"target_long_passive_gross_ticks_{horizon}",
        f"target_short_passive_gross_ticks_{horizon}",
        f"target_mid_change_ticks_{horizon}",
    ]
]

TIME_HORIZON_TARGET_COLUMNS = [
    column
    for seconds in TIME_TARGET_SECONDS
    for column in [
        f"target_long_passive_gross_ticks_{seconds}s",
        f"target_short_passive_gross_ticks_{seconds}s",
        f"target_mid_change_ticks_{seconds}s",
    ]
]

TARGET_COLUMNS = (
    LEGACY_TARGET_COLUMNS
    + MULTI_HORIZON_TARGET_COLUMNS
    + TIME_HORIZON_TARGET_COLUMNS
)


def required_columns() -> list[str]:
    columns = [
        "ts_event",
        "instrument_id",
        "action",
        "side",
        "size",
    ]

    for level in range(NUMBER_OF_LEVELS):
        columns.extend(
            [
                f"bid_px_{level:02d}",
                f"ask_px_{level:02d}",
                f"bid_sz_{level:02d}",
                f"ask_sz_{level:02d}",
            ]
        )

    return columns


def prepare_rows(raw: pd.DataFrame) -> pd.DataFrame:
    required = required_columns()

    missing = [
        column for column in required
        if column not in raw.columns
    ]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    result = raw[required].copy()

    price_columns = [
        column
        for column in required
        if "_px_" in column
    ]

    size_columns = [
        column
        for column in required
        if "_sz_" in column
    ]

    for column in price_columns:
        result[column] = result[column].astype("float64")

    # Convert unsigned quantities before subtraction.
    for column in size_columns + ["size"]:
        result[column] = result[column].astype("float64")

    result["ts_event"] = result["ts_event"].astype("int64")

    valid = (
        result["bid_px_00"].notna()
        & result["ask_px_00"].notna()
        & (result["bid_px_00"] < result["ask_px_00"])
        & (result["bid_sz_00"] > 0)
        & (result["ask_sz_00"] > 0)
    )

    return result.loc[valid].reset_index(drop=True)


def normalized_ofi(
    ofi: pd.Series,
    total_l1_depth: pd.Series,
    window: int,
) -> pd.Series:
    numerator = ofi.rolling(
        window,
        min_periods=window,
    ).sum()

    denominator = total_l1_depth.rolling(
        window,
        min_periods=window,
    ).mean()

    return numerator / denominator.replace(0, np.nan)


def calculate_features(rows: pd.DataFrame) -> pd.DataFrame:
    bid_price = rows["bid_px_00"]
    ask_price = rows["ask_px_00"]
    bid_size = rows["bid_sz_00"]
    ask_size = rows["ask_sz_00"]

    midprice = (bid_price + ask_price) / 2
    spread_ticks = (
        ask_price - bid_price
    ) / ES_TICK_SIZE

    total_l1_depth = bid_size + ask_size

    book_imbalance_l1 = (
        bid_size - ask_size
    ) / total_l1_depth

    bid_size_columns = [
        f"bid_sz_{level:02d}"
        for level in range(NUMBER_OF_LEVELS)
    ]

    ask_size_columns = [
        f"ask_sz_{level:02d}"
        for level in range(NUMBER_OF_LEVELS)
    ]

    bid_depth = rows[bid_size_columns].to_numpy(
        dtype="float64"
    )

    ask_depth = rows[ask_size_columns].to_numpy(
        dtype="float64"
    )

    total_bid_depth = bid_depth.sum(axis=1)
    total_ask_depth = ask_depth.sum(axis=1)
    total_l10_depth = total_bid_depth + total_ask_depth

    book_imbalance_l10 = np.divide(
        total_bid_depth - total_ask_depth,
        total_l10_depth,
        out=np.zeros_like(total_l10_depth),
        where=total_l10_depth > 0,
    )

    # Give more weight to levels near the top of the book.
    weights = 1.0 / (
        np.arange(NUMBER_OF_LEVELS, dtype="float64") + 1.0
    )

    weighted_bid_depth = bid_depth @ weights
    weighted_ask_depth = ask_depth @ weights
    weighted_total_depth = (
        weighted_bid_depth + weighted_ask_depth
    )

    weighted_book_imbalance = np.divide(
        weighted_bid_depth - weighted_ask_depth,
        weighted_total_depth,
        out=np.zeros_like(weighted_total_depth),
        where=weighted_total_depth > 0,
    )

    previous_bid_price = bid_price.shift(1)
    previous_ask_price = ask_price.shift(1)
    previous_bid_size = bid_size.shift(1)
    previous_ask_size = ask_size.shift(1)

    # Best-level order-flow imbalance.
    bid_contribution = (
        np.where(
            bid_price >= previous_bid_price,
            bid_size,
            0.0,
        )
        - np.where(
            bid_price <= previous_bid_price,
            previous_bid_size,
            0.0,
        )
    )

    ask_contribution = (
        -np.where(
            ask_price <= previous_ask_price,
            ask_size,
            0.0,
        )
        + np.where(
            ask_price >= previous_ask_price,
            previous_ask_size,
            0.0,
        )
    )

    ofi = pd.Series(
        bid_contribution + ask_contribution,
        index=rows.index,
    )

    ofi_20 = normalized_ofi(
        ofi,
        total_l1_depth,
        window=20,
    )

    ofi_100 = normalized_ofi(
        ofi,
        total_l1_depth,
        window=100,
    )

    is_trade = rows["action"] == "T"

    signed_trade_size = np.select(
        [
            is_trade & (rows["side"] == "B"),
            is_trade & (rows["side"] == "A"),
        ],
        [
            rows["size"],
            -rows["size"],
        ],
        default=0.0,
    )

    absolute_trade_size = np.where(
        is_trade,
        rows["size"],
        0.0,
    )

    signed_trade_size = pd.Series(
        signed_trade_size,
        index=rows.index,
    )

    absolute_trade_size = pd.Series(
        absolute_trade_size,
        index=rows.index,
    )

    rolling_signed_volume = signed_trade_size.rolling(
        100,
        min_periods=100,
    ).sum()

    rolling_total_volume = absolute_trade_size.rolling(
        100,
        min_periods=100,
    ).sum()

    trade_imbalance_100 = (
        rolling_signed_volume
        / rolling_total_volume.replace(0, np.nan)
    ).fillna(0.0)

    mid_change_ticks = midprice.diff() / ES_TICK_SIZE

    return_10_ticks = (
        midprice - midprice.shift(10)
    ) / ES_TICK_SIZE

    return_50_ticks = (
        midprice - midprice.shift(50)
    ) / ES_TICK_SIZE

    volatility_100 = mid_change_ticks.rolling(
        100,
        min_periods=100,
    ).std()

    timestamps = rows["ts_event"].astype("int64")

    elapsed_seconds_100 = (
        timestamps - timestamps.shift(100)
    ) / 1_000_000_000

    event_rate_100 = (
        100 / elapsed_seconds_100.replace(0, np.nan)
    )

    result = pd.DataFrame(
        {
            "event_number": rows["event_number"],
            "ts_event": timestamps,
            "instrument_id": rows["instrument_id"],
            "book_imbalance_l1": book_imbalance_l1,
            "book_imbalance_l10": book_imbalance_l10,
            "weighted_book_imbalance": (
                weighted_book_imbalance
            ),
            "log_l1_depth": np.log1p(total_l1_depth),
            "log_l10_depth": np.log1p(total_l10_depth),
            "ofi_20": ofi_20,
            "ofi_100": ofi_100,
            "trade_imbalance_100": trade_imbalance_100,
            "return_10_ticks": return_10_ticks,
            "return_50_ticks": return_50_ticks,
            "volatility_100": volatility_100,
            "spread_ticks": spread_ticks,
            "event_rate_100": event_rate_100,
        }
    )

    for horizon in TARGET_HORIZONS:
        future_bid_horizon = bid_price.shift(-horizon)
        future_ask_horizon = ask_price.shift(-horizon)
        future_mid_horizon = midprice.shift(-horizon)

        long_target = (
            future_bid_horizon - bid_price
        ) / ES_TICK_SIZE

        short_target = (
            ask_price - future_ask_horizon
        ) / ES_TICK_SIZE

        mid_target = (
            future_mid_horizon - midprice
        ) / ES_TICK_SIZE

        if horizon == TARGET_HORIZON:
            result[
                "target_long_passive_gross_ticks"
            ] = long_target

            result[
                "target_short_passive_gross_ticks"
            ] = short_target

            result[
                "target_mid_change_ticks"
            ] = mid_target

        result[
            f"target_long_passive_gross_ticks_{horizon}"
        ] = long_target

        result[
            f"target_short_passive_gross_ticks_{horizon}"
        ] = short_target

        result[
            f"target_mid_change_ticks_{horizon}"
        ] = mid_target

    timestamp_values = timestamps.to_numpy(
        dtype="int64"
    )

    bid_values = bid_price.to_numpy(
        dtype="float64"
    )

    ask_values = ask_price.to_numpy(
        dtype="float64"
    )

    mid_values = midprice.to_numpy(
        dtype="float64"
    )

    number_of_rows = len(rows)

    for seconds in TIME_TARGET_SECONDS:
        target_timestamps = (
            timestamp_values
            + seconds * NANOSECONDS_PER_SECOND
        )

        future_indices = np.searchsorted(
            timestamp_values,
            target_timestamps,
            side="left",
        )

        valid_future = future_indices < number_of_rows

        future_bid_time = np.full(
            number_of_rows,
            np.nan,
            dtype="float64",
        )

        future_ask_time = np.full(
            number_of_rows,
            np.nan,
            dtype="float64",
        )

        future_mid_time = np.full(
            number_of_rows,
            np.nan,
            dtype="float64",
        )

        future_bid_time[valid_future] = bid_values[
            future_indices[valid_future]
        ]

        future_ask_time[valid_future] = ask_values[
            future_indices[valid_future]
        ]

        future_mid_time[valid_future] = mid_values[
            future_indices[valid_future]
        ]

        result[
            f"target_long_passive_gross_ticks_{seconds}s"
        ] = (
            future_bid_time - bid_values
        ) / ES_TICK_SIZE

        result[
            f"target_short_passive_gross_ticks_{seconds}s"
        ] = (
            ask_values - future_ask_time
        ) / ES_TICK_SIZE

        result[
            f"target_mid_change_ticks_{seconds}s"
        ] = (
            future_mid_time - mid_values
        ) / ES_TICK_SIZE

    return result.replace(
        [np.inf, -np.inf],
        np.nan,
    )


def write_batch(
    batch: pd.DataFrame,
    writer: pq.ParquetWriter | None,
    output_path: Path,
) -> pq.ParquetWriter:
    table = pa.Table.from_pandas(
        batch,
        preserve_index=False,
    )

    if writer is None:
        writer = pq.ParquetWriter(
            output_path,
            table.schema,
            compression="zstd",
        )

    writer.write_table(table)
    return writer


def process_file(
    input_path: Path,
    output_path: Path,
    date_label: str,
    chunk_size: int,
    sample_every: int,
    overwrite: bool,
) -> None:
    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"{output_path} already exists. "
            "Use --overwrite to replace it."
        )

    if output_path.exists():
        output_path.unlink()

    print(f"\nProcessing {input_path.name}")

    store = db.DBNStore.from_file(input_path)

    chunks = store.to_df(
        count=chunk_size,
        price_type="float",
        pretty_ts=False,
        map_symbols=False,
    )

    buffer = pd.DataFrame()
    writer = None

    next_event_number = 0
    last_ready_event = -1
    rows_written = 0

    instruments_seen: set[int] = set()

    try:
        for chunk_number, raw_chunk in enumerate(
            chunks,
            start=1,
        ):
            new_rows = prepare_rows(raw_chunk)

            if new_rows.empty:
                continue

            instruments_seen.update(
                int(value)
                for value in new_rows[
                    "instrument_id"
                ].unique()
            )

            if len(instruments_seen) > 1:
                raise ValueError(
                    f"{input_path.name} contains multiple "
                    f"instruments: {sorted(instruments_seen)}"
                )

            count = len(new_rows)

            new_rows["event_number"] = np.arange(
                next_event_number,
                next_event_number + count,
                dtype=np.int64,
            )

            next_event_number += count

            if buffer.empty:
                combined = new_rows
            else:
                combined = pd.concat(
                    [buffer, new_rows],
                    ignore_index=True,
                )

            if not combined[
                "ts_event"
            ].is_monotonic_increasing:
                raise ValueError(
                    f"Timestamps are not ordered in "
                    f"{input_path.name}"
                )

            event_stop = (
                len(combined) - MAX_TARGET_HORIZON
            )

            timestamp_values = combined[
                "ts_event"
            ].to_numpy(dtype="int64")

            latest_complete_timestamp = (
                int(timestamp_values[-1])
                - MAX_TIME_TARGET_NS
            )

            time_stop = int(
                np.searchsorted(
                    timestamp_values,
                    latest_complete_timestamp,
                    side="right",
                )
            )

            stop = min(event_stop, time_stop)

            if stop <= LOOKBACK:
                buffer = combined
                continue

            features = calculate_features(combined)

            ready = features.iloc[LOOKBACK:stop].copy()

            ready = ready[
                ready["event_number"] > last_ready_event
            ]

            # Sampling reduces memory and neighboring-label overlap.
            ready = ready[
                ready["event_number"] % sample_every == 0
            ]

            ready = ready.dropna(
                subset=FEATURE_COLUMNS + TARGET_COLUMNS
            )

            if not ready.empty:
                ready.insert(0, "date", date_label)

                writer = write_batch(
                    batch=ready,
                    writer=writer,
                    output_path=output_path,
                )

                rows_written += len(ready)

            last_ready_event = int(
                combined.iloc[stop - 1]["event_number"]
            )

            # Preserve every row whose longest target is not yet
            # available, plus enough history to rebuild features.
            buffer_start = max(0, stop - LOOKBACK)

            buffer = combined.iloc[
                buffer_start:
            ].copy().reset_index(drop=True)

            if chunk_number % 20 == 0:
                print(
                    f"  Chunks: {chunk_number:,} | "
                    f"Valid events: {next_event_number:,} | "
                    f"Rows written: {rows_written:,}"
                )

    finally:
        if writer is not None:
            writer.close()

    if rows_written == 0:
        raise ValueError(
            f"No model rows were written for {date_label}"
        )

    print(
        f"Finished {date_label}: "
        f"{next_event_number:,} valid events, "
        f"{rows_written:,} sampled model rows"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build model-ready ES feature datasets"
    )

    parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
    )

    parser.add_argument(
        "--sample-every",
        type=int,
        default=DEFAULT_SAMPLE_EVERY,
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.chunk_size <= LOOKBACK + MAX_TARGET_HORIZON:
        raise ValueError("Chunk size is too small")

    if args.sample_every <= 0:
        raise ValueError("sample-every must be positive")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for date_label in DATES:
        input_path = (
            RAW_DIR / f"es_{date_label}_mbp10.dbn"
        )

        output_path = (
            OUTPUT_DIR
            / f"es_{date_label}_model_features.parquet"
        )

        if not input_path.exists():
            raise FileNotFoundError(input_path)

        process_file(
            input_path=input_path,
            output_path=output_path,
            date_label=date_label,
            chunk_size=args.chunk_size,
            sample_every=args.sample_every,
            overwrite=args.overwrite,
        )


if __name__ == "__main__":
    main()
