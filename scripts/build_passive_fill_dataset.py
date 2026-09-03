from __future__ import annotations

import argparse
from pathlib import Path

import databento as db
import numpy as np
import pandas as pd


RAW_DIR = Path("data/raw")
OUTPUT_DIR = Path("data/fills")

DATES = [
    "2026-08-03",
    "2026-08-04",
    "2026-08-05",
    "2026-08-06",
    "2026-08-07",
]

ES_TICK_SIZE = 0.25
ES_DOLLARS_PER_TICK = 12.50
ROUND_TRIP_FEES_USD = 6.00
ROUND_TRIP_FEE_TICKS = (
    ROUND_TRIP_FEES_USD / ES_DOLLARS_PER_TICK
)

NANOSECONDS_PER_SECOND = 1_000_000_000
MARKOUT_SECONDS = [1, 5, 10]

DEFAULT_CHUNK_SIZE = 500_000
DEFAULT_SAMPLE_EVERY = 1_000
DEFAULT_TTL_SECONDS = 5.0
DEFAULT_ORDER_SIZE = 1.0

BAD_BOOK_FLAG = 1 << 2
SNAPSHOT_FLAG = 1 << 5

REQUIRED_COLUMNS = [
    "ts_event",
    "instrument_id",
    "action",
    "side",
    "price",
    "size",
    "flags",
    "sequence",
    "bid_px_00",
    "ask_px_00",
    "bid_sz_00",
    "ask_sz_00",
    "bid_ct_00",
    "ask_ct_00",
]


def encode_trade_side(
    action: pd.Series,
    side: pd.Series,
) -> np.ndarray:
    """Encode seller aggressors as -1 and buyer aggressors as +1."""
    action_text = action.astype(str).to_numpy()
    side_text = side.astype(str).to_numpy()

    result = np.zeros(len(action_text), dtype="int8")

    is_trade = action_text == "T"
    result[is_trade & (side_text == "A")] = -1
    result[is_trade & (side_text == "B")] = 1

    return result


def load_day_arrays(
    input_path: Path,
    chunk_size: int,
) -> tuple[dict[str, np.ndarray], int]:
    print(f"\nLoading {input_path.name}")

    store = db.DBNStore.from_file(input_path)
    chunks = store.to_df(
        count=chunk_size,
        price_type="float",
        pretty_ts=False,
        map_symbols=False,
    )

    pieces: dict[str, list[np.ndarray]] = {
        "ts_event": [],
        "sequence": [],
        "is_trade": [],
        "trade_side": [],
        "trade_price": [],
        "trade_size": [],
        "flags": [],
        "bid_price": [],
        "ask_price": [],
        "bid_size": [],
        "ask_size": [],
        "bid_count": [],
        "ask_count": [],
    }

    instruments_seen: set[int] = set()
    raw_rows = 0
    valid_rows = 0

    for chunk_number, raw in enumerate(chunks, start=1):
        raw_rows += len(raw)

        missing = [
            column
            for column in REQUIRED_COLUMNS
            if column not in raw.columns
        ]

        if missing:
            raise ValueError(
                f"Missing required columns in {input_path.name}: {missing}"
            )

        bid_price = pd.to_numeric(
            raw["bid_px_00"], errors="coerce"
        )
        ask_price = pd.to_numeric(
            raw["ask_px_00"], errors="coerce"
        )
        bid_size = pd.to_numeric(
            raw["bid_sz_00"], errors="coerce"
        )
        ask_size = pd.to_numeric(
            raw["ask_sz_00"], errors="coerce"
        )

        valid = (
            bid_price.notna()
            & ask_price.notna()
            & (bid_price < ask_price)
            & (bid_size > 0)
            & (ask_size > 0)
        )

        if not valid.any():
            continue

        selected = raw.loc[valid, REQUIRED_COLUMNS]
        valid_rows += len(selected)

        instruments_seen.update(
            int(value)
            for value in selected["instrument_id"].unique()
        )

        if len(instruments_seen) > 1:
            raise ValueError(
                f"{input_path.name} contains multiple instruments: "
                f"{sorted(instruments_seen)}"
            )

        pieces["ts_event"].append(
            selected["ts_event"].to_numpy(dtype="int64")
        )
        pieces["sequence"].append(
            selected["sequence"].to_numpy(dtype="uint32")
        )
        pieces["is_trade"].append(
            (
                selected["action"].astype(str) == "T"
            ).to_numpy(dtype="bool")
        )
        pieces["trade_side"].append(
            encode_trade_side(selected["action"], selected["side"])
        )
        pieces["trade_price"].append(
            selected["price"].to_numpy(dtype="float64")
        )
        pieces["trade_size"].append(
            selected["size"].to_numpy(dtype="float64")
        )
        pieces["flags"].append(
            selected["flags"].to_numpy(dtype="uint8")
        )
        pieces["bid_price"].append(
            selected["bid_px_00"].to_numpy(dtype="float64")
        )
        pieces["ask_price"].append(
            selected["ask_px_00"].to_numpy(dtype="float64")
        )
        pieces["bid_size"].append(
            selected["bid_sz_00"].to_numpy(dtype="float64")
        )
        pieces["ask_size"].append(
            selected["ask_sz_00"].to_numpy(dtype="float64")
        )
        pieces["bid_count"].append(
            selected["bid_ct_00"].to_numpy(dtype="uint32")
        )
        pieces["ask_count"].append(
            selected["ask_ct_00"].to_numpy(dtype="uint32")
        )

        if chunk_number % 20 == 0:
            print(
                f"  Chunks: {chunk_number:,} | "
                f"Raw rows: {raw_rows:,} | "
                f"Valid rows: {valid_rows:,}"
            )

    if not pieces["ts_event"]:
        raise ValueError(f"No valid rows found in {input_path.name}")

    arrays = {
        name: np.concatenate(values)
        for name, values in pieces.items()
    }

    timestamps = arrays["ts_event"]
    if np.any(timestamps[1:] < timestamps[:-1]):
        raise ValueError(
            f"ts_event is not monotonic in {input_path.name}"
        )

    instrument_id = next(iter(instruments_seen))

    print(
        f"Loaded {valid_rows:,} valid rows "
        f"from {raw_rows:,} raw rows"
    )

    return arrays, instrument_id


def first_true_position(values: np.ndarray) -> int | None:
    positions = np.flatnonzero(values)
    if len(positions) == 0:
        return None
    return int(positions[0])


def simulate_order(
    arrays: dict[str, np.ndarray],
    entry_index: int,
    order_side: str,
    ttl_ns: int,
    order_size: float,
) -> dict:
    timestamps = arrays["ts_event"]
    sequences = arrays["sequence"]

    entry_timestamp = int(timestamps[entry_index])
    expiry_timestamp = entry_timestamp + ttl_ns

    window_start = entry_index + 1
    window_stop = int(
        np.searchsorted(
            timestamps,
            expiry_timestamp,
            side="left",
        )
    )

    if order_side == "bid":
        order_price = float(arrays["bid_price"][entry_index])
        queue_ahead = float(arrays["bid_size"][entry_index])
        queue_order_count = int(arrays["bid_count"][entry_index])
        quote_prices = arrays["bid_price"]
        aggressor_code = -1
    elif order_side == "ask":
        order_price = float(arrays["ask_price"][entry_index])
        queue_ahead = float(arrays["ask_size"][entry_index])
        queue_order_count = int(arrays["ask_count"][entry_index])
        quote_prices = arrays["ask_price"]
        aggressor_code = 1
    else:
        raise ValueError(f"Unknown order side: {order_side}")

    queue_required = queue_ahead + order_size

    quote_window = quote_prices[window_start:window_stop]
    flags_window = arrays["flags"][window_start:window_stop]

    quote_changed_position = first_true_position(
        ~np.isclose(
            quote_window,
            order_price,
            atol=1e-9,
            rtol=0.0,
        )
    )

    bad_book_position = first_true_position(
        (flags_window & BAD_BOOK_FLAG) != 0
    )

    relevant_trades = (
        arrays["trade_side"][window_start:window_stop]
        == aggressor_code
    ) & np.isclose(
        arrays["trade_price"][window_start:window_stop],
        order_price,
        atol=1e-9,
        rtol=0.0,
    )

    traded_sizes = np.where(
        relevant_trades,
        arrays["trade_size"][window_start:window_stop],
        0.0,
    )

    cumulative_traded = np.cumsum(traded_sizes)
    fill_position = first_true_position(
        cumulative_traded >= queue_required
    )

    terminal_positions = [
        position
        for position in [
            quote_changed_position,
            bad_book_position,
        ]
        if position is not None
    ]

    terminal_position = (
        min(terminal_positions)
        if terminal_positions
        else np.inf
    )

    fill_before_terminal = (
        fill_position is not None
        and fill_position < terminal_position
    )

    if fill_before_terminal:
        resolution_position = fill_position
        resolution_index = window_start + resolution_position
        outcome = "filled"
        filled = True
        resolution_timestamp = int(timestamps[resolution_index])
        resolution_sequence = int(sequences[resolution_index])
        traded_volume = float(
            cumulative_traded[resolution_position]
        )
        fill_timestamp: int | None = resolution_timestamp
        fill_sequence: int | None = resolution_sequence
    elif (
        bad_book_position is not None
        and (
            quote_changed_position is None
            or bad_book_position <= quote_changed_position
        )
    ):
        resolution_position = bad_book_position
        resolution_index = window_start + resolution_position
        outcome = "data_quality"
        filled = False
        resolution_timestamp = int(timestamps[resolution_index])
        resolution_sequence = int(sequences[resolution_index])
        traded_volume = (
            float(cumulative_traded[resolution_position - 1])
            if resolution_position > 0
            else 0.0
        )
        fill_timestamp = None
        fill_sequence = None
    elif quote_changed_position is not None:
        resolution_position = quote_changed_position
        resolution_index = window_start + resolution_position
        outcome = "quote_changed"
        filled = False
        resolution_timestamp = int(timestamps[resolution_index])
        resolution_sequence = int(sequences[resolution_index])
        traded_volume = float(
            cumulative_traded[resolution_position]
        )
        fill_timestamp = None
        fill_sequence = None
    else:
        outcome = "expired"
        filled = False
        resolution_timestamp = expiry_timestamp
        resolution_sequence = None
        traded_volume = (
            float(cumulative_traded[-1])
            if len(cumulative_traded) > 0
            else 0.0
        )
        fill_timestamp = None
        fill_sequence = None

    queue_remaining = max(
        0.0,
        queue_required - traded_volume,
    )

    return {
        "order_side": order_side,
        "order_price": order_price,
        "order_size": order_size,
        "queue_ahead_initial": queue_ahead,
        "queue_order_count_initial": queue_order_count,
        "queue_required_for_fill": queue_required,
        "traded_volume_at_price": traded_volume,
        "queue_remaining_estimate": queue_remaining,
        "outcome": outcome,
        "filled": filled,
        "resolution_ts_event": resolution_timestamp,
        "resolution_sequence": resolution_sequence,
        "time_to_resolution_seconds": (
            resolution_timestamp - entry_timestamp
        ) / NANOSECONDS_PER_SECOND,
        "fill_ts_event": fill_timestamp,
        "fill_sequence": fill_sequence,
        "time_to_fill_seconds": (
            (
                fill_timestamp - entry_timestamp
            ) / NANOSECONDS_PER_SECOND
            if fill_timestamp is not None
            else np.nan
        ),
    }


def add_markouts(
    result: dict,
    arrays: dict[str, np.ndarray],
) -> None:
    for seconds in MARKOUT_SECONDS:
        result[f"markout_ticks_{seconds}s"] = np.nan

    if not result["filled"]:
        return

    timestamps = arrays["ts_event"]
    fill_timestamp = int(result["fill_ts_event"])
    order_price = float(result["order_price"])
    order_side = str(result["order_side"])

    for seconds in MARKOUT_SECONDS:
        target_timestamp = (
            fill_timestamp
            + seconds * NANOSECONDS_PER_SECOND
        )

        future_index = int(
            np.searchsorted(
                timestamps,
                target_timestamp,
                side="left",
            )
        )

        if future_index >= len(timestamps):
            continue

        future_mid = (
            arrays["bid_price"][future_index]
            + arrays["ask_price"][future_index]
        ) / 2

        if order_side == "bid":
            markout = (
                future_mid - order_price
            ) / ES_TICK_SIZE
        else:
            markout = (
                order_price - future_mid
            ) / ES_TICK_SIZE

        result[f"markout_ticks_{seconds}s"] = float(markout)


def build_fill_outcomes(
    arrays: dict[str, np.ndarray],
    instrument_id: int,
    date_label: str,
    sample_every: int,
    ttl_seconds: float,
    order_size: float,
) -> pd.DataFrame:
    timestamps = arrays["ts_event"]
    number_of_rows = len(timestamps)

    ttl_ns = int(
        round(ttl_seconds * NANOSECONDS_PER_SECOND)
    )

    required_future_ns = ttl_ns + (
        max(MARKOUT_SECONDS) * NANOSECONDS_PER_SECOND
    )

    latest_entry_timestamp = (
        int(timestamps[-1]) - required_future_ns
    )

    candidate_indices = np.arange(
        sample_every,
        number_of_rows,
        sample_every,
        dtype="int64",
    )

    candidate_indices = candidate_indices[
        timestamps[candidate_indices]
        <= latest_entry_timestamp
    ]

    spread_ticks = (
        arrays["ask_price"][candidate_indices]
        - arrays["bid_price"][candidate_indices]
    ) / ES_TICK_SIZE

    usable = (
        np.isclose(
            spread_ticks,
            1.0,
            atol=1e-9,
            rtol=0.0,
        )
        & (~arrays["is_trade"][candidate_indices])
        & (
            (
                arrays["flags"][candidate_indices]
                & BAD_BOOK_FLAG
            )
            == 0
        )
        & (
            (
                arrays["flags"][candidate_indices]
                & SNAPSHOT_FLAG
            )
            == 0
        )
    )

    candidate_indices = candidate_indices[usable]

    print(
        f"Simulating {len(candidate_indices):,} "
        f"two-sided quote decisions"
    )

    rows = []

    for decision_number, entry_index in enumerate(
        candidate_indices
    ):
        entry_index = int(entry_index)
        entry_timestamp = int(timestamps[entry_index])
        entry_mid = (
            arrays["bid_price"][entry_index]
            + arrays["ask_price"][entry_index]
        ) / 2

        bid_size = float(
            arrays["bid_size"][entry_index]
        )
        ask_size = float(
            arrays["ask_size"][entry_index]
        )

        imbalance = (
            (bid_size - ask_size)
            / (bid_size + ask_size)
        )

        common = {
            "date": date_label,
            "instrument_id": instrument_id,
            "decision_number": decision_number,
            "entry_event_number": entry_index,
            "entry_ts_event": entry_timestamp,
            "entry_sequence": int(
                arrays["sequence"][entry_index]
            ),
            "entry_bid_price": float(
                arrays["bid_price"][entry_index]
            ),
            "entry_ask_price": float(
                arrays["ask_price"][entry_index]
            ),
            "entry_midprice": float(entry_mid),
            "entry_spread_ticks": float(
                (
                    arrays["ask_price"][entry_index]
                    - arrays["bid_price"][entry_index]
                )
                / ES_TICK_SIZE
            ),
            "entry_bid_size": bid_size,
            "entry_ask_size": ask_size,
            "entry_bid_count": int(
                arrays["bid_count"][entry_index]
            ),
            "entry_ask_count": int(
                arrays["ask_count"][entry_index]
            ),
            "entry_book_imbalance_l1": float(imbalance),
            "ttl_seconds": ttl_seconds,
            "round_trip_fee_ticks": ROUND_TRIP_FEE_TICKS,
        }

        for order_side in ["bid", "ask"]:
            result = {
                **common,
                **simulate_order(
                    arrays=arrays,
                    entry_index=entry_index,
                    order_side=order_side,
                    ttl_ns=ttl_ns,
                    order_size=order_size,
                ),
            }

            add_markouts(result, arrays)
            rows.append(result)

        if (
            decision_number > 0
            and decision_number % 5_000 == 0
        ):
            print(
                f"  Decisions simulated: "
                f"{decision_number:,}"
            )

    if not rows:
        raise ValueError(
            f"No quote decisions were generated for {date_label}"
        )

    outcomes = pd.DataFrame(rows)

    for column in [
        "resolution_sequence",
        "fill_ts_event",
        "fill_sequence",
    ]:
        outcomes[column] = pd.array(
            outcomes[column],
            dtype="Int64",
        )

    return outcomes


def print_summary(
    outcomes: pd.DataFrame,
    date_label: str,
) -> None:
    print(f"\nSummary for {date_label}:")

    outcome_counts = pd.crosstab(
        outcomes["order_side"],
        outcomes["outcome"],
        margins=True,
    )
    print(outcome_counts.to_string())

    side_summary = (
        outcomes.groupby("order_side")
        .agg(
            orders=("filled", "size"),
            fill_rate=("filled", "mean"),
            average_time_to_fill_seconds=(
                "time_to_fill_seconds",
                "mean",
            ),
            average_markout_1s=(
                "markout_ticks_1s",
                "mean",
            ),
            average_markout_5s=(
                "markout_ticks_5s",
                "mean",
            ),
            average_markout_10s=(
                "markout_ticks_10s",
                "mean",
            ),
        )
        .reset_index()
    )

    print("\nFill and markout summary:")
    print(
        side_summary.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    fills_by_decision = outcomes.pivot(
        index="decision_number",
        columns="order_side",
        values="filled",
    )

    both_filled = (
        fills_by_decision.get("bid", False)
        & fills_by_decision.get("ask", False)
    )

    completed_cycles = int(both_filled.sum())
    total_decisions = len(fills_by_decision)

    print(
        f"\nBoth sides filled: "
        f"{completed_cycles:,} of "
        f"{total_decisions:,} decisions "
        f"({completed_cycles / total_decisions:.2%})"
    )

    if completed_cycles > 0:
        print(
            "One-tick completed-cycle P&L before "
            f"inventory effects: "
            f"{1.0 - ROUND_TRIP_FEE_TICKS:.4f} "
            "ticks after fees"
        )


def process_date(
    date_label: str,
    chunk_size: int,
    sample_every: int,
    ttl_seconds: float,
    order_size: float,
    overwrite: bool,
) -> None:
    input_path = RAW_DIR / f"es_{date_label}_mbp10.dbn"
    output_path = (
        OUTPUT_DIR
        / f"es_{date_label}_passive_fill_outcomes.parquet"
    )

    if not input_path.exists():
        raise FileNotFoundError(input_path)

    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"{output_path} already exists. "
            "Use --overwrite to replace it."
        )

    arrays, instrument_id = load_day_arrays(
        input_path=input_path,
        chunk_size=chunk_size,
    )

    outcomes = build_fill_outcomes(
        arrays=arrays,
        instrument_id=instrument_id,
        date_label=date_label,
        sample_every=sample_every,
        ttl_seconds=ttl_seconds,
        order_size=order_size,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    outcomes.to_parquet(
        output_path,
        index=False,
        compression="zstd",
    )

    print_summary(outcomes, date_label)
    print(f"\nSaved {output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build conservative passive fill outcomes "
            "from ES MBP-10 data"
        )
    )

    parser.add_argument(
        "--dates",
        nargs="+",
        default=DATES,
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
        "--ttl-seconds",
        type=float,
        default=DEFAULT_TTL_SECONDS,
    )
    parser.add_argument(
        "--order-size",
        type=float,
        default=DEFAULT_ORDER_SIZE,
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.chunk_size <= 0:
        raise ValueError("chunk-size must be positive")
    if args.sample_every <= 0:
        raise ValueError("sample-every must be positive")
    if args.ttl_seconds <= 0:
        raise ValueError("ttl-seconds must be positive")
    if args.order_size <= 0:
        raise ValueError("order-size must be positive")

    for date_label in args.dates:
        process_date(
            date_label=date_label,
            chunk_size=args.chunk_size,
            sample_every=args.sample_every,
            ttl_seconds=args.ttl_seconds,
            order_size=args.order_size,
            overwrite=args.overwrite,
        )


if __name__ == "__main__":
    main()
