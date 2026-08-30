from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path

import databento as db
import numpy as np
import pandas as pd


RAW_DIR = Path("data/raw")
RESULTS_DIR = Path("results")

TRAIN_DATES = ["2026-08-03", "2026-08-04", "2026-08-05"]
VALIDATION_DATE = "2026-08-06"
TEST_DATE = "2026-08-07"

THRESHOLDS = [0.6, 0.7, 0.8, 0.9]
HORIZONS = [10, 25, 50, 100, 250]

MAX_HORIZON = max(HORIZONS)
DEFAULT_CHUNK_SIZE = 100_000

ES_TICK_SIZE = 0.25
ES_DOLLARS_PER_TICK = 12.50
MIN_VALIDATION_TRADES = 100

Config = tuple[float, int]


@dataclass
class Performance:
    trades: int = 0
    long_trades: int = 0
    short_trades: int = 0

    direction_correct: int = 0
    aggressive_wins: int = 0
    passive_wins: int = 0

    aggressive_gross_ticks: float = 0.0
    aggressive_net_ticks: float = 0.0
    passive_gross_ticks: float = 0.0
    passive_net_ticks: float = 0.0

    aggressive_equity_ticks: float = 0.0
    aggressive_peak_ticks: float = 0.0
    aggressive_max_drawdown_ticks: float = 0.0

    passive_equity_ticks: float = 0.0
    passive_peak_ticks: float = 0.0
    passive_max_drawdown_ticks: float = 0.0

    def add_trade(
        self,
        aggressive_gross_ticks: float,
        passive_gross_ticks: float,
        fee_ticks: float,
        direction: str,
        direction_correct: bool,
    ) -> None:
        aggressive_net = aggressive_gross_ticks - fee_ticks
        passive_net = passive_gross_ticks - fee_ticks

        self.trades += 1

        if direction == "long":
            self.long_trades += 1
        else:
            self.short_trades += 1

        if direction_correct:
            self.direction_correct += 1

        if aggressive_net > 0:
            self.aggressive_wins += 1

        if passive_net > 0:
            self.passive_wins += 1

        self.aggressive_gross_ticks += aggressive_gross_ticks
        self.aggressive_net_ticks += aggressive_net
        self.passive_gross_ticks += passive_gross_ticks
        self.passive_net_ticks += passive_net

        self.aggressive_equity_ticks += aggressive_net
        self.aggressive_peak_ticks = max(
            self.aggressive_peak_ticks,
            self.aggressive_equity_ticks,
        )

        self.aggressive_max_drawdown_ticks = max(
            self.aggressive_max_drawdown_ticks,
            (
                self.aggressive_peak_ticks
                - self.aggressive_equity_ticks
            ),
        )

        self.passive_equity_ticks += passive_net
        self.passive_peak_ticks = max(
            self.passive_peak_ticks,
            self.passive_equity_ticks,
        )

        self.passive_max_drawdown_ticks = max(
            self.passive_max_drawdown_ticks,
            self.passive_peak_ticks - self.passive_equity_ticks,
        )

    def as_dict(self) -> dict:
        if self.trades == 0:
            return {
                "trades": 0,
                "long_trades": 0,
                "short_trades": 0,
                "direction_accuracy": np.nan,
                "average_aggressive_gross_ticks": np.nan,
                "average_aggressive_net_ticks": np.nan,
                "aggressive_win_rate": np.nan,
                "average_passive_gross_ticks": np.nan,
                "average_passive_net_ticks": np.nan,
                "passive_win_rate": np.nan,
                "total_passive_net_usd": 0.0,
                "passive_max_drawdown_usd": 0.0,
            }

        return {
            "trades": self.trades,
            "long_trades": self.long_trades,
            "short_trades": self.short_trades,
            "direction_accuracy": (
                self.direction_correct / self.trades
            ),
            "average_aggressive_gross_ticks": (
                self.aggressive_gross_ticks / self.trades
            ),
            "average_aggressive_net_ticks": (
                self.aggressive_net_ticks / self.trades
            ),
            "aggressive_win_rate": (
                self.aggressive_wins / self.trades
            ),
            "average_passive_gross_ticks": (
                self.passive_gross_ticks / self.trades
            ),
            "average_passive_net_ticks": (
                self.passive_net_ticks / self.trades
            ),
            "passive_win_rate": (
                self.passive_wins / self.trades
            ),
            "total_passive_net_ticks": self.passive_net_ticks,
            "total_passive_net_usd": (
                self.passive_net_ticks * ES_DOLLARS_PER_TICK
            ),
            "passive_max_drawdown_ticks": (
                self.passive_max_drawdown_ticks
            ),
            "passive_max_drawdown_usd": (
                self.passive_max_drawdown_ticks
                * ES_DOLLARS_PER_TICK
            ),
        }


@dataclass
class StrategyState:
    performance: Performance = field(default_factory=Performance)
    next_allowed_event: int = 0


def path_for_date(date: str) -> Path:
    return RAW_DIR / f"es_{date}_mbp10.dbn"


def validate_paths(paths: list[Path]) -> None:
    missing = [path for path in paths if not path.exists()]

    if missing:
        missing_text = "\n".join(str(path) for path in missing)
        raise FileNotFoundError(
            f"Missing DBN files:\n{missing_text}"
        )


def prepare_features(raw: pd.DataFrame) -> pd.DataFrame:
    required = [
        "instrument_id",
        "bid_px_00",
        "ask_px_00",
        "bid_sz_00",
        "ask_sz_00",
    ]

    missing = [
        column for column in required
        if column not in raw.columns
    ]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    bid_price = raw["bid_px_00"].astype("float64")
    ask_price = raw["ask_px_00"].astype("float64")
    bid_size = raw["bid_sz_00"].astype("float64")
    ask_size = raw["ask_sz_00"].astype("float64")

    total_size = bid_size + ask_size

    valid = (
        bid_price.notna()
        & ask_price.notna()
        & (bid_price < ask_price)
        & (bid_size > 0)
        & (ask_size > 0)
        & (total_size > 0)
    )

    result = pd.DataFrame(
        {
            "instrument_id": raw.loc[valid, "instrument_id"],
            "bid_price": bid_price.loc[valid],
            "ask_price": ask_price.loc[valid],
            "book_imbalance_l1": (
                (
                    bid_size.loc[valid]
                    - ask_size.loc[valid]
                )
                / total_size.loc[valid]
            ),
        }
    )

    return result.reset_index(drop=True)


def execute_configuration(
    combined: pd.DataFrame,
    ready_count: int,
    threshold: float,
    horizon: int,
    state: StrategyState,
    fee_ticks: float,
) -> None:
    current = combined.iloc[:ready_count]
    future = combined.iloc[
        horizon:horizon + ready_count
    ]

    imbalance = current[
        "book_imbalance_l1"
    ].to_numpy()

    event_numbers = current["event_number"].to_numpy()

    current_bid = current["bid_price"].to_numpy()
    current_ask = current["ask_price"].to_numpy()
    future_bid = future["bid_price"].to_numpy()
    future_ask = future["ask_price"].to_numpy()

    current_mid = (current_bid + current_ask) / 2
    future_mid = (future_bid + future_ask) / 2

    candidate_positions = np.flatnonzero(
        (imbalance >= threshold)
        | (imbalance <= -threshold)
    )

    for position in candidate_positions:
        event_number = int(event_numbers[position])

        if event_number < state.next_allowed_event:
            continue

        if imbalance[position] >= threshold:
            direction = "long"

            # Cross the spread to enter and exit.
            aggressive_gross_ticks = (
                future_bid[position]
                - current_ask[position]
            ) / ES_TICK_SIZE

            # Optimistically assume an immediate fill at the bid.
            passive_gross_ticks = (
                future_bid[position]
                - current_bid[position]
            ) / ES_TICK_SIZE

            direction_correct = (
                future_mid[position] > current_mid[position]
            )

        else:
            direction = "short"

            # Cross the spread to enter and exit.
            aggressive_gross_ticks = (
                current_bid[position]
                - future_ask[position]
            ) / ES_TICK_SIZE

            # Optimistically assume an immediate fill at the ask.
            passive_gross_ticks = (
                current_ask[position]
                - future_ask[position]
            ) / ES_TICK_SIZE

            direction_correct = (
                future_mid[position] < current_mid[position]
            )

        state.performance.add_trade(
            aggressive_gross_ticks=aggressive_gross_ticks,
            passive_gross_ticks=passive_gross_ticks,
            fee_ticks=fee_ticks,
            direction=direction,
            direction_correct=direction_correct,
        )

        state.next_allowed_event = event_number + horizon

def process_file(
    path: Path,
    states: dict[Config, StrategyState],
    chunk_size: int,
    fee_ticks: float,
) -> None:
    print(f"\nProcessing {path.name}")

    # Positions cannot carry across trading days.
    for state in states.values():
        state.next_allowed_event = 0

    store = db.DBNStore.from_file(path)

    chunks = store.to_df(
        count=chunk_size,
        price_type="float",
        pretty_ts=False,
        map_symbols=False,
    )

    pending = pd.DataFrame()
    next_event_number = 0
    instruments_seen: set[int] = set()

    for chunk_number, raw_chunk in enumerate(chunks, start=1):
        features = prepare_features(raw_chunk)

        if features.empty:
            continue

        instruments_seen.update(
            int(value)
            for value in features["instrument_id"].unique()
        )

        if len(instruments_seen) > 1:
            raise ValueError(
                f"{path.name} contains multiple instruments: "
                f"{sorted(instruments_seen)}"
            )

        feature_count = len(features)

        features["event_number"] = np.arange(
            next_event_number,
            next_event_number + feature_count,
            dtype=np.int64,
        )

        next_event_number += feature_count

        if pending.empty:
            combined = features
        else:
            combined = pd.concat(
                [pending, features],
                ignore_index=True,
            )

        ready_count = len(combined) - MAX_HORIZON

        if ready_count <= 0:
            pending = combined
            continue

        for (threshold, horizon), state in states.items():
            execute_configuration(
                combined=combined,
                ready_count=ready_count,
                threshold=threshold,
                horizon=horizon,
                state=state,
                fee_ticks=fee_ticks,
            )

        # These observations need future records from the next chunk.
        pending = combined.iloc[ready_count:].copy()

        if chunk_number % 20 == 0:
            print(
                f"  Chunks processed: {chunk_number:,} | "
                f"Valid events: {next_event_number:,}"
            )

    print(
        f"Finished {path.name}: "
        f"{next_event_number:,} valid events"
    )


def run_backtest(
    paths: list[Path],
    configurations: list[Config],
    chunk_size: int,
    fee_ticks: float,
) -> dict[Config, StrategyState]:
    states = {
        config: StrategyState()
        for config in configurations
    }

    for path in paths:
        process_file(
            path=path,
            states=states,
            chunk_size=chunk_size,
            fee_ticks=fee_ticks,
        )

    return states


def results_frame(
    states: dict[Config, StrategyState],
) -> pd.DataFrame:
    rows = []

    for (threshold, horizon), state in states.items():
        row = {
            "threshold": threshold,
            "horizon": horizon,
        }

        row.update(state.performance.as_dict())
        rows.append(row)

    return pd.DataFrame(rows)


def print_results(
    title: str,
    results: pd.DataFrame,
) -> None:
    columns = [
        "threshold",
        "horizon",
        "trades",
        "direction_accuracy",
        "average_aggressive_net_ticks",
        "average_passive_gross_ticks",
        "average_passive_net_ticks",
        "passive_win_rate",
        "total_passive_net_usd",
        "passive_max_drawdown_usd",
    ]

    display = results.sort_values(
        "average_passive_net_ticks",
        ascending=False,
    )

    print(f"\n{title}")
    print(
        display[columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aggressive ES imbalance backtest"
    )

    parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
    )

    parser.add_argument(
        "--round-trip-fees-usd",
        type=float,
        default=0.0,
        help=(
            "Total commission and exchange fees for opening "
            "and closing one ES contract"
        ),
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.chunk_size <= MAX_HORIZON:
        raise ValueError(
            f"Chunk size must exceed {MAX_HORIZON}"
        )

    if args.round_trip_fees_usd < 0:
        raise ValueError("Fees cannot be negative")

    train_paths = [
        path_for_date(date)
        for date in TRAIN_DATES
    ]

    validation_path = path_for_date(VALIDATION_DATE)
    test_path = path_for_date(TEST_DATE)

    all_paths = train_paths + [validation_path, test_path]
    validate_paths(all_paths)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    fee_ticks = (
        args.round_trip_fees_usd
        / ES_DOLLARS_PER_TICK
    )

    configurations = [
        (threshold, horizon)
        for threshold in THRESHOLDS
        for horizon in HORIZONS
    ]

    print(
        f"Round-trip fees: ${args.round_trip_fees_usd:.2f} "
        f"({fee_ticks:.4f} ticks)"
    )

    # Development/training-period results
    training_states = run_backtest(
        paths=train_paths,
        configurations=configurations,
        chunk_size=args.chunk_size,
        fee_ticks=fee_ticks,
    )

    training_results = results_frame(training_states)
    training_results.to_csv(
        RESULTS_DIR / "aggressive_training_grid.csv",
        index=False,
    )

    print_results("Training results", training_results)

    # Parameter selection uses only August 6.
    validation_states = run_backtest(
        paths=[validation_path],
        configurations=configurations,
        chunk_size=args.chunk_size,
        fee_ticks=fee_ticks,
    )

    validation_results = results_frame(validation_states)
    validation_results.to_csv(
        RESULTS_DIR / "aggressive_validation_grid.csv",
        index=False,
    )

    print_results("Validation results", validation_results)

    eligible = validation_results[
        validation_results["trades"]
        >= MIN_VALIDATION_TRADES
    ]

    if eligible.empty:
        raise ValueError(
            "No configuration produced enough validation trades"
        )

    best_row = eligible.sort_values(
        "average_passive_net_ticks",
        ascending=False,
    ).iloc[0]

    selected_threshold = float(best_row["threshold"])
    selected_horizon = int(best_row["horizon"])

    selected_config = (
        selected_threshold,
        selected_horizon,
    )

    print(
        "\nBest passive upper-bound configuration:"
        f"\n  Threshold: {selected_threshold}"
        f"\n  Horizon: {selected_horizon}"
        f"\n  Validation passive gross P&L: "
        f"{best_row['average_passive_gross_ticks']:.4f} ticks"
        f"\n  Validation passive net P&L: "
        f"{best_row['average_passive_net_ticks']:.4f} ticks"
    )

    if best_row["average_passive_net_ticks"] <= 0:
        print(
            "\nWARNING: Even the perfect-fill passive upper bound "
            "is unprofitable after fees."
        )

    # Run the selected configuration once on untouched August 7 data.
    test_states = run_backtest(
        paths=[test_path],
        configurations=[selected_config],
        chunk_size=args.chunk_size,
        fee_ticks=fee_ticks,
    )

    test_results = results_frame(test_states)
    test_results.to_csv(
        RESULTS_DIR / "aggressive_test_result.csv",
        index=False,
    )

    print_results("Final test result", test_results)

    print(
        "\nSaved results in:"
        f"\n  {RESULTS_DIR / 'aggressive_training_grid.csv'}"
        f"\n  {RESULTS_DIR / 'aggressive_validation_grid.csv'}"
        f"\n  {RESULTS_DIR / 'aggressive_test_result.csv'}"
    )


if __name__ == "__main__":
    main()