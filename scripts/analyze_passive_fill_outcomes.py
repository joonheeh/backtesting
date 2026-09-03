from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


FILLS_DIR = Path("data/fills")
RESULTS_DIR = Path("results")

TRAIN_DATES = [
    "2026-08-03",
    "2026-08-04",
    "2026-08-05",
]

VALIDATION_DATES = ["2026-08-06"]
DEVELOPMENT_DATES = ["2026-08-07"]

ALL_DATES = (
    TRAIN_DATES
    + VALIDATION_DATES
    + DEVELOPMENT_DATES
)

SIGNAL_THRESHOLDS = [
    0.0,
    0.1,
    0.2,
    0.3,
    0.4,
    0.5,
    0.6,
    0.7,
    0.8,
]

QUEUE_LIMIT_QUANTILES = [
    0.25,
    0.50,
    0.75,
    1.00,
]

MIN_TRAIN_FILLS = 200

REQUIRED_COLUMNS = [
    "date",
    "decision_number",
    "order_side",
    "filled",
    "entry_book_imbalance_l1",
    "queue_ahead_initial",
    "queue_order_count_initial",
    "round_trip_fee_ticks",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Analyze state-conditioned passive fills and "
            "select a simple quote filter"
        )
    )

    parser.add_argument(
        "--markout-seconds",
        type=int,
        choices=[1, 5, 10],
        default=5,
    )

    parser.add_argument(
        "--min-train-fills",
        type=int,
        default=MIN_TRAIN_FILLS,
    )

    return parser.parse_args()


def load_outcomes(
    dates: list[str],
    markout_seconds: int,
) -> pd.DataFrame:
    markout_column = (
        f"markout_ticks_{markout_seconds}s"
    )
    required = REQUIRED_COLUMNS + [markout_column]

    frames = []

    for date_label in dates:
        path = (
            FILLS_DIR
            / f"es_{date_label}_passive_fill_outcomes.parquet"
        )

        if not path.exists():
            raise FileNotFoundError(path)

        frame = pd.read_parquet(
            path,
            columns=required,
        )

        missing = [
            column
            for column in required
            if column not in frame.columns
        ]

        if missing:
            raise ValueError(
                f"{path.name} is missing columns: {missing}"
            )

        frame["date"] = frame["date"].astype(str)

        if not (frame["date"] == date_label).all():
            raise ValueError(
                f"Unexpected date values in {path.name}"
            )

        frames.append(frame)

        print(
            f"Loaded {len(frame):,} order outcomes "
            f"from {path.name}"
        )

    result = pd.concat(
        frames,
        ignore_index=True,
    )

    duplicate = result.duplicated(
        ["date", "decision_number", "order_side"]
    )

    if duplicate.any():
        raise ValueError(
            "Duplicate date/decision/side rows found"
        )

    if not result["order_side"].isin(
        ["bid", "ask"]
    ).all():
        raise ValueError("Unexpected order_side value")

    result["filled"] = result["filled"].astype(bool)

    filled_without_markout = (
        result["filled"]
        & result[markout_column].isna()
    )

    if filled_without_markout.any():
        raise ValueError(
            "Filled orders with missing markouts found"
        )

    if not np.isfinite(
        result["round_trip_fee_ticks"]
    ).all():
        raise ValueError("Non-finite fee values found")

    result["gross_markout_ticks"] = result[
        markout_column
    ]

    result["net_markout_ticks"] = (
        result["gross_markout_ticks"]
        - result["round_trip_fee_ticks"]
    )

    result["upper_bound_pnl_ticks"] = np.where(
        result["filled"],
        result["net_markout_ticks"],
        0.0,
    )

    result["directional_support"] = np.where(
        result["order_side"].eq("bid"),
        result["entry_book_imbalance_l1"],
        -result["entry_book_imbalance_l1"],
    )

    result["split"] = np.select(
        [
            result["date"].isin(TRAIN_DATES),
            result["date"].isin(VALIDATION_DATES),
            result["date"].isin(DEVELOPMENT_DATES),
        ],
        [
            "training",
            "validation",
            "development",
        ],
        default="unknown",
    )

    if result["split"].eq("unknown").any():
        raise ValueError("Rows outside the expected date split")

    return add_decision_fill_state(result)


def add_decision_fill_state(
    data: pd.DataFrame,
) -> pd.DataFrame:
    fill_counts = (
        data.groupby(
            ["date", "decision_number"],
            sort=False,
        )["filled"]
        .sum()
        .rename("decision_fill_count")
        .reset_index()
    )

    result = data.merge(
        fill_counts,
        on=["date", "decision_number"],
        how="left",
        validate="many_to_one",
    )

    result["decision_fill_state"] = result[
        "decision_fill_count"
    ].map(
        {
            0: "neither",
            1: "one_side",
            2: "both_sides",
        }
    )

    if result["decision_fill_state"].isna().any():
        raise ValueError("Unexpected decision fill count")

    return result


def summarize_orders(
    data: pd.DataFrame,
) -> dict:
    orders = len(data)
    fills = int(data["filled"].sum())

    filled = data.loc[data["filled"]]

    return {
        "selected_orders": orders,
        "fills": fills,
        "fill_rate": (
            fills / orders
            if orders > 0
            else np.nan
        ),
        "average_gross_markout_ticks": (
            filled["gross_markout_ticks"].mean()
            if fills > 0
            else np.nan
        ),
        "average_net_markout_ticks": (
            filled["net_markout_ticks"].mean()
            if fills > 0
            else np.nan
        ),
        "expected_upper_bound_ticks_per_quote": (
            data["upper_bound_pnl_ticks"].mean()
            if orders > 0
            else np.nan
        ),
        "total_upper_bound_pnl_ticks": (
            data["upper_bound_pnl_ticks"].sum()
        ),
    }


def baseline_by_split(
    data: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    for split in [
        "training",
        "validation",
        "development",
    ]:
        subset = data.loc[data["split"].eq(split)]
        metrics = summarize_orders(subset)

        decisions = subset[
            [
                "date",
                "decision_number",
                "decision_fill_count",
            ]
        ].drop_duplicates(
            ["date", "decision_number"]
        )

        rows.append(
            {
                "split": split,
                "decisions": len(decisions),
                "one_side_rate": (
                    decisions[
                        "decision_fill_count"
                    ].eq(1).mean()
                ),
                "both_sides_rate": (
                    decisions[
                        "decision_fill_count"
                    ].eq(2).mean()
                ),
                **metrics,
            }
        )

    return pd.DataFrame(rows)


def make_side_cutoffs(
    training: pd.DataFrame,
) -> dict[float, dict[str, dict[str, float]]]:
    cutoffs: dict[
        float,
        dict[str, dict[str, float]],
    ] = {}

    for quantile in QUEUE_LIMIT_QUANTILES:
        cutoffs[quantile] = {}

        for side in ["bid", "ask"]:
            side_data = training.loc[
                training["order_side"].eq(side)
            ]

            cutoffs[quantile][side] = {
                "queue_ahead": float(
                    side_data[
                        "queue_ahead_initial"
                    ].quantile(quantile)
                ),
                "queue_count": float(
                    side_data[
                        "queue_order_count_initial"
                    ].quantile(quantile)
                ),
            }

    return cutoffs


def policy_mask(
    data: pd.DataFrame,
    signal_threshold: float,
    queue_quantile: float,
    cutoffs: dict[
        float,
        dict[str, dict[str, float]],
    ],
) -> pd.Series:
    selected = pd.Series(
        False,
        index=data.index,
    )

    for side in ["bid", "ask"]:
        limits = cutoffs[queue_quantile][side]

        side_selected = (
            data["order_side"].eq(side)
            & (
                data["directional_support"]
                >= signal_threshold
            )
            & (
                data["queue_ahead_initial"]
                <= limits["queue_ahead"]
            )
            & (
                data["queue_order_count_initial"]
                <= limits["queue_count"]
            )
        )

        selected |= side_selected

    return selected


def training_policy_grid(
    training: pd.DataFrame,
    cutoffs: dict[
        float,
        dict[str, dict[str, float]],
    ],
) -> pd.DataFrame:
    rows = []

    for signal_threshold in SIGNAL_THRESHOLDS:
        for queue_quantile in QUEUE_LIMIT_QUANTILES:
            selected = training.loc[
                policy_mask(
                    data=training,
                    signal_threshold=signal_threshold,
                    queue_quantile=queue_quantile,
                    cutoffs=cutoffs,
                )
            ]

            rows.append(
                {
                    "signal_threshold": signal_threshold,
                    "queue_limit_quantile": queue_quantile,
                    **summarize_orders(selected),
                }
            )

    return pd.DataFrame(rows)


def select_training_policy(
    grid: pd.DataFrame,
    min_train_fills: int,
) -> dict:
    eligible = grid.loc[
        grid["fills"] >= min_train_fills
    ].copy()

    if eligible.empty:
        raise ValueError(
            "No policy generated at least "
            f"{min_train_fills:,} training fills"
        )

    best = (
        eligible.sort_values(
            [
                "expected_upper_bound_ticks_per_quote",
                "total_upper_bound_pnl_ticks",
                "fills",
            ],
            ascending=[False, False, False],
        )
        .iloc[0]
        .to_dict()
    )

    return best


def evaluate_selected_policy(
    data: pd.DataFrame,
    signal_threshold: float,
    queue_quantile: float,
    cutoffs: dict[
        float,
        dict[str, dict[str, float]],
    ],
) -> pd.DataFrame:
    rows = []

    for split in [
        "training",
        "validation",
        "development",
    ]:
        split_data = data.loc[data["split"].eq(split)]

        selected = split_data.loc[
            policy_mask(
                data=split_data,
                signal_threshold=signal_threshold,
                queue_quantile=queue_quantile,
                cutoffs=cutoffs,
            )
        ]

        side_counts = (
            selected["order_side"].value_counts()
        )

        rows.append(
            {
                "split": split,
                "signal_threshold": signal_threshold,
                "queue_limit_quantile": queue_quantile,
                "bid_orders": int(
                    side_counts.get("bid", 0)
                ),
                "ask_orders": int(
                    side_counts.get("ask", 0)
                ),
                **summarize_orders(selected),
            }
        )

    return pd.DataFrame(rows)


def directional_bucket_summary(
    data: pd.DataFrame,
) -> pd.DataFrame:
    edges = [
        -1.000001,
        -0.6,
        -0.2,
        0.2,
        0.6,
        1.000001,
    ]

    labels = [
        "[-1.0, -0.6)",
        "[-0.6, -0.2)",
        "[-0.2, 0.2)",
        "[0.2, 0.6)",
        "[0.6, 1.0]",
    ]

    work = data.copy()
    work["support_bucket"] = pd.cut(
        work["directional_support"],
        bins=edges,
        labels=labels,
        right=False,
        include_lowest=True,
    )

    rows = []

    for (split, bucket), subset in work.groupby(
        ["split", "support_bucket"],
        observed=True,
        sort=False,
    ):
        rows.append(
            {
                "split": split,
                "support_bucket": str(bucket),
                **summarize_orders(subset),
            }
        )

    return pd.DataFrame(rows)


def print_frame(
    frame: pd.DataFrame,
    columns: list[str],
) -> None:
    print(
        frame[columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )


def main() -> None:
    args = parse_args()

    if args.min_train_fills <= 0:
        raise ValueError(
            "min-train-fills must be positive"
        )

    data = load_outcomes(
        dates=ALL_DATES,
        markout_seconds=args.markout_seconds,
    )

    training = data.loc[
        data["split"].eq("training")
    ].copy()

    cutoffs = make_side_cutoffs(training)

    baseline = baseline_by_split(data)

    print(
        "\nUnfiltered two-sided quoting baseline "
        f"using {args.markout_seconds}-second markouts:"
    )

    baseline_columns = [
        "split",
        "decisions",
        "fills",
        "fill_rate",
        "one_side_rate",
        "both_sides_rate",
        "average_gross_markout_ticks",
        "average_net_markout_ticks",
        "expected_upper_bound_ticks_per_quote",
    ]

    print_frame(baseline, baseline_columns)

    bucket_summary = directional_bucket_summary(data)

    print("\nResults by direction-adjusted L1 imbalance:")

    bucket_columns = [
        "split",
        "support_bucket",
        "selected_orders",
        "fills",
        "fill_rate",
        "average_gross_markout_ticks",
        "average_net_markout_ticks",
        "expected_upper_bound_ticks_per_quote",
    ]

    print_frame(bucket_summary, bucket_columns)

    grid = training_policy_grid(
        training=training,
        cutoffs=cutoffs,
    )

    best = select_training_policy(
        grid=grid,
        min_train_fills=args.min_train_fills,
    )

    eligible = grid.loc[
        grid["fills"] >= args.min_train_fills
    ].sort_values(
        "expected_upper_bound_ticks_per_quote",
        ascending=False,
    )

    print("\nTop eligible training policies:")

    grid_columns = [
        "signal_threshold",
        "queue_limit_quantile",
        "selected_orders",
        "fills",
        "fill_rate",
        "average_gross_markout_ticks",
        "average_net_markout_ticks",
        "expected_upper_bound_ticks_per_quote",
        "total_upper_bound_pnl_ticks",
    ]

    print_frame(eligible.head(15), grid_columns)

    selected_signal = float(
        best["signal_threshold"]
    )
    selected_queue_quantile = float(
        best["queue_limit_quantile"]
    )

    selected = evaluate_selected_policy(
        data=data,
        signal_threshold=selected_signal,
        queue_quantile=selected_queue_quantile,
        cutoffs=cutoffs,
    )

    print(
        "\nSelected using August 3-5 only:"
        f"\n  Minimum direction-adjusted imbalance: "
        f"{selected_signal:.2f}"
        f"\n  Maximum queue-size/count quantile: "
        f"{selected_queue_quantile:.2f}"
    )

    print("Selected-policy comparison:")

    selected_columns = [
        "split",
        "bid_orders",
        "ask_orders",
        "selected_orders",
        "fills",
        "fill_rate",
        "average_gross_markout_ticks",
        "average_net_markout_ticks",
        "expected_upper_bound_ticks_per_quote",
        "total_upper_bound_pnl_ticks",
    ]

    print_frame(selected, selected_columns)

    validation = selected.loc[
        selected["split"].eq("validation")
    ].iloc[0]

    development = selected.loc[
        selected["split"].eq("development")
    ].iloc[0]

    passes_screen = (
        validation["fills"] >= 50
        and development["fills"] >= 50
        and validation[
            "average_net_markout_ticks"
        ] > 0
        and development[
            "average_net_markout_ticks"
        ] > 0
    )

    if passes_screen:
        print(
            "\nRESULT: The selected rule passes the "
            "optimistic midpoint-exit screen on both "
            "unseen days. A non-overlapping inventory "
            "backtest is justified next."
        )
    else:
        print(
            "\nRESULT: The selected rule fails the "
            "optimistic midpoint-exit screen. Do not "
            "interpret it as a tradable strategy."
        )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    suffix = f"{args.markout_seconds}s"

    baseline_output = (
        RESULTS_DIR
        / f"passive_fill_baseline_{suffix}.csv"
    )
    bucket_output = (
        RESULTS_DIR
        / f"passive_fill_support_buckets_{suffix}.csv"
    )
    grid_output = (
        RESULTS_DIR
        / f"passive_fill_policy_grid_{suffix}.csv"
    )
    selected_output = (
        RESULTS_DIR
        / f"passive_fill_selected_policy_{suffix}.csv"
    )

    baseline.to_csv(baseline_output, index=False)
    bucket_summary.to_csv(bucket_output, index=False)
    grid.to_csv(grid_output, index=False)
    selected.to_csv(selected_output, index=False)

    print(
        "\nSaved:"
        f"\n  {baseline_output}"
        f"\n  {bucket_output}"
        f"\n  {grid_output}"
        f"\n  {selected_output}"
    )

    print(
        "\nCaution: These are overlapping hypothetical "
        "quotes and midpoint-exit upper bounds, not "
        "realized strategy P&L."
    )


if __name__ == "__main__":
    main()
