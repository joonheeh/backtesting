from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score

from train_passive_model import (
    DEVELOPMENT_TEST_DATES,
    ES_DOLLARS_PER_TICK,
    FEATURE_COLUMNS,
    SAFETY_MARGINS,
    TRAIN_DATES,
    VALIDATION_DATES,
)


DATA_DIR = Path("data/model")
RESULTS_DIR = Path("results")
MODELS_DIR = Path("models")

TIME_HORIZONS_SECONDS = [
    1,
    2,
    5,
    10,
]

NANOSECONDS_PER_SECOND = 1_000_000_000
MIN_VALIDATION_TRADES = 200

MODEL_PARAMETERS = {
    "learning_rate": 0.03,
    "max_iter": 250,
    "max_leaf_nodes": 31,
    "min_samples_leaf": 1_000,
    "l2_regularization": 10.0,
}


def target_columns(
    seconds: int,
) -> tuple[str, str]:
    return (
        f"target_long_passive_gross_ticks_{seconds}s",
        f"target_short_passive_gross_ticks_{seconds}s",
    )


ALL_TARGET_COLUMNS = [
    column
    for seconds in TIME_HORIZONS_SECONDS
    for column in target_columns(seconds)
]


def load_dates(
    dates: list[str] | tuple[str, ...],
) -> pd.DataFrame:
    frames = []

    columns = [
        "date",
        "event_number",
        "ts_event",
        *FEATURE_COLUMNS,
        *ALL_TARGET_COLUMNS,
    ]

    for date in dates:
        path = (
            DATA_DIR
            / f"es_{date}_model_features.parquet"
        )

        if not path.exists():
            raise FileNotFoundError(
                f"Missing model dataset: {path}"
            )

        frame = pd.read_parquet(
            path,
            columns=columns,
        )

        frame["date"] = str(date)
        frames.append(frame)

    result = pd.concat(
        frames,
        ignore_index=True,
    )

    numeric_columns = [
        "event_number",
        "ts_event",
        *FEATURE_COLUMNS,
        *ALL_TARGET_COLUMNS,
    ]

    for column in numeric_columns:
        result[column] = pd.to_numeric(
            result[column],
            errors="coerce",
        )

    result = result.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    before_spread_filter = len(result)

    one_tick_spread = np.isclose(
        result["spread_ticks"].to_numpy(
            dtype="float64"
        ),
        1.0,
        atol=1e-9,
    )

    result = result.loc[
        one_tick_spread
    ].copy()

    result = result.dropna(
        subset=numeric_columns,
    )

    result["event_number"] = (
        result["event_number"].astype("int64")
    )

    result["ts_event"] = (
        result["ts_event"].astype("int64")
    )

    result = result.sort_values(
        ["date", "ts_event", "event_number"],
        ignore_index=True,
    )

    print(
        f"Loaded {len(result):,} usable one-tick rows "
        f"for {', '.join(dates)} "
        f"from {before_spread_filter:,} total rows"
    )

    return result


def correlation(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> float:
    if (
        np.std(actual) == 0
        or np.std(predicted) == 0
    ):
        return np.nan

    return float(
        np.corrcoef(actual, predicted)[0, 1]
    )


def prediction_metrics(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> dict:
    r2_values = r2_score(
        actual,
        predicted,
        multioutput="raw_values",
    )

    long_rmse = np.sqrt(
        mean_squared_error(
            actual[:, 0],
            predicted[:, 0],
        )
    )

    short_rmse = np.sqrt(
        mean_squared_error(
            actual[:, 1],
            predicted[:, 1],
        )
    )

    return {
        "long_r2": float(r2_values[0]),
        "short_r2": float(r2_values[1]),
        "long_rmse": float(long_rmse),
        "short_rmse": float(short_rmse),
        "long_correlation": correlation(
            actual[:, 0],
            predicted[:, 0],
        ),
        "short_correlation": correlation(
            actual[:, 1],
            predicted[:, 1],
        ),
    }


def fit_model_pair(
    x: np.ndarray,
    y: np.ndarray,
) -> tuple[
    HistGradientBoostingRegressor,
    HistGradientBoostingRegressor,
]:
    long_model = HistGradientBoostingRegressor(
        loss="squared_error",
        early_stopping=False,
        random_state=42,
        **MODEL_PARAMETERS,
    )

    short_model = HistGradientBoostingRegressor(
        loss="squared_error",
        early_stopping=False,
        random_state=43,
        **MODEL_PARAMETERS,
    )

    long_model.fit(x, y[:, 0])
    short_model.fit(x, y[:, 1])

    return long_model, short_model


def predict_pair(
    long_model: HistGradientBoostingRegressor,
    short_model: HistGradientBoostingRegressor,
    x: np.ndarray,
) -> np.ndarray:
    return np.column_stack(
        [
            long_model.predict(x),
            short_model.predict(x),
        ]
    )


def arrays_for_horizon(
    data: pd.DataFrame,
    seconds: int,
) -> tuple[np.ndarray, np.ndarray]:
    long_target, short_target = target_columns(
        seconds
    )

    x = data[
        FEATURE_COLUMNS
    ].to_numpy(dtype="float32")

    y = data[
        [long_target, short_target]
    ].to_numpy(dtype="float32")

    return x, y


def backtest_predictions(
    data: pd.DataFrame,
    predictions: np.ndarray,
    horizon_seconds: int,
    gross_cutoff_ticks: float,
    fee_ticks: float,
) -> dict:
    long_target, short_target = target_columns(
        horizon_seconds
    )

    work = data[
        [
            "date",
            "ts_event",
            long_target,
            short_target,
        ]
    ].copy()

    work["predicted_long"] = predictions[:, 0]
    work["predicted_short"] = predictions[:, 1]

    trades = 0
    long_trades = 0
    short_trades = 0
    wins = 0

    predicted_gross_total = 0.0
    actual_gross_total = 0.0
    net_total = 0.0

    equity = 0.0
    peak = 0.0
    max_drawdown = 0.0

    holding_period_ns = (
        horizon_seconds * NANOSECONDS_PER_SECOND
    )

    for _, day in work.groupby(
        "date",
        sort=True,
    ):
        next_allowed_timestamp = -1

        for row in day.itertuples(index=False):
            timestamp = int(row.ts_event)

            if timestamp < next_allowed_timestamp:
                continue

            predicted_long = float(
                row.predicted_long
            )

            predicted_short = float(
                row.predicted_short
            )

            best_prediction = max(
                predicted_long,
                predicted_short,
            )

            if best_prediction < gross_cutoff_ticks:
                continue

            if predicted_long >= predicted_short:
                actual_gross = float(
                    getattr(row, long_target)
                )
                long_trades += 1
            else:
                actual_gross = float(
                    getattr(row, short_target)
                )
                short_trades += 1

            net_pnl = actual_gross - fee_ticks

            trades += 1
            predicted_gross_total += best_prediction
            actual_gross_total += actual_gross
            net_total += net_pnl

            if net_pnl > 0:
                wins += 1

            equity += net_pnl
            peak = max(peak, equity)
            max_drawdown = max(
                max_drawdown,
                peak - equity,
            )

            next_allowed_timestamp = (
                timestamp + holding_period_ns
            )

    if trades == 0:
        return {
            "trades": 0,
            "long_trades": 0,
            "short_trades": 0,
            "average_predicted_gross_ticks": np.nan,
            "average_actual_gross_ticks": np.nan,
            "average_net_pnl_ticks": np.nan,
            "win_rate": np.nan,
            "total_net_pnl_ticks": 0.0,
            "total_net_pnl_usd": 0.0,
            "max_drawdown_ticks": 0.0,
            "max_drawdown_usd": 0.0,
        }

    return {
        "trades": trades,
        "long_trades": long_trades,
        "short_trades": short_trades,
        "average_predicted_gross_ticks": (
            predicted_gross_total / trades
        ),
        "average_actual_gross_ticks": (
            actual_gross_total / trades
        ),
        "average_net_pnl_ticks": (
            net_total / trades
        ),
        "win_rate": wins / trades,
        "total_net_pnl_ticks": net_total,
        "total_net_pnl_usd": (
            net_total * ES_DOLLARS_PER_TICK
        ),
        "max_drawdown_ticks": max_drawdown,
        "max_drawdown_usd": (
            max_drawdown * ES_DOLLARS_PER_TICK
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare fixed nonlinear passive-P&L "
            "models across clock-time horizons"
        )
    )

    parser.add_argument(
        "--round-trip-fees-usd",
        type=float,
        default=6.0,
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.round_trip_fees_usd < 0:
        raise ValueError("Fees cannot be negative")

    fee_ticks = (
        args.round_trip_fees_usd
        / ES_DOLLARS_PER_TICK
    )

    fee_tag = (
        f"{args.round_trip_fees_usd:.2f}"
        .replace(".", "p")
    )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    MODELS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        f"Round-trip fees: "
        f"${args.round_trip_fees_usd:.2f} "
        f"({fee_ticks:.4f} ticks)"
    )

    train = load_dates(TRAIN_DATES)
    validation = load_dates(VALIDATION_DATES)
    development_test = load_dates(
        DEVELOPMENT_TEST_DATES
    )

    validation_rows = []
    summary_rows = []
    saved_models = {}

    train_and_validation = pd.concat(
        [train, validation],
        ignore_index=True,
    )

    for seconds in TIME_HORIZONS_SECONDS:
        print(
            f"\nTraining {seconds}-second model"
        )

        x_train, y_train = arrays_for_horizon(
            train,
            seconds,
        )

        x_validation, y_validation = (
            arrays_for_horizon(
                validation,
                seconds,
            )
        )

        long_model, short_model = fit_model_pair(
            x=x_train,
            y=y_train,
        )

        validation_predictions = predict_pair(
            long_model=long_model,
            short_model=short_model,
            x=x_validation,
        )

        validation_diagnostics = prediction_metrics(
            actual=y_validation,
            predicted=validation_predictions,
        )

        horizon_rows = []

        for safety_margin in SAFETY_MARGINS:
            gross_cutoff = (
                fee_ticks + safety_margin
            )

            performance = backtest_predictions(
                data=validation,
                predictions=validation_predictions,
                horizon_seconds=seconds,
                gross_cutoff_ticks=gross_cutoff,
                fee_ticks=fee_ticks,
            )

            row = {
                "horizon_seconds": seconds,
                "safety_margin_ticks": (
                    safety_margin
                ),
                "gross_cutoff_ticks": gross_cutoff,
                **validation_diagnostics,
                **performance,
            }

            validation_rows.append(row)
            horizon_rows.append(row)

        eligible = [
            row
            for row in horizon_rows
            if row["trades"]
            >= MIN_VALIDATION_TRADES
        ]

        if not eligible:
            print(
                f"No {seconds}-second configuration "
                f"generated at least "
                f"{MIN_VALIDATION_TRADES} "
                f"validation trades"
            )
            continue

        best = max(
            eligible,
            key=lambda row: (
                row["average_net_pnl_ticks"],
                row["total_net_pnl_ticks"],
            ),
        )

        selected_margin = float(
            best["safety_margin_ticks"]
        )

        selected_cutoff = float(
            best["gross_cutoff_ticks"]
        )

        print(
            f"Selected safety margin: "
            f"{selected_margin:.4f} ticks"
            f"\nValidation trades: "
            f"{int(best['trades']):,}"
            f"\nValidation average net P&L: "
            f"{best['average_net_pnl_ticks']:.4f} "
            f"ticks"
        )

        x_final, y_final = arrays_for_horizon(
            train_and_validation,
            seconds,
        )

        final_long_model, final_short_model = (
            fit_model_pair(
                x=x_final,
                y=y_final,
            )
        )

        x_test, y_test = arrays_for_horizon(
            development_test,
            seconds,
        )

        test_predictions = predict_pair(
            long_model=final_long_model,
            short_model=final_short_model,
            x=x_test,
        )

        test_diagnostics = prediction_metrics(
            actual=y_test,
            predicted=test_predictions,
        )

        test_performance = backtest_predictions(
            data=development_test,
            predictions=test_predictions,
            horizon_seconds=seconds,
            gross_cutoff_ticks=selected_cutoff,
            fee_ticks=fee_ticks,
        )

        summary_rows.append(
            {
                "horizon_seconds": seconds,
                "safety_margin_ticks": (
                    selected_margin
                ),
                "gross_cutoff_ticks": (
                    selected_cutoff
                ),
                "validation_trades": (
                    best["trades"]
                ),
                "validation_average_predicted_gross_ticks": (
                    best[
                        "average_predicted_gross_ticks"
                    ]
                ),
                "validation_average_actual_gross_ticks": (
                    best[
                        "average_actual_gross_ticks"
                    ]
                ),
                "validation_average_net_pnl_ticks": (
                    best["average_net_pnl_ticks"]
                ),
                "validation_win_rate": (
                    best["win_rate"]
                ),
                "validation_total_net_pnl_usd": (
                    best["total_net_pnl_usd"]
                ),
                "validation_long_r2": (
                    best["long_r2"]
                ),
                "validation_short_r2": (
                    best["short_r2"]
                ),
                "development_trades": (
                    test_performance["trades"]
                ),
                "development_average_predicted_gross_ticks": (
                    test_performance[
                        "average_predicted_gross_ticks"
                    ]
                ),
                "development_average_actual_gross_ticks": (
                    test_performance[
                        "average_actual_gross_ticks"
                    ]
                ),
                "development_average_net_pnl_ticks": (
                    test_performance[
                        "average_net_pnl_ticks"
                    ]
                ),
                "development_win_rate": (
                    test_performance["win_rate"]
                ),
                "development_total_net_pnl_usd": (
                    test_performance[
                        "total_net_pnl_usd"
                    ]
                ),
                "development_long_r2": (
                    test_diagnostics["long_r2"]
                ),
                "development_short_r2": (
                    test_diagnostics["short_r2"]
                ),
            }
        )

        saved_models[seconds] = {
            "horizon_seconds": seconds,
            "safety_margin_ticks": selected_margin,
            "gross_cutoff_ticks": selected_cutoff,
            "long_model": final_long_model,
            "short_model": final_short_model,
        }

    validation_results = pd.DataFrame(
        validation_rows
    )

    validation_output = (
        RESULTS_DIR
        / f"gbm_time_horizon_validation_grid_fee_{fee_tag}.csv"
    )

    validation_results.to_csv(
        validation_output,
        index=False,
    )

    if not summary_rows:
        raise ValueError(
            "No time horizon produced enough "
            "validation trades"
        )

    summary = pd.DataFrame(summary_rows)

    summary_output = (
        RESULTS_DIR
        / f"gbm_time_horizon_comparison_fee_{fee_tag}.csv"
    )

    summary.to_csv(
        summary_output,
        index=False,
    )

    model_output = (
        MODELS_DIR
        / f"passive_gbm_time_horizons_fee_{fee_tag}.joblib"
    )

    joblib.dump(
        {
            "feature_columns": FEATURE_COLUMNS,
            "time_horizons_seconds": (
                TIME_HORIZONS_SECONDS
            ),
            "model_parameters": MODEL_PARAMETERS,
            "minimum_validation_trades": (
                MIN_VALIDATION_TRADES
            ),
            "round_trip_fees_usd": (
                args.round_trip_fees_usd
            ),
            "fee_ticks": fee_ticks,
            "models": saved_models,
        },
        model_output,
    )

    validation_display_columns = [
        "horizon_seconds",
        "safety_margin_ticks",
        "gross_cutoff_ticks",
        "trades",
        "average_predicted_gross_ticks",
        "average_actual_gross_ticks",
        "average_net_pnl_ticks",
        "win_rate",
        "total_net_pnl_usd",
        "long_r2",
        "short_r2",
    ]

    eligible_validation = validation_results[
        validation_results["trades"]
        >= MIN_VALIDATION_TRADES
    ]

    print(
        "\nTop eligible validation configurations:"
    )

    print(
        eligible_validation.sort_values(
            "average_net_pnl_ticks",
            ascending=False,
        )[validation_display_columns]
        .head(20)
        .to_string(
            index=False,
            float_format=lambda value: (
                f"{value:.4f}"
            ),
        )
    )

    summary_display_columns = [
        "horizon_seconds",
        "safety_margin_ticks",
        "validation_trades",
        "validation_average_net_pnl_ticks",
        "validation_total_net_pnl_usd",
        "development_trades",
        "development_average_net_pnl_ticks",
        "development_total_net_pnl_usd",
        "validation_long_r2",
        "development_long_r2",
    ]

    print(
        "\nSelected clock-time horizon comparison:"
    )

    print(
        summary[
            summary_display_columns
        ].to_string(
            index=False,
            float_format=lambda value: (
                f"{value:.4f}"
            ),
        )
    )

    print(
        "\nSaved:"
        f"\n  {validation_output}"
        f"\n  {summary_output}"
        f"\n  {model_output}"
    )


if __name__ == "__main__":
    main()
