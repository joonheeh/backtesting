from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler


DATA_DIR = Path("data/model")
RESULTS_DIR = Path("results")
MODELS_DIR = Path("models")

TRAIN_DATES = [
    "2026-08-03",
    "2026-08-04",
    "2026-08-05",
]

VALIDATION_DATES = ["2026-08-06"]
DEVELOPMENT_TEST_DATES = ["2026-08-07"]

ES_DOLLARS_PER_TICK = 12.50
TARGET_HORIZON = 250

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

LONG_TARGET = "target_long_passive_gross_ticks"
SHORT_TARGET = "target_short_passive_gross_ticks"
TARGET_COLUMNS = [LONG_TARGET, SHORT_TARGET]

# With standardized inputs, larger alpha values provide progressively
# stronger coefficient shrinkage.
ALPHAS = [
    0.1,
    1.0,
    10.0,
    100.0,
    1_000.0,
    10_000.0,
]

# A trade is considered only when its predicted gross P&L exceeds
# fees by at least this margin.
SAFETY_MARGINS = [
    0.00,
    0.05,
    0.10,
    0.20,
    0.30,
    0.50,
    0.75,
]

MIN_VALIDATION_TRADES = 100


def path_for_date(date: str) -> Path:
    return (
        DATA_DIR
        / f"es_{date}_model_features.parquet"
    )


def load_dates(dates: list[str]) -> pd.DataFrame:
    columns = [
        "date",
        "event_number",
        *FEATURE_COLUMNS,
        *TARGET_COLUMNS,
    ]

    frames = []

    for date in dates:
        path = path_for_date(date)

        if not path.exists():
            raise FileNotFoundError(path)

        frame = pd.read_parquet(
            path,
            columns=columns,
        )

        frames.append(frame)

    result = pd.concat(
        frames,
        ignore_index=True,
    )

    before_spread_filter = len(result)

    result["spread_ticks"] = pd.to_numeric(
        result["spread_ticks"],
        errors="coerce",
    )

    one_tick_spread = np.isclose(
        result["spread_ticks"],
        1.0,
        atol=1e-9,
    )

    result = result.loc[one_tick_spread].copy()

    print(
        f"One-tick spread filter retained "
        f"{len(result):,} of "
        f"{before_spread_filter:,} rows "
        f"({len(result) / before_spread_filter:.2%})"
    )

    numeric_columns = [
        *FEATURE_COLUMNS,
        *TARGET_COLUMNS,
    ]

    result[numeric_columns] = (
        result[numeric_columns]
        .replace([np.inf, -np.inf], np.nan)
        .astype("float32")
    )

    result = result.dropna(
        subset=numeric_columns
    )

    result["event_number"] = (
        result["event_number"].astype("int64")
    )

    result = result.sort_values(
        ["date", "event_number"],
        ignore_index=True,
    )

    print(
        f"Loaded {len(result):,} rows "
        f"for {', '.join(dates)}"
    )

    return result


def correlation(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> float:
    if np.std(actual) == 0 or np.std(predicted) == 0:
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


def backtest_predictions(
    data: pd.DataFrame,
    predictions: np.ndarray,
    gross_cutoff_ticks: float,
    fee_ticks: float,
) -> dict:
    work = data[
        [
            "date",
            "event_number",
            LONG_TARGET,
            SHORT_TARGET,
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

    for _, day in work.groupby(
        "date",
        sort=True,
    ):
        next_allowed_event = -1

        for row in day.itertuples(index=False):
            event_number = int(row.event_number)

            if event_number < next_allowed_event:
                continue

            predicted_long = float(row.predicted_long)
            predicted_short = float(row.predicted_short)

            best_prediction = max(
                predicted_long,
                predicted_short,
            )

            if best_prediction < gross_cutoff_ticks:
                continue

            if predicted_long >= predicted_short:
                direction = "long"
                actual_gross = float(
                    row.target_long_passive_gross_ticks
                )
                long_trades += 1
            else:
                direction = "short"
                actual_gross = float(
                    row.target_short_passive_gross_ticks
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

            next_allowed_event = (
                event_number + TARGET_HORIZON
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


def validation_search(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    fee_ticks: float,
) -> tuple[pd.DataFrame, dict]:
    x_train = train[
        FEATURE_COLUMNS
    ].to_numpy(dtype="float32")

    y_train = train[
        TARGET_COLUMNS
    ].to_numpy(dtype="float32")

    x_validation = validation[
        FEATURE_COLUMNS
    ].to_numpy(dtype="float32")

    y_validation = validation[
        TARGET_COLUMNS
    ].to_numpy(dtype="float32")

    scaler = StandardScaler()

    x_train_scaled = scaler.fit_transform(x_train)
    x_validation_scaled = scaler.transform(x_validation)

    rows = []

    for alpha in ALPHAS:
        print(f"Testing alpha={alpha:g}")

        model = Ridge(alpha=alpha)
        model.fit(x_train_scaled, y_train)

        predictions = model.predict(
            x_validation_scaled
        )

        diagnostics = prediction_metrics(
            y_validation,
            predictions,
        )

        for safety_margin in SAFETY_MARGINS:
            gross_cutoff = fee_ticks + safety_margin

            performance = backtest_predictions(
                data=validation,
                predictions=predictions,
                gross_cutoff_ticks=gross_cutoff,
                fee_ticks=fee_ticks,
            )

            rows.append(
                {
                    "alpha": alpha,
                    "safety_margin_ticks": safety_margin,
                    "gross_cutoff_ticks": gross_cutoff,
                    **diagnostics,
                    **performance,
                }
            )

    results = pd.DataFrame(rows)

    eligible = results[
        results["trades"] >= MIN_VALIDATION_TRADES
    ].copy()

    if eligible.empty:
        raise ValueError(
            "No configuration generated enough "
            "validation trades"
        )

    best = (
        eligible.sort_values(
            [
                "average_net_pnl_ticks",
                "total_net_pnl_ticks",
            ],
            ascending=[False, False],
        )
        .iloc[0]
        .to_dict()
    )

    return results, best


def fit_final_model(
    train_and_validation: pd.DataFrame,
    alpha: float,
) -> tuple[StandardScaler, Ridge]:
    x = train_and_validation[
        FEATURE_COLUMNS
    ].to_numpy(dtype="float32")

    y = train_and_validation[
        TARGET_COLUMNS
    ].to_numpy(dtype="float32")

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x)

    model = Ridge(alpha=alpha)
    model.fit(x_scaled, y)

    return scaler, model


def coefficient_frame(
    model: Ridge,
) -> pd.DataFrame:
    result = pd.DataFrame(
        {
            "feature": FEATURE_COLUMNS,
            "long_coefficient": model.coef_[0],
            "short_coefficient": model.coef_[1],
        }
    )

    result["maximum_absolute_coefficient"] = (
        result[
            [
                "long_coefficient",
                "short_coefficient",
            ]
        ]
        .abs()
        .max(axis=1)
    )

    return result.sort_values(
        "maximum_absolute_coefficient",
        ascending=False,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train a cost-aware passive P&L model"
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

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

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

    validation_results, best = validation_search(
        train=train,
        validation=validation,
        fee_ticks=fee_ticks,
    )

    validation_output = (
        RESULTS_DIR
        / f"model_validation_grid_fee_{fee_tag}.csv"
    )

    validation_results.to_csv(
        validation_output,
        index=False,
    )

    display_columns = [
        "alpha",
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

    print("\nTop validation configurations:")

    print(
        validation_results.sort_values(
            "average_net_pnl_ticks",
            ascending=False,
        )[display_columns]
        .head(15)
        .to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    selected_alpha = float(best["alpha"])
    selected_margin = float(
        best["safety_margin_ticks"]
    )
    selected_cutoff = float(
        best["gross_cutoff_ticks"]
    )

    print(
        "\nSelected on August 6:"
        f"\n  Alpha: {selected_alpha:g}"
        f"\n  Safety margin: "
        f"{selected_margin:.4f} ticks"
        f"\n  Gross cutoff: "
        f"{selected_cutoff:.4f} ticks"
        f"\n  Validation trades: "
        f"{int(best['trades']):,}"
        f"\n  Validation average net P&L: "
        f"{best['average_net_pnl_ticks']:.4f} ticks"
    )

    if best["average_net_pnl_ticks"] <= 0:
        print(
            "\nWARNING: No profitable validation edge "
            "was found even with perfect passive fills."
        )

    train_and_validation = pd.concat(
        [train, validation],
        ignore_index=True,
    )

    scaler, model = fit_final_model(
        train_and_validation=train_and_validation,
        alpha=selected_alpha,
    )

    x_test = development_test[
        FEATURE_COLUMNS
    ].to_numpy(dtype="float32")

    y_test = development_test[
        TARGET_COLUMNS
    ].to_numpy(dtype="float32")

    test_predictions = model.predict(
        scaler.transform(x_test)
    )

    test_diagnostics = prediction_metrics(
        y_test,
        test_predictions,
    )

    test_performance = backtest_predictions(
        data=development_test,
        predictions=test_predictions,
        gross_cutoff_ticks=selected_cutoff,
        fee_ticks=fee_ticks,
    )

    test_result = {
        "alpha": selected_alpha,
        "safety_margin_ticks": selected_margin,
        "gross_cutoff_ticks": selected_cutoff,
        **test_diagnostics,
        **test_performance,
    }

    test_results = pd.DataFrame([test_result])

    test_output = (
        RESULTS_DIR
        / f"model_development_test_fee_{fee_tag}.csv"
    )

    test_results.to_csv(
        test_output,
        index=False,
    )

    print(
        "\nDevelopment holdout result "
        "(August 7, previously viewed):"
    )

    print(
        test_results[display_columns]
        .to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    coefficients = coefficient_frame(model)

    coefficient_output = (
        RESULTS_DIR
        / f"model_coefficients_fee_{fee_tag}.csv"
    )

    coefficients.to_csv(
        coefficient_output,
        index=False,
    )

    print("\nLargest standardized coefficients:")

    print(
        coefficients.head(10).to_string(
            index=False,
            float_format=lambda value: f"{value:.5f}",
        )
    )

    model_output = (
        MODELS_DIR
        / f"passive_ridge_fee_{fee_tag}.joblib"
    )

    joblib.dump(
        {
            "feature_columns": FEATURE_COLUMNS,
            "target_columns": TARGET_COLUMNS,
            "target_horizon": TARGET_HORIZON,
            "round_trip_fees_usd": (
                args.round_trip_fees_usd
            ),
            "fee_ticks": fee_ticks,
            "alpha": selected_alpha,
            "safety_margin_ticks": selected_margin,
            "gross_cutoff_ticks": selected_cutoff,
            "scaler": scaler,
            "model": model,
        },
        model_output,
    )

    print(
        "\nSaved:"
        f"\n  {validation_output}"
        f"\n  {test_output}"
        f"\n  {coefficient_output}"
        f"\n  {model_output}"
    )


if __name__ == "__main__":
    main()