from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from train_passive_model import (
    DEVELOPMENT_TEST_DATES,
    ES_DOLLARS_PER_TICK,
    FEATURE_COLUMNS,
    MIN_VALIDATION_TRADES,
    SAFETY_MARGINS,
    TARGET_COLUMNS,
    TRAIN_DATES,
    VALIDATION_DATES,
    backtest_predictions,
    load_dates,
    prediction_metrics,
)


RESULTS_DIR = Path("results")
MODELS_DIR = Path("models")

MODEL_CONFIGS = [
    {
        "config_name": "shallow",
        "learning_rate": 0.05,
        "max_iter": 150,
        "max_leaf_nodes": 7,
        "min_samples_leaf": 500,
        "l2_regularization": 1.0,
    },
    {
        "config_name": "medium",
        "learning_rate": 0.05,
        "max_iter": 200,
        "max_leaf_nodes": 15,
        "min_samples_leaf": 500,
        "l2_regularization": 5.0,
    },
    {
        "config_name": "regularized",
        "learning_rate": 0.05,
        "max_iter": 200,
        "max_leaf_nodes": 15,
        "min_samples_leaf": 1_000,
        "l2_regularization": 10.0,
    },
    {
        "config_name": "deeper",
        "learning_rate": 0.03,
        "max_iter": 250,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 1_000,
        "l2_regularization": 10.0,
    },
]


def model_parameters(config: dict) -> dict:
    return {
        key: value
        for key, value in config.items()
        if key != "config_name"
    }


def fit_model_pair(
    x: np.ndarray,
    y: np.ndarray,
    config: dict,
) -> tuple[
    HistGradientBoostingRegressor,
    HistGradientBoostingRegressor,
]:
    parameters = model_parameters(config)

    long_model = HistGradientBoostingRegressor(
        loss="squared_error",
        early_stopping=False,
        random_state=42,
        **parameters,
    )

    short_model = HistGradientBoostingRegressor(
        loss="squared_error",
        early_stopping=False,
        random_state=43,
        **parameters,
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

    rows = []

    for config in MODEL_CONFIGS:
        name = config["config_name"]
        print(f"\nTraining configuration: {name}")

        long_model, short_model = fit_model_pair(
            x=x_train,
            y=y_train,
            config=config,
        )

        predictions = predict_pair(
            long_model=long_model,
            short_model=short_model,
            x=x_validation,
        )

        diagnostics = prediction_metrics(
            actual=y_validation,
            predicted=predictions,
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
                    "config_name": name,
                    **model_parameters(config),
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
            "No configuration generated at least "
            f"{MIN_VALIDATION_TRADES} validation trades"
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


def find_config(name: str) -> dict:
    for config in MODEL_CONFIGS:
        if config["config_name"] == name:
            return config

    raise ValueError(f"Unknown configuration: {name}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train nonlinear passive-P&L models "
            "on one-tick ES observations"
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
        / f"gbm_validation_grid_fee_{fee_tag}.csv"
    )

    validation_results.to_csv(
        validation_output,
        index=False,
    )

    display_columns = [
        "config_name",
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

    print("\nTop eligible validation configurations:")

    eligible_display = validation_results[
        validation_results["trades"]
        >= MIN_VALIDATION_TRADES
    ]

    print(
        eligible_display.sort_values(
            "average_net_pnl_ticks",
            ascending=False,
        )[display_columns]
        .head(15)
        .to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    selected_name = str(best["config_name"])
    selected_margin = float(
        best["safety_margin_ticks"]
    )
    selected_cutoff = float(
        best["gross_cutoff_ticks"]
    )

    selected_config = find_config(selected_name)

    print(
        "\nSelected on August 6:"
        f"\n  Model: {selected_name}"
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
            "\nWARNING: The nonlinear model did not find "
            "a profitable perfect-fill validation edge."
        )

    # Refit the selected model using training + validation.
    train_and_validation = pd.concat(
        [train, validation],
        ignore_index=True,
    )

    x_final = train_and_validation[
        FEATURE_COLUMNS
    ].to_numpy(dtype="float32")

    y_final = train_and_validation[
        TARGET_COLUMNS
    ].to_numpy(dtype="float32")

    long_model, short_model = fit_model_pair(
        x=x_final,
        y=y_final,
        config=selected_config,
    )

    x_test = development_test[
        FEATURE_COLUMNS
    ].to_numpy(dtype="float32")

    y_test = development_test[
        TARGET_COLUMNS
    ].to_numpy(dtype="float32")

    test_predictions = predict_pair(
        long_model=long_model,
        short_model=short_model,
        x=x_test,
    )

    test_diagnostics = prediction_metrics(
        actual=y_test,
        predicted=test_predictions,
    )

    test_performance = backtest_predictions(
        data=development_test,
        predictions=test_predictions,
        gross_cutoff_ticks=selected_cutoff,
        fee_ticks=fee_ticks,
    )

    test_result = {
        "config_name": selected_name,
        **model_parameters(selected_config),
        "safety_margin_ticks": selected_margin,
        "gross_cutoff_ticks": selected_cutoff,
        **test_diagnostics,
        **test_performance,
    }

    test_results = pd.DataFrame([test_result])

    test_output = (
        RESULTS_DIR
        / f"gbm_development_test_fee_{fee_tag}.csv"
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
        test_results[display_columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    model_output = (
        MODELS_DIR
        / f"passive_gbm_fee_{fee_tag}.joblib"
    )

    joblib.dump(
        {
            "feature_columns": FEATURE_COLUMNS,
            "target_columns": TARGET_COLUMNS,
            "round_trip_fees_usd": (
                args.round_trip_fees_usd
            ),
            "fee_ticks": fee_ticks,
            "model_config": selected_config,
            "safety_margin_ticks": selected_margin,
            "gross_cutoff_ticks": selected_cutoff,
            "long_model": long_model,
            "short_model": short_model,
        },
        model_output,
    )

    print(
        "\nSaved:"
        f"\n  {validation_output}"
        f"\n  {test_output}"
        f"\n  {model_output}"
    )


if __name__ == "__main__":
    main()