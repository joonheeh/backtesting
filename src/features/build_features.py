from pathlib import Path

import databento as db
import numpy as np
import pandas as pd


RAW_PATH = Path("data/raw/es_mbp10_sample.dbn")
OUTPUT_PATH = Path("data/processed/es_mbp10_features.parquet")

ES_TICK_SIZE = 0.25
NUMBER_OF_LEVELS = 10


def load_data(path: Path) -> pd.DataFrame:
    store = db.DBNStore.from_file(path)
    df = store.to_df()

    print(f"Loaded {len(df):,} records")
    return df


def validate_top_of_book(df: pd.DataFrame) -> None:
    required = [
        "bid_px_00",
        "ask_px_00",
        "bid_sz_00",
        "ask_sz_00",
    ]

    missing = [column for column in required if column not in df.columns]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    valid = df.dropna(subset=["bid_px_00", "ask_px_00"])

    crossed = valid["bid_px_00"] > valid["ask_px_00"]
    locked = valid["bid_px_00"] == valid["ask_px_00"]
    nonpositive_bid_size = valid["bid_sz_00"] <= 0
    nonpositive_ask_size = valid["ask_sz_00"] <= 0

    print(f"Valid top-of-book records: {len(valid):,}")
    print(f"Crossed records: {crossed.sum():,}")
    print(f"Locked records: {locked.sum():,}")
    print(f"Nonpositive bid sizes: {nonpositive_bid_size.sum():,}")
    print(f"Nonpositive ask sizes: {nonpositive_ask_size.sum():,}")


def add_top_of_book_features(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()

    bid_price = result["bid_px_00"].astype("float64")
    ask_price = result["ask_px_00"].astype("float64")

    # Databento quantities may be unsigned integers.
    # Convert before calculating bid_size - ask_size.
    bid_size = result["bid_sz_00"].astype("float64")
    ask_size = result["ask_sz_00"].astype("float64")

    total_size = bid_size + ask_size

    result["midprice"] = (bid_price + ask_price) / 2
    result["spread"] = ask_price - bid_price
    result["spread_ticks"] = result["spread"] / ES_TICK_SIZE

    result["book_imbalance_l1"] = np.where(
        total_size > 0,
        (bid_size - ask_size) / total_size,
        np.nan,
    )

    result["microprice"] = np.where(
        total_size > 0,
        (
            ask_size * bid_price
            + bid_size * ask_price
        ) / total_size,
        np.nan,
    )

    result["microprice_minus_mid"] = (
        result["microprice"] - result["midprice"]
    )

    return result

def add_multilevel_imbalance(
    df: pd.DataFrame,
    levels: int = NUMBER_OF_LEVELS,
) -> pd.DataFrame:
    result = df.copy()

    bid_columns = [
        f"bid_sz_{level:02d}"
        for level in range(levels)
    ]
    ask_columns = [
        f"ask_sz_{level:02d}"
        for level in range(levels)
    ]

    missing = [
        column
        for column in bid_columns + ask_columns
        if column not in result.columns
    ]

    if missing:
        raise ValueError(f"Missing depth columns: {missing}")

    # Convert before subtraction to avoid unsigned underflow.
    bid_depth = result[bid_columns].astype("float64")
    ask_depth = result[ask_columns].astype("float64")

    total_bid_depth = bid_depth.sum(axis=1)
    total_ask_depth = ask_depth.sum(axis=1)
    total_depth = total_bid_depth + total_ask_depth

    result["total_bid_depth_10"] = total_bid_depth
    result["total_ask_depth_10"] = total_ask_depth

    result["book_imbalance_l10"] = np.where(
        total_depth > 0,
        (total_bid_depth - total_ask_depth) / total_depth,
        np.nan,
    )

    return result


def print_summary(df: pd.DataFrame) -> None:
    feature_columns = [
        "midprice",
        "spread_ticks",
        "book_imbalance_l1",
        "book_imbalance_l10",
        "microprice_minus_mid",
    ]

    print("\nFeature summary:")
    print(df[feature_columns].describe())

    print("\nSpread distribution:")
    print(
        df["spread_ticks"]
        .value_counts()
        .sort_index()
        .head(10)
    )


HORIZONS = [10, 25, 50, 100, 250]


def add_prediction_targets(
    df: pd.DataFrame,
    horizons: list[int] = HORIZONS,
) -> pd.DataFrame:
    result = df.copy()

    for horizon in horizons:
        future_midprice = (
            result.groupby("instrument_id")["midprice"]
            .shift(-horizon)
        )

        change_ticks = (
            future_midprice - result["midprice"]
        ) / ES_TICK_SIZE

        result[f"future_change_{horizon}"] = change_ticks

        result[f"target_{horizon}"] = np.select(
            [
                change_ticks > 0,
                change_ticks < 0,
            ],
            [1, -1],
            default=0,
        )

    return result


def analyze_imbalance(
    df: pd.DataFrame,
    horizon: int = 50,
) -> None:
    analysis_df = df.dropna(
        subset=[
            "book_imbalance_l1",
            f"future_change_{horizon}",
        ]
    ).copy()

    analysis_df["imbalance_decile"] = pd.qcut(
        analysis_df["book_imbalance_l1"],
        q=10,
        duplicates="drop",
    )

    analysis = analysis_df.groupby(
        "imbalance_decile",
        observed=True,
    ).agg(
        observations=(f"target_{horizon}", "size"),
        mean_imbalance=("book_imbalance_l1", "mean"),
        mean_future_change=(
            f"future_change_{horizon}",
            "mean",
        ),
        probability_up=(
            f"target_{horizon}",
            lambda x: (x == 1).mean(),
        ),
        probability_down=(
            f"target_{horizon}",
            lambda x: (x == -1).mean(),
        ),
    )

    print(f"\nL1 imbalance analysis: {horizon}-event horizon")
    print(analysis.to_string())


def main() -> None:
    df = load_data(RAW_PATH)

    validate_top_of_book(df)

    features = add_top_of_book_features(df)
    features = add_multilevel_imbalance(features)

    # Keep only valid two-sided book observations.
    features = features.dropna(
        subset=[
            "bid_px_00",
            "ask_px_00",
            "midprice",
            "book_imbalance_l1",
            "book_imbalance_l10",
            "microprice",
        ]
    )

    # Validate calculated features.
    assert (features["spread"] >= 0).all()
    

    assert features["book_imbalance_l1"].between(-1, 1).all()
    assert features["book_imbalance_l10"].between(-1, 1).all()

    assert (
        features["microprice"] >= features["bid_px_00"]
    ).all()

    assert (
        features["microprice"] <= features["ask_px_00"]
    ).all()

    print("All feature validation checks passed.")
    
    print_summary(features)

    if not features.index.is_monotonic_increasing:
        raise ValueError("Records are not ordered by event timestamp")

    print("\nInstrument counts:")
    print(features["instrument_id"].value_counts())

    features = add_prediction_targets(features)
    for horizon in HORIZONS:
        analyze_imbalance(features, horizon=horizon)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    features.to_parquet(OUTPUT_PATH)

    print(f"\nSaved {len(features):,} rows to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()