from pathlib import Path

import databento as db
import numpy as np
import pandas as pd


RAW_DIR = Path("data/raw")
OUTPUT_PATH = Path("results/daily_imbalance_analysis.csv")

HORIZONS = [10, 25, 50, 100, 250]
MAX_HORIZON = max(HORIZONS)
CHUNK_SIZE = 100_000
ES_TICK_SIZE = 0.25

# Fixed buckets are more comparable across days than recalculating deciles daily.
BIN_EDGES = np.linspace(-1.0, 1.0, 11)


def prepare_features(raw: pd.DataFrame) -> pd.DataFrame:
    required = [
        "instrument_id",
        "bid_px_00",
        "ask_px_00",
        "bid_sz_00",
        "ask_sz_00",
    ]

    missing = [column for column in required if column not in raw.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    result = raw[required].copy()

    bid_price = result["bid_px_00"].astype("float64")
    ask_price = result["ask_px_00"].astype("float64")
    bid_size = result["bid_sz_00"].astype("float64")
    ask_size = result["ask_sz_00"].astype("float64")

    total_size = bid_size + ask_size

    valid = (
        bid_price.notna()
        & ask_price.notna()
        & (bid_price <= ask_price)
        & (bid_size > 0)
        & (ask_size > 0)
        & (total_size > 0)
    )

    result = result.loc[valid, ["instrument_id"]].copy()

    result["midprice"] = (
        bid_price.loc[valid] + ask_price.loc[valid]
    ) / 2

    result["book_imbalance_l1"] = (
        bid_size.loc[valid] - ask_size.loc[valid]
    ) / total_size.loc[valid]

    return result.reset_index(drop=True)


def process_file(path: Path) -> list[dict]:
    print(f"\nProcessing {path.name}")

    store = db.DBNStore.from_file(path)

    chunks = store.to_df(
        count=CHUNK_SIZE,
        price_type="float",
        pretty_ts=False,
        map_symbols=False,
    )

    pending = pd.DataFrame()
    aggregates = {}
    processed = 0

    for chunk_number, raw_chunk in enumerate(chunks, start=1):
        features = prepare_features(raw_chunk)

        if not pending.empty:
            combined = pd.concat(
                [pending, features],
                ignore_index=True,
            )
        else:
            combined = features

        grouped_midprice = combined.groupby(
            "instrument_id",
            sort=False,
        )["midprice"]

        # Retain the final 250 records of each instrument so targets can
        # cross chunk boundaries without crossing day boundaries.
        rows_from_end = combined.groupby(
            "instrument_id",
            sort=False,
        ).cumcount(ascending=False)

        ready_mask = rows_from_end >= MAX_HORIZON
        ready = combined.loc[ready_mask].copy()

        for horizon in HORIZONS:
            future_midprice = grouped_midprice.shift(-horizon)

            future_change = (
                future_midprice - combined["midprice"]
            ) / ES_TICK_SIZE

            ready_change = future_change.loc[ready_mask]

            bin_ids = np.searchsorted(
                BIN_EDGES,
                ready["book_imbalance_l1"],
                side="right",
            ) - 1

            bin_ids = np.clip(bin_ids, 0, len(BIN_EDGES) - 2)

            analysis_chunk = pd.DataFrame(
                {
                    "bin_id": bin_ids,
                    "change": ready_change.to_numpy(),
                }
            )

            for bin_id, group in analysis_chunk.groupby("bin_id"):
                key = (horizon, int(bin_id))

                if key not in aggregates:
                    aggregates[key] = {
                        "observations": 0,
                        "sum_change": 0.0,
                        "up": 0,
                        "down": 0,
                    }

                values = group["change"]
                aggregate = aggregates[key]

                aggregate["observations"] += len(values)
                aggregate["sum_change"] += values.sum()
                aggregate["up"] += (values > 0).sum()
                aggregate["down"] += (values < 0).sum()

        processed += len(ready)

        pending = combined.loc[
            ~ready_mask,
            [
                "instrument_id",
                "midprice",
                "book_imbalance_l1",
            ],
        ].copy()

        if chunk_number % 10 == 0:
            print(
                f"  Chunks: {chunk_number:,} | "
                f"Rows analyzed: {processed:,}"
            )

    rows = []
    date_label = path.stem.removeprefix("es_").removesuffix("_mbp10")

    for (horizon, bin_id), aggregate in sorted(aggregates.items()):
        observations = aggregate["observations"]

        rows.append(
            {
                "date": date_label,
                "horizon": horizon,
                "bin_left": BIN_EDGES[bin_id],
                "bin_right": BIN_EDGES[bin_id + 1],
                "observations": observations,
                "mean_future_change": (
                    aggregate["sum_change"] / observations
                ),
                "probability_up": aggregate["up"] / observations,
                "probability_down": aggregate["down"] / observations,
            }
        )

    print(f"Finished {date_label}: {processed:,} rows analyzed")
    return rows


def main() -> None:
    paths = sorted(RAW_DIR.glob("es_2026-08-*_mbp10.dbn"))

    if not paths:
        raise FileNotFoundError(f"No daily DBN files found in {RAW_DIR}")

    all_results = []

    for path in paths:
        all_results.extend(process_file(path))

    results = pd.DataFrame(all_results)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT_PATH, index=False)

    print(f"\nSaved results to {OUTPUT_PATH}")

    comparison = results[
        results["horizon"] == 50
    ].pivot(
        index=["bin_left", "bin_right"],
        columns="date",
        values="mean_future_change",
    )

    print("\n50-event mean future change by day:")
    print(comparison.to_string())


if __name__ == "__main__":
    main()