from pathlib import Path

import databento as db


DATASET = "GLBX.MDP3"
SCHEMA = "mbp-10"

# Volume-ranked front ES futures contract
SYMBOLS = ["ES.v.0"]
STYPE_IN = "continuous"

# Ten minutes during the US trading session
START = "2026-08-03T14:30:00Z"
END = "2026-08-03T14:40:00Z"

OUTPUT_DIR = Path("data/raw")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

client = db.Historical()

request = {
    "dataset": DATASET,
    "schema": SCHEMA,
    "symbols": SYMBOLS,
    "stype_in": STYPE_IN,
    "start": START,
    "end": END,
}

# Checking the price does not download or bill for the data.
cost = client.metadata.get_cost(**request)
print(f"Estimated cost: ${cost:.4f}")

confirmation = input("Download this data? [y/N]: ")
if confirmation.lower() != "y":
    raise SystemExit("Download cancelled.")

data = client.timeseries.get_range(**request)

dbn_path = OUTPUT_DIR / "es_mbp10_sample.dbn"
parquet_path = OUTPUT_DIR / "es_mbp10_sample.parquet"

data.to_file(dbn_path)
data.to_parquet(parquet_path)

print(f"Saved DBN: {dbn_path}")
print(f"Saved Parquet: {parquet_path}")

df = data.to_df()

print("\nShape:")
print(df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nFirst five records:")
print(df.head())