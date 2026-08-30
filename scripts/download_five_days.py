from pathlib import Path

import databento as db


DATASET = "GLBX.MDP3"
SCHEMA = "mbp-10"
SYMBOLS = ["ES.v.0"]
STYPE_IN = "continuous"

# ES regular U.S. session in August:
# 09:30–16:00 New York time = 13:30–20:00 UTC
SESSIONS = [
    ("2026-08-03T13:30:00Z", "2026-08-03T20:00:00Z", "2026-08-03"),
    ("2026-08-04T13:30:00Z", "2026-08-04T20:00:00Z", "2026-08-04"),
    ("2026-08-05T13:30:00Z", "2026-08-05T20:00:00Z", "2026-08-05"),
    ("2026-08-06T13:30:00Z", "2026-08-06T20:00:00Z", "2026-08-06"),
    ("2026-08-07T13:30:00Z", "2026-08-07T20:00:00Z", "2026-08-07"),
]

OUTPUT_DIR = Path("data/raw")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

client = db.Historical()


def make_request(start: str, end: str) -> dict:
    return {
        "dataset": DATASET,
        "schema": SCHEMA,
        "symbols": SYMBOLS,
        "stype_in": STYPE_IN,
        "start": start,
        "end": end,
    }


def main() -> None:
    requests = []
    total_cost = 0.0

    print("Estimating download costs...\n")

    for start, end, date_label in SESSIONS:
        output_path = OUTPUT_DIR / f"es_{date_label}_mbp10.dbn"

        # Do not accidentally purchase and download an existing day again.
        if output_path.exists():
            print(f"{date_label}: already exists — skipping")
            continue

        request = make_request(start, end)
        cost = client.metadata.get_cost(**request)

        print(f"{date_label}: ${cost:.4f}")
        total_cost += cost
        requests.append((request, output_path, date_label))

    if not requests:
        print("\nAll five files already exist.")
        return

    print(f"\nTotal estimated cost: ${total_cost:.4f}")

    confirmation = input(
        f"Download {len(requests)} remaining day(s)? [y/N]: "
    )

    if confirmation.strip().lower() != "y":
        raise SystemExit("Download cancelled.")

    for number, (request, output_path, date_label) in enumerate(
        requests,
        start=1,
    ):
        print(
            f"\nDownloading {date_label} "
            f"({number}/{len(requests)})..."
        )

        data = client.timeseries.get_range(**request)
        data.to_file(output_path)

        size_mb = output_path.stat().st_size / (1024**2)

        print(f"Saved: {output_path}")
        print(f"File size: {size_mb:,.1f} MB")

    print("\nAll requested downloads completed.")


if __name__ == "__main__":
    main()