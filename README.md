# ES Order Book Imbalance: From Predictability to Executability

This project studies whether short-horizon order book signals in E-mini S&P 500 (ES) futures can be converted into executable, after-cost trading profits.

The central finding is negative but useful: Level 1 book imbalance has a strong monotonic relationship with subsequent price changes in this sample, but the signal is not large or stable enough to overcome the spread, fees, and execution constraints under the strategies tested. The project therefore separates **statistical predictability** from **economic tradability** instead of treating directional accuracy as evidence of a profitable strategy.

## Project status

The directional imbalance study is complete. It includes:

- Multi-day MBP-10 data validation
- Order book and order-flow feature engineering
- Chronological training, validation, and development splits
- Aggressive and passive execution formulations
- Linear and nonlinear models
- Event-count and clock-time prediction horizons
- Explicit transaction costs and non-overlapping trades
- Diagnosis and removal of a wide-spread compression artifact

The next planned phase is a separate queue-aware, two-sided market-making study. It is not intended to rescue the rejected directional strategy.

## Data

- Instrument: E-mini S&P 500 futures (ES)
- Schema: market by price, 10 levels (MBP-10)
- Source format: Databento DBN
- Dates: August 3–7, 2026
- Valid book events: approximately 36.3 million
- Tick size: 0.25 index points
- Tick value: $12.50 per contract
- Assumed round-trip fees: $6.00, or 0.48 ticks

Each raw file contains one instrument. Records with crossed books, missing best quotes, or nonpositive best-level sizes are removed. Model rows are sampled every 50 valid events after features and targets are calculated on the full event stream.

Raw and derived market data are not committed to the repository.

## Experimental split

| Purpose | Dates | Use |
|---|---|---|
| Training | August 3–5 | Fit model parameters |
| Validation | August 6 | Select model configuration and trading cutoff |
| Development evaluation | August 7 | Check whether the selected configuration transfers to the next day |

August 7 has been inspected repeatedly during development and is therefore **not** treated as a final untouched test set. A future confirmatory study would require new dates and a locked specification.

## Features

The model uses information available at the decision event:

| Category | Features |
|---|---|
| Book imbalance | Level 1, Level 10, and depth-weighted imbalance |
| Displayed depth | Log Level 1 and Level 10 depth |
| Order flow | Normalized OFI over 20 and 100 events |
| Trades | Signed trade-volume imbalance over 100 events |
| Price dynamics | 10- and 50-event returns; 100-event volatility |
| Market state | Spread in ticks and 100-event event rate |

In the Ridge model, Level 1 imbalance was consistently the dominant standardized feature. Its predictive contribution did not, however, imply positive net P&L.

## Targets

The passive directional targets are defined as:

```text
long gross P&L  = future bid - current bid
short gross P&L = current ask - future ask
```

Prices are expressed in ticks. These targets represent a passive entry at the current best quote followed by an aggressive liquidation at the future best quote.

Two horizon families are evaluated:

- Event horizons: 250, 500, 1,000, and 2,500 valid events
- Clock-time horizons: 1, 2, 5, and 10 seconds

For a clock-time target, the future quote is the first valid book state at or after the requested horizon. Targets never cross daily file boundaries.

The passive tests assume an immediate fill at the current quote. This is deliberately optimistic: queue position, latency, missed fills, and fill-conditioned adverse selection can only make the current strategy less attractive.

## Research progression

### 1. Imbalance predicts short-horizon direction

At a 50-event horizon, mean future price changes increased monotonically across Level 1 imbalance deciles. The lowest decile produced approximately -0.39 ticks, while the highest produced approximately +0.39 ticks. The relationship appeared on each of the five days.

This established statistical predictability, but not profitability.

### 2. Aggressive execution loses money

A simple strategy crossed the spread when absolute Level 1 imbalance exceeded a threshold. Thresholds from 0.6 to 0.9 and horizons from 10 to 250 events were evaluated chronologically.

The selected 0.9 threshold and 250-event horizon produced approximately:

- -0.61 ticks per trade before the $6 round-trip fee on August 7
- -1.09 ticks per trade after the fee

The directional response was too small to overcome aggressive execution costs.

### 3. Apparent passive profitability came from wide spreads

The first cost-aware Ridge model appeared profitable when all spreads were included:

- Validation: +0.46 net ticks per trade
- Development: +0.41 net ticks per trade

The positive coefficient on `spread_ticks` revealed that the model was exploiting temporary spreads wider than one tick. It effectively assumed an immediate passive fill at a distant quote and then benefited from spread compression.

After restricting the dataset to one-tick spreads, the Ridge result became:

- Validation: -0.02 net ticks per trade
- Development: -0.15 net ticks per trade

The original profit was therefore an execution artifact rather than a credible trading edge.

### 4. Nonlinear event-horizon models do not produce a stable edge

A fixed, regularized histogram gradient-boosting model was evaluated across event horizons. The table reports the best validation-eligible safety margin for each horizon.

| Horizon | Validation trades | Validation net ticks/trade | Development net ticks/trade |
|---:|---:|---:|---:|
| 250 events | 253 | +0.0338 | -0.0497 |
| 500 events | 376 | -0.0332 | -0.0467 |
| 1,000 events | 1,747 | -0.1074 | -0.0667 |
| 2,500 events | 2,280 | -0.0353 | +0.0222 |

No horizon was positive on both validation and development data. The small positive results reversed sign across days and had no margin for queue or latency effects.

### 5. Clock-time horizons also fail validation

Clock-time targets were introduced because a fixed number of events corresponds to different elapsed times in active and quiet markets.

| Horizon | Safety margin | Validation trades | Validation net ticks/trade | Development net ticks/trade |
|---:|---:|---:|---:|---:|
| 1 second | 0.00 | 1,174 | -0.0550 | -0.0619 |
| 2 seconds | 0.05 | 1,444 | -0.1012 | -0.0750 |
| 5 seconds | 0.00 | 2,862 | -0.1107 | -0.1743 |
| 10 seconds | 0.50 | 587 | -0.0745 | +0.1179 |

Every clock-time horizon lost money on validation. The positive 10-second development result does not constitute evidence of an edge: its validation result was negative, its overall R-squared was negative, and its high-tail predictions were poorly calibrated.

At the 1-second horizon, realized gross P&L was approximately 0.42 ticks per selected trade, below the 0.48-tick fee even before realistic fill costs. This corresponds to a break-even round-trip fee of roughly $5.25 under the immediate-fill assumption.

## Backtest controls

The experiments use the following safeguards:

- Chronological rather than random data splits
- Training-only feature scaling for Ridge regression
- Hyperparameter and cutoff selection on August 6
- One-tick-spread filtering for the final passive tests
- At least 200 validation trades in horizon comparisons
- Non-overlapping positions measured in either events or elapsed time
- Explicit $6 round-trip fees
- Separate reporting of predicted gross, realized gross, and realized net P&L
- No queue simulation when the immediate-fill benchmark is already negative

## Conclusion

The study demonstrates a recurring market-microstructure distinction:

> A feature can predict the direction of the next price change without supporting a profitable trading strategy.

Book imbalance and order flow contain short-horizon information in this dataset. That information is nevertheless too small and unstable to monetize through the tested aggressive or one-sided passive entry rules after costs. Increasing model complexity and changing the horizon definition did not resolve the economic limitation.

The directional hypothesis is therefore rejected for the current dataset and execution assumptions. Further tuning on the same five dates would create additional selection bias without addressing the underlying economics.

## Reproduction

Create and activate an environment, then install the project dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Place the raw DBN files in `data/raw` using names of the form:

```text
es_2026-08-03_mbp10.dbn
```

Build the model-ready feature and target datasets:

```bash
python scripts/build_model_dataset.py --overwrite
```

Run the principal passive-model experiments:

```bash
python scripts/train_passive_model.py \
    --round-trip-fees-usd 6.00

python scripts/train_passive_gbm.py \
    --round-trip-fees-usd 6.00

python scripts/compare_passive_horizons.py \
    --round-trip-fees-usd 6.00

python scripts/compare_passive_time_horizons.py \
    --round-trip-fees-usd 6.00
```

Generated CSV results are written to `results/`. Reproducible serialized models are written to `models/` and are not intended for version control.

## Next phase: queue-aware market making

The next research question is different from the rejected directional strategy:

> Can a two-sided passive strategy capture enough of a one-tick spread to offset fees, fill risk, inventory risk, and adverse selection?

The planned first step is a conservative fill-outcome dataset:

1. Simulate a one-lot order at the current best bid or ask.
2. Treat displayed size at that price as queue ahead.
3. Count only observed trades at the order price as queue depletion.
4. Do not assume cancellations occurred ahead of the simulated order.
5. Cancel the order after a fixed lifetime or when its quote becomes invalid.
6. Record fill probability, time to fill, and post-fill midprice markouts.
7. Evaluate unconditional execution economics before training another predictive model.

MBP-10 data do not identify individual orders, so queue position can only be approximated. Results from this phase will be labeled accordingly.

## Disclaimer

This repository is an educational market-microstructure research project. It is not investment advice, and the reported simulations are not live-trading results.
