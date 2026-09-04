# ES Order Book Signals: From Predictability to Executability

This project studies whether short-horizon order book signals in E-mini S&P 500 (ES) futures can be converted into executable, after-cost trading profits.

The central finding is negative but useful: Level 1 book imbalance has a strong monotonic relationship with subsequent price changes in this sample, but the signal is not large or stable enough to overcome the spread, fees, fill risk, and adverse selection under the strategies tested. The project therefore separates **statistical predictability** from **economic tradability** instead of treating directional accuracy as evidence of a profitable strategy.

## Project status

The directional and queue-aware studies are complete. They include:

- Multi-day MBP-10 data validation
- Order book and order-flow feature engineering
- Chronological training, validation, and development splits
- Aggressive and passive execution formulations
- Linear and nonlinear models
- Event-count and clock-time prediction horizons
- Explicit transaction costs
- Diagnosis and removal of a wide-spread compression artifact
- Conservative passive-fill simulation using observed trade volume
- Fill-conditioned markouts and queue-state filtering
- Out-of-sample evaluation of two-sided and selective quoting

Both the directional strategy and the simple queue-aware market-making strategy are rejected under the tested specifications.

## Data

- Instrument: E-mini S&P 500 futures (ES)
- Schema: market by price, 10 levels (MBP-10)
- Source format: Databento DBN
- Dates: August 3–7, 2026
- Valid book events: approximately 36.3 million
- Tick size: 0.25 index points
- Tick value: $12.50 per contract
- Assumed round-trip fees: $6.00, or 0.48 ticks

Each raw file contains one instrument. Records with crossed books, missing best quotes, or nonpositive best-level sizes are removed. Model rows are sampled only after features and targets are calculated on the full event stream.

Raw and derived market data are not committed to the repository.

## Experimental split

| Purpose | Dates | Directional study | Queue-aware study |
|---|---|---|---|
| Training | August 3–5 | Fit model parameters | Select the quote filter |
| Validation | August 6 | Select model configuration and cutoff | Test the fixed quote filter |
| Development evaluation | August 7 | Check transfer to the next day | Check transfer to the next day |

August 7 has been inspected repeatedly during development and is therefore **not** treated as a final untouched test set. A future confirmatory study would require new dates and a locked specification.

## Directional study

### Features

The directional models use information available at the decision event:

| Category | Features |
|---|---|
| Book imbalance | Level 1, Level 10, and depth-weighted imbalance |
| Displayed depth | Log Level 1 and Level 10 depth |
| Order flow | Normalized OFI over 20 and 100 events |
| Trades | Signed trade-volume imbalance over 100 events |
| Price dynamics | 10- and 50-event returns; 100-event volatility |
| Market state | Spread in ticks and 100-event event rate |

In the Ridge model, Level 1 imbalance was consistently the dominant standardized feature. Its predictive contribution did not, however, imply positive net P&L.

### Targets

The passive directional targets are defined as:

```text
long gross P&L  = future bid - current bid
short gross P&L = current ask - future ask
```

Prices are expressed in ticks. These targets represent a passive entry at the current best quote followed by an aggressive liquidation at the future best quote.

Two horizon families are evaluated:

- Event horizons: 250, 500, 1,000, and 2,500 valid events
- Clock-time horizons: 1, 2, 5, and 10 seconds

These tests initially assume an immediate passive fill. This is deliberately optimistic: queue position, latency, missed fills, and fill-conditioned adverse selection can only make the strategy less attractive.

### 1. Imbalance predicts short-horizon direction

At a 50-event horizon, mean future price changes increased monotonically across Level 1 imbalance deciles. The lowest decile produced approximately -0.39 ticks, while the highest produced approximately +0.39 ticks. The relationship appeared on each of the five days.

This established statistical predictability, but not profitability.

### 2. Aggressive execution loses money

A simple strategy crossed the spread when absolute Level 1 imbalance exceeded a threshold. The selected 0.9 threshold and 250-event horizon produced approximately:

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

A fixed, regularized histogram gradient-boosting model was evaluated across event horizons.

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

At the 1-second horizon, realized gross P&L was approximately 0.42 ticks per selected trade, below the 0.48-tick fee even before realistic fill costs.

## Queue-aware market-making study

This study asks a different question from the rejected directional strategy:

> Can a two-sided passive strategy capture enough of a one-tick spread to offset fees, fill risk, inventory risk, and adverse selection?

### Conservative fill approximation

Each sampled decision places hypothetical one-lot orders at both current best quotes. For each side, the simulation:

1. Treats displayed size at the order price as queue ahead.
2. Counts only observed trades at that price as queue depletion.
3. Does not assume that cancellations occurred ahead of the simulated order.
4. Cancels after five seconds or when the relevant best quote changes.
5. Records fill probability, time to fill, and direction-adjusted midprice markouts 1, 5, and 10 seconds after a fill.

Ignoring cancellations ahead makes the fill rule conservative. MBP-10 data do not identify individual orders, however, so exact queue position cannot be reconstructed.

The simulation sampled 32,591 two-sided decisions across the five days, representing 65,182 hypothetical individual orders.

### Unconditional fill results

| Metric | Five-day result |
|---|---:|
| Bid fill rate | 9.51% |
| Ask fill rate | 9.07% |
| At least one side filled | 18.37% of decisions |
| Exactly one side filled | 18.17% of decisions |
| Both sides filled | 0.21% of decisions |
| Neither side filled | 81.63% of decisions |

Only 67 decisions filled both sides. A completed one-tick cycle earns 0.52 ticks after the assumed 0.48-tick round-trip fee, but those rare completed cycles cannot be evaluated separately from the much larger number of one-sided fills and their inventory exposure.

Across all 6,055 fills, the approximate direction-adjusted gross markouts were:

| Markout horizon | Gross ticks per fill |
|---:|---:|
| 1 second | -0.055 |
| 5 seconds | -0.024 |
| 10 seconds | -0.080 |

These markouts are negative before fees. They also value liquidation at the future midpoint, which is more favorable than an immediately executable exit.

### Adverse selection

For a bid, direction-adjusted imbalance equals Level 1 imbalance. For an ask, its sign is reversed. Positive values therefore indicate that the visible book points in a direction favorable to the hypothetical order.

The fill probability moved in the opposite direction from quote desirability:

- Highly unfavorable quotes filled approximately 28% to 33% of the time.
- Highly favorable quotes filled approximately 0.3% to 1.0% of the time.

The favorable side often moved away without filling, while the unfavorable side was much more likely to execute. This is the central adverse-selection problem faced by the passive strategy.

### Selective quoting test

A simple policy grid combined minimum direction-adjusted Level 1 imbalance with maximum initial queue-size and order-count quantiles.

The rule was selected using August 3–5 only. It required at least 200 training fills and was then applied unchanged to August 6 and August 7. Each nonfill received zero value; each fill received its five-second midpoint markout minus the 0.48-tick fee.

The selected rule required nonnegative direction-adjusted imbalance and queue size and count no higher than their 75th-percentile training cutoffs.

| Split | Fills | Gross markout per fill | Net markout per fill | Upper-bound ticks per quote |
|---|---:|---:|---:|---:|
| Training, August 3–5 | 208 | +0.1875 | -0.2925 | -0.0066 |
| Validation, August 6 | 69 | -0.4710 | -0.9510 | -0.0110 |
| Development, August 7 | 65 | -0.4769 | -0.9569 | -0.0117 |

The rule lost money even in training after fees and deteriorated sharply on both unseen days. Since the screen assumes midpoint liquidation and assigns no cost to unfilled orders, a realistic inventory backtest would not improve this conclusion.

### Queue-study conclusion

Unconditional two-sided quoting and the tested imbalance-and-queue filter both fail. The result should not be interpreted as evidence that market making is impossible in ES. It shows that this strategy specification does not survive conservative fill modeling and out-of-sample adverse-selection tests using aggregated MBP-10 data.

## Controls and limitations

- Chronological rather than random data splits
- Training-only feature scaling for Ridge regression
- One-tick-spread filtering for the final passive tests
- At least 200 validation trades in directional horizon comparisons
- Non-overlapping directional positions measured in events or elapsed time
- Explicit $6 round-trip fees
- Separate reporting of predicted gross, realized gross, and realized net P&L
- Training-only selection of the queue-aware quote filter
- No retuning of that filter on August 6 or August 7

The queue-aware experiment has additional limitations:

- Quote decisions are sampled and may overlap, so reported totals are not strategy equity curves.
- Midpoint liquidation is an optimistic diagnostic rather than an executable exit.
- MBP-10 does not reveal order-level queue position or which cancellations occurred ahead of the simulated order.
- The conservative queue rule may undercount fills by ignoring cancellations ahead.
- The five-day sample supports development and rejection of these specifications, not a broad claim about every market regime.

## Conclusion

The study demonstrates a recurring market-microstructure distinction:

> A feature can predict the direction of the next price change without supporting a profitable trading strategy.

Book imbalance and order flow contain short-horizon information in this dataset. That information is nevertheless too small and unstable to monetize through the tested aggressive, one-sided passive, or queue-filtered quoting rules after costs.

The queue-aware results also illustrate why passive execution cannot be modeled as guaranteed spread capture. Favorable quotes rarely filled, while fills concentrated on the side exposed to adverse price movement.

Both the directional hypothesis and the simple queue-aware market-making hypothesis are therefore rejected for the current dataset and execution assumptions. Further tuning on the same five dates would create additional selection bias without addressing the underlying economics.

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

Build the conservative passive-fill outcomes:

```bash
python scripts/build_passive_fill_dataset.py \
    --dates \
    2026-08-03 \
    2026-08-04 \
    2026-08-05 \
    2026-08-06 \
    2026-08-07 \
    --overwrite
```

Run the state-conditioned fill analysis:

```bash
python scripts/analyze_passive_fill_outcomes.py \
    --markout-seconds 5
```

Generated CSV results are written to `results/`. Fill-outcome Parquet files are written to `data/fills/`. Reproducible serialized models are written to `models/` and are not intended for version control.

## Disclaimer

This repository is an educational market-microstructure research project. It is not investment advice, and the reported simulations are not live-trading results.
