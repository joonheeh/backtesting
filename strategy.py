"""
Pairs trading strategy: bets on mean reversion of the price spread between
two correlated symbols.

Note on terminology: this is statistical arbitrage, not true arbitrage.
True arbitrage is risk-free (same asset, two prices, simultaneous trade).
Pairs trading carries real risk -- the spread can keep diverging instead
of reverting. That risk is the actual thing this strategy has to manage.

Mechanics:
    1. Track spread = log(price_A) - log(price_B) over a rolling lookback window.
    2. Compute the z-score of the current spread vs. its rolling mean/std.
    3. If z-score exceeds +entry_z: spread is unusually wide -> short A, long B.
       If z-score is below -entry_z: spread is unusually narrow -> long A, short B.
    4. Exit both legs when the z-score reverts back across exit_z (default 0).

Using log prices instead of raw prices keeps the spread symmetric --
a doubling in A and a halving in B move the spread by the same magnitude
in either direction, which isn't true with raw price differences.
"""

import numpy as np
from events import SignalEvent


class PairsTradingStrategy:
    def __init__(
        self,
        bars,              # DataHandler instance
        events: list,       # shared event queue
        symbol_a: str,
        symbol_b: str,
        lookback: int = 20,
        entry_z: float = 2.0,
        exit_z: float = 0.0,
    ):
        self.bars = bars
        self.events = events
        self.symbol_a = symbol_a
        self.symbol_b = symbol_b
        self.lookback = lookback
        self.entry_z = entry_z
        self.exit_z = exit_z

        # position state: 'FLAT', 'LONG_SPREAD' (long A / short B),
        # or 'SHORT_SPREAD' (short A / long B)
        self.position_state = "FLAT"

    def calculate_signals(self, event) -> None:
        """Called on every MarketEvent. Computes the current z-score and
        emits SignalEvents if an entry or exit condition is triggered."""
        if event.type != "MARKET":
            return

        try:
            bars_a = self.bars.get_latest_bars(self.symbol_a, n=self.lookback)
            bars_b = self.bars.get_latest_bars(self.symbol_b, n=self.lookback)
        except ValueError:
            return  # not enough bars released yet

        if len(bars_a) < self.lookback or len(bars_b) < self.lookback:
            return  # still warming up

        spread = np.log(bars_a["close"].values) - np.log(bars_b["close"].values)
        current_z = (spread[-1] - spread.mean()) / spread.std()
        current_dt = bars_a.index[-1]

        if self.position_state == "FLAT":
            if current_z > self.entry_z:
                self._enter_short_spread(current_dt, current_z)
            elif current_z < -self.entry_z:
                self._enter_long_spread(current_dt, current_z)

        elif self.position_state == "SHORT_SPREAD" and current_z <= self.exit_z:
            self._exit(current_dt, current_z)

        elif self.position_state == "LONG_SPREAD" and current_z >= self.exit_z:
            self._exit(current_dt, current_z)

    def _enter_long_spread(self, dt, z) -> None:
        """Spread unusually narrow/negative -> bet it widens: long A, short B."""
        self.events.append(SignalEvent(self.symbol_a, dt, "LONG", strength=abs(z)))
        self.events.append(SignalEvent(self.symbol_b, dt, "SHORT", strength=abs(z)))
        self.position_state = "LONG_SPREAD"

    def _enter_short_spread(self, dt, z) -> None:
        """Spread unusually wide/positive -> bet it narrows: short A, long B."""
        self.events.append(SignalEvent(self.symbol_a, dt, "SHORT", strength=abs(z)))
        self.events.append(SignalEvent(self.symbol_b, dt, "LONG", strength=abs(z)))
        self.position_state = "SHORT_SPREAD"

    def _exit(self, dt, z) -> None:
        self.events.append(SignalEvent(self.symbol_a, dt, "EXIT"))
        self.events.append(SignalEvent(self.symbol_b, dt, "EXIT"))
        self.position_state = "FLAT"


if __name__ == "__main__":
    from data_handler import HistoricParquetDataHandler

    event_queue: list = []
    bars = HistoricParquetDataHandler("data/daily", ["AAPL", "MSFT"], event_queue)
    strategy = PairsTradingStrategy(bars, event_queue, "AAPL", "MSFT", lookback=20)

    # Step through the whole dataset and print any signals generated.
    while bars.continue_backtest:
        bars.update_bars()
        while event_queue:
            event = event_queue.pop(0)
            if event.type == "MARKET":
                strategy.calculate_signals(event)
            elif event.type == "SIGNAL":
                print(event)