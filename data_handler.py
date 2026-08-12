"""
DataHandler: feeds historical bars into the backtester one at a time,
mimicking how a live data feed would deliver bars in production.

This is the first component of the event-driven backtester:
    DataHandler -> Strategy -> Portfolio -> ExecutionHandler

Design note:
    We never expose the full DataFrame to the Strategy. Each call to
    update_bars() advances exactly one time step across all symbols.
    This structurally prevents look-ahead bias -- the Strategy can only
    ever see bars up to "now."
"""

from abc import ABC, abstractmethod
from pathlib import Path
import pandas as pd

from events import MarketEvent


class DataHandler(ABC):
    """Abstract base class. Any data source (Parquet, tick data, live feed)
    should implement this interface so the rest of the engine doesn't care
    where the data actually comes from."""

    @abstractmethod
    def get_latest_bar(self, symbol: str) -> pd.Series:
        """Return the most recent bar for a symbol."""
        raise NotImplementedError

    @abstractmethod
    def get_latest_bars(self, symbol: str, n: int = 1) -> pd.DataFrame:
        """Return the last n bars for a symbol (for indicators needing lookback)."""
        raise NotImplementedError

    @abstractmethod
    def update_bars(self) -> None:
        """Push the latest bar for all symbols forward by one time step.
        Sets self.continue_backtest = False when data is exhausted."""
        raise NotImplementedError


class HistoricParquetDataHandler(DataHandler):
    """Reads cached Parquet files (one per symbol) and streams bars
    chronologically, in lockstep across all symbols."""

    def __init__(self, data_dir: str, symbol_list: list[str], events: list):
        self.data_dir = Path(data_dir)
        self.symbol_list = symbol_list
        self.events = events  # shared event queue with the rest of the engine
        self.continue_backtest = True

        # symbol -> full DataFrame, indexed by date
        self.symbol_data: dict[str, pd.DataFrame] = {}
        # symbol -> list of bars "released" so far (grows as update_bars() is called)
        self.latest_symbol_data: dict[str, list] = {s: [] for s in symbol_list}

        self._load_data()
        self._combined_index = self._build_combined_index()
        self._current_idx = 0

    def _load_data(self) -> None:
        for symbol in self.symbol_list:
            path = self.data_dir / f"{symbol}.parquet"
            if not path.exists():
                raise FileNotFoundError(
                    f"No cached data for {symbol} at {path}. "
                    f"Run fetch_daily_data.py first."
                )
            df = pd.read_parquet(path)
            df = df.sort_index()
            self.symbol_data[symbol] = df

    def _build_combined_index(self) -> pd.DatetimeIndex:
        """Union of all trading dates across symbols, sorted.
        This is what update_bars() steps through."""
        all_dates = pd.Index([])
        for df in self.symbol_data.values():
            all_dates = all_dates.union(df.index)
        return all_dates.sort_values()

    def get_latest_bar(self, symbol: str) -> pd.Series:
        bars = self.latest_symbol_data[symbol]
        if not bars:
            raise ValueError(f"No bars released yet for {symbol}. Call update_bars() first.")
        return bars[-1]

    def get_latest_bars(self, symbol: str, n: int = 1) -> pd.DataFrame:
        bars = self.latest_symbol_data[symbol]
        if not bars:
            raise ValueError(f"No bars released yet for {symbol}. Call update_bars() first.")
        return pd.DataFrame(bars[-n:])

    def update_bars(self) -> None:
        """Advance one time step: release the next bar for every symbol
        that has data on this date."""
        if self._current_idx >= len(self._combined_index):
            self.continue_backtest = False
            return

        current_date = self._combined_index[self._current_idx]

        for symbol in self.symbol_list:
            df = self.symbol_data[symbol]
            if current_date in df.index:
                bar = df.loc[current_date].copy()
                bar.name = current_date
                self.latest_symbol_data[symbol].append(bar)
            # If a symbol has no data for this date (holiday gaps, IPO date,
            # etc.), we simply don't append -- get_latest_bar() will still
            # return its last known bar, which is the correct behavior.

        self._current_idx += 1
        self.events.append(MarketEvent())


if __name__ == "__main__":
    # Quick sanity check: step through a few bars and print them.
    event_queue: list = []
    handler = HistoricParquetDataHandler("data/daily", ["AAPL"], event_queue)
    for _ in range(3):
        handler.update_bars()
        print(handler.get_latest_bar("AAPL"))
        print(f"Events on queue: {event_queue}")
        event_queue.clear()
        print("---")