"""
Event classes for the backtester.

Architecture: DataHandler -> [MarketEvent] -> Strategy -> [SignalEvent] ->
              Portfolio -> [OrderEvent] -> ExecutionHandler -> [FillEvent] -> Portfolio

Each component only reacts to events, and only produces the next event type
in the chain. This decoupling is what lets you swap out, e.g., the Strategy
without touching the Portfolio or ExecutionHandler.
"""


class Event:
    """Base class. All events must have a `type` attribute."""
    pass


class MarketEvent(Event):
    """Emitted by DataHandler when new bars are available for all symbols."""
    def __init__(self):
        self.type = "MARKET"


class SignalEvent(Event):
    """Emitted by Strategy when it wants to enter or exit a position.

    signal_type: 'LONG', 'SHORT', or 'EXIT'
    strength: optional sizing hint (e.g. z-score magnitude), default 1.0
    """
    def __init__(self, symbol: str, datetime, signal_type: str, strength: float = 1.0):
        self.type = "SIGNAL"
        self.symbol = symbol
        self.datetime = datetime
        self.signal_type = signal_type
        self.strength = strength

    def __repr__(self):
        return f"SignalEvent({self.symbol}, {self.signal_type}, strength={self.strength:.2f})"