"""Core type definitions for the trading desk."""

from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Literal
import pandas as pd
import numpy as np


class Side(str, Enum):
    LONG = "long"
    SHORT = "short"
    FLAT = "flat"


class SignalType(str, Enum):
    BUY = "buy"
    SELL = "sell"
    HOLD = "hold"


class OrderStatus(str, Enum):
    PENDING = "pending"
    FILLED = "filled"
    REJECTED = "rejected"
    CANCELLED = "cancelled"


class OrderSide(str, Enum):
    BUY = "buy"
    SELL = "sell"


@dataclass(frozen=True, slots=True)
class Candle:
    """Immutable OHLCV candle."""
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float

    def to_dict(self) -> dict:
        return {
            "timestamp": self.timestamp.isoformat(),
            "open": self.open,
            "high": self.high,
            "low": self.low,
            "close": self.close,
            "volume": self.volume,
        }

    @classmethod
    def from_dict(cls, d: dict) -> Candle:
        return cls(
            timestamp=datetime.fromisoformat(d["timestamp"]),
            open=d["open"],
            high=d["high"],
            low=d["low"],
            close=d["close"],
            volume=d["volume"],
        )


@dataclass(frozen=True, slots=True)
class Signal:
    """Trading signal generated at candle close."""
    timestamp: datetime
    symbol: str
    signal_type: SignalType
    price: float
    reason: str
    metadata: dict = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Order:
    """Order placed at next open after signal."""
    id: str
    timestamp: datetime
    symbol: str
    side: OrderSide
    quantity: float
    price: float
    signal_timestamp: datetime
    signal_reason: str
    status: OrderStatus = OrderStatus.PENDING
    fill_price: float | None = None
    fill_timestamp: datetime | None = None
    commission: float = 0.0
    slippage: float = 0.0


@dataclass(frozen=True, slots=True)
class Position:
    """Open position."""
    id: str
    symbol: str
    side: Side
    entry_price: float
    entry_timestamp: datetime
    quantity: float
    entry_order_id: str
    current_price: float = 0.0
    unrealized_pnl: float = 0.0


@dataclass(frozen=True, slots=True)
class Trade:
    """Completed trade (round trip)."""
    id: str
    symbol: str
    side: Side
    entry_price: float
    entry_timestamp: datetime
    exit_price: float
    exit_timestamp: datetime
    quantity: float
    entry_order_id: str
    exit_order_id: str
    entry_commission: float
    exit_commission: float
    entry_slippage: float
    exit_slippage: float
    entry_reason: str
    exit_reason: str
    gross_pnl: float
    net_pnl: float

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "symbol": self.symbol,
            "side": self.side.value,
            "entry_price": self.entry_price,
            "entry_timestamp": self.entry_timestamp.isoformat(),
            "exit_price": self.exit_price,
            "exit_timestamp": self.exit_timestamp.isoformat(),
            "quantity": self.quantity,
            "entry_commission": self.entry_commission,
            "exit_commission": self.exit_commission,
            "entry_slippage": self.entry_slippage,
            "exit_slippage": self.exit_slippage,
            "entry_reason": self.entry_reason,
            "exit_reason": self.exit_reason,
            "gross_pnl": self.gross_pnl,
            "net_pnl": self.net_pnl,
        }


@dataclass(frozen=True, slots=True)
class EquityPoint:
    """Equity curve point."""
    timestamp: datetime
    equity: float
    cash: float
    positions_value: float
    drawdown: float


@dataclass(frozen=True, slots=True)
class BacktestConfig:
    """Backtest configuration."""
    initial_capital: float = 10_000.0
    position_cap_pct: float = 0.25
    commission_bps: float = 10.0
    slippage_bps: float = 5.0
    symbol: str = "SPY"
    start_date: str = "2020-01-01"
    end_date: str = "2024-12-31"
    train_split: float = 0.7

    def __post_init__(self):
        if not 0 < self.position_cap_pct <= 1:
            raise ValueError("position_cap_pct must be in (0, 1]")
        if self.commission_bps < 0 or self.slippage_bps < 0:
            raise ValueError("Fees must be non-negative")


@dataclass(frozen=True, slots=True)
class DatasetInfo:
    """Metadata about the loaded dataset."""
    symbol: str
    source: str
    start_date: datetime
    end_date: datetime
    n_candles: int
    frequency: str
    dataset_id: str
    missing_sessions: list[datetime] = field(default_factory=list)
    duplicate_timestamps: int = 0
    incomplete_bars: int = 0


@dataclass(frozen=True, slots=True)
class BacktestResult:
    """Complete backtest result."""
    config: BacktestConfig
    dataset_info: DatasetInfo
    trades: list[Trade]
    equity_curve: list[EquityPoint]
    open_positions: list[Position]
    rejected_orders: list[Order]
    metrics: dict
    train_metrics: dict
    test_metrics: dict