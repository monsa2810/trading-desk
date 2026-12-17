"""Unit tests for core types."""

import pytest
from datetime import datetime
from src.core.types import (
    Candle, Signal, Order, Position, Trade, EquityPoint,
    BacktestConfig, DatasetInfo, BacktestResult,
    Side, SignalType, OrderSide, OrderStatus,
)


def test_candle_creation():
    """Test candle creation and serialization."""
    c = Candle(
        timestamp=datetime(2020, 1, 1, 12, 0),
        open=100.0,
        high=105.0,
        low=99.0,
        close=103.0,
        volume=1000000,
    )
    assert c.open == 100.0
    assert c.high == 105.0
    assert c.low == 99.0
    assert c.close == 103.0
    
    # Test round-trip
    d = c.to_dict()
    c2 = Candle.from_dict(d)
    assert c2.open == c.open
    assert c2.timestamp == c.timestamp


def test_backtest_config_defaults():
    """Test default config values."""
    config = BacktestConfig()
    assert config.initial_capital == 10_000.0
    assert config.position_cap_pct == 0.25
    assert config.commission_bps == 10.0
    assert config.slippage_bps == 5.0
    assert config.symbol == "SPY"


def test_backtest_config_validation():
    """Test config validation."""
    with pytest.raises(ValueError):
        BacktestConfig(position_cap_pct=0.0)
    with pytest.raises(ValueError):
        BacktestConfig(position_cap_pct=1.5)
    with pytest.raises(ValueError):
        BacktestConfig(commission_bps=-1)
    with pytest.raises(ValueError):
        BacktestConfig(slippage_bps=-1)


def test_signal_types():
    """Test signal type enum."""
    assert SignalType.BUY.value == "buy"
    assert SignalType.SELL.value == "sell"
    assert SignalType.HOLD.value == "hold"


def test_side_enum():
    """Test side enum."""
    assert Side.LONG.value == "long"
    assert Side.SHORT.value == "short"
    assert Side.FLAT.value == "flat"


def test_order_status():
    """Test order status enum."""
    assert OrderStatus.PENDING.value == "pending"
    assert OrderStatus.FILLED.value == "filled"
    assert OrderStatus.REJECTED.value == "rejected"
    assert OrderStatus.CANCELLED.value == "cancelled"


def test_trade_to_dict():
    """Test trade serialization."""
    trade = Trade(
        id="t1",
        symbol="SPY",
        side=Side.LONG,
        entry_price=100.0,
        entry_timestamp=datetime(2020, 1, 1),
        exit_price=105.0,
        exit_timestamp=datetime(2020, 1, 5),
        quantity=10.0,
        entry_order_id="o1",
        exit_order_id="o2",
        entry_commission=1.0,
        exit_commission=1.0,
        entry_slippage=0.5,
        exit_slippage=0.5,
        entry_reason="SMA cross",
        exit_reason="SMA cross down",
        gross_pnl=50.0,
        net_pnl=47.0,
    )
    d = trade.to_dict()
    assert d["id"] == "t1"
    assert d["symbol"] == "SPY"
    assert d["side"] == "long"
    assert d["net_pnl"] == 47.0


def test_dataset_info():
    """Test dataset info creation."""
    info = DatasetInfo(
        symbol="SPY",
        source="yfinance",
        start_date=datetime(2020, 1, 1),
        end_date=datetime(2024, 12, 31),
        n_candles=1000,
        frequency="1d",
        dataset_id="abc123",
    )
    assert info.symbol == "SPY"
    assert info.n_candles == 1000


if __name__ == "__main__":
    pytest.main([__file__, "-v"])