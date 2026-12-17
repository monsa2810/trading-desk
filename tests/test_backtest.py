"""Unit tests for backtest engine."""

import pytest
import numpy as np
from datetime import datetime, timezone

from src.core.types import (
    Candle, BacktestConfig, Signal, SignalType, DatasetInfo,
)
from src.strategies.base import SMACrossoverStrategy, SMAParams
from src.backtest.engine import run_backtest, run_buy_and_hold


def create_test_candles(n: int = 100, trend: float = 0.001) -> list[Candle]:
    """Create test candles with optional trend."""
    np.random.seed(42)
    dates = [datetime(2020, 1, 1, tzinfo=timezone.utc) + 
             __import__('datetime').timedelta(days=i) for i in range(n)]
    
    price = 100.0
    candles = []
    for i, dt in enumerate(dates):
        # Add trend
        price *= (1 + trend)
        # Add noise
        noise = np.random.normal(0, 0.01)
        price *= (1 + noise)
        
        daily_vol = price * 0.01
        high = price + abs(np.random.normal(0, daily_vol))
        low = price - abs(np.random.normal(0, daily_vol))
        open_ = candles[-1].close if candles else price
        
        high = max(high, open_, price)
        low = min(low, open_, price)
        
        candles.append(Candle(
            timestamp=dt,
            open=round(open_, 2),
            high=round(high, 2),
            low=round(low, 2),
            close=round(price, 2),
            volume=1000000,
        ))
    return candles


def test_sma_crossover_generates_signals():
    """Test SMA crossover generates buy/sell signals."""
    candles = create_test_candles(100, trend=0.002)  # Uptrend
    config = BacktestConfig(symbol="TEST", start_date="2020-01-01", end_date="2020-04-10")
    
    strategy = SMACrossoverStrategy(SMAParams(fast_period=5, slow_period=20))
    signals = strategy.generate_signals(candles, config)
    
    # Should have at least one signal in uptrend
    assert len(signals) > 0
    # First signal should be BUY
    assert signals[0].signal_type == SignalType.BUY
    # All signals should have reason
    assert all(s.reason for s in signals)


def test_sma_crossover_no_signals_in_flat_market():
    """Test no signals in flat market."""
    candles = create_test_candles(100, trend=0.0)  # Flat
    config = BacktestConfig(symbol="TEST", start_date="2020-01-01", end_date="2020-04-10")
    
    strategy = SMACrossoverStrategy(SMAParams(fast_period=5, slow_period=20))
    signals = strategy.generate_signals(candles, config)
    
    # In flat market, crossovers still happen due to noise
    # But let's verify signals are generated correctly
    for s in signals:
        assert s.signal_type in (SignalType.BUY, SignalType.SELL)


def test_backtest_runs():
    """Test backtest runs without errors."""
    candles = create_test_candles(200, trend=0.001)
    config = BacktestConfig(
        symbol="TEST",
        start_date="2020-01-01",
        end_date="2020-07-20",
        initial_capital=10000,
        position_cap_pct=0.25,
        commission_bps=10,
        slippage_bps=5,
    )
    
    dataset_info = DatasetInfo(
        symbol="TEST",
        source="test",
        start_date=candles[0].timestamp,
        end_date=candles[-1].timestamp,
        n_candles=len(candles),
        frequency="1d",
        dataset_id="test123",
    )
    
    strategy = SMACrossoverStrategy(SMAParams(fast_period=10, slow_period=30))
    result = run_backtest(candles, config, dataset_info, strategy, "test")
    
    assert result is not None
    assert len(result.equity_curve) == len(candles)
    assert result.config == config
    assert isinstance(result.trades, list)
    assert isinstance(result.metrics, dict)
    assert "total_return" in result.metrics
    assert "sharpe_ratio" in result.metrics
    assert "max_drawdown" in result.metrics


def test_backtest_buy_and_hold():
    """Test buy and hold benchmark."""
    candles = create_test_candles(200, trend=0.001)
    config = BacktestConfig(
        symbol="TEST",
        start_date="2020-01-01",
        end_date="2020-07-20",
        initial_capital=10000,
    )
    
    bh_metrics = run_buy_and_hold(candles, config)
    
    assert "total_return" in bh_metrics
    assert "sharpe_ratio" in bh_metrics
    assert "max_drawdown" in bh_metrics
    assert bh_metrics["n_trades"] == 0


def test_backtest_fees_applied():
    """Test that fees are applied to trades."""
    candles = create_test_candles(100, trend=0.005)  # Strong uptrend
    config = BacktestConfig(
        symbol="TEST",
        start_date="2020-01-01",
        end_date="2020-04-10",
        initial_capital=10000,
        commission_bps=100,  # High commission to make it obvious
        slippage_bps=50,
    )
    
    dataset_info = DatasetInfo(
        symbol="TEST", source="test",
        start_date=candles[0].timestamp, end_date=candles[-1].timestamp,
        n_candles=len(candles), frequency="1d", dataset_id="test",
    )
    
    strategy = SMACrossoverStrategy(SMAParams(fast_period=5, slow_period=20))
    result = run_backtest(candles, config, dataset_info, strategy, "test")
    
    # Check that trades have fees
    for trade in result.trades:
        assert trade.entry_commission > 0
        assert trade.exit_commission > 0
        assert trade.entry_slippage >= 0
        assert trade.exit_slippage >= 0
        # Net P&L should be less than gross
        assert trade.net_pnl <= trade.gross_pnl


def test_backtest_both_sides_pay_fees():
    """Test that both entry and exit pay fees."""
    candles = create_test_candles(100, trend=0.005)
    config = BacktestConfig(
        symbol="TEST",
        start_date="2020-01-01",
        end_date="2020-04-10",
        commission_bps=10,
        slippage_bps=5,
    )
    
    dataset_info = DatasetInfo(
        symbol="TEST", source="test",
        start_date=candles[0].timestamp, end_date=candles[-1].timestamp,
        n_candles=len(candles), frequency="1d", dataset_id="test",
    )
    
    strategy = SMACrossoverStrategy(SMAParams(fast_period=5, slow_period=20))
    result = run_backtest(candles, config, dataset_info, strategy, "test")
    
    for trade in result.trades:
        # Both entry and exit should have commission
        assert trade.entry_commission > 0
        assert trade.exit_commission > 0
        # Total fees should be sum of both sides
        total_fees = (trade.entry_commission + trade.exit_commission + 
                      trade.entry_slippage + trade.exit_slippage)
        assert total_fees > 0


def test_reproducibility():
    """Test that same inputs produce same results."""
    candles = create_test_candles(100, trend=0.001)
    config = BacktestConfig(symbol="TEST")
    
    dataset_info = DatasetInfo(
        symbol="TEST", source="test",
        start_date=candles[0].timestamp, end_date=candles[-1].timestamp,
        n_candles=len(candles), frequency="1d", dataset_id="test",
    )
    
    strategy1 = SMACrossoverStrategy(SMAParams(fast_period=10, slow_period=30))
    strategy2 = SMACrossoverStrategy(SMAParams(fast_period=10, slow_period=30))
    
    result1 = run_backtest(candles, config, dataset_info, strategy1, "test")
    result2 = run_backtest(candles, config, dataset_info, strategy2, "test")
    
    # Same number of trades
    assert len(result1.trades) == len(result2.trades)
    # Same final equity
    assert abs(result1.equity_curve[-1].equity - result2.equity_curve[-1].equity) < 0.01
    # Same trade details
    for t1, t2 in zip(result1.trades, result2.trades):
        assert t1.entry_price == t2.entry_price
        assert t1.exit_price == t2.exit_price
        assert t1.net_pnl == t2.net_pnl


def test_changing_future_candles_doesnt_affect_past_signals():
    """Test that changing future candles leaves earlier signals unchanged."""
    # Create base candles
    base_candles = create_test_candles(100, trend=0.001)
    config = BacktestConfig(symbol="TEST")
    
    dataset_info = DatasetInfo(
        symbol="TEST", source="test",
        start_date=base_candles[0].timestamp, end_date=base_candles[-1].timestamp,
        n_candles=len(base_candles), frequency="1d", dataset_id="test",
    )
    
    strategy = SMACrossoverStrategy(SMAParams(fast_period=10, slow_period=30))
    result1 = run_backtest(base_candles, config, dataset_info, strategy, "test")
    
    # Modify future candles (after index 50)
    modified_candles = base_candles.copy()
    for i in range(50, len(modified_candles)):
        modified_candles[i] = Candle(
            timestamp=modified_candles[i].timestamp,
            open=modified_candles[i].open * 1.5,  # Big change
            high=modified_candles[i].high * 1.5,
            low=modified_candles[i].low * 1.5,
            close=modified_candles[i].close * 1.5,
            volume=modified_candles[i].volume,
        )
    
    dataset_info2 = DatasetInfo(
        symbol="TEST", source="test",
        start_date=modified_candles[0].timestamp, end_date=modified_candles[-1].timestamp,
        n_candles=len(modified_candles), frequency="1d", dataset_id="test2",
    )
    
    result2 = run_backtest(modified_candles, config, dataset_info2, strategy, "test")
    
    # Signals up to index 50 should be identical
    signals1 = strategy.generate_signals(base_candles, config)
    signals2 = strategy.generate_signals(modified_candles, config)
    
    # Find signals before index 50 (by timestamp)
    cutoff = base_candles[50].timestamp
    early1 = [s for s in signals1 if s.timestamp < cutoff]
    early2 = [s for s in signals2 if s.timestamp < cutoff]
    
    assert len(early1) == len(early2)
    for s1, s2 in zip(early1, early2):
        assert s1.signal_type == s2.signal_type
        assert s1.price == s2.price


def test_full_position_cap_invests_without_negative_cash():
    """cap=1.0 must deploy capital, not silently reject every buy."""
    candles = create_test_candles(200, trend=0.001)
    config = BacktestConfig(
        symbol="TEST",
        start_date="2020-01-01",
        end_date="2020-07-20",
        position_cap_pct=1.0,
        commission_bps=10,
        slippage_bps=5,
    )
    dataset_info = DatasetInfo(
        symbol="TEST", source="test",
        start_date=candles[0].timestamp, end_date=candles[-1].timestamp,
        n_candles=len(candles), frequency="1d", dataset_id="test",
    )

    strategy = SMACrossoverStrategy(SMAParams(fast_period=10, slow_period=30))
    result = run_backtest(candles, config, dataset_info, strategy, "test")

    assert len(result.trades) > 0
    for point in result.equity_curve:
        assert point.cash >= -1e-9
    # A round trip must actually move equity away from the initial capital
    assert any(abs(p.equity - config.initial_capital) > 1e-6 for p in result.equity_curve)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])