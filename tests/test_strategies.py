"""Unit tests for strategies."""

import pytest
import numpy as np
from datetime import datetime, timezone

from src.core.types import BacktestConfig, SignalType
from src.strategies.base import (
    SMACrossoverStrategy, ForecastFilterStrategy,
    SMAParams, ForecastFilterParams, get_strategy,
)
from tests.test_backtest import create_test_candles


def test_sma_crossover_strategy_creation():
    """Test strategy creation with params."""
    params = SMAParams(fast_period=10, slow_period=30)
    strategy = SMACrossoverStrategy(params)
    assert strategy.name == "sma_crossover"
    assert strategy.params.fast_period == 10
    assert strategy.params.slow_period == 30


def test_sma_crossover_default_params():
    """Test default parameters."""
    strategy = SMACrossoverStrategy()
    assert strategy.params.fast_period == 20
    assert strategy.params.slow_period == 50


def test_forecast_filter_strategy_creation():
    """Test forecast filter strategy."""
    params = ForecastFilterParams(lookback_window=60, threshold=0.001)
    strategy = ForecastFilterStrategy(params)
    assert strategy.name == "sma_crossover_forecast"
    assert strategy.params.lookback_window == 60
    assert strategy.params.threshold == 0.001


def test_get_strategy_factory():
    """Test strategy factory function."""
    s1 = get_strategy("sma_crossover", fast_period=10, slow_period=30)
    assert isinstance(s1, SMACrossoverStrategy)
    assert s1.params.fast_period == 10
    
    s2 = get_strategy("sma_crossover_forecast", lookback_window=30, threshold=0.01)
    assert isinstance(s2, ForecastFilterStrategy)
    assert s2.params.lookback_window == 30


def test_get_strategy_invalid():
    """Test factory raises for invalid strategy."""
    with pytest.raises(ValueError):
        get_strategy("invalid_strategy")


def test_sma_signals_in_uptrend():
    """Test SMA generates buy signals in uptrend."""
    candles = create_test_candles(100, trend=0.003)
    config = BacktestConfig(symbol="TEST")
    
    strategy = SMACrossoverStrategy(SMAParams(fast_period=5, slow_period=20))
    signals = strategy.generate_signals(candles, config)
    
    # Should have buy signals
    buy_signals = [s for s in signals if s.signal_type == SignalType.BUY]
    sell_signals = [s for s in signals if s.signal_type == SignalType.SELL]
    
    assert len(buy_signals) > 0
    # In uptrend, more buys than sells (or equal)
    # Actually with crossover, they should alternate
    # First should be buy
    assert signals[0].signal_type == SignalType.BUY


def test_sma_signals_alternate():
    """Test signals alternate buy/sell."""
    candles = create_test_candles(200, trend=0.001)
    config = BacktestConfig(symbol="TEST")
    
    strategy = SMACrossoverStrategy(SMAParams(fast_period=10, slow_period=30))
    signals = strategy.generate_signals(candles, config)
    
    # Check alternation
    for i in range(1, len(signals)):
        assert signals[i].signal_type != signals[i-1].signal_type


def test_forecast_filter_trains():
    """Test forecast filter training."""
    candles = create_test_candles(200, trend=0.001)
    config = BacktestConfig(symbol="TEST", train_split=0.7)
    
    strategy = ForecastFilterStrategy(ForecastFilterParams(lookback_window=20))
    strategy.train(candles, config)
    
    # Model should be trained
    assert strategy._model_coef is not None
    assert strategy._train_end_idx > 0


def test_forecast_filter_filters_buys():
    """Test forecast filter can filter out buy signals."""
    # Create candles with predictable pattern
    candles = create_test_candles(200, trend=0.001)
    config = BacktestConfig(symbol="TEST", train_split=0.7)
    
    # SMA strategy
    sma_strategy = SMACrossoverStrategy(SMAParams(fast_period=10, slow_period=30))
    sma_signals = sma_strategy.generate_signals(candles, config)
    
    # Forecast filter strategy - use same SMA params
    ff_strategy = ForecastFilterStrategy(ForecastFilterParams(
        fast_period=10, slow_period=30, lookback_window=20, threshold=0.001
    ))
    ff_strategy.train(candles, config)
    ff_signals = ff_strategy.generate_signals(candles, config)
    
    # Forecast filter should have same or fewer buy signals
    sma_buys = [s for s in sma_signals if s.signal_type == SignalType.BUY]
    ff_buys = [s for s in ff_signals if s.signal_type == SignalType.BUY]
    
    # Filter should not add buy signals
    assert len(ff_buys) <= len(sma_buys)
    # Sell signals should be same (filter doesn't affect sells)
    sma_sells = [s for s in sma_signals if s.signal_type == SignalType.SELL]
    ff_sells = [s for s in ff_signals if s.signal_type == SignalType.SELL]
    assert len(ff_sells) == len(sma_sells)


def test_strategy_train_noop_for_sma():
    """Test SMA train is noop."""
    candles = create_test_candles(100)
    config = BacktestConfig(symbol="TEST")
    
    strategy = SMACrossoverStrategy()
    # Should not raise
    strategy.train(candles, config)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])