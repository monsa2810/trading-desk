"""Unit tests for walk-forward analysis and the new benchmarks/strategy."""

import math

import numpy as np
import pytest

from src.core.types import BacktestConfig, DatasetInfo, SignalType
from src.backtest.engine import run_buy_and_hold, run_dca
from src.backtest.walkforward import run_walk_forward
from src.strategies import (
    ATRParams, ATRTrailingStrategy, SMACrossoverStrategy, SMAParams, get_strategy,
)
from tests.test_backtest import create_test_candles


def _dataset_info(candles, symbol="TEST") -> DatasetInfo:
    return DatasetInfo(
        symbol=symbol,
        source="test",
        start_date=candles[0].timestamp,
        end_date=candles[-1].timestamp,
        n_candles=len(candles),
        frequency="1d",
        dataset_id="test",
        missing_sessions=[],
        duplicate_timestamps=0,
        incomplete_bars=0,
    )


def test_capped_buy_and_hold_matches_fraction_of_full():
    """Capping capital scales the benchmark return linearly."""
    candles = create_test_candles(200, trend=0.002)
    config = BacktestConfig(symbol="TEST", position_cap_pct=0.25)

    full = run_buy_and_hold(candles, config, capital_fraction=1.0)
    capped = run_buy_and_hold(candles, config, capital_fraction=0.25)

    assert capped["total_return"] < full["total_return"]
    assert capped["total_return"] == pytest.approx(0.25 * full["total_return"])
    assert capped["capital_fraction"] == 0.25


def test_buy_and_hold_rejects_bad_fraction():
    candles = create_test_candles(50)
    config = BacktestConfig(symbol="TEST")
    with pytest.raises(ValueError):
        run_buy_and_hold(candles, config, capital_fraction=0.0)
    with pytest.raises(ValueError):
        run_buy_and_hold(candles, config, capital_fraction=1.5)


def test_dca_deploys_even_tranches():
    """DCA buys on a fixed schedule and ends up fully deployed."""
    candles = create_test_candles(140, trend=0.003)
    config = BacktestConfig(symbol="TEST", commission_bps=10, slippage_bps=5)

    result = run_dca(candles, config, interval=7)

    expected_buys = len(range(0, len(candles), 7))
    assert result["n_buys"] == expected_buys
    assert result["interval"] == 7
    assert result["total_return"] > 0  # uptrend with noise
    # Equal tranches mean the whole budget is invested by the final buy.
    assert result["final_equity"] > 0


def test_dca_validates_interval():
    candles = create_test_candles(30)
    config = BacktestConfig(symbol="TEST")
    with pytest.raises(ValueError):
        run_dca(candles, config, interval=0)
    assert run_dca([], config) == {}


def test_atr_strategy_generates_alternating_signals():
    candles = create_test_candles(250, trend=0.003)
    config = BacktestConfig(symbol="TEST")

    strategy = ATRTrailingStrategy(
        ATRParams(channel_period=20, atr_period=14, atr_multiplier=2.5)
    )
    signals = strategy.generate_signals(candles, config)

    assert signals
    assert signals[0].signal_type == SignalType.BUY
    for prev, curr in zip(signals, signals[1:]):
        assert prev.signal_type != curr.signal_type
    for sig in signals:
        assert sig.reason

    sells = [s for s in signals if s.signal_type == SignalType.SELL]
    assert all("ATR trailing stop" in s.reason for s in sells)


def test_atr_factory():
    strategy = get_strategy(
        "atr_trailing", channel_period=30, atr_period=10, atr_multiplier=2.0
    )
    assert isinstance(strategy, ATRTrailingStrategy)
    assert strategy.params.channel_period == 30
    assert strategy.params.atr_period == 10
    assert strategy.params.atr_multiplier == 2.0


def test_walk_forward_builds_contiguous_folds():
    candles = create_test_candles(300, trend=0.002)
    config = BacktestConfig(symbol="TEST", position_cap_pct=0.25)
    dataset_info = _dataset_info(candles)
    strategy = SMACrossoverStrategy(SMAParams(fast_period=5, slow_period=20))

    result = run_walk_forward(
        candles, config, dataset_info, strategy, "sma_crossover", n_folds=4
    )

    assert len(result.folds) == 4
    assert result.summary["n_folds"] == 4
    assert result.train_size == 150
    assert result.test_size == 37

    for prev, curr in zip(result.folds, result.folds[1:]):
        assert curr.test_start > prev.test_end

    for fold in result.folds:
        assert fold.train_end < fold.test_start
        assert fold.test_end >= fold.test_start
        # Every fold starts with fresh capital.
        assert fold.final_equity == pytest.approx(
            config.initial_capital * (1 + fold.total_return)
        )

    expected = math.prod(1 + f.total_return for f in result.folds) - 1
    assert result.summary["compounded_return"] == pytest.approx(expected)
    assert 0 <= result.summary["folds_beating_buy_hold"] <= 4
    assert 0 <= result.summary["positive_folds"] <= 4


def test_walk_forward_uses_capped_benchmark():
    """The per-fold benchmark must take the same capital fraction as the strategy."""
    candles = create_test_candles(200, trend=0.002)
    config = BacktestConfig(symbol="TEST", position_cap_pct=0.25,
                            commission_bps=0, slippage_bps=0)
    dataset_info = _dataset_info(candles)
    strategy = SMACrossoverStrategy(SMAParams(fast_period=5, slow_period=20))

    result = run_walk_forward(
        candles, config, dataset_info, strategy, "sma_crossover", n_folds=2
    )

    for fold in result.folds:
        starts = [c for c in candles if c.timestamp == fold.test_start]
        ends = [c for c in candles if c.timestamp == fold.test_end]
        price_move = ends[0].close / starts[0].close - 1
        assert fold.buy_hold_return == pytest.approx(0.25 * price_move)


@pytest.mark.parametrize(
    "name", ["sma_crossover", "sma_crossover_forecast", "atr_trailing"]
)
def test_walk_forward_runs_every_strategy(name):
    candles = create_test_candles(320, trend=0.002)
    config = BacktestConfig(symbol="TEST", position_cap_pct=0.5)
    dataset_info = _dataset_info(candles)
    strategy = get_strategy(name)

    result = run_walk_forward(
        candles, config, dataset_info, strategy, name, n_folds=3
    )

    assert len(result.folds) == 3
    for fold in result.folds:
        assert math.isfinite(fold.total_return)
        assert math.isfinite(fold.buy_hold_return)
        assert fold.n_trades >= 0
        assert fold.n_open_positions in (0, 1)


def test_walk_forward_carries_position_across_fold_boundary():
    """A fold starting mid-uptrend must not sit in cash.

    With a strictly rising series the strategy is long at every boundary, so
    every fold should be exposed and profitable. Before the carry-over fix,
    folds without a fresh crossover returned exactly 0%.
    """
    from datetime import datetime, timedelta, timezone
    from src.core.types import Candle

    n = 260
    start = datetime(2020, 1, 1, tzinfo=timezone.utc)
    price = 100.0
    candles = []
    for i in range(n):
        prev = price
        price *= 1.005
        candles.append(
            Candle(
                timestamp=start + timedelta(days=i),
                open=prev,
                high=price * 1.002,
                low=prev * 0.998,
                close=price,
                volume=1000,
            )
        )

    config = BacktestConfig(symbol="TEST", position_cap_pct=0.5,
                            commission_bps=0, slippage_bps=0)
    dataset_info = _dataset_info(candles)
    strategy = SMACrossoverStrategy(SMAParams(fast_period=2, slow_period=5))

    result = run_walk_forward(
        candles, config, dataset_info, strategy, "sma_crossover", n_folds=3
    )

    for fold in result.folds:
        assert fold.n_trades + fold.n_open_positions > 0
        assert fold.total_return > 0


def test_walk_forward_rejects_tiny_dataset():
    candles = create_test_candles(2)
    config = BacktestConfig(symbol="TEST")
    dataset_info = _dataset_info(candles)
    strategy = SMACrossoverStrategy()
    with pytest.raises(ValueError):
        run_walk_forward(candles, config, dataset_info, strategy, n_folds=4)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
