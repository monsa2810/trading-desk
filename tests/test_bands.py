"""Unit tests for the band rebalancers (core + USDT reserve)."""

from datetime import datetime, timedelta, timezone

import pytest

from src.core.types import BacktestConfig, Candle
from src.backtest.bands import run_band_sleeve, run_rebalance_bands


def _candles_from_prices(prices, start=datetime(2020, 1, 1, tzinfo=timezone.utc)):
    candles = []
    prev = prices[0]
    for i, price in enumerate(prices):
        candles.append(
            Candle(
                timestamp=start + timedelta(days=i),
                open=prev,
                high=max(prev, price) * 1.001,
                low=min(prev, price) * 0.999,
                close=price,
                volume=1000.0,
            )
        )
        prev = price
    return candles


def _config(**kwargs):
    base = dict(symbol="BTCUSDT", commission_bps=10, slippage_bps=5)
    base.update(kwargs)
    return BacktestConfig(**base)


def test_rebalance_sells_to_target_on_first_candle():
    """A BTC-only account starts at 100% and must sell down to the target."""
    candles = _candles_from_prices([100.0] * 40)
    result = run_rebalance_bands(
        candles, _config(), target_btc_weight=0.7, band=0.05
    )

    assert result.trades, "expected an initial rebalance sell"
    assert result.trades[0].side == "SELL"
    assert result.final_usdt > 0
    first_weight = result.equity_curve[0].positions_value / result.equity_curve[0].equity
    assert first_weight == pytest.approx(0.70, abs=0.01)


def test_rebalance_sells_into_strength_and_buys_the_dip():
    """A round trip must produce both a buy and a sell."""
    prices = [100, 100, 100, 130, 130, 130, 100, 100, 100]
    candles = _candles_from_prices(prices)
    result = run_rebalance_bands(
        candles, _config(), target_btc_weight=0.7, band=0.05
    )

    sides = [t.side for t in result.trades]
    assert "SELL" in sides
    assert "BUY" in sides
    assert result.metrics["round_trips"] >= 1
    assert result.final_usdt >= 0


def test_rebalance_usdt_never_negative():
    prices = [100, 80, 60, 40, 20, 10, 20, 40, 80, 160]
    candles = _candles_from_prices(prices)
    result = run_rebalance_bands(
        candles, _config(), target_btc_weight=0.7, band=0.02
    )

    for point in result.equity_curve:
        assert point.cash >= -1e-9
        assert point.equity > 0


def test_rebalance_equity_identity():
    prices = [100, 120, 90, 150, 70, 130, 110]
    candles = _candles_from_prices(prices)
    result = run_rebalance_bands(
        candles, _config(), target_btc_weight=0.6, band=0.05
    )

    expected = result.final_btc * candles[-1].close + result.final_usdt
    assert result.final_equity == pytest.approx(expected, rel=1e-9)
    assert result.metrics["final_equity"] == pytest.approx(expected, rel=1e-9)


def test_trend_filter_blocks_buys_below_the_average():
    """With the filter on, a falling market must not spend the reserve."""
    prices = [200.0] * 25 + [190, 170, 150, 130, 110, 90, 70, 50]
    candles = _candles_from_prices(prices)
    result = run_rebalance_bands(
        candles,
        _config(),
        target_btc_weight=0.7,
        band=0.05,
        trend_period=10,
        use_trend_filter=True,
    )

    # Sells are always allowed, so the initial reserve exists; below the SMA
    # every would-be buy must be skipped.
    below_sma_buys = [
        t for t in result.trades
        if t.side == "BUY" and t.timestamp > candles[25].timestamp
    ]
    assert below_sma_buys == []
    assert result.final_usdt > 0


def test_higher_fees_reduce_returns():
    prices = [100, 140, 90, 160, 80, 150, 100]
    candles = _candles_from_prices(prices)

    cheap = run_rebalance_bands(
        candles, _config(commission_bps=0, slippage_bps=0),
        target_btc_weight=0.7, band=0.02,
    )
    pricey = run_rebalance_bands(
        candles, _config(commission_bps=100, slippage_bps=50),
        target_btc_weight=0.7, band=0.02,
    )

    assert pricey.metrics["fees_paid"] > cheap.metrics["fees_paid"]
    assert pricey.metrics["total_return"] < cheap.metrics["total_return"]


def test_grid_mode_keeps_the_core():
    prices = [100, 130, 90, 150, 80, 160, 100, 120]
    candles = _candles_from_prices(prices)
    result = run_band_sleeve(
        candles, _config(), core_fraction=0.7, band=0.10,
        trade_fraction=1 / 3, initial_reserve_fraction=0.25,
    )

    # The core is never sold.
    assert result.final_btc >= result.core_btc - 1e-9
    assert result.metrics["btc_change_pct"] >= -0.30 - 1e-9
    for point in result.equity_curve:
        assert point.cash >= -1e-9


def test_rebalance_regime_switch_cuts_exposure_below_the_average():
    """Below the SMA the target weight must drop, raising the USDT reserve."""
    prices = [200.0] * 25 + [190, 170, 150, 130, 110, 90, 70, 50]
    candles = _candles_from_prices(prices)
    result = run_rebalance_bands(
        candles,
        _config(),
        target_btc_weight=0.7,
        band=0.05,
        trend_period=10,
        bear_target_btc_weight=0.2,
    )

    last = result.equity_curve[-1]
    weight = last.positions_value / last.equity
    assert weight < 0.35
    assert result.final_usdt > 0
    # It must have sold at/after the regime switch into the downtrend, not just stopped buying.
    sells_after = [
        t for t in result.trades
        if t.side == "SELL" and t.timestamp >= candles[25].timestamp
    ]
    assert sells_after


def test_rebalance_rejects_bad_bear_target():
    candles = _candles_from_prices([100.0] * 20)
    with pytest.raises(ValueError):
        run_rebalance_bands(
            candles, _config(), bear_target_btc_weight=1.0
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"target_btc_weight": 0.0},
        {"target_btc_weight": 1.0},
        {"band": 0.0},
        {"trend_period": 1},
    ],
)
def test_rebalance_rejects_bad_parameters(kwargs):
    candles = _candles_from_prices([100.0] * 20)
    with pytest.raises(ValueError):
        run_rebalance_bands(candles, _config(), **kwargs)


def test_grid_rejects_bad_core_fraction():
    candles = _candles_from_prices([100.0] * 20)
    with pytest.raises(ValueError):
        run_band_sleeve(candles, _config(), core_fraction=1.0)
