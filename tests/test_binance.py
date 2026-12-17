"""Unit tests for the Binance public data provider (network mocked)."""

from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from src.core.types import BacktestConfig, Candle
from src.data.binance import (
    BinanceDataError,
    fetch_klines,
    load_from_binance,
    validate_crypto_candles,
)


def _row(open_ms: int, open_, high, low, close, volume) -> list:
    """Build a Binance kline row."""
    return [
        open_ms,
        str(open_),
        str(high),
        str(low),
        str(close),
        str(volume),
        open_ms + 86_399_999,
        "0",
        0,
        "0",
        "0",
        "0",
    ]


def _fake_response(payload, status_code: int = 200):
    return SimpleNamespace(
        status_code=status_code,
        json=lambda: payload,
        text="error",
        raise_for_status=lambda: None,
    )


DAY_MS = 86_400_000
BASE = int(datetime(2024, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)


def test_fetch_klines_parses_rows():
    """A single page of klines becomes Candles with correct values."""
    payload = [
        _row(BASE, 42000.0, 42500.0, 41800.0, 42300.0, 1234.5),
        _row(BASE + DAY_MS, 42300.0, 43100.0, 42100.0, 43000.0, 2345.6),
    ]

    with patch("src.data.binance.requests.get", return_value=_fake_response(payload)):
        candles = fetch_klines("BTCUSDT", "1d", "2024-01-01", "2024-01-03")

    assert len(candles) == 2
    assert all(isinstance(c, Candle) for c in candles)
    assert candles[0].open == 42000.0
    assert candles[1].close == 43000.0
    assert candles[0].timestamp < candles[1].timestamp
    assert candles[0].timestamp.tzinfo is not None


def test_fetch_klines_paginates():
    """Two full pages trigger a second request and merge without duplicates."""
    page_one = [
        _row(BASE + i * DAY_MS, 100 + i, 101 + i, 99 + i, 100.5 + i, 10)
        for i in range(1000)
    ]
    page_two = [
        _row(BASE + (1000 + i) * DAY_MS, 200 + i, 201 + i, 199 + i, 200.5 + i, 10)
        for i in range(5)
    ]

    responses = [_fake_response(page_one), _fake_response(page_two)]
    calls = []

    def fake_get(url, params=None, timeout=None):
        calls.append(params)
        return responses[len(calls) - 1]

    with patch("src.data.binance.requests.get", side_effect=fake_get):
        candles = fetch_klines("BTCUSDT", "1d", "2024-01-01", "2030-01-01")

    assert len(candles) == 1005
    assert len(calls) == 2
    timestamps = [c.timestamp for c in candles]
    assert len(timestamps) == len(set(timestamps))


def test_fetch_klines_geo_blocked_falls_back_to_mirror():
    """A 451 from the primary host is retried on a mirror."""
    payload = [_row(BASE, 1.0, 2.0, 0.5, 1.5, 100)]
    responses = [
        _fake_response({"msg": "restricted"}, status_code=451),
        _fake_response(payload),
    ]
    urls = []

    def fake_get(url, params=None, timeout=None):
        urls.append(url)
        return responses[len(urls) - 1]

    with patch("src.data.binance.requests.get", side_effect=fake_get):
        candles = fetch_klines("BTCUSDT", "1d", "2024-01-01", "2024-01-02")

    assert len(candles) == 1
    assert urls[0] == "https://api.binance.com/api/v3/klines"
    assert urls[1] != urls[0]


def test_fetch_klines_all_hosts_blocked_raises():
    """A clear error is raised when every endpoint is geo-restricted."""
    with patch(
        "src.data.binance.requests.get",
        return_value=_fake_response({"msg": "restricted"}, status_code=451),
    ):
        with pytest.raises(BinanceDataError, match="geo-restricted"):
            fetch_klines("BTCUSDT", "1d", "2024-01-01", "2024-01-02")


def test_fetch_klines_rejects_bad_interval():
    with pytest.raises(ValueError):
        fetch_klines("BTCUSDT", "5m", "2024-01-01", "2024-01-02")


def test_fetch_klines_rejects_inverted_range():
    with pytest.raises(ValueError):
        fetch_klines("BTCUSDT", "1d", "2024-02-01", "2024-01-01")


def test_validate_crypto_candles_counts_issues():
    ts = datetime(2024, 1, 1, tzinfo=timezone.utc)
    candles = [
        Candle(ts, 1.0, 2.0, 0.5, 1.5, 10),
        Candle(ts, 1.0, 2.0, 0.5, 1.5, 10),  # duplicate
        Candle(ts.replace(day=2), 1.0, 2.0, 0.5, 1.5, 0),  # zero volume
        Candle(ts.replace(day=3), 5.0, 2.0, 1.0, 1.5, 10),  # open above high
    ]
    duplicates, incomplete = validate_crypto_candles(candles)
    assert duplicates == 1
    assert incomplete == 2


def test_validate_crypto_candles_accepts_weekend_gaps():
    """Crypto trades 24/7, so no sessions are reported as missing."""
    ts = datetime(2024, 1, 6, tzinfo=timezone.utc)  # Saturday
    candles = [
        Candle(ts, 1.0, 2.0, 0.5, 1.5, 10),
        Candle(ts.replace(day=8), 1.0, 2.0, 0.5, 1.5, 10),
    ]
    duplicates, incomplete = validate_crypto_candles(candles)
    assert duplicates == 0
    assert incomplete == 0


def test_load_from_binance_builds_dataset_info():
    payload = [
        _row(BASE + i * DAY_MS, 100.0 + i, 101.0 + i, 99.0 + i, 100.5 + i, 50)
        for i in range(10)
    ]
    config = BacktestConfig(
        symbol="BTCUSDT", start_date="2024-01-01", end_date="2024-01-11"
    )

    with patch("src.data.binance.requests.get", return_value=_fake_response(payload)):
        result = load_from_binance(config, interval="1d")

    assert result.dataset_info.symbol == "BTCUSDT"
    assert result.dataset_info.source == "binance:1d"
    assert result.dataset_info.n_candles == 10
    assert result.dataset_info.missing_sessions == []
    assert result.dataset_info.duplicate_timestamps == 0
    assert result.dataset_info.incomplete_bars == 0
    assert len(result.candles) == 10
    assert len(result.raw_dataframe) == 10


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
