"""Unit tests for data loading."""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timezone

from src.core.types import Candle
from src.data.loader import _normalize_dataframe, _validate_candles, get_sample_candles


def test_normalize_dataframe():
    """Test dataframe normalization."""
    # Create test dataframe with various column names
    dates = pd.date_range("2020-01-01", periods=10, freq="D", tz="UTC")
    df = pd.DataFrame({
        "o": np.random.uniform(100, 110, 10),
        "h": np.random.uniform(110, 115, 10),
        "l": np.random.uniform(95, 100, 10),
        "c": np.random.uniform(100, 110, 10),
        "v": np.random.randint(1000000, 5000000, 10),
    }, index=dates)
    
    # Ensure OHLC consistency
    for i in range(len(df)):
        df.iloc[i, df.columns.get_loc("h")] = max(df.iloc[i]["o"], df.iloc[i]["h"], df.iloc[i]["c"])
        df.iloc[i, df.columns.get_loc("l")] = min(df.iloc[i]["o"], df.iloc[i]["l"], df.iloc[i]["c"])
    
    normalized = _normalize_dataframe(df, "TEST")
    
    assert list(normalized.columns) == ["Open", "High", "Low", "Close", "Volume"]
    assert isinstance(normalized.index, pd.DatetimeIndex)
    assert normalized.index.tz is not None


def test_validate_candles():
    """Test candle validation."""
    # Use business day frequency to match validation logic
    dates = pd.bdate_range("2020-01-01", periods=10, freq="B", tz="UTC")
    df = pd.DataFrame({
        "Open": [100, 101, 102, 103, 104, 105, 106, 107, 108, 109],
        "High": [105, 106, 107, 108, 109, 110, 111, 112, 113, 114],
        "Low": [95, 96, 97, 98, 99, 100, 101, 102, 103, 104],
        "Close": [102, 103, 104, 105, 106, 107, 108, 109, 110, 111],
        "Volume": [1000000] * 10,
    }, index=dates)
    
    missing, dupes, incomplete = _validate_candles(df)
    assert dupes == 0
    assert incomplete == 0
    # With continuous business days, no missing sessions expected
    assert len(missing) == 0


def test_validate_candles_with_issues():
    """Test validation catches issues."""
    dates = pd.date_range("2020-01-01", periods=5, freq="D", tz="UTC")
    df = pd.DataFrame({
        "Open": [100, 101, 102, 103, 104],
        "High": [105, 106, 107, 108, 109],
        "Low": [95, 96, 97, 98, 99],
        "Close": [102, 103, 104, 105, 106],
        "Volume": [1000000, 1000000, 0, 1000000, 1000000],  # Zero volume
    }, index=dates)
    
    # Add duplicate
    df = pd.concat([df, df.iloc[[0]]])
    
    missing, dupes, incomplete = _validate_candles(df)
    assert dupes == 1
    assert incomplete == 1  # Zero volume


def test_get_sample_candles():
    """Test sample candle generation."""
    candles = get_sample_candles()
    assert len(candles) > 0
    assert all(isinstance(c, Candle) for c in candles)
    
    # Check date range
    assert candles[0].timestamp.year == 2020
    assert candles[-1].timestamp.year == 2024
    
    # Check OHLC consistency
    for c in candles:
        assert c.high >= c.open
        assert c.high >= c.close
        assert c.low <= c.open
        assert c.low <= c.close
        assert c.volume > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])