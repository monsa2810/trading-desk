"""Pytest configuration."""

import sys
from pathlib import Path

# Add src to path
src_path = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(src_path))

import pytest


@pytest.fixture
def sample_candles():
    """Provide sample candles for tests."""
    from tests.test_backtest import create_test_candles
    return create_test_candles(100, trend=0.001)


@pytest.fixture
def backtest_config():
    """Provide default backtest config."""
    from src.core.types import BacktestConfig
    return BacktestConfig(symbol="TEST")