"""Smoke tests for the chart widgets (offscreen Qt).

These catch regressions that unit tests miss: re-rendering, axis handling,
and replay visibility. They render twice on purpose.
"""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PyQt6")

from PyQt6 import QtWidgets

from src.core.types import EquityPoint
from src.ui.charts import CandlestickChart, ChartData, EquityChart
from tests.test_backtest import create_test_candles


@pytest.fixture(scope="module")
def qapp():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    yield app


@pytest.fixture
def candles():
    return create_test_candles(30, trend=0.001)


def test_candlestick_chart_renders_twice(qapp, candles):
    chart = CandlestickChart()
    data = ChartData(
        candles=candles, trades=[], equity_curve=[], signals=[], current_idx=0
    )

    chart.set_data(data)
    # Re-rendering used to raise "Can't add an axis to multiple plots".
    chart.set_data(data)

    # Replay visibility used to raise because the method was missing.
    chart.set_current_index(5)
    chart.set_current_index(len(candles) - 1)


def test_equity_chart_renders_twice(qapp, candles):
    curve = [
        EquityPoint(
            timestamp=c.timestamp,
            equity=10000.0 + i * 10,
            cash=10000.0,
            positions_value=i * 10,
            drawdown=-0.01 * (i % 5),
        )
        for i, c in enumerate(candles)
    ]
    chart = EquityChart()

    chart.set_data(curve)
    chart.set_data(curve)
    chart.set_current_index(10)
