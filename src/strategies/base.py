"""Strategy base classes and registry."""

from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from typing import Protocol
import pandas as pd
import numpy as np

from ..core.types import Candle, Signal, SignalType, BacktestConfig


class Strategy(Protocol):
    """Strategy protocol - generates signals from candles."""
    name: str
    
    def generate_signals(self, candles: list[Candle], config: BacktestConfig) -> list[Signal]:
        ...
    
    def train(self, candles: list[Candle], config: BacktestConfig) -> None:
        """Optional training step for ML strategies."""
        pass


@dataclass(frozen=True, slots=True)
class SMAParams:
    """SMA crossover parameters."""
    fast_period: int = 20
    slow_period: int = 50
    min_periods: int = 1


class SMACrossoverStrategy:
    """Long-only SMA crossover strategy."""
    
    name = "sma_crossover"
    
    def __init__(self, params: SMAParams | None = None):
        self.params = params or SMAParams()
    
    def generate_signals(self, candles: list[Candle], config: BacktestConfig) -> list[Signal]:
        if len(candles) < self.params.slow_period:
            return []
        
        closes = np.array([c.close for c in candles])
        
        fast_sma = pd.Series(closes).rolling(
            window=self.params.fast_period, min_periods=self.params.min_periods
        ).mean().values
        slow_sma = pd.Series(closes).rolling(
            window=self.params.slow_period, min_periods=self.params.min_periods
        ).mean().values
        
        signals = []
        prev_position = 0
        
        for i in range(len(candles)):
            if i < self.params.slow_period - 1:
                continue
            
            fast_val = fast_sma[i]
            slow_val = slow_sma[i]
            current_position = 1 if fast_val > slow_val else 0
            
            if current_position != prev_position:
                signal_type = SignalType.BUY if current_position == 1 else SignalType.SELL
                reason = (
                    f"SMA({self.params.fast_period}) {'crossed above' if signal_type == SignalType.BUY else 'crossed below'} "
                    f"SMA({self.params.slow_period}): {fast_val:.2f} vs {slow_val:.2f}"
                )
                
                signals.append(Signal(
                    timestamp=candles[i].timestamp,
                    symbol=config.symbol,
                    signal_type=signal_type,
                    price=candles[i].close,
                    reason=reason,
                    metadata={
                        "fast_sma": float(fast_val),
                        "slow_sma": float(slow_val),
                        "crossover": True,
                    }
                ))
                prev_position = current_position
        
        return signals
    
    def train(self, candles: list[Candle], config: BacktestConfig) -> None:
        pass


@dataclass(frozen=True, slots=True)
class ForecastFilterParams:
    """Forecast filter parameters."""
    fast_period: int = 20
    slow_period: int = 50
    lookback_window: int = 60
    threshold: float = 0.0


class ForecastFilterStrategy:
    """SMA crossover with a forecast filter."""
    
    name = "sma_crossover_forecast"
    
    def __init__(self, params: ForecastFilterParams | None = None):
        self.params = params or ForecastFilterParams()
        self._model_coef: float | None = None
        self._model_intercept: float = 0.0
        self._train_end_idx: int = 0
    
    def train(self, candles: list[Candle], config: BacktestConfig) -> None:
        n = len(candles)
        self._train_end_idx = int(n * config.train_split)
        
        if self._train_end_idx < self.params.lookback_window + 10:
            self._model_coef = 0.0
            return
        
        train_candles = candles[:self._train_end_idx]
        closes = np.array([c.close for c in train_candles])
        
        X = []
        y = []
        for i in range(self.params.lookback_window, len(train_candles) - 1):
            ret = (closes[i] - closes[i - self.params.lookback_window]) / closes[i - self.params.lookback_window]
            next_ret = (closes[i + 1] - closes[i]) / closes[i]
            X.append(ret)
            y.append(next_ret)
        
        if len(X) < 10:
            self._model_coef = 0.0
            return
        
        X = np.array(X).reshape(-1, 1)
        y = np.array(y)
        X_mean = X.mean()
        y_mean = y.mean()
        num = ((X - X_mean) * (y - y_mean)).sum()
        den = ((X - X_mean) ** 2).sum()
        
        if den > 1e-10:
            self._model_coef = num / den
            self._model_intercept = y_mean - self._model_coef * X_mean
        else:
            self._model_coef = 0.0
            self._model_intercept = 0.0
    
    def generate_signals(self, candles: list[Candle], config: BacktestConfig) -> list[Signal]:
        if len(candles) < self.params.slow_period:
            return []
        
        sma_params = SMAParams(
            fast_period=self.params.fast_period,
            slow_period=self.params.slow_period,
        )
        sma_strategy = SMACrossoverStrategy(sma_params)
        base_signals = sma_strategy.generate_signals(candles, config)
        
        filtered_signals = []
        closes = np.array([c.close for c in candles])
        
        for sig in base_signals:
            idx = next(i for i, c in enumerate(candles) if c.timestamp == sig.timestamp)
            
            if idx < self._train_end_idx:
                filtered_signals.append(sig)
                continue
            
            if sig.signal_type == SignalType.BUY:
                if idx >= self.params.lookback_window and self._model_coef is not None:
                    ret = (closes[idx] - closes[idx - self.params.lookback_window]) / closes[idx - self.params.lookback_window]
                    forecast = self._model_coef * ret + self._model_intercept
                    
                    if forecast > self.params.threshold:
                        filtered_signals.append(sig)
                else:
                    filtered_signals.append(sig)
            else:
                filtered_signals.append(sig)
        
        return filtered_signals


@dataclass(frozen=True, slots=True)
class ATRParams:
    """Breakout + ATR trailing-stop parameters."""
    channel_period: int = 20
    atr_period: int = 14
    atr_multiplier: float = 2.5


class ATRTrailingStrategy:
    """Long-only channel breakout with an ATR trailing stop."""
    
    name = "atr_trailing"

    def __init__(self, params: ATRParams | None = None):
        self.params = params or ATRParams()

    @staticmethod
    def _atr(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, period: int) -> np.ndarray:
        prev_close = np.roll(closes, 1)
        prev_close[0] = closes[0]
        true_range = np.maximum.reduce(
            [
                highs - lows,
                np.abs(highs - prev_close),
                np.abs(lows - prev_close),
            ]
        )
        return pd.Series(true_range).rolling(
            window=period, min_periods=period
        ).mean().values

    def generate_signals(self, candles: list[Candle], config: BacktestConfig) -> list[Signal]:
        p = self.params
        warmup = max(p.channel_period, p.atr_period) + 1
        if len(candles) < warmup + 1:
            return []

        closes = np.array([c.close for c in candles], dtype=float)
        highs = np.array([c.high for c in candles], dtype=float)
        lows = np.array([c.low for c in candles], dtype=float)
        atr = self._atr(highs, lows, closes, p.atr_period)

        channel_high = pd.Series(closes).rolling(
            window=p.channel_period, min_periods=p.channel_period
        ).max().shift(1).values

        signals: list[Signal] = []
        is_long = False
        peak_since_entry = 0.0

        for i in range(len(candles)):
            if i < warmup or np.isnan(atr[i]) or np.isnan(channel_high[i]):
                continue

            if not is_long:
                if closes[i] > channel_high[i]:
                    is_long = True
                    peak_since_entry = closes[i]
                    signals.append(
                        Signal(
                            timestamp=candles[i].timestamp,
                            symbol=config.symbol,
                            signal_type=SignalType.BUY,
                            price=closes[i],
                            reason=(
                                f"Breakout: close {closes[i]:.2f} > {p.channel_period}-bar high "
                                f"{channel_high[i]:.2f}"
                            ),
                            metadata={
                                "channel_high": float(channel_high[i]),
                                "atr": float(atr[i]),
                            },
                        )
                    )
            else:
                peak_since_entry = max(peak_since_entry, closes[i])
                stop = peak_since_entry - p.atr_multiplier * atr[i]
                if closes[i] < stop:
                    is_long = False
                    signals.append(
                        Signal(
                            timestamp=candles[i].timestamp,
                            symbol=config.symbol,
                            signal_type=SignalType.SELL,
                            price=closes[i],
                            reason=(
                                f"ATR trailing stop: close {closes[i]:.2f} < "
                                f"stop {stop:.2f} (peak {peak_since_entry:.2f}, "
                                f"{p.atr_multiplier:.1f}xATR)"
                            ),
                            metadata={
                                "stop": float(stop),
                                "peak": float(peak_since_entry),
                                "atr": float(atr[i]),
                            },
                        )
                    )

        return signals

    def train(self, candles: list[Candle], config: BacktestConfig) -> None:
        pass


@dataclass(frozen=True, slots=True)
class CoreSatParams:
    """Core-Satellite-DCA strategy parameters."""
    core_fraction: float = 0.60
    sat_fraction: float = 0.30
    dca_fraction: float = 0.10
    sat_target_weight: float = 0.70
    sat_band: float = 0.15
    trend_period: int = 200
    dca_day_of_week: int = 4


class CoreSatelliteStrategy:
    """
    Core-Satellite-DCA strategy for BTC/USDT.
    
    Three layers executed at each daily close:
    1. CORE (trend): Long BTC when close > SMA(trend_period), else 0
    2. SATELLITE (vol harvest): Constant-mix rebalance to sat_target_weight ± band
    3. DCA (accumulation): Buy fixed USDT amount every dca_day_of_week
    
    The engine reads signal.metadata and executes all three layers together.
    """
    
    name = "core_satellite"

    def __init__(self, params: CoreSatParams | None = None):
        self.params = params or CoreSatParams()

    def generate_signals(self, candles: list[Candle], config: BacktestConfig) -> list[Signal]:
        p = self.params
        if len(candles) < p.trend_period + 5:
            return []

        closes = np.array([c.close for c in candles])
        trend = pd.Series(closes).rolling(p.trend_period).mean().values
        
        signals = []
        for i, c in enumerate(candles):
            if np.isnan(trend[i]):
                continue
            
            price = c.close
            core_long = price > trend[i]
            is_dca_day = c.timestamp.weekday() == p.dca_day_of_week
            
            signals.append(Signal(
                timestamp=c.timestamp,
                symbol=config.symbol,
                signal_type=SignalType.BUY if (core_long or is_dca_day) else SignalType.SELL,
                price=price,
                reason="core_satellite",
                metadata={
                    "core_long": core_long,
                    "core_frac": p.core_fraction,
                    "sat_target": p.sat_target_weight,
                    "sat_band": p.sat_band,
                    "sat_frac": p.sat_fraction,
                    "dca_day": is_dca_day,
                    "dca_frac": p.dca_fraction,
                    "trend": float(trend[i]),
                }
            ))
        return signals

    def train(self, candles: list[Candle], config: BacktestConfig) -> None:
        pass


def get_strategy(name: str, **params) -> Strategy:
    """Factory function to get strategy by name."""
    if name == "sma_crossover":
        return SMACrossoverStrategy(SMAParams(**params))
    elif name == "sma_crossover_forecast":
        return ForecastFilterStrategy(ForecastFilterParams(**params))
    elif name == "atr_trailing":
        return ATRTrailingStrategy(ATRParams(**params))
    elif name == "core_satellite":
        return CoreSatelliteStrategy(CoreSatParams(**params))
    
    raise ValueError(
        f"Unknown strategy: {name}. "
        f"Available: sma_crossover, sma_crossover_forecast, atr_trailing, core_satellite"
    )