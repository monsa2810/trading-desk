"""Walk-forward analysis with rolling train/test windows."""

from __future__ import annotations
from dataclasses import dataclass, replace
from datetime import datetime
import numpy as np

from ..core.types import (
    BacktestConfig, Candle, DatasetInfo, EquityPoint, Signal, SignalType, Trade,
    BacktestResult,
)
from ..strategies import Strategy
from .engine import run_backtest, run_buy_and_hold


@dataclass(slots=True)
class FoldResult:
    """One train/test fold of a walk-forward run."""

    fold: int
    train_start: datetime
    train_end: datetime
    test_start: datetime
    test_end: datetime
    total_return: float
    sharpe_ratio: float
    max_drawdown: float
    n_trades: int
    n_open_positions: int
    buy_hold_return: float
    final_equity: float
    equity_curve: list[EquityPoint]
    trades: list[Trade]

    def to_dict(self) -> dict:
        return {
            "fold": self.fold,
            "train_start": self.train_start.isoformat(),
            "train_end": self.train_end.isoformat(),
            "test_start": self.test_start.isoformat(),
            "test_end": self.test_end.isoformat(),
            "total_return": self.total_return,
            "buy_hold_return": self.buy_hold_return,
            "excess_return": self.total_return - self.buy_hold_return,
            "sharpe_ratio": self.sharpe_ratio,
            "max_drawdown": self.max_drawdown,
            "n_trades": self.n_trades,
            "n_open_positions": self.n_open_positions,
            "final_equity": self.final_equity,
        }


@dataclass(slots=True)
class WalkForwardResult:
    """Aggregated walk-forward analysis."""

    folds: list[FoldResult]
    train_size: int
    test_size: int
    strategy_name: str
    summary: dict


def run_walk_forward(
    candles: list[Candle],
    config: BacktestConfig,
    dataset_info: DatasetInfo,
    strategy: Strategy,
    strategy_name: str = "strategy",
    n_folds: int = 4,
    train_ratio: float = 0.5,
) -> WalkForwardResult:
    """Roll a train/test window through the candles.

    Each fold is independent: the strategy is trained on the fold's train
    slice, signals are generated on train+test so indicators have warmup
    history, but only test-window signals are executed with fresh capital.

    The buy-and-hold comparison uses the same capital fraction as the
    strategy (``config.position_cap_pct``) so the benchmark is not taking
    five times the risk.
    """
    if not candles:
        raise ValueError("No candles provided")
    if not 0.1 <= train_ratio <= 0.9:
        raise ValueError("train_ratio must be in [0.1, 0.9]")
    if n_folds < 1:
        raise ValueError("n_folds must be >= 1")

    n = len(candles)
    train_size = int(n * train_ratio)
    remaining = n - train_size
    if remaining < 2:
        raise ValueError("Not enough candles for a train/test split")

    # Shrink the fold count if the test window would be too thin.
    max_folds = max(1, remaining // 10)
    n_folds = max(1, min(n_folds, max_folds))
    test_size = remaining // n_folds

    if test_size < 2:
        raise ValueError("Test window too small: need at least 2 candles per fold")

    folds: list[FoldResult] = []
    for k in range(n_folds):
        offset = k * test_size
        train_start_idx = offset
        train_end_idx = offset + train_size
        test_end_idx = train_end_idx + test_size
        if test_end_idx > n:
            break

        window = candles[train_start_idx:test_end_idx]
        train_candles = candles[train_start_idx:train_end_idx]
        test_candles = candles[train_end_idx:test_end_idx]

        # Train on the fold's train slice only.
        fold_config = replace(config, train_split=len(train_candles) / len(window))
        strategy.train(window, fold_config)
        signals = strategy.generate_signals(window, fold_config)

        # Carry an open position across the boundary. Without this, a fold
        # that starts in the middle of an uptrend would sit in cash because
        # the entry signal happened inside the train window.
        last_train_signal = None
        for sig in signals:
            if sig.timestamp < test_candles[0].timestamp:
                last_train_signal = sig
            else:
                break
        pending_entry = None
        if (
            last_train_signal is not None
            and last_train_signal.signal_type == SignalType.BUY
        ):
            pending_entry = Signal(
                timestamp=test_candles[0].timestamp,
                symbol=config.symbol,
                signal_type=SignalType.BUY,
                price=test_candles[0].open,
                reason="Carried long from train window",
                metadata={"walk_forward": True},
            )

        # Execute only the test slice, with fresh capital.
        result = run_backtest(
            test_candles, config, dataset_info, strategy, strategy_name,
            signals=signals, pending_entry=pending_entry,
        )

        bh = run_buy_and_hold(
            test_candles, config, capital_fraction=config.position_cap_pct
        )

        folds.append(
            FoldResult(
                fold=k + 1,
                train_start=train_candles[0].timestamp,
                train_end=train_candles[-1].timestamp,
                test_start=test_candles[0].timestamp,
                test_end=test_candles[-1].timestamp,
                total_return=result.metrics.get("total_return", 0.0),
                sharpe_ratio=result.metrics.get("sharpe_ratio", 0.0),
                max_drawdown=result.metrics.get("max_drawdown", 0.0),
                n_trades=len(result.trades),
                n_open_positions=len(result.open_positions),
                buy_hold_return=bh.get("total_return", 0.0),
                final_equity=result.equity_curve[-1].equity,
                equity_curve=result.equity_curve,
                trades=result.trades,
            )
        )

    if not folds:
        raise ValueError("No walk-forward folds could be built")

    returns = np.array([f.total_return for f in folds], dtype=float)
    bh_returns = np.array([f.buy_hold_return for f in folds], dtype=float)
    sharpes = np.array([f.sharpe_ratio for f in folds], dtype=float)

    summary = {
        "n_folds": len(folds),
        "train_size": train_size,
        "test_size": test_size,
        "compounded_return": float(np.prod(1 + returns) - 1),
        "compounded_buy_hold": float(np.prod(1 + bh_returns) - 1),
        "mean_return": float(returns.mean()),
        "median_return": float(np.median(returns)),
        "std_return": float(returns.std()),
        "mean_sharpe": float(sharpes.mean()),
        "worst_drawdown": float(min(f.max_drawdown for f in folds)),
        "total_trades": int(sum(f.n_trades for f in folds)),
        "total_open_positions": int(sum(f.n_open_positions for f in folds)),
        "positive_folds": int((returns > 0).sum()),
        "folds_beating_buy_hold": int((returns > bh_returns).sum()),
    }

    return WalkForwardResult(
        folds=folds,
        train_size=train_size,
        test_size=test_size,
        strategy_name=strategy_name,
        summary=summary,
    )
