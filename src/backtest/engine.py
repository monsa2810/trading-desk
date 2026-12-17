"""Backtest engine - event-driven simulation."""

from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal
import uuid
import numpy as np
import pandas as pd

from ..core.types import (
    Candle, Signal, Order, Position, Trade, EquityPoint,
    BacktestConfig, DatasetInfo, BacktestResult,
    Side, SignalType, OrderSide, OrderStatus,
)
from ..strategies import Strategy


@dataclass
class BacktestState:
    """Mutable backtest state."""
    cash: float
    positions: dict[str, Position] = field(default_factory=dict)
    orders: list[Order] = field(default_factory=list)
    trades: list[Trade] = field(default_factory=list)
    equity_curve: list[EquityPoint] = field(default_factory=list)
    rejected_orders: list[Order] = field(default_factory=list)
    current_candle_idx: int = 0
    
    def get_position_value(self, candles: list[Candle], symbol: str) -> float:
        """Calculate total position value at current prices."""
        value = 0.0
        current_price = candles[self.current_candle_idx].close
        for pos in self.positions.values():
            if pos.symbol == symbol:
                value += pos.quantity * current_price
        return value
    
    def total_equity(self, candles: list[Candle], symbol: str) -> float:
        return self.cash + self.get_position_value(candles, symbol)


def _calculate_position_size(
    capital: float,
    price: float,
    position_cap_pct: float,
    commission_bps: float,
    slippage_bps: float,
) -> float:
    """Calculate max shares we can buy.

    Commission is charged on the slipped notional, so the two multipliers
    compose: ``price * (1 + slip) * (1 + commission)``. Using a sum instead
    overspends by a few thousandths and the fill gets dropped.
    """
    max_capital = capital * position_cap_pct
    effective_price = (
        price
        * (1 + slippage_bps / 10000)
        * (1 + commission_bps / 10000)
    )
    return max_capital / effective_price


def _apply_slippage(price: float, side: OrderSide, slippage_bps: float) -> float:
    """Apply slippage to fill price."""
    if side == OrderSide.BUY:
        return price * (1 + slippage_bps / 10000)
    else:
        return price * (1 - slippage_bps / 10000)


def _calculate_commission(value: float, commission_bps: float) -> float:
    """Calculate commission in dollars."""
    return value * commission_bps / 10000


def run_backtest(
    candles: list[Candle],
    config: BacktestConfig,
    dataset_info: DatasetInfo,
    strategy: Strategy,
    strategy_name: str = "strategy",
    signals: list[Signal] | None = None,
    pending_entry: Signal | None = None,
) -> BacktestResult:
    """Run event-driven backtest.

    ``signals`` may be supplied to replay precomputed signals (used by the
    walk-forward analysis, where signals are generated on a combined
    train+test window but only the test part is executed). ``pending_entry``
    is an optional buy signal executed at the very first candle's open, used
    to carry an open position across a fold boundary.
    
    If strategy_name == "core_satellite", a specialized executor handles the
    three layers (core trend, satellite rebalance, DCA) in a single pass.
    """
    
    if not candles:
        raise ValueError("No candles provided")
    
    # Specialized executor for core-satellite
    if strategy_name == "core_satellite":
        return _run_core_satellite_backtest(candles, config, dataset_info, strategy)
    
    # Generate all signals upfront (no lookahead - signals at candle close)
    all_signals = signals if signals is not None else strategy.generate_signals(candles, config)
    signals_by_time = {sig.timestamp: sig for sig in all_signals}
    
    # Initialize state
    state = BacktestState(cash=config.initial_capital)
    
    # Track equity at each candle
    prev_equity = config.initial_capital
    peak_equity = config.initial_capital
    
    for i, candle in enumerate(candles):
        state.current_candle_idx = i
        current_price = candle.close
        
        # 1. Check for signals at THIS candle's close (for next open)
        signal = signals_by_time.get(candle.timestamp)
        
        # 2. Process pending orders at THIS candle's open
        # Orders are filled at the open of the NEXT candle after signal
        # So we process orders that were placed at previous candle's close.
        # ``pending_entry`` lets walk-forward folds start already long when the
        # strategy was holding at the train/test boundary.
        if i == 0 and pending_entry is not None:
            _execute_signal(pending_entry, candle, config, state)
        elif i > 0:
            prev_candle = candles[i - 1]
            prev_signal = signals_by_time.get(prev_candle.timestamp)
            if prev_signal:
                _execute_signal(prev_signal, candle, config, state)
        
        # 3. Update position values
        for pos in state.positions.values():
            if pos.symbol == config.symbol:
                pos = Position(
                    id=pos.id,
                    symbol=pos.symbol,
                    side=pos.side,
                    entry_price=pos.entry_price,
                    entry_timestamp=pos.entry_timestamp,
                    quantity=pos.quantity,
                    entry_order_id=pos.entry_order_id,
                    current_price=current_price,
                    unrealized_pnl=(current_price - pos.entry_price) * pos.quantity 
                                   if pos.side == Side.LONG 
                                   else (pos.entry_price - current_price) * pos.quantity,
                )
                state.positions[pos.symbol] = pos
        
        # 4. Record equity point
        equity = state.total_equity(candles, config.symbol)
        positions_value = equity - state.cash
        drawdown = (peak_equity - equity) / peak_equity if peak_equity > 0 else 0
        peak_equity = max(peak_equity, equity)
        
        state.equity_curve.append(EquityPoint(
            timestamp=candle.timestamp,
            equity=equity,
            cash=state.cash,
            positions_value=positions_value,
            drawdown=drawdown,
        ))
    
    # Calculate metrics
    metrics = _calculate_metrics(state.equity_curve, state.trades, config)
    
    # Split train/test metrics
    split_idx = int(len(candles) * config.train_split)
    train_equity = state.equity_curve[:split_idx]
    test_equity = state.equity_curve[split_idx:]
    train_trades = [t for t in state.trades if t.exit_timestamp <= candles[split_idx - 1].timestamp]
    test_trades = [t for t in state.trades if t.exit_timestamp > candles[split_idx - 1].timestamp]
    
    train_metrics = _calculate_metrics(train_equity, train_trades, config)
    test_metrics = _calculate_metrics(test_equity, test_trades, config)
    
    return BacktestResult(
        config=config,
        dataset_info=dataset_info,
        trades=state.trades,
        equity_curve=state.equity_curve,
        open_positions=list(state.positions.values()),
        rejected_orders=state.rejected_orders,
        metrics=metrics,
        train_metrics=train_metrics,
        test_metrics=test_metrics,
    )


def _run_core_satellite_backtest(
    candles: list[Candle],
    config: BacktestConfig,
    dataset_info: DatasetInfo,
    strategy: Strategy,
) -> BacktestResult:
    """Specialized executor for Core-Satellite-DCA strategy.
    
    Three layers managed simultaneously:
    1. CORE: trend-following (long when price > SMA200, else flat)
    2. SATELLITE: constant-mix rebalance to target weight ± band
    3. DCA: fixed USDT purchase every N candles (default Friday)
    """
    from ..strategies.base import CoreSatParams
    
    # Get parameters from strategy
    if hasattr(strategy, 'params'):
        p = strategy.params
    else:
        # Fallback: generate one signal to extract metadata
        test_signals = strategy.generate_signals(candles[:5], config)
        if test_signals and test_signals[0].metadata:
            m = test_signals[0].metadata
            p = CoreSatParams(
                core_fraction=m.get("core_frac", 0.60),
                sat_fraction=m.get("sat_frac", 0.30),
                dca_fraction=m.get("dca_frac", 0.10),
                sat_target_weight=m.get("sat_target", 0.70),
                sat_band=m.get("sat_band", 0.05),
                trend_period=int(m.get("trend_period", 200)),
                dca_day_of_week=int(m.get("dca_day", 4)),
            )
        else:
            p = CoreSatParams()
    
    if not candles:
        raise ValueError("No candles provided")
    
    # Generate signals for trend reference
    all_signals = strategy.generate_signals(candles, config)
    
    # Initialize state
    state = BacktestState(cash=config.initial_capital)
    
    # Pre-calculate SMA trend
    closes = np.array([c.close for c in candles])
    trend = pd.Series(closes).rolling(p.trend_period).mean().values
    
    fee_rate = config.commission_bps / 10000
    slip = config.slippage_bps / 10000
    
    peak_equity = config.initial_capital
    
    for i, candle in enumerate(candles):
        state.current_candle_idx = i
        price = candle.close
        
        # Process previous day's signal at this open
        if i > 0:
            prev_signal = next((s for s in all_signals if s.timestamp == candles[i-1].timestamp), None)
            if prev_signal:
                _execute_core_satellite_signal(prev_signal, candle, config, state, p, candles, i)
        
        # Update position values
        for pos in state.positions.values():
            if pos.symbol == config.symbol:
                pos = Position(
                    id=pos.id,
                    symbol=pos.symbol,
                    side=pos.side,
                    entry_price=pos.entry_price,
                    entry_timestamp=pos.entry_timestamp,
                    quantity=pos.quantity,
                    entry_order_id=pos.entry_order_id,
                    current_price=price,
                    unrealized_pnl=(price - pos.entry_price) * pos.quantity 
                                   if pos.side == Side.LONG 
                                   else (pos.entry_price - price) * pos.quantity,
                )
                state.positions[pos.symbol] = pos
        
        # Record equity
        equity = state.total_equity(candles, config.symbol)
        positions_value = equity - state.cash
        drawdown = (peak_equity - equity) / peak_equity if peak_equity > 0 else 0
        peak_equity = max(peak_equity, equity)
        
        state.equity_curve.append(EquityPoint(
            timestamp=candle.timestamp,
            equity=equity,
            cash=state.cash,
            positions_value=positions_value,
            drawdown=drawdown,
        ))
    
    # Calculate metrics
    metrics = _calculate_metrics(state.equity_curve, state.trades, config)
    
    split_idx = int(len(candles) * config.train_split)
    train_equity = state.equity_curve[:split_idx]
    test_equity = state.equity_curve[split_idx:]
    train_trades = [t for t in state.trades if t.exit_timestamp <= candles[split_idx - 1].timestamp]
    test_trades = [t for t in state.trades if t.exit_timestamp > candles[split_idx - 1].timestamp]
    
    train_metrics = _calculate_metrics(train_equity, train_trades, config)
    test_metrics = _calculate_metrics(test_equity, test_trades, config)
    
    return BacktestResult(
        config=config,
        dataset_info=dataset_info,
        trades=state.trades,
        equity_curve=state.equity_curve,
        open_positions=list(state.positions.values()),
        rejected_orders=state.rejected_orders,
        metrics=metrics,
        train_metrics=train_metrics,
        test_metrics=test_metrics,
    )


def _execute_core_satellite_signal(
    signal: Signal,
    candle: Candle,
    config: BacktestConfig,
    state: BacktestState,
    p,
    all_candles: list[Candle],
    candle_idx: int,
) -> None:
    """Execute the three layers of core-satellite at candle open.
    
    Three independent sleeves:
    1. CORE: trend-following, all-or-nothing (long when price > SMA200)
    2. SATELLITE: constant-mix rebalance within its allocation
    3. DCA: fixed weekly USDT purchase
    """
    meta = signal.metadata
    if not meta:
        return
    
    price = candle.open
    equity = state.total_equity(all_candles, config.symbol)
    if equity <= 0:
        return
    
    fee_rate = config.commission_bps / 10000
    slip = config.slippage_bps / 10000
    
    # Parameters
    core_frac = meta.get("core_frac", 0.60)
    sat_frac = meta.get("sat_frac", 0.30)
    dca_frac = meta.get("dca_frac", 0.10)
    sat_target_weight = meta.get("sat_target", 0.70)  # BTC weight within satellite
    sat_band = meta.get("sat_band", 0.15)             # band around sat_target_weight
    core_long = meta.get("core_long", False)
    is_dca_day = meta.get("dca_day", False)
    
    # Current total BTC position
    pos = state.positions.get(config.symbol)
    total_btc = pos.quantity if pos and pos.side == Side.LONG else 0.0
    total_btc_value = total_btc * price
    
    # ===== 1. CORE SLEEVE =====
    # Target: core_frac of equity in BTC when trend is up, else 0
    core_btc_target = (core_frac * equity) / price if core_long else 0.0
    
    # ===== 2. SATELLITE SLEEVE =====
    # Target: sat_frac * sat_target_weight of equity in BTC
    # Rebalance only when satellite's internal BTC weight drifts outside band
    sat_equity = sat_frac * equity
    sat_btc_target = (sat_frac * sat_target_weight * equity) / price
    
    # Current satellite BTC value (total - core)
    core_btc_value = core_btc_target * price
    sat_btc_value = max(0.0, total_btc_value - core_btc_value)
    sat_btc_weight = sat_btc_value / sat_equity if sat_equity > 0 else 0.0
    
    # Only rebalance satellite if its internal weight is outside band
    if abs(sat_btc_weight - sat_target_weight) > sat_band:
        # Rebalance satellite to target
        pass  # sat_btc_target already set
    else:
        # Keep current satellite allocation, only adjust core
        sat_btc_target = (sat_btc_value) / price
    
    # ===== 3. DCA SLEEVE =====
    dca_usdt = dca_frac * config.initial_capital / 52 if is_dca_day else 0.0
    dca_btc = dca_usdt / (price * (1 + slip) * (1 + fee_rate))
    
    # Total target
    total_btc_target = core_btc_target + sat_btc_target + dca_btc
    
    # Execute the delta
    delta_btc = total_btc_target - total_btc
    
    if abs(delta_btc) * price < 10:  # min notional
        return
    
    if delta_btc > 0:
        # BUY
        qty = delta_btc
        fill_price = price * (1 + slip)
        cost = qty * fill_price
        commission = cost * fee_rate
        total_cost = cost + commission
        
        if state.cash + 1e-9 >= total_cost:
            state.cash = max(0.0, state.cash - total_cost)
            if pos and pos.side == Side.LONG:
                new_qty = pos.quantity + qty
                new_entry = (pos.entry_price * pos.quantity + fill_price * qty) / new_qty
                pos = Position(
                    id=pos.id,
                    symbol=pos.symbol,
                    side=pos.side,
                    entry_price=new_entry,
                    entry_timestamp=pos.entry_timestamp,
                    quantity=new_qty,
                    entry_order_id=pos.entry_order_id,
                )
            else:
                pos = Position(
                    id=str(uuid.uuid4())[:8],
                    symbol=config.symbol,
                    side=Side.LONG,
                    entry_price=fill_price,
                    entry_timestamp=candle.timestamp,
                    quantity=qty,
                    entry_order_id=str(uuid.uuid4())[:8],
                )
            state.positions[config.symbol] = pos
            
            order = Order(
                id=pos.entry_order_id,
                timestamp=candle.timestamp,
                symbol=config.symbol,
                side=OrderSide.BUY,
                quantity=qty,
                price=fill_price,
                signal_timestamp=signal.timestamp,
                signal_reason=signal.reason,
                status=OrderStatus.FILLED,
                fill_price=fill_price,
                fill_timestamp=candle.timestamp,
                commission=commission,
                slippage=abs(fill_price - price) * qty,
            )
            state.orders.append(order)
    
    elif delta_btc < 0:
        # SELL
        qty = -delta_btc
        qty = min(qty, total_btc)
        if qty * price < 10:
            return
        
        fill_price = price * (1 - slip)
        proceeds = qty * fill_price
        commission = proceeds * fee_rate
        net_proceeds = proceeds - commission
        
        state.cash += net_proceeds
        
        if pos and pos.side == Side.LONG:
            remaining = pos.quantity - qty
            if remaining > 1e-12:
                pos = Position(
                    id=pos.id,
                    symbol=pos.symbol,
                    side=pos.side,
                    entry_price=pos.entry_price,
                    entry_timestamp=pos.entry_timestamp,
                    quantity=remaining,
                    entry_order_id=pos.entry_order_id,
                )
                state.positions[config.symbol] = pos
            else:
                del state.positions[config.symbol]
            
            gross_pnl = (fill_price - pos.entry_price) * qty
            entry_order = next((o for o in state.orders if o.id == pos.entry_order_id), None)
            entry_comm = entry_order.commission if entry_order else 0
            entry_slip = entry_order.slippage if entry_order else 0
            net_pnl = gross_pnl - entry_comm - commission - entry_slip - abs(fill_price - price) * qty
            
            trade = Trade(
                id=str(uuid.uuid4())[:8],
                symbol=config.symbol,
                side=Side.LONG,
                entry_price=pos.entry_price,
                entry_timestamp=pos.entry_timestamp,
                exit_price=fill_price,
                exit_timestamp=candle.timestamp,
                quantity=qty,
                entry_order_id=pos.entry_order_id,
                exit_order_id=str(uuid.uuid4())[:8],
                entry_commission=entry_comm,
                exit_commission=commission,
                entry_slippage=entry_slip,
                exit_slippage=abs(fill_price - price) * qty,
                entry_reason=entry_order.signal_reason if entry_order else '',
                exit_reason=signal.reason,
                gross_pnl=gross_pnl,
                net_pnl=net_pnl,
            )
            state.trades.append(trade)


def _execute_signal(
    signal: Signal,
    candle: Candle,
    config: BacktestConfig,
    state: BacktestState,
) -> None:
    """Create and fill an order for ``signal`` at ``candle``'s open."""
    order = _create_order_from_signal(signal, candle, config, state)
    
    if order.quantity > 0:
        # Fill at this candle's open with slippage
        fill_price = _apply_slippage(candle.open, order.side, config.slippage_bps)
        commission = _calculate_commission(fill_price * order.quantity, config.commission_bps)
        
        filled_order = Order(
            id=order.id,
            timestamp=candle.timestamp,
            symbol=order.symbol,
            side=order.side,
            quantity=order.quantity,
            price=fill_price,
            signal_timestamp=order.signal_timestamp,
            signal_reason=order.signal_reason,
            status=OrderStatus.FILLED,
            fill_price=fill_price,
            fill_timestamp=candle.timestamp,
            commission=commission,
            slippage=abs(fill_price - candle.open) * order.quantity,
        )
        state.orders.append(filled_order)
        _process_fill(state, filled_order, config)
    else:
        # Rejected order
        state.rejected_orders.append(
            Order(
                id=order.id,
                timestamp=candle.timestamp,
                symbol=order.symbol,
                side=order.side,
                quantity=0,
                price=candle.open,
                signal_timestamp=order.signal_timestamp,
                signal_reason=order.signal_reason,
                status=OrderStatus.REJECTED,
            )
        )


def _create_order_from_signal(
    signal: Signal,
    next_candle: Candle,
    config: BacktestConfig,
    state: BacktestState,
) -> Order:
    """Create order from signal at next candle's open."""
    order_id = str(uuid.uuid4())[:8]
    
    if signal.signal_type == SignalType.BUY:
        # Calculate position size
        available_cash = state.cash
        if available_cash <= 0:
            return Order(
                id=order_id,
                timestamp=next_candle.timestamp,
                symbol=signal.symbol,
                side=OrderSide.BUY,
                quantity=0,
                price=next_candle.open,
                signal_timestamp=signal.timestamp,
                signal_reason=signal.reason,
                status=OrderStatus.REJECTED,
            )
        
        qty = _calculate_position_size(
            available_cash, next_candle.open,
            config.position_cap_pct,
            config.commission_bps,
            config.slippage_bps,
        )
        
        return Order(
            id=order_id,
            timestamp=next_candle.timestamp,
            symbol=signal.symbol,
            side=OrderSide.BUY,
            quantity=qty,
            price=next_candle.open,
            signal_timestamp=signal.timestamp,
            signal_reason=signal.reason,
        )
    
    elif signal.signal_type == SignalType.SELL:
        # Close existing long position
        pos = state.positions.get(signal.symbol)
        if pos and pos.side == Side.LONG:
            return Order(
                id=order_id,
                timestamp=next_candle.timestamp,
                symbol=signal.symbol,
                side=OrderSide.SELL,
                quantity=pos.quantity,
                price=next_candle.open,
                signal_timestamp=signal.timestamp,
                signal_reason=signal.reason,
            )
    
    return Order(
        id=order_id,
        timestamp=next_candle.timestamp,
        symbol=signal.symbol,
        side=OrderSide.BUY,
        quantity=0,
        price=next_candle.open,
        signal_timestamp=signal.timestamp,
        signal_reason=signal.reason,
        status=OrderStatus.REJECTED,
    )


def _process_fill(state: BacktestState, order: Order, config: BacktestConfig) -> None:
    """Process a filled order and update state."""
    cost = order.fill_price * order.quantity
    commission = order.commission
    total_cost = cost + commission
    
    if order.side == OrderSide.BUY:
        # Open long position. The epsilon absorbs float noise from sizing.
        if state.cash + 1e-9 >= total_cost:
            state.cash = max(0.0, state.cash - total_cost)
            pos = Position(
                id=order.id,
                symbol=order.symbol,
                side=Side.LONG,
                entry_price=order.fill_price,
                entry_timestamp=order.fill_timestamp,
                quantity=order.quantity,
                entry_order_id=order.id,
            )
            state.positions[order.symbol] = pos
        else:
            # Never drop an unaffordable buy silently.
            state.rejected_orders.append(
                Order(
                    id=order.id,
                    timestamp=order.timestamp,
                    symbol=order.symbol,
                    side=order.side,
                    quantity=0,
                    price=order.price,
                    signal_timestamp=order.signal_timestamp,
                    signal_reason=order.signal_reason,
                    status=OrderStatus.REJECTED,
                )
            )
    
    elif order.side == OrderSide.SELL:
        # Close long position
        pos = state.positions.get(order.symbol)
        if pos and pos.side == Side.LONG:
            proceeds = order.fill_price * order.quantity - commission
            state.cash += proceeds
            
            # Calculate P&L
            gross_pnl = (order.fill_price - pos.entry_price) * order.quantity
            total_commission = commission
            # Find entry commission
            entry_order = next((o for o in state.orders if o.id == pos.entry_order_id), None)
            entry_commission = entry_order.commission if entry_order else 0
            entry_slippage = entry_order.slippage if entry_order else 0
            
            net_pnl = gross_pnl - entry_commission - commission - entry_slippage - order.slippage
            
            trade = Trade(
                id=order.id,
                symbol=order.symbol,
                side=Side.LONG,
                entry_price=pos.entry_price,
                entry_timestamp=pos.entry_timestamp,
                exit_price=order.fill_price,
                exit_timestamp=order.fill_timestamp,
                quantity=order.quantity,
                entry_order_id=pos.entry_order_id,
                exit_order_id=order.id,
                entry_commission=entry_commission,
                exit_commission=commission,
                entry_slippage=entry_slippage,
                exit_slippage=order.slippage,
                entry_reason=entry_order.signal_reason if entry_order else '',
                exit_reason=order.signal_reason,
                gross_pnl=gross_pnl,
                net_pnl=net_pnl,
            )
            state.trades.append(trade)
            del state.positions[order.symbol]


def _calculate_metrics(
    equity_curve: list[EquityPoint],
    trades: list[Trade],
    config: BacktestConfig,
) -> dict:
    """Calculate performance metrics."""
    if not equity_curve:
        return {}
    
    equity_series = pd.Series(
        [e.equity for e in equity_curve],
        index=pd.DatetimeIndex([e.timestamp for e in equity_curve]),
    )
    
    returns = equity_series.pct_change().dropna()
    
    total_return = (equity_series.iloc[-1] - config.initial_capital) / config.initial_capital
    
    # Annualized return
    days = (equity_series.index[-1] - equity_series.index[0]).days
    years = max(days / 365.25, 1/365.25)
    annualized_return = (1 + total_return) ** (1 / years) - 1
    
    # Volatility
    volatility = returns.std() * np.sqrt(252)
    
    # Sharpe (assume 0% risk-free)
    sharpe = annualized_return / volatility if volatility > 0 else 0
    
    # Sortino
    downside_returns = returns[returns < 0]
    downside_vol = downside_returns.std() * np.sqrt(252) if len(downside_returns) > 0 else 0
    sortino = annualized_return / downside_vol if downside_vol > 0 else 0
    
    # Max drawdown
    peak = equity_series.expanding().max()
    drawdown = (equity_series - peak) / peak
    max_drawdown = drawdown.min()
    
    # Max drawdown duration
    dd_duration = 0
    current_dd = 0
    for dd in drawdown:
        if dd < 0:
            current_dd += 1
            dd_duration = max(dd_duration, current_dd)
        else:
            current_dd = 0
    
    # Trade metrics
    if trades:
        winning = [t for t in trades if t.net_pnl > 0]
        losing = [t for t in trades if t.net_pnl <= 0]
        win_rate = len(winning) / len(trades)
        profit_factor = (
            sum(t.net_pnl for t in winning) / abs(sum(t.net_pnl for t in losing))
            if losing else float('inf')
        )
    else:
        win_rate = 0
        profit_factor = 0
    
    # Calmar
    calmar = annualized_return / abs(max_drawdown) if max_drawdown < 0 else 0
    
    # VaR / CVaR 95%
    var_95 = returns.quantile(0.05) if len(returns) > 0 else 0
    cvar_95 = returns[returns <= var_95].mean() if len(returns) > 0 else 0
    
    return {
        "total_return": total_return,
        "annualized_return": annualized_return,
        "volatility": volatility,
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
        "max_drawdown": max_drawdown,
        "max_drawdown_duration": dd_duration,
        "win_rate": win_rate,
        "profit_factor": profit_factor,
        "calmar_ratio": calmar,
        "var_95": var_95,
        "cvar_95": cvar_95,
        "n_trades": len(trades),
        "total_fees": sum(t.entry_commission + t.exit_commission + t.entry_slippage + t.exit_slippage for t in trades),
    }


def run_buy_and_hold(
    candles: list[Candle],
    config: BacktestConfig,
    capital_fraction: float = 1.0,
) -> dict:
    """Run a buy-and-hold benchmark.

    ``capital_fraction`` controls how much of the initial capital is invested
    at the first candle. Use ``config.position_cap_pct`` for an apples-to-apples
    comparison against a capped strategy; the rest of the capital sits in cash.
    """
    if not candles:
        return {}

    if not 0 < capital_fraction <= 1:
        raise ValueError("capital_fraction must be in (0, 1]")

    initial_price = candles[0].close
    final_price = candles[-1].close
    invested = config.initial_capital * capital_fraction
    cash = config.initial_capital - invested
    shares = invested / initial_price
    final_value = cash + shares * final_price
    total_return = (final_value - config.initial_capital) / config.initial_capital

    equity_series = pd.Series(
        [cash + shares * c.close for c in candles],
        index=pd.DatetimeIndex([c.timestamp for c in candles]),
    )
    returns = equity_series.pct_change().dropna()
    
    days = (candles[-1].timestamp - candles[0].timestamp).days
    years = max(days / 365.25, 1/365.25)
    annualized_return = (1 + total_return) ** (1 / years) - 1
    volatility = returns.std() * np.sqrt(252)
    sharpe = annualized_return / volatility if volatility > 0 else 0
    
    peak = equity_series.expanding().max()
    drawdown = (equity_series - peak) / peak
    max_drawdown = drawdown.min()
    
    return {
        "total_return": total_return,
        "annualized_return": annualized_return,
        "volatility": volatility,
        "sharpe_ratio": sharpe,
        "max_drawdown": max_drawdown,
        "n_trades": 0,
        "final_equity": final_value,
        "capital_fraction": capital_fraction,
    }


def run_dca(
    candles: list[Candle],
    config: BacktestConfig,
    interval: int = 7,
    capital_fraction: float = 1.0,
) -> dict:
    """Dollar-cost averaging benchmark: buy equal tranches every N candles.

    The ``capital_fraction`` of the initial capital is split into equal
    tranches and deployed at the close of every ``interval``-th candle,
    starting with the first candle. Commission and slippage are paid on
    each purchase and nothing is ever sold, so the whole budget ends up
    invested by the last scheduled buy.
    """
    if not candles:
        return {}
    if interval < 1:
        raise ValueError("interval must be >= 1")
    if not 0 < capital_fraction <= 1:
        raise ValueError("capital_fraction must be in (0, 1]")

    deploy = config.initial_capital * capital_fraction
    slip = config.slippage_bps / 10000
    comm_rate = config.commission_bps / 10000

    buy_indices = list(range(0, len(candles), interval))
    tranche = deploy / len(buy_indices)

    cash = config.initial_capital
    shares = 0.0
    buys = 0
    equity_values: list[float] = []

    for i, candle in enumerate(candles):
        if i in buy_indices and cash > 0:
            fill_price = candle.close * (1 + slip)
            budget = min(tranche, cash)
            qty = budget / (fill_price * (1 + comm_rate))
            cost = qty * fill_price
            commission = cost * comm_rate
            if cost + commission <= cash + 1e-9:
                cash = max(0.0, cash - cost - commission)
                shares += qty
                buys += 1
        equity_values.append(cash + shares * candle.close)

    equity_series = pd.Series(
        equity_values,
        index=pd.DatetimeIndex([c.timestamp for c in candles]),
    )
    returns = equity_series.pct_change().dropna()

    final_value = equity_values[-1]
    total_return = (final_value - config.initial_capital) / config.initial_capital
    days = (candles[-1].timestamp - candles[0].timestamp).days
    years = max(days / 365.25, 1/365.25)
    annualized_return = (1 + total_return) ** (1 / years) - 1
    volatility = returns.std() * np.sqrt(252)
    sharpe = annualized_return / volatility if volatility > 0 else 0

    peak = equity_series.expanding().max()
    drawdown = (equity_series - peak) / peak

    return {
        "total_return": total_return,
        "annualized_return": annualized_return,
        "volatility": volatility,
        "sharpe_ratio": sharpe,
        "max_drawdown": drawdown.min(),
        "n_trades": 0,
        "n_buys": buys,
        "final_equity": final_value,
        "capital_fraction": capital_fraction,
        "interval": interval,
    }