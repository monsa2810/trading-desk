"""Band rebalancing ("sleeve grid") for generating USDT from a BTC holding.

The user keeps a core of BTC that is never sold, and trades a sleeve: it sells
a fixed tranche into strength (raising USDT) and buys a fixed tranche back on
weakness. This is a daily-close approximation of a spot grid. It is not free
income: it gives up upside in strong rallies and can buy too early in a crash.
"""

from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime
import numpy as np
import pandas as pd

from ..core.types import BacktestConfig, Candle, EquityPoint


@dataclass(slots=True)
class BandTrade:
    timestamp: datetime
    side: str          # "BUY" | "SELL"
    price: float
    quantity: float
    usdt: float        # net proceeds (SELL) or total cost incl. fee (BUY)
    fee: float
    reason: str

    def to_dict(self) -> dict:
        return {
            "timestamp": self.timestamp.isoformat(),
            "side": self.side,
            "price": self.price,
            "quantity": self.quantity,
            "usdt": self.usdt,
            "fee": self.fee,
            "reason": self.reason,
        }


@dataclass(slots=True)
class BandResult:
    config: BacktestConfig
    initial_btc: float
    core_btc: float
    trades: list[BandTrade]
    equity_curve: list[EquityPoint]
    final_btc: float
    final_usdt: float
    final_equity: float
    metrics: dict


def _max_drawdown(equity: list[float]) -> float:
    peak = equity[0]
    worst = 0.0
    for value in equity:
        peak = max(peak, value)
        worst = min(worst, value / peak - 1)
    return worst


def run_band_sleeve(
    candles: list[Candle],
    config: BacktestConfig,
    core_fraction: float = 0.70,
    band: float = 0.15,
    trade_fraction: float = 1 / 3,
    initial_reserve_fraction: float = 0.25,
    use_trend_filter: bool = False,
    trend_period: int = 200,
    min_notional: float = 10.0,
) -> BandResult:
    """Run a core + trading-sleeve band strategy.

    Parameters
    ----------
    core_fraction:
        Fraction of the initial BTC that is never sold.
    band:
        Trigger distance. Sell when close >= anchor * (1 + band), buy when
        close <= anchor * (1 - band). The anchor resets to the trade price.
    trade_fraction:
        Fraction of the initial sleeve traded per trigger. With 1/3 the grid
        has three levels up and three down.
    initial_reserve_fraction:
        Fraction of the sleeve sold at the first close to create dry powder.
    use_trend_filter:
        When true, only buy back while close >= SMA(trend_period). Sells are
        always allowed. This keeps the USDT reserve from being spent in a bear.
    """
    if not candles:
        raise ValueError("No candles provided")
    if not 0 <= core_fraction < 1:
        raise ValueError("core_fraction must be in [0, 1)")
    if band <= 0:
        raise ValueError("band must be > 0")
    if not 0 < trade_fraction <= 1:
        raise ValueError("trade_fraction must be in (0, 1]")
    if not 0 <= initial_reserve_fraction <= 1:
        raise ValueError("initial_reserve_fraction must be in [0, 1]")
    if trend_period < 2:
        raise ValueError("trend_period must be >= 2")

    fee_rate = config.commission_bps / 10000
    slip = config.slippage_bps / 10000

    first_price = candles[0].close
    initial_btc = config.initial_capital / first_price
    core_btc = initial_btc * core_fraction
    sleeve_btc = initial_btc - core_btc
    initial_sleeve = sleeve_btc
    tranche_btc = initial_sleeve * trade_fraction
    tranche_usdt = initial_sleeve * first_price * trade_fraction

    usdt = 0.0
    trades: list[BandTrade] = []
    equity_curve: list[EquityPoint] = []
    fees_paid = 0.0
    usdt_from_sells = 0.0
    usdt_spent = 0.0

    closes = np.array([c.close for c in candles], dtype=float)
    if use_trend_filter:
        trend = pd.Series(closes).rolling(
            window=trend_period, min_periods=trend_period
        ).mean().values
    else:
        trend = np.full(len(candles), np.nan)

    # Optional initial sale to create a reserve from day one.
    anchor = first_price
    if initial_reserve_fraction > 0 and sleeve_btc > 0:
        qty = sleeve_btc * initial_reserve_fraction
        fill = first_price * (1 - slip)
        notional = qty * fill
        fee = notional * fee_rate
        usdt += notional - fee
        usdt_from_sells += notional - fee
        fees_paid += fee
        sleeve_btc -= qty
        trades.append(
            BandTrade(
                timestamp=candles[0].timestamp,
                side="SELL",
                price=fill,
                quantity=qty,
                usdt=notional - fee,
                fee=fee,
                reason=f"Initial reserve: sell {initial_reserve_fraction:.0%} of sleeve",
            )
        )

    peak_equity = config.initial_capital

    for i, candle in enumerate(candles):
        price = candle.close
        total_btc = core_btc + sleeve_btc

        sell_trigger = anchor * (1 + band)
        buy_trigger = anchor * (1 - band)

        if price >= sell_trigger and sleeve_btc > 1e-12:
            qty = min(sleeve_btc, tranche_btc)
            if qty * price >= min_notional:
                fill = price * (1 - slip)
                notional = qty * fill
                fee = notional * fee_rate
                usdt += notional - fee
                usdt_from_sells += notional - fee
                fees_paid += fee
                sleeve_btc -= qty
                anchor = price
                trades.append(
                    BandTrade(
                        timestamp=candle.timestamp,
                        side="SELL",
                        price=fill,
                        quantity=qty,
                        usdt=notional - fee,
                        fee=fee,
                        reason=f"Sell tranche: close {price:.2f} >= anchor*(1+{band:.0%})",
                    )
                )

        elif price <= buy_trigger and usdt > min_notional:
            trend_ok = np.isnan(trend[i]) or price >= trend[i]
            if not use_trend_filter or trend_ok:
                spend = min(usdt, tranche_usdt)
                if spend >= min_notional:
                    fill = price * (1 + slip)
                    qty = spend / (fill * (1 + fee_rate))
                    cost = qty * fill
                    fee = cost * fee_rate
                    usdt -= cost + fee
                    usdt_spent += cost + fee
                    fees_paid += fee
                    sleeve_btc += qty
                    anchor = price
                    trades.append(
                        BandTrade(
                            timestamp=candle.timestamp,
                            side="BUY",
                            price=fill,
                            quantity=qty,
                            usdt=cost + fee,
                            fee=fee,
                            reason=f"Buy tranche: close {price:.2f} <= anchor*(1-{band:.0%})",
                        )
                    )

        total_btc = core_btc + sleeve_btc
        equity = total_btc * price + usdt
        peak_equity = max(peak_equity, equity)
        equity_curve.append(
            EquityPoint(
                timestamp=candle.timestamp,
                equity=equity,
                cash=usdt,
                positions_value=total_btc * price,
                drawdown=(peak_equity - equity) / peak_equity if peak_equity else 0.0,
            )
        )

    final_price = candles[-1].close
    final_btc = core_btc + sleeve_btc
    final_equity = final_btc * final_price + usdt
    total_return = final_equity / config.initial_capital - 1

    equity_values = [point.equity for point in equity_curve]
    n_sells = sum(1 for t in trades if t.side == "SELL")
    n_buys = sum(1 for t in trades if t.side == "BUY")
    years = max((candles[-1].timestamp - candles[0].timestamp).days / 365.25, 1 / 365.25)

    # Daily returns from the equity series. Periods per year are estimated from
    # the median spacing so the same code works on 1d, 4h and 1h candles.
    eq = np.asarray(equity_values, dtype=float)
    if len(eq) > 1:
        rets = np.diff(eq) / eq[:-1]
        rets = rets[np.isfinite(rets)]
    else:
        rets = np.array([0.0])
    gaps = np.diff([c.timestamp.timestamp() for c in candles])
    median_gap = float(np.median(gaps)) if len(gaps) else 86400.0
    periods_per_year = 365.25 * 86400.0 / median_gap if median_gap > 0 else 365.25
    vol = float(rets.std(ddof=1) * np.sqrt(periods_per_year)) if len(rets) > 1 else 0.0
    mu = float(rets.mean() * periods_per_year)
    sharpe = mu / vol if vol > 0 else 0.0
    downside = rets[rets < 0]
    downside_vol = (
        float(downside.std(ddof=1) * np.sqrt(periods_per_year))
        if len(downside) > 1
        else 0.0
    )
    sortino = mu / downside_vol if downside_vol > 0 else 0.0
    max_dd = _max_drawdown(equity_values)

    metrics = {
        "total_return": total_return,
        "annualized_return": (1 + total_return) ** (1 / years) - 1,
        "volatility": vol,
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
        "calmar_ratio": ((1 + total_return) ** (1 / years) - 1) / abs(max_dd)
        if max_dd < 0
        else 0.0,
        "max_drawdown": max_dd,
        "final_equity": final_equity,
        "final_btc": final_btc,
        "final_usdt": usdt,
        "btc_change_pct": final_btc / initial_btc - 1,
        "core_btc": core_btc,
        "sleeve_btc": sleeve_btc,
        "n_sells": n_sells,
        "n_buys": n_buys,
        "n_trades": len(trades),
        "usdt_from_sells": usdt_from_sells,
        "usdt_spent_on_buys": usdt_spent,
        "fees_paid": fees_paid,
        "avg_btc_weight": float(
            np.mean([p.positions_value / p.equity for p in equity_curve if p.equity > 0])
        ),
        "years": years,
    }

    return BandResult(
        config=config,
        initial_btc=initial_btc,
        core_btc=core_btc,
        trades=trades,
        equity_curve=equity_curve,
        final_btc=final_btc,
        final_usdt=usdt,
        final_equity=final_equity,
        metrics=metrics,
    )


def run_rebalance_bands(
    candles: list[Candle],
    config: BacktestConfig,
    target_btc_weight: float = 0.70,
    band: float = 0.05,
    trend_period: int = 200,
    use_trend_filter: bool = False,
    bear_target_btc_weight: float | None = None,
    min_notional: float = 10.0,
) -> BandResult:
    """Constant-mix band rebalancer for a BTC-only account.

    Unlike :func:`run_band_sleeve`, this never runs out of sleeve. The account
    starts 100% in BTC (which is the real starting point) and the first candle
    sells down to ``target_btc_weight``, producing the USDT reserve. Then every
    time the BTC weight drifts outside ``target ± band`` it trades back to the
    target: it sells into strength to raise USDT and spends USDT into weakness
    to buy BTC back, forever.

    This is "volatility harvesting": it does not create money from nothing, it
    converts part of BTC's volatility into realised USDT. In a one-way bull it
    lags buy & hold; in chop it can add return; in a crash it loses less because
    the reserve is not in BTC.

    ``use_trend_filter`` blocks buys while close < SMA(trend_period), which
    keeps the reserve intact in a downtrend but means the reserve can sit idle
    for a long time.

    ``bear_target_btc_weight`` turns the rebalancer into a regime switch: while
    close < SMA(trend_period) the *target* weight drops to this value, so the
    strategy sells BTC down as the downtrend starts and only rebuilds the normal
    target after the price recovers above the average. It is a trend overlay,
    not a free lunch: it whipsaws in sideways markets.
    """
    if not candles:
        raise ValueError("No candles provided")
    if not 0 < target_btc_weight < 1:
        raise ValueError("target_btc_weight must be in (0, 1)")
    if bear_target_btc_weight is not None and not 0 <= bear_target_btc_weight < 1:
        raise ValueError("bear_target_btc_weight must be in [0, 1)")
    if band <= 0:
        raise ValueError("band must be > 0")
    if trend_period < 2:
        raise ValueError("trend_period must be >= 2")

    fee_rate = config.commission_bps / 10000
    slip = config.slippage_bps / 10000

    first_price = candles[0].close
    btc = config.initial_capital / first_price
    usdt = 0.0
    initial_btc = btc

    trades: list[BandTrade] = []
    equity_curve: list[EquityPoint] = []
    fees_paid = 0.0
    usdt_from_sells = 0.0
    usdt_spent = 0.0
    round_trips = 0
    last_side: str | None = None

    closes = np.array([c.close for c in candles], dtype=float)
    if use_trend_filter or bear_target_btc_weight is not None:
        trend = pd.Series(closes).rolling(
            window=trend_period, min_periods=trend_period
        ).mean().values
    else:
        trend = np.full(len(candles), np.nan)

    peak_equity = config.initial_capital

    for i, candle in enumerate(candles):
        price = candle.close
        equity = btc * price + usdt
        weight = btc * price / equity if equity > 0 else 0.0

        target = target_btc_weight
        if (
            bear_target_btc_weight is not None
            and not np.isnan(trend[i])
            and price < trend[i]
        ):
            target = bear_target_btc_weight

        if weight > target + band:
            # Sell down to the target weight.
            excess = (weight - target) * equity
            qty = excess / (price * (1 - slip))
            qty = min(qty, btc)
            if qty * price >= min_notional:
                fill = price * (1 - slip)
                notional = qty * fill
                fee = notional * fee_rate
                usdt += notional - fee
                usdt_from_sells += notional - fee
                fees_paid += fee
                btc -= qty
                if last_side == "BUY":
                    round_trips += 1
                last_side = "SELL"
                trades.append(
                    BandTrade(
                        timestamp=candle.timestamp,
                        side="SELL",
                        price=fill,
                        quantity=qty,
                        usdt=notional - fee,
                        fee=fee,
                        reason=(
                            f"Rebalance: BTC weight {weight:.1%} > "
                            f"{target + band:.1%} (target {target:.0%})"
                        ),
                    )
                )

        elif weight < target - band:
            # Buy back up to the target weight, as far as the reserve allows.
            deficit = (target - weight) * equity
            spend = min(deficit, usdt)
            trend_ok = np.isnan(trend[i]) or price >= trend[i]
            if spend >= min_notional and (not use_trend_filter or trend_ok):
                fill = price * (1 + slip)
                qty = spend / (fill * (1 + fee_rate))
                cost = qty * fill
                fee = cost * fee_rate
                usdt -= cost + fee
                usdt = max(usdt, 0.0)
                usdt_spent += cost + fee
                fees_paid += fee
                btc += qty
                if last_side == "SELL":
                    round_trips += 1
                last_side = "BUY"
                trades.append(
                    BandTrade(
                        timestamp=candle.timestamp,
                        side="BUY",
                        price=fill,
                        quantity=qty,
                        usdt=cost + fee,
                        fee=fee,
                        reason=(
                            f"Rebalance: BTC weight {weight:.1%} < "
                            f"{target - band:.1%} (target {target:.0%})"
                        ),
                    )
                )

        equity = btc * price + usdt
        peak_equity = max(peak_equity, equity)
        equity_curve.append(
            EquityPoint(
                timestamp=candle.timestamp,
                equity=equity,
                cash=usdt,
                positions_value=btc * price,
                drawdown=(peak_equity - equity) / peak_equity if peak_equity else 0.0,
            )
        )

    final_price = candles[-1].close
    final_equity = btc * final_price + usdt
    total_return = final_equity / config.initial_capital - 1

    equity_values = [p.equity for p in equity_curve]
    n_sells = sum(1 for t in trades if t.side == "SELL")
    n_buys = sum(1 for t in trades if t.side == "BUY")
    years = max((candles[-1].timestamp - candles[0].timestamp).days / 365.25, 1 / 365.25)

    eq = np.asarray(equity_values, dtype=float)
    rets = np.diff(eq) / eq[:-1] if len(eq) > 1 else np.array([0.0])
    rets = rets[np.isfinite(rets)]
    gaps = np.diff([c.timestamp.timestamp() for c in candles])
    median_gap = float(np.median(gaps)) if len(gaps) else 86400.0
    periods_per_year = 365.25 * 86400.0 / median_gap if median_gap > 0 else 365.25
    vol = float(rets.std(ddof=1) * np.sqrt(periods_per_year)) if len(rets) > 1 else 0.0
    mu = float(rets.mean() * periods_per_year)
    max_dd = _max_drawdown(equity_values)
    downside = rets[rets < 0]
    downside_vol = (
        float(downside.std(ddof=1) * np.sqrt(periods_per_year))
        if len(downside) > 1
        else 0.0
    )
    avg_weight = float(np.mean([p.positions_value / p.equity for p in equity_curve]))

    metrics = {
        "total_return": total_return,
        "annualized_return": (1 + total_return) ** (1 / years) - 1,
        "volatility": vol,
        "sharpe_ratio": mu / vol if vol > 0 else 0.0,
        "sortino_ratio": mu / downside_vol if downside_vol > 0 else 0.0,
        "calmar_ratio": ((1 + total_return) ** (1 / years) - 1) / abs(max_dd)
        if max_dd < 0
        else 0.0,
        "max_drawdown": max_dd,
        "final_equity": final_equity,
        "final_btc": btc,
        "final_usdt": usdt,
        "btc_change_pct": btc / initial_btc - 1,
        "n_sells": n_sells,
        "n_buys": n_buys,
        "n_trades": len(trades),
        "round_trips": round_trips,
        "usdt_from_sells": usdt_from_sells,
        "usdt_spent_on_buys": usdt_spent,
        "net_usdt_raised": usdt_from_sells - usdt_spent,
        "fees_paid": fees_paid,
        "avg_btc_weight": avg_weight,
        "years": years,
    }

    return BandResult(
        config=config,
        initial_btc=initial_btc,
        core_btc=0.0,
        trades=trades,
        equity_curve=equity_curve,
        final_btc=btc,
        final_usdt=usdt,
        final_equity=final_equity,
        metrics=metrics,
    )
