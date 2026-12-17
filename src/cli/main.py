"""CLI entry point for trading desk."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
from datetime import datetime
import pandas as pd

from ..core.types import BacktestConfig
from ..data import load_from_yfinance, load_from_csv, get_sample_candles, save_normalized_data
from ..strategies import get_strategy
from ..backtest import run_backtest, run_buy_and_hold, run_dca, run_walk_forward


def run_backtest_command(args: argparse.Namespace) -> int:
    """Run a backtest and save results."""
    # Resolve data source and symbol
    source = args.source
    if source is None:
        if args.use_sample:
            source = "sample"
        elif args.csv:
            source = "csv"
        else:
            source = "yfinance"

    symbol = args.symbol or ("BTCUSDT" if source == "binance" else "SPY")

    # Load config
    config = BacktestConfig(
        initial_capital=args.capital,
        position_cap_pct=args.position_cap,
        commission_bps=args.commission,
        slippage_bps=args.slippage,
        symbol=symbol,
        start_date=args.start,
        end_date=args.end,
        train_split=args.train_split,
    )
    
    # Load data
    print(f"Loading {source} data for {config.symbol} from {config.start_date} to {config.end_date}...")
    
    if source == "sample":
        candles = get_sample_candles()
        # Filter by date range
        start = pd.Timestamp(config.start_date, tz="UTC")
        end = pd.Timestamp(config.end_date, tz="UTC")
        candles = [c for c in candles if start <= c.timestamp <= end]
        dataset_info = type('obj', (object,), {
            'symbol': config.symbol,
            'source': 'sample',
            'start_date': candles[0].timestamp,
            'end_date': candles[-1].timestamp,
            'n_candles': len(candles),
            'frequency': '1d',
            'dataset_id': 'sample',
            'missing_sessions': [],
            'duplicate_timestamps': 0,
            'incomplete_bars': 0,
        })()
    elif source == "csv":
        from ..data.loader import load_from_csv
        result = load_from_csv(Path(args.csv), config)
        candles = result.candles
        dataset_info = result.dataset_info
    elif source == "binance":
        from ..data.binance import BinanceDataError, load_from_binance
        try:
            result = load_from_binance(config, interval=args.interval)
        except BinanceDataError as exc:
            print(f"Binance data error: {exc}")
            print("Tip: Binance may block this network. Try a CSV export, or use --use-sample.")
            return 1
        candles = result.candles
        dataset_info = result.dataset_info
    else:
        result = load_from_yfinance(config)
        candles = result.candles
        dataset_info = result.dataset_info
    
    print(f"Loaded {len(candles)} candles")
    print(f"Dataset ID: {dataset_info.dataset_id}")
    if dataset_info.missing_sessions:
        print(f"Warning: {len(dataset_info.missing_sessions)} missing sessions")
    if dataset_info.duplicate_timestamps:
        print(f"Warning: {dataset_info.duplicate_timestamps} duplicate timestamps")
    if dataset_info.incomplete_bars:
        print(f"Warning: {dataset_info.incomplete_bars} incomplete bars")
    
    # Save normalized data if requested
    if args.save_data:
        save_path = Path(args.save_data)
        save_normalized_data(candles, save_path)
        print(f"Saved normalized data to {save_path}")
    
    # Create strategy - filter CLI args to only strategy params
    cli_args = {'command', 'func', 'strategy', 'use_sample', 'csv', 'save_data', 
                'capital', 'position_cap', 'commission', 'slippage', 'symbol', 
                'start', 'end', 'train_split', 'output', 'output_equity', 'equity_output',
                'source', 'interval', 'walk_forward', 'n_folds', 'dca_interval',
                'walk_forward_output'}
    
    # Strategy-specific params
    if args.strategy == "sma_crossover":
        strategy_param_names = {'fast_period', 'slow_period'}
    elif args.strategy == "sma_crossover_forecast":
        strategy_param_names = {'fast_period', 'slow_period', 'lookback_window', 'threshold'}
    elif args.strategy == "atr_trailing":
        strategy_param_names = {'channel_period', 'atr_period', 'atr_multiplier'}
    elif args.strategy == "core_satellite":
        strategy_param_names = {
            'core_fraction', 'sat_fraction', 'dca_fraction',
            'sat_target_weight', 'sat_band', 'trend_period', 'dca_day_of_week'
        }
    else:
        strategy_param_names = set()
    
    strategy_params = {k: v for k, v in vars(args).items() 
                       if k not in cli_args and k in strategy_param_names}
    strategy = get_strategy(args.strategy, **strategy_params)
    
    # Train if needed
    if hasattr(strategy, 'train'):
        print("Training strategy...")
        strategy.train(candles, config)
    
    # Run backtest
    print(f"Running backtest with {args.strategy}...")
    result = run_backtest(candles, config, dataset_info, strategy, args.strategy)
    
    # Benchmarks. The capped buy & hold takes the same risk as the strategy.
    bh_full = run_buy_and_hold(candles, config, capital_fraction=1.0)
    bh_fair = run_buy_and_hold(candles, config, capital_fraction=config.position_cap_pct)
    dca = run_dca(
        candles, config,
        interval=args.dca_interval,
        capital_fraction=config.position_cap_pct,
    )
    dca_full = run_dca(candles, config, interval=args.dca_interval)
    
    # Print results
    print("\n" + "=" * 60)
    print(f"BACKTEST RESULTS: {args.strategy}")
    print("=" * 60)
    print(f"Period: {config.start_date} to {config.end_date}")
    print(f"Initial Capital: ${config.initial_capital:,.2f}")
    print(f"Final Equity: ${result.equity_curve[-1].equity:,.2f}")
    print()
    
    for key, value in result.metrics.items():
        if isinstance(value, float):
            if 'ratio' in key or 'return' in key or 'drawdown' in key or 'rate' in key or 'factor' in key:
                print(f"  {key}: {value:.4f}")
            else:
                print(f"  {key}: {value:,.2f}")
        else:
            print(f"  {key}: {value}")
    
    def _bench_line(label: str, metrics: dict) -> str:
        return (
            f"  {label:<34} {metrics.get('total_return', 0):>+9.2%}  "
            f"Sharpe {metrics.get('sharpe_ratio', 0):>5.2f}  "
            f"MaxDD {metrics.get('max_drawdown', 0):>7.2%}"
        )
    
    print()
    print("BENCHMARKS")
    print(_bench_line("Buy & Hold, 100% invested", bh_full))
    print(_bench_line(f"Buy & Hold, {config.position_cap_pct:.0%} cap", bh_fair))
    print(_bench_line(f"DCA every {args.dca_interval} candles", dca_full))
    print(_bench_line(f"DCA, {config.position_cap_pct:.0%} cap", dca))
    excess = result.metrics.get('total_return', 0) - bh_fair.get('total_return', 0)
    print(f"  Strategy vs capped buy & hold: {excess:+.2%} excess return")
    
    print()
    print("TRAIN/TEST SPLIT:")
    print(f"  Train: {result.train_metrics.get('total_return', 0):.4%} return, "
          f"{result.train_metrics.get('n_trades', 0)} trades")
    print(f"  Test:  {result.test_metrics.get('total_return', 0):.4%} return, "
          f"{result.test_metrics.get('n_trades', 0)} trades")
    
    if args.walk_forward:
        print()
        try:
            walk = run_walk_forward(
                candles, config, dataset_info, strategy, args.strategy,
                n_folds=args.n_folds,
            )
        except ValueError as exc:
            print(f"WALK-FORWARD SKIPPED: {exc}")
        else:
            summary = walk.summary
            print("WALK-FORWARD")
            print(
                f"  {summary['n_folds']} folds, "
                f"train={summary['train_size']} candles, "
                f"test={summary['test_size']} candles"
            )
            for fold in walk.folds:
                open_note = (
                    f", {fold.n_open_positions} open" if fold.n_open_positions else ""
                )
                print(
                    f"  Fold {fold.fold}: test {fold.test_start:%Y-%m-%d}..{fold.test_end:%Y-%m-%d}"
                    f" | ret {fold.total_return:+.2%}"
                    f" | BH {fold.buy_hold_return:+.2%}"
                    f" | sharpe {fold.sharpe_ratio:.2f}"
                    f" | dd {fold.max_drawdown:.2%}"
                    f" | {fold.n_trades} closed{open_note}"
                )
            print(f"  Compounded strategy return:  {summary['compounded_return']:+.2%}")
            print(f"  Compounded capped BH:        {summary['compounded_buy_hold']:+.2%}")
            print(f"  Positive folds:              {summary['positive_folds']}/{summary['n_folds']}")
            print(f"  Folds beating capped BH:     {summary['folds_beating_buy_hold']}/{summary['n_folds']}")
            print(f"  Mean fold Sharpe:            {summary['mean_sharpe']:.2f}")
            
            if args.walk_forward_output:
                wf_path = Path(args.walk_forward_output)
                pd.DataFrame([f.to_dict() for f in walk.folds]).to_csv(wf_path, index=False)
                print(f"  Exported folds to {wf_path}")
    
    # Export trades
    if args.output:
        output_path = Path(args.output)
        trades_df = pd.DataFrame([t.to_dict() for t in result.trades])
        trades_df.to_csv(output_path, index=False)
        print(f"\nExported {len(result.trades)} trades to {output_path}")
    
    # Export equity curve
    if args.equity_output:
        equity_path = Path(args.equity_output)
        equity_df = pd.DataFrame([
            {
                "timestamp": e.timestamp.isoformat(),
                "equity": e.equity,
                "cash": e.cash,
                "positions_value": e.positions_value,
                "drawdown": e.drawdown,
            }
            for e in result.equity_curve
        ])
        equity_df.to_csv(equity_path, index=False)
        print(f"Exported equity curve to {equity_path}")
    
    return 0


def list_strategies(args: argparse.Namespace) -> int:
    """List available strategies."""
    print("Available strategies:")
    print("  sma_crossover          - Long-only SMA crossover (default: 20/50)")
    print("  sma_crossover_forecast - SMA crossover with forecast filter")
    print("  atr_trailing           - Channel breakout with ATR trailing stop")
    print("  core_satellite         - Core trend + Satellite rebalance + DCA (BTC/USDT)")
    return 0


def run_bands_command(args: argparse.Namespace) -> int:
    """Run a BTC core + USDT reserve band rebalancer."""
    from ..backtest import run_band_sleeve, run_rebalance_bands

    source = args.source
    config = BacktestConfig(
        initial_capital=args.capital,
        position_cap_pct=1.0,
        commission_bps=args.commission,
        slippage_bps=args.slippage,
        symbol=args.symbol,
        start_date=args.start,
        end_date=args.end,
    )

    print(f"Loading {source} data for {config.symbol} from {config.start_date} to {config.end_date}...")
    if source == "sample":
        all_candles = get_sample_candles()
        start = pd.Timestamp(config.start_date, tz="UTC")
        end = pd.Timestamp(config.end_date, tz="UTC")
        candles = [c for c in all_candles if start <= c.timestamp <= end]
    elif source == "csv":
        from ..data.loader import load_from_csv
        candles = load_from_csv(Path(args.csv), config).candles
    elif source == "binance":
        from ..data.binance import BinanceDataError, load_from_binance
        try:
            candles = load_from_binance(config, interval=args.interval).candles
        except BinanceDataError as exc:
            print(f"Binance data error: {exc}")
            return 1
    else:
        from ..data import load_from_yfinance
        candles = load_from_yfinance(config).candles

    if not candles:
        print("No candles loaded.")
        return 1
    print(f"Loaded {len(candles)} candles")
    first_price = candles[0].close
    print(f"Initial: {config.initial_capital / first_price:.6f} {config.symbol} @ {first_price:.2f}")

    if args.mode == "grid":
        result = run_band_sleeve(
            candles,
            config,
            core_fraction=args.core_fraction,
            band=args.band,
            trade_fraction=args.trade_fraction,
            initial_reserve_fraction=args.initial_reserve,
            use_trend_filter=args.trend_filter,
            trend_period=args.trend_period,
        )
    else:
        result = run_rebalance_bands(
            candles,
            config,
            target_btc_weight=args.target_weight,
            band=args.band,
            use_trend_filter=args.trend_filter,
            trend_period=args.trend_period,
            bear_target_btc_weight=args.bear_target_weight,
        )

    m = result.metrics
    print()
    print(f"BAND RESULT: {args.mode}")
    print("=" * 60)
    print(f"Final equity:        ${m['final_equity']:,.2f}")
    print(f"Total return:        {m['total_return']:+.2%}")
    print(f"Annualized return:   {m['annualized_return']:+.2%}")
    print(f"Sharpe / Sortino:    {m['sharpe_ratio']:.2f} / {m['sortino_ratio']:.2f}")
    print(f"Max drawdown:        {m['max_drawdown']:.2%}")
    print(f"Fees paid:           ${m['fees_paid']:,.2f}")
    print()
    print(f"Final BTC:           {result.final_btc:.6f} ({m['btc_change_pct']:+.1%})")
    print(f"Final USDT:          ${result.final_usdt:,.2f}")
    print(f"Sells / buys:        {m['n_sells']} / {m['n_buys']}")
    if "round_trips" in m:
        print(f"Round trips:         {m['round_trips']}")
    print(f"USDT raised (gross): ${m['usdt_from_sells']:,.2f}")
    print(f"USDT spent on buys:  ${m['usdt_spent_on_buys']:,.2f}")
    print(f"Avg BTC weight:      {m['avg_btc_weight']:.1%}")
    print()
    print("Trades:")
    for trade in result.trades:
        print(
            f"  {trade.timestamp:%Y-%m-%d} {trade.side:4s} "
            f"{trade.quantity:.6f} @ {trade.price:,.2f} "
            f"= ${trade.usdt:,.2f} (fee ${trade.fee:.2f})"
        )

    if args.trades_output:
        out = pd.DataFrame([t.to_dict() for t in result.trades])
        out.to_csv(args.trades_output, index=False)
        print(f"Exported trades to {args.trades_output}")

    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Trading Desk - Local strategy replay and analysis",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    
    # Backtest command
    bt = subparsers.add_parser("backtest", help="Run a backtest")
    bt.add_argument("--symbol", default=None, help="Symbol to trade (default: SPY, or BTCUSDT for binance)")
    bt.add_argument("--start", default="2020-01-01", help="Start date (YYYY-MM-DD)")
    bt.add_argument("--end", default="2024-12-31", help="End date (YYYY-MM-DD)")
    bt.add_argument("--strategy", default="sma_crossover", help="Strategy name")
    bt.add_argument("--capital", type=float, default=10000, help="Initial capital")
    bt.add_argument("--position-cap", type=float, default=0.25, help="Max position as fraction of capital")
    bt.add_argument("--commission", type=float, default=10, help="Commission in basis points")
    bt.add_argument("--slippage", type=float, default=5, help="Slippage in basis points")
    bt.add_argument("--train-split", type=float, default=0.7, help="Train/test split ratio")
    bt.add_argument(
        "--source",
        choices=["yfinance", "sample", "binance", "csv"],
        default=None,
        help="Data source (default: yfinance; --use-sample and --csv imply theirs)",
    )
    bt.add_argument("--interval", default="1d", help="Binance interval: 1h, 4h, 1d, 1w")
    bt.add_argument("--use-sample", action="store_true", help="Use bundled sample data (offline)")
    bt.add_argument("--csv", help="Load data from CSV file")
    bt.add_argument("--save-data", help="Save normalized data to CSV")
    bt.add_argument("--output", help="Export trades to CSV")
    bt.add_argument("--equity-output", help="Export equity curve to CSV")
    bt.add_argument(
        "--walk-forward",
        action="store_true",
        help="Roll train/test windows across the data",
    )
    bt.add_argument("--n-folds", type=int, default=4, help="Walk-forward folds (default: 4)")
    bt.add_argument(
        "--walk-forward-output",
        help="Export walk-forward fold metrics to CSV",
    )
    bt.add_argument(
        "--dca-interval",
        type=int,
        default=7,
        help="Candles between DCA buys in the benchmark (default: 7)",
    )
    
    # Strategy-specific args
    bt.add_argument("--fast-period", type=int, default=20, help="Fast SMA period")
    bt.add_argument("--slow-period", type=int, default=50, help="Slow SMA period")
    bt.add_argument("--lookback-window", type=int, default=60, help="Forecast lookback window")
    bt.add_argument("--threshold", type=float, default=0.0, help="Forecast threshold")
    bt.add_argument("--channel-period", type=int, default=20, help="ATR breakout look-back")
    bt.add_argument("--atr-period", type=int, default=14, help="ATR smoothing period")
    bt.add_argument("--atr-multiplier", type=float, default=2.5, help="ATR stop multiplier")
    # Core-Satellite-DCA args
    bt.add_argument("--core-fraction", type=float, default=0.60, help="Core trend allocation (default: 0.60)")
    bt.add_argument("--sat-fraction", type=float, default=0.30, help="Satellite rebalance allocation (default: 0.30)")
    bt.add_argument("--dca-fraction", type=float, default=0.10, help="DCA allocation (default: 0.10)")
    bt.add_argument("--sat-target-weight", type=float, default=0.70, help="Satellite BTC target weight (default: 0.70)")
    bt.add_argument("--sat-band", type=float, default=0.15, help="Satellite rebalance band (default: 0.15)")
    bt.add_argument("--trend-period", type=int, default=200, help="Core trend SMA period (default: 200)")
    bt.add_argument("--dca-day-of-week", type=int, default=4, help="DCA day 0=Mon..4=Fri (default: 4)")
    
    bt.set_defaults(func=run_backtest_command)
    
    # List strategies
    ls = subparsers.add_parser("list-strategies", help="List available strategies")
    ls.set_defaults(func=list_strategies)

    # Band rebalancer (BTC core + USDT reserve)
    bands = subparsers.add_parser(
        "bands",
        help="Run a core + sleeve band rebalancer that raises USDT from BTC swings",
    )
    bands.add_argument("--symbol", default="BTCUSDT", help="Trading pair (default: BTCUSDT)")
    bands.add_argument("--start", default="2020-01-01", help="Start date (YYYY-MM-DD)")
    bands.add_argument("--end", default="2024-12-31", help="End date (YYYY-MM-DD)")
    bands.add_argument(
        "--source",
        choices=["binance", "sample", "csv", "yfinance"],
        default="binance",
        help="Data source (default: binance)",
    )
    bands.add_argument("--interval", default="1d", help="Binance interval: 1h, 4h, 1d, 1w")
    bands.add_argument("--csv", help="CSV file when --source csv")
    bands.add_argument("--capital", type=float, default=10000, help="Initial capital in USDT")
    bands.add_argument("--commission", type=float, default=10, help="Commission in basis points")
    bands.add_argument("--slippage", type=float, default=5, help="Slippage in basis points")
    bands.add_argument(
        "--mode",
        choices=["rebalance", "grid"],
        default="rebalance",
        help="rebalance = constant mix (never runs out); grid = fixed sleeve",
    )
    bands.add_argument(
        "--target-weight",
        type=float,
        default=0.70,
        help="Target BTC weight for rebalance mode (default: 0.70)",
    )
    bands.add_argument("--band", type=float, default=0.05, help="Weight/price band (default: 0.05)")
    bands.add_argument(
        "--core-fraction",
        type=float,
        default=0.70,
        help="Never-sold core fraction for grid mode (default: 0.70)",
    )
    bands.add_argument(
        "--trade-fraction",
        type=float,
        default=1 / 3,
        help="Sleeve fraction traded per trigger in grid mode (default: 1/3)",
    )
    bands.add_argument(
        "--initial-reserve",
        type=float,
        default=0.25,
        help="Sleeve fraction sold at the first close in grid mode (default: 0.25)",
    )
    bands.add_argument("--trend-period", type=int, default=200, help="Trend filter SMA period")
    bands.add_argument(
        "--trend-filter",
        action="store_true",
        help="Only buy back while price is above the trend SMA",
    )
    bands.add_argument(
        "--bear-target-weight",
        type=float,
        default=None,
        help="Rebalance target while price is below the trend SMA (e.g. 0.3)",
    )
    bands.add_argument("--trades-output", help="Export band trades to CSV")
    bands.set_defaults(func=run_bands_command)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    exit(main())