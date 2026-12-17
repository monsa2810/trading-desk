# Trading Desk - Local Strategy Replay & Analysis

Paper-only trading desk for strategy backtesting, walk-forward analysis, and BTC/USDT portfolio management. No API keys, no live orders, no account access.

## Features
- **Data sources**: Bundled sample, CSV, Yahoo Finance, Binance public klines (1h/4h/1d/1w, no keys)
- **Strategies**: SMA crossover, SMA + forecast filter, ATR trailing stop, **Core-Satellite-DCA**
- **Benchmarks**: Risk-matched Buy & Hold (same capital cap), DCA
- **Walk-forward**: Rolling train/test folds, fresh capital per fold, capped benchmark
- **BTC Bands**: Core+sleeve rebalancer (constant-mix or fixed grid) with trend filter
- **Dark GUI**: Candles+volume, equity+drawdown, trade log, replay, CSV export
- **Offline-first**: Works with bundled synthetic data; Binance data cached locally

## Quick Start

```bash
# 1. Create venv
python -m venv .venv
.venv\Scripts\activate  # Windows
# source .venv/bin/activate  # Linux/Mac

# 2. Install deps
pip install -r requirements.txt

# 3. Run GUI
python -m src.ui.main_window

# 4. Or run CLI backtest
python -m src.cli.main backtest --use-sample --strategy core_satellite
```

## CLI Examples

```bash
# Download Binance BTCUSDT daily data (public, no API key)
python -m src.cli.main backtest \
  --source binance --symbol BTCUSDT --interval 1d \
  --start 2020-01-01 --end 2024-12-31 \
  --save-data data/btc_1d.csv

# Core-Satellite-DCA backtest on local CSV
python -m src.cli.main backtest \
  --source csv --csv data/btc_1d.csv \
  --capital 10000 \
  --strategy core_satellite \
  --core-fraction 0.6 --sat-fraction 0.3 --dca-fraction 0.1 \
  --sat-target-weight 0.7 --sat-band 0.15 --trend-period 200 \
  --output trades.csv --equity-output equity.csv

# Walk-forward validation
python -m src.cli.main backtest \
  --source binance --symbol BTCUSDT --interval 1d \
  --start 2020-01-01 --end 2024-12-31 \
  --strategy core_satellite --walk-forward --n-folds 4

# Band rebalancer (USDT reserve generator)
python -m src.cli.main bands \
  --source binance --symbol BTCUSDT \
  --start 2020-01-01 --end 2024-12-31 \
  --mode rebalance --target-weight 0.7 --band 0.05 \
  --trend-filter --trend-period 200
```

## Core-Satellite-DCA Strategy

Three independent sleeves executed at each daily close:

| Sleeve | Allocation | Rule |
|--------|------------|------|
| **Core** | 60% | Long BTC if `close > SMA(200)`, else 0% |
| **Satellite** | 30% | Constant-mix rebalance to 70% BTC / 30% USDT ±15% band |
| **DCA** | 10% | Fixed USDT purchase every Friday |

**Parameters** (all configurable):
- `core_fraction`, `sat_fraction`, `dca_fraction` (sum = 1.0)
- `sat_target_weight` (BTC weight inside satellite)
- `sat_band` (rebalance trigger band)
- `trend_period` (SMA for core)
- `dca_day_of_week` (0=Mon .. 4=Fri)

## Project Structure
```
trading-desk/
├── src/
│   ├── core/types.py           # Dataclasses: Candle, Signal, Trade, Config, Result
│   ├── data/
│   │   ├── binance.py          # Binance public REST /api/v3/klines (paginated, mirrors)
│   │   └── loader.py           # CSV / Yahoo Finance loaders
│   ├── strategies/base.py      # All strategies + get_strategy()
│   ├── backtest/
│   │   ├── engine.py           # Event-driven backtest + Core-Satellite executor
│   │   ├── walkforward.py      # Rolling WF analysis
│   │   └── bands.py            # Core+sleeve rebalancer
│   ├── ui/
│   │   ├── main_window.py      # PyQt6 GUI (charts, trade log, replay, dialogs)
│   │   ├── charts.py           # Candlestick + equity charts (pyqtgraph)
│   │   ├── trade_log.py        # Trade table with CSV export
│   │   └── replay_controls.py  # Play/pause/step slider
│   └── cli/main.py             # CLI entry point
├── tests/                      # 69 tests (unit + GUI offscreen)
├── data/                       # Local CSV cache (gitignored)
├── requirements.txt
└── README.md
```

## Data & Privacy
- **No API keys ever**: Binance uses public `/api/v3/klines` only
- **No account access**: No balance reads, no order placement, no withdrawals
- **Local only**: All data stays in `data/` and your CSV exports
- **Binance mirrors**: Auto-fallback to `data-api.binance.vision`, `api1/2.binance.com` on 403/451

## Tests
```bash
python -m pytest tests/ -q
# 69 passed (core, data, binance, strategies, backtest, walkforward, bands, charts)
```

## Requirements
- Python 3.11+
- PyQt6, pyqtgraph, pandas, numpy, requests

## License
MIT - Use at your own risk. Not financial advice.