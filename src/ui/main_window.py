"""Main application window."""

from __future__ import annotations
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Optional
import pandas as pd

from PyQt6 import QtCore, QtWidgets, QtGui

from ..core.types import (
    Candle, Trade, EquityPoint, Signal, BacktestConfig, BacktestResult,
    SignalType,
)
from ..data import get_sample_candles
from ..strategies import get_strategy, SMACrossoverStrategy
from ..backtest import (
    run_band_sleeve, run_backtest, run_buy_and_hold, run_dca, run_rebalance_bands,
    run_walk_forward,
)
from .charts import CandlestickChart, EquityChart, ChartData
from .trade_log import TradeLogWidget, TradeDetailWidget
from .replay_controls import ReplayControls


@dataclass
class AppState:
    """Application state."""
    candles: list[Candle] = None
    trades: list[Trade] = None
    equity_curve: list[EquityPoint] = None
    signals: list[Signal] = None
    current_idx: int = 0
    config: BacktestConfig = None
    result: BacktestResult = None
    bh_metrics: dict = None
    bh_full_metrics: dict = None
    dca_metrics: dict = None
    dataset_info: object = None
    strategy_name: str = "sma_crossover"
    strategy_params: dict = None


class MainWindow(QtWidgets.QMainWindow):
    """Main trading desk window."""
    
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Trading Desk - Local Strategy Replay")
        self.resize(1600, 1000)
        
        self.state = AppState()
        self._setup_ui()
        self._apply_dark_theme()
        
        # Load sample data on startup
        QtCore.QTimer.singleShot(100, self._load_sample_data)
    
    def _setup_ui(self) -> None:
        """Setup the main UI layout."""
        # Central widget with splitter
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        main_layout = QtWidgets.QHBoxLayout(central)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)
        
        # Main splitter (charts | side panel)
        main_splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        main_layout.addWidget(main_splitter)
        
        # Left side - Charts
        charts_widget = QtWidgets.QWidget()
        charts_layout = QtWidgets.QVBoxLayout(charts_widget)
        charts_layout.setContentsMargins(4, 4, 4, 4)
        charts_layout.setSpacing(4)
        
        # Candlestick chart
        self.candle_chart = CandlestickChart()
        self.candle_chart.trade_clicked.connect(self._on_trade_clicked)
        charts_layout.addWidget(self.candle_chart, 3)
        
        # Equity chart
        self.equity_chart = EquityChart()
        charts_layout.addWidget(self.equity_chart, 1)
        
        # Replay controls
        self.replay_controls = ReplayControls()
        self.replay_controls.play_clicked.connect(self._on_play)
        self.replay_controls.pause_clicked.connect(self._on_pause)
        self.replay_controls.step_clicked.connect(self._on_step)
        self.replay_controls.reset_clicked.connect(self._on_reset)
        self.replay_controls.speed_changed.connect(self._on_speed_changed)
        self.replay_controls.index_changed.connect(self._on_index_changed)
        charts_layout.addWidget(self.replay_controls)
        
        main_splitter.addWidget(charts_widget)
        
        # Right side - Trade log and details
        side_widget = QtWidgets.QWidget()
        side_layout = QtWidgets.QVBoxLayout(side_widget)
        side_layout.setContentsMargins(4, 4, 4, 4)
        side_layout.setSpacing(4)
        
        # Trade log
        self.trade_log = TradeLogWidget()
        self.trade_log.trade_selected.connect(self._on_trade_selected)
        side_layout.addWidget(self.trade_log, 2)
        
        # Trade details
        self.trade_details = TradeDetailWidget()
        side_layout.addWidget(self.trade_details, 1)
        
        # Metrics panel
        self.metrics_panel = self._create_metrics_panel()
        side_layout.addWidget(self.metrics_panel)
        
        main_splitter.addWidget(side_widget)
        main_splitter.setSizes([1100, 500])
        
        # Status bar
        self.statusBar().showMessage("Ready")
        
        # Menu bar
        self._create_menu_bar()
    
    def _create_metrics_panel(self) -> QtWidgets.QWidget:
        """Create metrics comparison panel."""
        panel = QtWidgets.QGroupBox("Performance Comparison")
        panel.setStyleSheet("""
            QGroupBox {
                color: #ffffff;
                font-weight: bold;
                border: 1px solid #333333;
                border-radius: 4px;
                margin-top: 8px;
                padding-top: 8px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 8px;
                padding: 0 4px;
            }
        """)
        
        layout = QtWidgets.QVBoxLayout(panel)
        
        # Table for metrics
        self.metrics_table = QtWidgets.QTableWidget()
        self.metrics_table.setColumnCount(4)
        self.metrics_table.setHorizontalHeaderLabels(
            ["Metric", "Strategy", "Buy & Hold (cap)", "Difference"]
        )
        self.metrics_table.horizontalHeader().setStretchLastSection(True)
        self.metrics_table.setMaximumHeight(250)
        self.metrics_table.setStyleSheet("""
            QTableWidget {
                background-color: #1e1e1e;
                color: #ffffff;
                gridline-color: #333333;
            }
            QHeaderView::section {
                background-color: #2d2d2d;
                color: #ffffff;
                padding: 4px;
                border: 1px solid #333333;
            }
        """)
        layout.addWidget(self.metrics_table)
        
        return panel
    
    def _create_menu_bar(self) -> None:
        """Create menu bar."""
        menubar = self.menuBar()
        
        # File menu
        file_menu = menubar.addMenu("&File")
        
        load_action = QtGui.QAction("&Load CSV Data...", self)
        load_action.triggered.connect(self._load_csv)
        file_menu.addAction(load_action)
        
        load_binance_action = QtGui.QAction("Load &Binance Data...", self)
        load_binance_action.triggered.connect(self._load_binance)
        file_menu.addAction(load_binance_action)
        
        run_action = QtGui.QAction("&Run Backtest...", self)
        run_action.triggered.connect(self._run_backtest_dialog)
        file_menu.addAction(run_action)
        
        file_menu.addSeparator()
        
        export_trades_action = QtGui.QAction("Export &Trades...", self)
        export_trades_action.triggered.connect(self._export_trades)
        file_menu.addAction(export_trades_action)
        
        export_equity_action = QtGui.QAction("Export &Equity Curve...", self)
        export_equity_action.triggered.connect(self._export_equity)
        file_menu.addAction(export_equity_action)
        
        file_menu.addSeparator()
        
        exit_action = QtGui.QAction("E&xit", self)
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)
        
        # View menu
        view_menu = menubar.addMenu("&View")
        
        reset_view_action = QtGui.QAction("&Reset View", self)
        reset_view_action.triggered.connect(self._reset_view)
        view_menu.addAction(reset_view_action)
        
        view_menu.addSeparator()
        
        walk_forward_action = QtGui.QAction("&Walk-Forward Analysis...", self)
        walk_forward_action.triggered.connect(self._run_walk_forward)
        view_menu.addAction(walk_forward_action)

        bands_action = QtGui.QAction("BTC &Bands / USDT Reserve...", self)
        bands_action.triggered.connect(self._show_bands)
        view_menu.addAction(bands_action)
        
        # Help menu
        help_menu = menubar.addMenu("&Help")
        
        about_action = QtGui.QAction("&About", self)
        about_action.triggered.connect(self._show_about)
        help_menu.addAction(about_action)
    
    def _apply_dark_theme(self) -> None:
        """Apply dark theme."""
        self.setStyleSheet("""
            QMainWindow {
                background-color: #1e1e1e;
            }
            QWidget {
                background-color: #1e1e1e;
                color: #ffffff;
            }
            QGroupBox {
                border: 1px solid #333333;
                border-radius: 4px;
                margin-top: 8px;
                padding-top: 8px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 8px;
                padding: 0 4px;
                color: #ffffff;
            }
            QPushButton {
                background-color: #2d2d2d;
                color: #ffffff;
                border: 1px solid #333333;
                border-radius: 4px;
                padding: 6px 12px;
            }
            QPushButton:hover {
                background-color: #3d3d3d;
                border-color: #00b894;
            }
            QPushButton:pressed {
                background-color: #00b894;
            }
            QPushButton:disabled {
                background-color: #1e1e1e;
                color: #666666;
            }
            QComboBox {
                background-color: #2d2d2d;
                color: #ffffff;
                border: 1px solid #333333;
                border-radius: 4px;
                padding: 4px 8px;
            }
            QComboBox::drop-down {
                border: none;
            }
            QComboBox QAbstractItemView {
                background-color: #2d2d2d;
                color: #ffffff;
                selection-background-color: #00b894;
            }
            QSlider::groove:horizontal {
                border: 1px solid #333333;
                height: 6px;
                background: #2d2d2d;
                border-radius: 3px;
            }
            QSlider::handle:horizontal {
                background: #00b894;
                border: 1px solid #00b894;
                width: 14px;
                margin: -5px 0;
                border-radius: 7px;
            }
            QSlider::handle:horizontal:hover {
                background: #00cec9;
            }
            QMenuBar {
                background-color: #1e1e1e;
                color: #ffffff;
            }
            QMenuBar::item:selected {
                background-color: #2d2d2d;
            }
            QMenu {
                background-color: #2d2d2d;
                color: #ffffff;
                border: 1px solid #333333;
            }
            QMenu::item:selected {
                background-color: #00b894;
            }
            QStatusBar {
                background-color: #1e1e1e;
                color: #b2bec3;
            }
            QLabel {
                color: #ffffff;
            }
        """)
    
    def _load_sample_data(self) -> None:
        """Load bundled sample data."""
        try:
            self.statusBar().showMessage("Loading sample data...")
            candles = get_sample_candles()
            
            # Default config
            config = BacktestConfig(
                symbol="SPY",
                start_date="2020-01-01",
                end_date="2024-12-31",
            )
            
            # Filter candles to date range
            start = pd.Timestamp(config.start_date, tz="UTC")
            end = pd.Timestamp(config.end_date, tz="UTC")
            candles = [c for c in candles if start <= c.timestamp <= end]
            
            self.state.candles = candles
            self.state.config = config
            
            # Run default strategy
            self._run_strategy("sma_crossover")
            
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, "Error", f"Failed to load sample data: {e}")
            self.statusBar().showMessage("Error loading data")
    
    def _run_strategy(self, strategy_name: str, **params) -> None:
        """Run a strategy and update UI."""
        if not self.state.candles or not self.state.config:
            return
        
        try:
            self.statusBar().showMessage(f"Running {strategy_name}...")
            QtWidgets.QApplication.processEvents()
            
            # Create strategy
            strategy = get_strategy(strategy_name, **params)
            
            # Train if needed
            if hasattr(strategy, 'train'):
                strategy.train(self.state.candles, self.state.config)
            
            # Create dataset info (reuse the loaded one when it still matches)
            from ..core.types import DatasetInfo
            loaded = self.state.dataset_info
            if (
                loaded is not None
                and getattr(loaded, "n_candles", None) == len(self.state.candles)
                and getattr(loaded, "symbol", None) == self.state.config.symbol
            ):
                dataset_info = loaded
            else:
                dataset_info = DatasetInfo(
                    symbol=self.state.config.symbol,
                    source="sample",
                    start_date=self.state.candles[0].timestamp,
                    end_date=self.state.candles[-1].timestamp,
                    n_candles=len(self.state.candles),
                    frequency="1d",
                    dataset_id="sample",
                    missing_sessions=[],
                    duplicate_timestamps=0,
                    incomplete_bars=0,
                )
            
            # Run backtest
            result = run_backtest(
                self.state.candles,
                self.state.config,
                dataset_info,
                strategy,
                strategy_name,
            )
            
            # Benchmarks: capped buy & hold takes the same risk as the strategy
            bh_fair = run_buy_and_hold(
                self.state.candles,
                self.state.config,
                capital_fraction=self.state.config.position_cap_pct,
            )
            bh_full = run_buy_and_hold(
                self.state.candles, self.state.config, capital_fraction=1.0
            )
            dca_metrics = run_dca(
                self.state.candles,
                self.state.config,
                capital_fraction=self.state.config.position_cap_pct,
            )
            
            # Update state
            self.state.result = result
            self.state.trades = result.trades
            self.state.equity_curve = result.equity_curve
            self.state.signals = strategy.generate_signals(self.state.candles, self.state.config)
            self.state.bh_metrics = bh_fair
            self.state.bh_full_metrics = bh_full
            self.state.dca_metrics = dca_metrics
            self.state.strategy_name = strategy_name
            self.state.strategy_params = dict(params)
            self.state.current_idx = 0
            
            # Update UI
            self._update_charts()
            self._update_trade_log()
            self._update_metrics()
            self._update_replay_controls()
            
            self.statusBar().showMessage(
                f"Done: {len(result.trades)} trades, "
                f"Return: {result.metrics.get('total_return', 0):.2%}, "
                f"Fees: ${result.metrics.get('total_fees', 0):.2f}"
            )
            
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, "Backtest Error", f"Failed to run strategy: {e}")
            self.statusBar().showMessage("Backtest failed")
    
    def _update_charts(self) -> None:
        """Update chart data."""
        if not self.state.candles or not self.state.equity_curve:
            return
        
        chart_data = ChartData(
            candles=self.state.candles,
            trades=self.state.trades or [],
            equity_curve=self.state.equity_curve,
            signals=self.state.signals or [],
            current_idx=self.state.current_idx,
        )
        
        self.candle_chart.set_data(chart_data)
        self.equity_chart.set_data(self.state.equity_curve)
        
        # Update replay position
        self.candle_chart.set_current_index(self.state.current_idx)
        self.equity_chart.set_current_index(self.state.current_idx)
    
    def _update_trade_log(self) -> None:
        """Update trade log table."""
        self.trade_log.set_trades(self.state.trades or [])
    
    def _update_metrics(self) -> None:
        """Update metrics comparison table."""
        if not self.state.result or not self.state.bh_metrics:
            return
        
        m = self.state.result.metrics
        bh = self.state.bh_metrics
        bh_full = self.state.bh_full_metrics or {}
        dca = self.state.dca_metrics or {}
        
        metrics_to_show = [
            ("Total Return", m.get('total_return', 0), bh.get('total_return', 0), "%"),
            ("Annualized Return", m.get('annualized_return', 0), bh.get('annualized_return', 0), "%"),
            ("Volatility", m.get('volatility', 0), bh.get('volatility', 0), "%"),
            ("Sharpe Ratio", m.get('sharpe_ratio', 0), bh.get('sharpe_ratio', 0), ""),
            ("Max Drawdown", m.get('max_drawdown', 0), bh.get('max_drawdown', 0), "%"),
            ("Win Rate", m.get('win_rate', 0), 0, "%"),
            ("Profit Factor", m.get('profit_factor', 0), 0, ""),
            ("Calmar Ratio", m.get('calmar_ratio', 0), 0, ""),
            ("# Trades", m.get('n_trades', 0), bh.get('n_trades', 0), ""),
            ("Total Fees", m.get('total_fees', 0), 0, "$"),
            ("vs DCA Return", m.get('total_return', 0), dca.get('total_return', 0), "%"),
            ("vs Buy & Hold 100%", m.get('total_return', 0), bh_full.get('total_return', 0), "%"),
        ]
        
        self.metrics_table.setRowCount(len(metrics_to_show))
        
        for row, (name, strat_val, bh_val, fmt) in enumerate(metrics_to_show):
            self.metrics_table.setItem(row, 0, QtWidgets.QTableWidgetItem(name))
            
            if fmt == "%":
                strat_text = f"{strat_val:.2%}" if isinstance(strat_val, float) else str(strat_val)
                bh_text = f"{bh_val:.2%}" if isinstance(bh_val, float) else str(bh_val)
                diff = strat_val - bh_val if isinstance(strat_val, float) and isinstance(bh_val, float) else 0
                diff_text = f"{diff:.2%}" if isinstance(diff, float) else ""
            elif fmt == "$":
                strat_text = f"${strat_val:.2f}"
                bh_text = f"${bh_val:.2f}" if bh_val else "N/A"
                diff = strat_val - bh_val if isinstance(bh_val, float) else 0
                diff_text = f"${diff:.2f}" if isinstance(diff, float) else ""
            else:
                strat_text = f"{strat_val:.4f}" if isinstance(strat_val, float) else str(strat_val)
                bh_text = f"{bh_val:.4f}" if isinstance(bh_val, float) else str(bh_val)
                diff = strat_val - bh_val if isinstance(strat_val, float) and isinstance(bh_val, float) else 0
                diff_text = f"{diff:.4f}" if isinstance(diff, float) else ""
            
            self.metrics_table.setItem(row, 1, QtWidgets.QTableWidgetItem(strat_text))
            self.metrics_table.setItem(row, 2, QtWidgets.QTableWidgetItem(bh_text))
            
            diff_item = QtWidgets.QTableWidgetItem(diff_text)
            if isinstance(diff, float):
                if diff > 0:
                    diff_item.setForeground(QtGui.QColor('#00b894'))
                elif diff < 0:
                    diff_item.setForeground(QtGui.QColor('#e17055'))
            self.metrics_table.setItem(row, 3, diff_item)
        
        self.metrics_table.resizeColumnsToContents()
    
    def _update_replay_controls(self) -> None:
        """Update replay controls."""
        if not self.state.candles:
            return
        
        max_idx = len(self.state.candles) - 1
        self.replay_controls.set_max_index(max_idx)
        self.replay_controls.set_current_index(
            self.state.current_idx,
            self.state.candles[self.state.current_idx].timestamp.strftime('%Y-%m-%d')
        )
    
    def _on_play(self) -> None:
        """Handle play."""
        self._start_replay_timer()
    
    def _on_pause(self) -> None:
        """Handle pause."""
        self._stop_replay_timer()
    
    def _on_step(self) -> None:
        """Handle step forward."""
        if self.state.current_idx < len(self.state.candles) - 1:
            self.state.current_idx += 1
            self._update_replay_position()
    
    def _on_reset(self) -> None:
        """Handle reset."""
        self._stop_replay_timer()
        self.state.current_idx = 0
        self._update_replay_position()
    
    def _on_speed_changed(self, ms: int) -> None:
        """Handle speed change."""
        if hasattr(self, '_replay_timer'):
            self._replay_timer.setInterval(ms)
    
    def _on_index_changed(self, idx: int) -> None:
        """Handle manual slider change."""
        self.state.current_idx = idx
        self._update_replay_position()
    
    def _start_replay_timer(self) -> None:
        """Start replay timer."""
        if not hasattr(self, '_replay_timer'):
            self._replay_timer = QtCore.QTimer()
            self._replay_timer.timeout.connect(self._on_step)
        self._replay_timer.start(100)
    
    def _stop_replay_timer(self) -> None:
        """Stop replay timer."""
        if hasattr(self, '_replay_timer'):
            self._replay_timer.stop()
    
    def _update_replay_position(self) -> None:
        """Update charts for current replay position."""
        if not self.state.candles:
            return
        
        # Update charts with current index
        chart_data = ChartData(
            candles=self.state.candles,
            trades=self.state.trades or [],
            equity_curve=self.state.equity_curve,
            signals=self.state.signals or [],
            current_idx=self.state.current_idx,
        )
        self.candle_chart.set_data(chart_data)
        self.candle_chart.set_current_index(self.state.current_idx)
        self.equity_chart.set_current_index(self.state.current_idx)
        
        # Update replay controls
        self.replay_controls.set_current_index(
            self.state.current_idx,
            self.state.candles[self.state.current_idx].timestamp.strftime('%Y-%m-%d')
        )
    
    def _on_trade_clicked(self, trade: Trade) -> None:
        """Handle trade click on chart."""
        self.trade_details.set_trade(trade)
        self.statusBar().showMessage(f"Selected trade: {trade.symbol} {trade.side.value} "
                                     f"${trade.entry_price:.2f} -> ${trade.exit_price:.2f} "
                                     f"Net: ${trade.net_pnl:.2f}")
    
    def _on_trade_selected(self, trade: Trade) -> None:
        """Handle trade selection in log."""
        self.trade_details.set_trade(trade)
        
        # Find trade in chart and jump to it
        if trade.entry_timestamp:
            for i, candle in enumerate(self.state.candles):
                if candle.timestamp >= trade.entry_timestamp:
                    self.state.current_idx = i
                    self._update_replay_position()
                    break
    
    def _load_binance(self) -> None:
        """Load public market data from Binance (read-only, no API key)."""
        from .binance_dialog import BinanceDialog
        from ..data.binance import BinanceDataError, load_from_binance

        dialog = BinanceDialog(self.state.config, self)
        if dialog.exec() != QtWidgets.QDialog.DialogCode.Accepted:
            return

        symbol, interval, start, end = dialog.values()
        base = self.state.config or BacktestConfig()
        config = replace(base, symbol=symbol, start_date=start, end_date=end)

        self.statusBar().showMessage(f"Downloading {symbol} {interval} from Binance...")
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
        try:
            result = load_from_binance(config, interval=interval)
        except BinanceDataError as exc:
            QtWidgets.QApplication.restoreOverrideCursor()
            QtWidgets.QMessageBox.warning(
                self,
                "Binance Unavailable",
                f"{exc}\n\nTry the bundled sample data or a CSV export instead.",
            )
            self.statusBar().showMessage("Binance load failed")
            return
        except Exception as exc:
            QtWidgets.QApplication.restoreOverrideCursor()
            QtWidgets.QMessageBox.critical(
                self, "Error", f"Failed to load Binance data: {exc}"
            )
            self.statusBar().showMessage("Binance load failed")
            return
        finally:
            if QtWidgets.QApplication.overrideCursor() is not None:
                QtWidgets.QApplication.restoreOverrideCursor()

        self.state.candles = result.candles
        self.state.config = config
        self.state.dataset_info = result.dataset_info
        self._run_strategy("sma_crossover")

    def _load_csv(self) -> None:
        """Load data from CSV file."""
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Load CSV Data", "", "CSV Files (*.csv)"
        )
        if path:
            try:
                from ..data import load_from_csv
                config = self.state.config or BacktestConfig()
                from ..data.loader import load_from_csv as load_csv
                result = load_csv(Path(path), config)
                self.state.candles = result.candles
                self.state.config = config
                self.state.dataset_info = result.dataset_info
                self._run_strategy("sma_crossover")
            except Exception as e:
                QtWidgets.QMessageBox.critical(self, "Error", f"Failed to load CSV: {e}")
    
    def _run_backtest_dialog(self) -> None:
        """Show backtest configuration dialog."""
        dialog = BacktestDialog(self.state.config, self)
        if dialog.exec() == QtWidgets.QDialog.DialogCode.Accepted:
            config = dialog.get_config()
            strategy_name, strategy_params = dialog.get_strategy()
            self.state.config = config
            self.state.dataset_info = None

            # Restrict the candles already in memory to the new date range
            if self.state.candles:
                start = pd.Timestamp(config.start_date, tz="UTC")
                end = pd.Timestamp(config.end_date, tz="UTC")
                filtered = [c for c in self.state.candles if start <= c.timestamp <= end]
                if filtered:
                    self.state.candles = filtered

            self._run_strategy(strategy_name, **strategy_params)
    
    def _run_walk_forward(self) -> None:
        """Roll train/test windows and show the per-fold results."""
        if not self.state.candles or not self.state.config:
            QtWidgets.QMessageBox.information(
                self, "Walk-Forward", "Load data and run a backtest first."
            )
            return

        dataset_info = self.state.dataset_info
        if dataset_info is None:
            from ..core.types import DatasetInfo
            dataset_info = DatasetInfo(
                symbol=self.state.config.symbol,
                source="memory",
                start_date=self.state.candles[0].timestamp,
                end_date=self.state.candles[-1].timestamp,
                n_candles=len(self.state.candles),
                frequency="1d",
                dataset_id="memory",
                missing_sessions=[],
                duplicate_timestamps=0,
                incomplete_bars=0,
            )

        self.statusBar().showMessage("Running walk-forward analysis...")
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
        try:
            strategy = get_strategy(
                self.state.strategy_name, **(self.state.strategy_params or {})
            )
            result = run_walk_forward(
                self.state.candles,
                self.state.config,
                dataset_info,
                strategy,
                self.state.strategy_name,
            )
        except Exception as exc:
            QtWidgets.QApplication.restoreOverrideCursor()
            QtWidgets.QMessageBox.critical(
                self, "Walk-Forward Error", f"Analysis failed: {exc}"
            )
            self.statusBar().showMessage("Walk-forward failed")
            return
        finally:
            if QtWidgets.QApplication.overrideCursor() is not None:
                QtWidgets.QApplication.restoreOverrideCursor()

        self.statusBar().showMessage(
            f"Walk-forward: {result.summary['n_folds']} folds, "
            f"{result.summary['compounded_return']:+.2%} compounded"
        )
        WalkForwardDialog(result, self).exec()

    def _show_bands(self) -> None:
        """Open the core + USDT reserve band rebalancer."""
        if not self.state.candles or not self.state.config:
            QtWidgets.QMessageBox.information(
                self, "Bands", "Load data first (Binance BTCUSDT or a CSV)."
            )
            return
        BandDialog(self.state.candles, self.state.config, self).exec()
    
    def _export_trades(self) -> None:
        """Export trades to CSV."""
        if not self.state.trades:
            QtWidgets.QMessageBox.information(self, "Export", "No trades to export")
            return
        
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Export Trades", "trades.csv", "CSV Files (*.csv)"
        )
        if path:
            df = pd.DataFrame([t.to_dict() for t in self.state.trades])
            df.to_csv(path, index=False)
            QtWidgets.QMessageBox.information(self, "Export Complete", f"Exported {len(self.state.trades)} trades")
    
    def _export_equity(self) -> None:
        """Export equity curve to CSV."""
        if not self.state.equity_curve:
            QtWidgets.QMessageBox.information(self, "Export", "No equity data to export")
            return
        
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Export Equity Curve", "equity.csv", "CSV Files (*.csv)"
        )
        if path:
            df = pd.DataFrame([
                {
                    "timestamp": e.timestamp.isoformat(),
                    "equity": e.equity,
                    "cash": e.cash,
                    "positions_value": e.positions_value,
                    "drawdown": e.drawdown,
                }
                for e in self.state.equity_curve
            ])
            df.to_csv(path, index=False)
            QtWidgets.QMessageBox.information(self, "Export Complete", "Equity curve exported")
    
    def _reset_view(self) -> None:
        """Reset chart view."""
        self.candle_chart.price_plot.enableAutoRange()
        self.equity_chart.equity_plot.enableAutoRange()
        self.equity_chart.dd_plot.enableAutoRange()
    
    def _show_about(self) -> None:
        """Show about dialog."""
        QtWidgets.QMessageBox.about(self, "About Trading Desk",
            "Trading Desk v0.1.0\n\n"
            "Local strategy replay and analysis tool.\n"
            "Built with PyQt6 and pyqtgraph.\n\n"
            "Features:\n"
            "- Candle-by-candle replay\n"
            "- Click trades for details\n"
            "- SMA crossover, forecast filter, ATR breakout\n"
            "- Risk-matched buy & hold and DCA benchmarks\n"
            "- Walk-forward analysis\n"
            "- CSV export\n\n"
            "All data stays local. Paper trading only."
        )


class BacktestDialog(QtWidgets.QDialog):
    """Backtest configuration dialog."""
    
    def __init__(self, config: BacktestConfig | None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Backtest Configuration")
        self.setModal(True)
        self.resize(400, 640)
        self._config = config or BacktestConfig()
        self._setup_ui()
    
    def _setup_ui(self) -> None:
        layout = QtWidgets.QVBoxLayout(self)
        
        # Form
        form = QtWidgets.QFormLayout()
        
        self.symbol_edit = QtWidgets.QLineEdit(self._config.symbol)
        form.addRow("Symbol:", self.symbol_edit)
        
        self.start_edit = QtWidgets.QDateEdit()
        self.start_edit.setCalendarPopup(True)
        self.start_edit.setDate(QtCore.QDate.fromString(self._config.start_date, "yyyy-MM-dd"))
        form.addRow("Start Date:", self.start_edit)
        
        self.end_edit = QtWidgets.QDateEdit()
        self.end_edit.setCalendarPopup(True)
        self.end_edit.setDate(QtCore.QDate.fromString(self._config.end_date, "yyyy-MM-dd"))
        form.addRow("End Date:", self.end_edit)
        
        self.capital_spin = QtWidgets.QDoubleSpinBox()
        self.capital_spin.setRange(1000, 10000000)
        self.capital_spin.setValue(self._config.initial_capital)
        self.capital_spin.setPrefix("$")
        form.addRow("Initial Capital:", self.capital_spin)
        
        self.pos_cap_spin = QtWidgets.QDoubleSpinBox()
        self.pos_cap_spin.setRange(0.01, 1.0)
        self.pos_cap_spin.setSingleStep(0.05)
        self.pos_cap_spin.setValue(self._config.position_cap_pct)
        self.pos_cap_spin.setSuffix(" (fraction)")
        form.addRow("Position Cap:", self.pos_cap_spin)
        
        self.commission_spin = QtWidgets.QDoubleSpinBox()
        self.commission_spin.setRange(0, 100)
        self.commission_spin.setValue(self._config.commission_bps)
        self.commission_spin.setSuffix(" bps")
        form.addRow("Commission:", self.commission_spin)
        
        self.slippage_spin = QtWidgets.QDoubleSpinBox()
        self.slippage_spin.setRange(0, 100)
        self.slippage_spin.setValue(self._config.slippage_bps)
        self.slippage_spin.setSuffix(" bps")
        form.addRow("Slippage:", self.slippage_spin)
        
        self.train_split_spin = QtWidgets.QDoubleSpinBox()
        self.train_split_spin.setRange(0.1, 0.9)
        self.train_split_spin.setSingleStep(0.05)
        self.train_split_spin.setValue(self._config.train_split)
        form.addRow("Train Split:", self.train_split_spin)
        
        self.strategy_combo = QtWidgets.QComboBox()
        self.strategy_combo.addItem("SMA crossover", "sma_crossover")
        self.strategy_combo.addItem("SMA + forecast filter", "sma_crossover_forecast")
        self.strategy_combo.addItem("Channel breakout + ATR stop", "atr_trailing")
        self.strategy_combo.addItem("Core-Satellite-DCA (BTC/USDT)", "core_satellite")
        form.addRow("Strategy:", self.strategy_combo)
        
        # Strategy params - SMA
        self.fast_period_spin = QtWidgets.QSpinBox()
        self.fast_period_spin.setRange(5, 200)
        self.fast_period_spin.setValue(20)
        form.addRow("Fast SMA:", self.fast_period_spin)
        
        self.slow_period_spin = QtWidgets.QSpinBox()
        self.slow_period_spin.setRange(10, 500)
        self.slow_period_spin.setValue(50)
        form.addRow("Slow SMA:", self.slow_period_spin)
        
        # Strategy params - ATR
        self.channel_period_spin = QtWidgets.QSpinBox()
        self.channel_period_spin.setRange(5, 200)
        self.channel_period_spin.setValue(20)
        form.addRow("ATR Channel:", self.channel_period_spin)
        
        self.atr_period_spin = QtWidgets.QSpinBox()
        self.atr_period_spin.setRange(2, 100)
        self.atr_period_spin.setValue(14)
        form.addRow("ATR Period:", self.atr_period_spin)
        
        self.atr_mult_spin = QtWidgets.QDoubleSpinBox()
        self.atr_mult_spin.setRange(0.5, 10.0)
        self.atr_mult_spin.setSingleStep(0.1)
        self.atr_mult_spin.setValue(2.5)
        self.atr_mult_spin.setSuffix(" x ATR")
        form.addRow("ATR Stop:", self.atr_mult_spin)
        
        # Strategy params - Core-Satellite-DCA
        self.core_frac_spin = QtWidgets.QDoubleSpinBox()
        self.core_frac_spin.setRange(0.0, 1.0)
        self.core_frac_spin.setSingleStep(0.05)
        self.core_frac_spin.setValue(0.60)
        self.core_frac_spin.setSuffix(" (core)")
        form.addRow("Core fraction:", self.core_frac_spin)
        
        self.sat_frac_spin = QtWidgets.QDoubleSpinBox()
        self.sat_frac_spin.setRange(0.0, 1.0)
        self.sat_frac_spin.setSingleStep(0.05)
        self.sat_frac_spin.setValue(0.30)
        self.sat_frac_spin.setSuffix(" (sat)")
        form.addRow("Satellite fraction:", self.sat_frac_spin)
        
        self.dca_frac_spin = QtWidgets.QDoubleSpinBox()
        self.dca_frac_spin.setRange(0.0, 1.0)
        self.dca_frac_spin.setSingleStep(0.05)
        self.dca_frac_spin.setValue(0.10)
        self.dca_frac_spin.setSuffix(" (DCA)")
        form.addRow("DCA fraction:", self.dca_frac_spin)
        
        self.sat_target_spin = QtWidgets.QDoubleSpinBox()
        self.sat_target_spin.setRange(0.1, 1.0)
        self.sat_target_spin.setSingleStep(0.05)
        self.sat_target_spin.setValue(0.70)
        form.addRow("Sat target weight:", self.sat_target_spin)
        
        self.sat_band_spin = QtWidgets.QDoubleSpinBox()
        self.sat_band_spin.setRange(0.01, 0.5)
        self.sat_band_spin.setSingleStep(0.01)
        self.sat_band_spin.setValue(0.15)
        form.addRow("Sat band:", self.sat_band_spin)
        
        self.trend_period_spin = QtWidgets.QSpinBox()
        self.trend_period_spin.setRange(20, 500)
        self.trend_period_spin.setValue(200)
        form.addRow("Trend SMA:", self.trend_period_spin)
        
        self.dca_day_spin = QtWidgets.QSpinBox()
        self.dca_day_spin.setRange(0, 6)
        self.dca_day_spin.setValue(4)
        self.dca_day_spin.setSuffix(" (0=Mon, 4=Fri)")
        form.addRow("DCA day:", self.dca_day_spin)
        
        layout.addLayout(form)
        
        # Buttons
        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok |
            QtWidgets.QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
    
    def get_config(self) -> BacktestConfig:
        """Get configured BacktestConfig."""
        return BacktestConfig(
            symbol=self.symbol_edit.text(),
            start_date=self.start_edit.date().toString("yyyy-MM-dd"),
            end_date=self.end_edit.date().toString("yyyy-MM-dd"),
            initial_capital=self.capital_spin.value(),
            position_cap_pct=self.pos_cap_spin.value(),
            commission_bps=self.commission_spin.value(),
            slippage_bps=self.slippage_spin.value(),
            train_split=self.train_split_spin.value(),
        )
    
    def get_strategy(self) -> tuple[str, dict]:
        """Get the selected strategy and its parameters."""
        name = self.strategy_combo.currentData()
        if name == "atr_trailing":
            params = {
                "channel_period": self.channel_period_spin.value(),
                "atr_period": self.atr_period_spin.value(),
                "atr_multiplier": self.atr_mult_spin.value(),
            }
        elif name == "core_satellite":
            params = {
                "core_fraction": self.core_frac_spin.value(),
                "sat_fraction": self.sat_frac_spin.value(),
                "dca_fraction": self.dca_frac_spin.value(),
                "sat_target_weight": self.sat_target_spin.value(),
                "sat_band": self.sat_band_spin.value(),
                "trend_period": self.trend_period_spin.value(),
                "dca_day_of_week": self.dca_day_spin.value(),
            }
        else:
            params = {
                "fast_period": self.fast_period_spin.value(),
                "slow_period": self.slow_period_spin.value(),
            }
        return name, params


class WalkForwardDialog(QtWidgets.QDialog):
    """Read-only view of a walk-forward run."""

    HEADERS = [
        "Fold", "Test window", "Return", "Buy & Hold", "Excess",
        "Sharpe", "Max DD", "Trades",
    ]

    def __init__(self, result, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Walk-Forward Analysis")
        self.resize(900, 420)
        self._result = result
        
        layout = QtWidgets.QVBoxLayout(self)
        summary = result.summary
        header = QtWidgets.QLabel(
            f"{result.strategy_name}: {summary['n_folds']} folds, "
            f"train {summary['train_size']} / test {summary['test_size']} candles\n"
            f"Compounded return {summary['compounded_return']:+.2%} vs "
            f"capped buy & hold {summary['compounded_buy_hold']:+.2%}  |  "
            f"positive folds {summary['positive_folds']}/{summary['n_folds']}  |  "
            f"beats buy & hold in {summary['folds_beating_buy_hold']}/{summary['n_folds']} folds"
        )
        layout.addWidget(header)
        
        table = QtWidgets.QTableWidget(len(result.folds), len(self.HEADERS))
        table.setHorizontalHeaderLabels(self.HEADERS)
        table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        
        for row, fold in enumerate(result.folds):
            trades_text = str(fold.n_trades)
            if fold.n_open_positions:
                trades_text += f" (+{fold.n_open_positions} open)"
            cells = [
                str(fold.fold),
                f"{fold.test_start:%Y-%m-%d} .. {fold.test_end:%Y-%m-%d}",
                f"{fold.total_return:+.2%}",
                f"{fold.buy_hold_return:+.2%}",
                f"{fold.total_return - fold.buy_hold_return:+.2%}",
                f"{fold.sharpe_ratio:.2f}",
                f"{fold.max_drawdown:.2%}",
                trades_text,
            ]
            for col, text in enumerate(cells):
                table.setItem(row, col, QtWidgets.QTableWidgetItem(text))
        
        table.resizeColumnsToContents()
        layout.addWidget(table)
        
        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Close
        )
        buttons.rejected.connect(self.reject)
        buttons.accepted.connect(self.accept)
        layout.addWidget(buttons)


class BandDialog(QtWidgets.QDialog):
    """Core + USDT reserve band rebalancer on the loaded candles."""

    HEADERS = ["Date", "Side", "Quantity", "Price", "USDT", "Fee", "Reason"]

    def __init__(self, candles, config, parent=None):
        super().__init__(parent)
        self.setWindowTitle("BTC Bands / USDT Reserve")
        self.resize(980, 560)
        self._candles = candles
        self._config = config
        self._result = None
        self._build_ui()
        self._run()

    def _build_ui(self) -> None:
        layout = QtWidgets.QVBoxLayout(self)

        form = QtWidgets.QHBoxLayout()
        form.addWidget(QtWidgets.QLabel("Mode:"))
        self.mode_combo = QtWidgets.QComboBox()
        self.mode_combo.addItems(["Rebalance (constant mix)", "Grid (fixed core)"])
        form.addWidget(self.mode_combo)

        form.addWidget(QtWidgets.QLabel("BTC weight:"))
        self.weight_spin = QtWidgets.QDoubleSpinBox()
        self.weight_spin.setRange(0.10, 0.95)
        self.weight_spin.setSingleStep(0.05)
        self.weight_spin.setValue(0.70)
        form.addWidget(self.weight_spin)

        form.addWidget(QtWidgets.QLabel("Band:"))
        self.band_spin = QtWidgets.QDoubleSpinBox()
        self.band_spin.setRange(0.01, 0.40)
        self.band_spin.setSingleStep(0.01)
        self.band_spin.setValue(0.05)
        form.addWidget(self.band_spin)

        self.trend_check = QtWidgets.QCheckBox("Trend filter")
        self.trend_check.setChecked(True)
        form.addWidget(self.trend_check)

        form.addWidget(QtWidgets.QLabel("SMA:"))
        self.trend_spin = QtWidgets.QSpinBox()
        self.trend_spin.setRange(5, 400)
        self.trend_spin.setValue(200)
        form.addWidget(self.trend_spin)

        self.regime_check = QtWidgets.QCheckBox("Below SMA target:")
        form.addWidget(self.regime_check)
        self.bear_spin = QtWidgets.QDoubleSpinBox()
        self.bear_spin.setRange(0.00, 0.95)
        self.bear_spin.setSingleStep(0.05)
        self.bear_spin.setValue(0.30)
        form.addWidget(self.bear_spin)

        run_btn = QtWidgets.QPushButton("Run")
        run_btn.clicked.connect(self._run)
        form.addWidget(run_btn)
        form.addStretch()
        layout.addLayout(form)

        self.summary = QtWidgets.QTextEdit()
        self.summary.setReadOnly(True)
        self.summary.setMaximumHeight(150)
        layout.addWidget(self.summary)

        self.table = QtWidgets.QTableWidget(0, len(self.HEADERS))
        self.table.setHorizontalHeaderLabels(self.HEADERS)
        self.table.setEditTriggers(
            QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers
        )
        layout.addWidget(self.table)

        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Close
        )
        buttons.rejected.connect(self.reject)
        buttons.accepted.connect(self.accept)
        layout.addWidget(buttons)

    def _run(self) -> None:
        try:
            if self.mode_combo.currentIndex() == 1:
                result = run_band_sleeve(
                    self._candles,
                    self._config,
                    core_fraction=self.weight_spin.value(),
                    band=self.band_spin.value(),
                    use_trend_filter=self.trend_check.isChecked(),
                    trend_period=self.trend_spin.value(),
                )
            else:
                result = run_rebalance_bands(
                    self._candles,
                    self._config,
                    target_btc_weight=self.weight_spin.value(),
                    band=self.band_spin.value(),
                    use_trend_filter=self.trend_check.isChecked(),
                    trend_period=self.trend_spin.value(),
                    bear_target_btc_weight=(
                        self.bear_spin.value()
                        if self.regime_check.isChecked()
                        else None
                    ),
                )
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Bands Error", str(exc))
            return

        self._result = result
        m = result.metrics
        self.summary.setPlainText(
            f"Final equity ${m['final_equity']:,.2f}  |  "
            f"return {m['total_return']:+.2%}  |  "
            f"annualized {m['annualized_return']:+.2%}  |  "
            f"Sharpe {m['sharpe_ratio']:.2f}  |  "
            f"max DD {m['max_drawdown']:.2%}\n"
            f"Final BTC {result.final_btc:.6f} ({m['btc_change_pct']:+.1%})  |  "
            f"USDT reserve ${result.final_usdt:,.2f}  |  "
            f"sells {m['n_sells']} / buys {m['n_buys']}  |  "
            f"fees ${m['fees_paid']:,.2f}\n"
            f"USDT raised ${m['usdt_from_sells']:,.2f}  |  "
            f"spent on buys ${m['usdt_spent_on_buys']:,.2f}  |  "
            f"avg BTC weight {m['avg_btc_weight']:.1%}"
        )

        self.table.setRowCount(len(result.trades))
        for row, trade in enumerate(result.trades):
            cells = [
                f"{trade.timestamp:%Y-%m-%d}",
                trade.side,
                f"{trade.quantity:.6f}",
                f"{trade.price:,.2f}",
                f"{trade.usdt:,.2f}",
                f"{trade.fee:.2f}",
                trade.reason,
            ]
            for col, text in enumerate(cells):
                self.table.setItem(row, col, QtWidgets.QTableWidgetItem(text))
        self.table.resizeColumnsToContents()
        self.table.horizontalHeader().setSectionResizeMode(
            6, QtWidgets.QHeaderView.ResizeMode.Stretch
        )