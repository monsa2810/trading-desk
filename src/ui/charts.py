"""Chart components using pyqtgraph."""

from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime
from typing import Optional
import numpy as np
import pyqtgraph as pg
from pyqtgraph import QtCore, QtWidgets, QtGui
from PyQt6.QtCore import Qt

from ..core.types import Candle, Trade, EquityPoint, Signal, SignalType


@dataclass
class ChartData:
    """Data for chart rendering."""
    candles: list[Candle]
    trades: list[Trade]
    equity_curve: list[EquityPoint]
    signals: list[Signal]
    current_idx: int = -1  # For replay mode


class CandlestickChart(pg.GraphicsLayoutWidget):
    """Interactive candlestick chart with trade markers."""
    
    # Signal emitted when user clicks a trade
    trade_clicked = QtCore.Signal(object)  # Trade object
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setBackground('#1e1e1e')
        
        # Main price plot
        self.price_plot = self.addPlot(row=0, col=0)
        self.price_plot.showGrid(x=True, y=True, alpha=0.3)
        self.price_plot.setLabel('left', 'Price', color='#ffffff')
        self.price_plot.setLabel('bottom', 'Date', color='#ffffff')
        self.price_plot.getAxis('left').setPen('#888888')
        self.price_plot.getAxis('bottom').setPen('#888888')
        self.price_plot.getAxis('left').setTextPen('#ffffff')
        self.price_plot.getAxis('bottom').setTextPen('#ffffff')
        
        # Enable mouse interaction
        self.price_plot.setMouseEnabled(x=True, y=True)
        self.price_plot.hideButtons()
        
        # Volume plot (bottom)
        self.volume_plot = self.addPlot(row=1, col=0)
        self.volume_plot.showGrid(x=True, y=True, alpha=0.3)
        self.volume_plot.setLabel('left', 'Volume', color='#ffffff')
        self.volume_plot.setMaximumHeight(100)
        self.volume_plot.getAxis('left').setPen('#888888')
        self.volume_plot.getAxis('bottom').setPen('#888888')
        self.volume_plot.getAxis('left').setTextPen('#ffffff')
        self.volume_plot.getAxis('bottom').setTextPen('#ffffff')
        self.volume_plot.hideButtons()
        
        # Link X axes
        self.volume_plot.setXLink(self.price_plot)
        
        # Store data
        self._candles: list[Candle] = []
        self._trades: list[Trade] = []
        self._signals: list[Signal] = []
        self._current_idx = -1
        
        # Chart items
        self._candle_items: list = []
        self._volume_items: list = []
        self._trade_markers: list = []
        self._signal_markers: list = []
        
        # Crosshair
        self._vline = pg.InfiniteLine(angle=90, movable=False, pen=pg.mkPen('#666666', style=Qt.PenStyle.DashLine))
        self._hline = pg.InfiniteLine(angle=0, movable=False, pen=pg.mkPen('#666666', style=Qt.PenStyle.DashLine))
        self.price_plot.addItem(self._vline, ignoreBounds=True)
        self.price_plot.addItem(self._hline, ignoreBounds=True)
        
        # Crosshair label
        self._crosshair_label = pg.TextItem('', color='#ffffff', anchor=(0, 1))
        self.price_plot.addItem(self._crosshair_label)
        
        # Connect mouse move
        self.price_plot.scene().sigMouseMoved.connect(self._on_mouse_move)
        self.price_plot.scene().sigMouseClicked.connect(self._on_mouse_click)
        
        # Date axis
        self._date_strings: list[str] = []
    
    def set_data(self, data: ChartData) -> None:
        """Set chart data and render."""
        self._candles = data.candles
        self._trades = data.trades
        self._signals = data.signals
        self._current_idx = data.current_idx
        self._render()
    
    def set_current_index(self, idx: int) -> None:
        """Update current replay index."""
        self._current_idx = idx
        self._update_visibility()
    
    def _render(self) -> None:
        """Render all chart elements."""
        self._clear()
        
        if not self._candles:
            return
        
        n = len(self._candles)
        x = np.arange(n)
        
        # Prepare date strings for axis
        self._date_strings = [c.timestamp.strftime('%Y-%m-%d') for c in self._candles]
        
        # Custom date axes. Each plot needs its own AxisItem: pyqtgraph
        # refuses to attach the same axis object to two plots.
        price_axis = pg.AxisItem(orientation='bottom')
        price_axis.setTicks([[(i, self._date_strings[i]) for i in range(0, n, max(1, n // 10))]])
        self.price_plot.setAxisItems({'bottom': price_axis})
        volume_axis = pg.AxisItem(orientation='bottom')
        volume_axis.setTicks([[(i, self._date_strings[i]) for i in range(0, n, max(1, n // 10))]])
        self.volume_plot.setAxisItems({'bottom': volume_axis})
        
        # Extract OHLCV
        opens = np.array([c.open for c in self._candles])
        highs = np.array([c.high for c in self._candles])
        lows = np.array([c.low for c in self._candles])
        closes = np.array([c.close for c in self._candles])
        volumes = np.array([c.volume for c in self._candles])
        
        # Draw candlesticks
        self._draw_candlesticks(x, opens, highs, lows, closes)
        
        # Draw volume bars
        self._draw_volume(x, opens, closes, volumes)
        
        # Draw trades
        self._draw_trades(x, opens, highs, lows, closes)
        
        # Draw signals
        self._draw_signals(x, highs, lows)
        
        # Set initial view range
        self.price_plot.setXRange(0, n - 1, padding=0.02)
        
        # Auto-scale Y
        self.price_plot.enableAutoRange('y', True)
        self.volume_plot.enableAutoRange('y', True)
    
    def _draw_candlesticks(self, x: np.ndarray, opens: np.ndarray, highs: np.ndarray,
                           lows: np.ndarray, closes: np.ndarray) -> None:
        """Draw candlestick chart."""
        # Bullish/bearish colors
        bull_color = '#00b894'  # green
        bear_color = '#e17055'  # red
        bull_pen = pg.mkPen(bull_color, width=1)
        bear_pen = pg.mkPen(bear_color, width=1)
        bull_brush = pg.mkBrush(bull_color)
        bear_brush = pg.mkBrush(bear_color)
        
        # Wick lines. One item per color with NaN gaps keeps the item count
        # low; drawing a separate plot item per candle is far too slow.
        for mask, color in ((closes >= opens, bull_color), (closes < opens, bear_color)):
            if not np.any(mask):
                continue
            xs = x[mask]
            wick_x = np.column_stack([xs, xs, np.full(xs.shape, np.nan)]).ravel()
            wick_y = np.column_stack(
                [lows[mask], highs[mask], np.full(xs.shape, np.nan)]
            ).ravel()
            wick = self.price_plot.plot(
                wick_x, wick_y,
                pen=pg.mkPen(color, width=1),
                connect='finite', antialias=False,
            )
            self._candle_items.append(wick)
        
        # Body rectangles
        body_height = np.abs(closes - opens)
        body_bottom = np.minimum(opens, closes)
        
        # Bullish bodies
        bull_mask = closes >= opens
        if np.any(bull_mask):
            bull_x = x[bull_mask]
            bull_y = body_bottom[bull_mask]
            bull_h = body_height[bull_mask]
            for xi, yi, hi in zip(bull_x, bull_y, bull_h):
                rect = QtCore.QRectF(xi - 0.3, yi, 0.6, max(hi, 0.01))
                item = pg.GraphicsObject()
                item.paint = lambda p, *args, r=rect: p.fillRect(r, bull_brush)
                item.boundingRect = lambda r=rect: r
                self.price_plot.addItem(item)
                self._candle_items.append(item)
        
        # Bearish bodies
        bear_mask = closes < opens
        if np.any(bear_mask):
            bear_x = x[bear_mask]
            bear_y = body_bottom[bear_mask]
            bear_h = body_height[bear_mask]
            for xi, yi, hi in zip(bear_x, bear_y, bear_h):
                rect = QtCore.QRectF(xi - 0.3, yi, 0.6, max(hi, 0.01))
                item = pg.GraphicsObject()
                item.paint = lambda p, *args, r=rect, br=bear_brush: p.fillRect(r, br)
                item.boundingRect = lambda r=rect: r
                self.price_plot.addItem(item)
                self._candle_items.append(item)
    
    def _draw_volume(self, x: np.ndarray, opens: np.ndarray, closes: np.ndarray,
                     volumes: np.ndarray) -> None:
        """Draw volume bars."""
        bull_color = '#00b894'
        bear_color = '#e17055'
        
        bull_mask = closes >= opens
        bear_mask = closes < opens
        
        if np.any(bull_mask):
            bx = x[bull_mask]
            bv = volumes[bull_mask]
            bars = pg.BarGraphItem(x=bx, height=bv, width=0.6, brush=bull_color, pen=bull_color)
            self.volume_plot.addItem(bars)
            self._volume_items.append(bars)
        
        if np.any(bear_mask):
            bx = x[bear_mask]
            bv = volumes[bear_mask]
            bars = pg.BarGraphItem(x=bx, height=bv, width=0.6, brush=bear_color, pen=bear_color)
            self.volume_plot.addItem(bars)
            self._volume_items.append(bars)
    
    def _draw_trades(self, x: np.ndarray, opens: np.ndarray, highs: np.ndarray,
                     lows: np.ndarray, closes: np.ndarray) -> None:
        """Draw trade entry/exit markers."""
        # Map timestamp to index
        time_to_idx = {c.timestamp: i for i, c in enumerate(self._candles)}
        
        for trade in self._trades:
            entry_idx = time_to_idx.get(trade.entry_timestamp)
            exit_idx = time_to_idx.get(trade.exit_timestamp)
            
            if entry_idx is not None:
                # Entry marker (triangle up for long)
                y = lows[entry_idx] * 0.999
                marker = pg.ScatterPlotItem(
                    [entry_idx], [y],
                    symbol='t1', size=12, brush='#00b894', pen='#00b894'
                )
                marker.setData([entry_idx], [y])
                marker.trade = trade
                marker.marker_type = 'entry'
                marker.marker_index = entry_idx
                self.price_plot.addItem(marker)
                self._trade_markers.append(marker)
            
            if exit_idx is not None:
                # Exit marker (triangle down)
                y = highs[exit_idx] * 1.001
                marker = pg.ScatterPlotItem(
                    [exit_idx], [y],
                    symbol='t', size=12, brush='#e17055', pen='#e17055'
                )
                marker.setData([exit_idx], [y])
                marker.trade = trade
                marker.marker_type = 'exit'
                marker.marker_index = exit_idx
                self.price_plot.addItem(marker)
                self._trade_markers.append(marker)
            
            # Connect entry and exit with line
            if entry_idx is not None and exit_idx is not None:
                entry_price = trade.entry_price
                exit_price = trade.exit_price
                line = pg.PlotDataItem(
                    [entry_idx, exit_idx],
                    [entry_price, exit_price],
                    pen=pg.mkPen('#74b9ff', width=1, style=QtCore.Qt.PenStyle.DashLine)
                )
                line.marker_index = exit_idx
                self.price_plot.addItem(line)
                self._trade_markers.append(line)
    
    def _draw_signals(self, x: np.ndarray, highs: np.ndarray, lows: np.ndarray) -> None:
        """Draw signal markers."""
        time_to_idx = {c.timestamp: i for i, c in enumerate(self._candles)}
        
        for signal in self._signals:
            idx = time_to_idx.get(signal.timestamp)
            if idx is None:
                continue
            
            if signal.signal_type == SignalType.BUY:
                y = lows[idx] * 0.998
                color = '#00cec9'
                symbol = 't1'
            elif signal.signal_type == SignalType.SELL:
                y = highs[idx] * 1.002
                color = '#fd79a8'
                symbol = 't'
            else:
                continue
            
            marker = pg.ScatterPlotItem(
                [idx], [y],
                symbol=symbol, size=10, brush=color, pen=color
            )
            marker.setData([idx], [y])
            marker.signal = signal
            marker.marker_index = idx
            self.price_plot.addItem(marker)
            self._signal_markers.append(marker)
    
    def _update_visibility(self) -> None:
        """Hide markers that belong to candles after the replay position."""
        if self._current_idx < 0:
            return
        for item in self._trade_markers + self._signal_markers:
            idx = getattr(item, "marker_index", None)
            if idx is not None:
                item.setVisible(idx <= self._current_idx)
    
    def _clear(self) -> None:
        """Clear all chart items."""
        for item in self._candle_items + self._volume_items + self._trade_markers + self._signal_markers:
            try:
                self.price_plot.removeItem(item)
            except:
                pass
            try:
                self.volume_plot.removeItem(item)
            except:
                pass
        self._candle_items.clear()
        self._volume_items.clear()
        self._trade_markers.clear()
        self._signal_markers.clear()
    
    def _on_mouse_move(self, pos) -> None:
        """Handle mouse move for crosshair."""
        if not self._candles:
            return
        
        # Map scene position to plot coordinates
        mouse_point = self.price_plot.vb.mapSceneToView(pos)
        x = mouse_point.x()
        y = mouse_point.y()
        
        # Update crosshair
        self._vline.setPos(x)
        self._hline.setPos(y)
        
        # Find nearest candle
        idx = int(round(x))
        if 0 <= idx < len(self._candles):
            candle = self._candles[idx]
            self._crosshair_label.setText(
                f"{candle.timestamp.strftime('%Y-%m-%d')}\n"
                f"O: {candle.open:.2f} H: {candle.high:.2f} L: {candle.low:.2f} C: {candle.close:.2f}\n"
                f"Vol: {candle.volume:,}"
            )
            self._crosshair_label.setPos(x, y)
    
    def _on_mouse_click(self, event) -> None:
        """Handle mouse click for trade selection."""
        if event.button() != QtCore.Qt.LeftButton:
            return
        
        # Check if clicked on a trade marker
        items = self.price_plot.scene().items(event.scenePos())
        for item in items:
            if hasattr(item, 'trade') and hasattr(item, 'marker_type'):
                self.trade_clicked.emit(item.trade)
                break


class EquityChart(pg.GraphicsLayoutWidget):
    """Equity curve and drawdown chart."""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setBackground('#1e1e1e')
        
        # Equity plot
        self.equity_plot = self.addPlot(row=0, col=0)
        self.equity_plot.showGrid(x=True, y=True, alpha=0.3)
        self.equity_plot.setLabel('left', 'Equity ($)', color='#ffffff')
        self.equity_plot.getAxis('left').setPen('#888888')
        self.equity_plot.getAxis('bottom').setPen('#888888')
        self.equity_plot.getAxis('left').setTextPen('#ffffff')
        self.equity_plot.getAxis('bottom').setTextPen('#ffffff')
        self.equity_plot.hideButtons()
        
        # Drawdown plot
        self.dd_plot = self.addPlot(row=1, col=0)
        self.dd_plot.showGrid(x=True, y=True, alpha=0.3)
        self.dd_plot.setLabel('left', 'Drawdown (%)', color='#ffffff')
        self.dd_plot.setLabel('bottom', 'Date', color='#ffffff')
        self.dd_plot.setMaximumHeight(100)
        self.dd_plot.getAxis('left').setPen('#888888')
        self.dd_plot.getAxis('bottom').setPen('#888888')
        self.dd_plot.getAxis('left').setTextPen('#ffffff')
        self.dd_plot.getAxis('bottom').setTextPen('#ffffff')
        self.dd_plot.hideButtons()
        
        # Link X axes
        self.dd_plot.setXLink(self.equity_plot)
        
        # Current position line
        self._current_line = pg.InfiniteLine(
            angle=90, movable=False, pen=pg.mkPen('#ffa502', width=2)
        )
        self.equity_plot.addItem(self._current_line, ignoreBounds=True)
        self.dd_plot.addItem(self._current_line, ignoreBounds=True)
        
        self._equity_curve: list[EquityPoint] = []
        self._date_strings: list[str] = []
    
    def set_data(self, equity_curve: list[EquityPoint]) -> None:
        """Set equity curve data."""
        self._equity_curve = equity_curve
        self._render()
    
    def set_current_index(self, idx: int) -> None:
        """Update current replay position."""
        self._current_line.setPos(idx)
    
    def _render(self) -> None:
        """Render equity and drawdown curves."""
        self.equity_plot.clear()
        self.dd_plot.clear()
        
        if not self._equity_curve:
            return
        
        n = len(self._equity_curve)
        x = np.arange(n)
        
        self._date_strings = [e.timestamp.strftime('%Y-%m-%d') for e in self._equity_curve]
        
        # Custom date axes: one AxisItem per plot (pyqtgraph forbids sharing).
        equity_axis = pg.AxisItem(orientation='bottom')
        equity_axis.setTicks([[(i, self._date_strings[i]) for i in range(0, n, max(1, n // 10))]])
        self.equity_plot.setAxisItems({'bottom': equity_axis})
        dd_axis = pg.AxisItem(orientation='bottom')
        dd_axis.setTicks([[(i, self._date_strings[i]) for i in range(0, n, max(1, n // 10))]])
        self.dd_plot.setAxisItems({'bottom': dd_axis})
        
        equity = np.array([e.equity for e in self._equity_curve])
        drawdown = np.array([e.drawdown * 100 for e in self._equity_curve])  # as percentage
        
        # Equity curve
        equity_line = pg.PlotDataItem(
            x, equity,
            pen=pg.mkPen('#00b894', width=2),
            antialias=True
        )
        self.equity_plot.addItem(equity_line)
        
        # Starting capital line
        start_line = pg.InfiniteLine(
            angle=0, pos=self._equity_curve[0].equity,
            pen=pg.mkPen('#636e72', width=1, style=QtCore.Qt.PenStyle.DashLine)
        )
        self.equity_plot.addItem(start_line, ignoreBounds=True)
        
        # Drawdown area
        dd_fill = pg.FillBetweenItem(
            pg.PlotDataItem(x, np.zeros_like(drawdown)),
            pg.PlotDataItem(x, drawdown),
            brush=pg.mkBrush(225, 112, 85, 100)
        )
        self.dd_plot.addItem(dd_fill)
        
        dd_line = pg.PlotDataItem(
            x, drawdown,
            pen=pg.mkPen('#e17055', width=1),
            antialias=True
        )
        self.dd_plot.addItem(dd_line)
        
        # Add current line back
        self.equity_plot.addItem(self._current_line, ignoreBounds=True)
        self.dd_plot.addItem(self._current_line, ignoreBounds=True)
        
        # Auto range
        self.equity_plot.enableAutoRange('y', True)
        self.dd_plot.enableAutoRange('y', True)