"""Trade log widget."""

from __future__ import annotations
from datetime import datetime
from typing import Optional
from PyQt6 import QtCore, QtWidgets, QtGui

from ..core.types import Trade


class TradeLogWidget(QtWidgets.QWidget):
    """Trade log table with details."""
    
    trade_selected = QtCore.pyqtSignal(object)  # Trade
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self._trades: list[Trade] = []
        self._setup_ui()
    
    def _setup_ui(self) -> None:
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        
        # Toolbar
        toolbar = QtWidgets.QHBoxLayout()
        
        self.export_btn = QtWidgets.QPushButton("Export CSV")
        self.export_btn.clicked.connect(self._export_csv)
        toolbar.addWidget(self.export_btn)
        
        toolbar.addStretch()
        
        self.filter_combo = QtWidgets.QComboBox()
        self.filter_combo.addItems(["All", "Winners", "Losers"])
        self.filter_combo.currentTextChanged.connect(self._apply_filter)
        toolbar.addWidget(QtWidgets.QLabel("Filter:"))
        toolbar.addWidget(self.filter_combo)
        
        layout.addLayout(toolbar)
        
        # Table
        self.table = QtWidgets.QTableWidget()
        self.table.setColumnCount(12)
        self.table.setHorizontalHeaderLabels([
            "Entry Date", "Exit Date", "Side", "Entry Price", "Exit Price",
            "Qty", "Gross P&L", "Net P&L", "Fees", "Return %", "Entry Reason", "Exit Reason"
        ])
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setAlternatingRowColors(True)
        self.table.setSortingEnabled(True)
        self.table.itemSelectionChanged.connect(self._on_selection_changed)
        self.table.doubleClicked.connect(self._on_double_click)
        
        # Style
        self.table.setStyleSheet("""
            QTableWidget {
                background-color: #1e1e1e;
                color: #ffffff;
                gridline-color: #333333;
                selection-background-color: #00b894;
            }
            QHeaderView::section {
                background-color: #2d2d2d;
                color: #ffffff;
                padding: 4px;
                border: 1px solid #333333;
            }
            QTableWidget::item {
                padding: 4px;
            }
        """)
        
        layout.addWidget(self.table)
        
        # Summary
        self.summary_label = QtWidgets.QLabel()
        self.summary_label.setStyleSheet("color: #b2bec3; padding: 8px;")
        layout.addWidget(self.summary_label)
    
    def set_trades(self, trades: list[Trade]) -> None:
        """Set trades and populate table."""
        self._trades = trades
        self._populate_table(trades)
        self._update_summary(trades)
    
    def _populate_table(self, trades: list[Trade]) -> None:
        """Populate table with trades."""
        self.table.setRowCount(len(trades))
        
        for row, trade in enumerate(trades):
            # Entry date
            entry_item = QtWidgets.QTableWidgetItem(trade.entry_timestamp.strftime('%Y-%m-%d'))
            entry_item.setData(QtCore.Qt.ItemDataRole.UserRole, trade)
            self.table.setItem(row, 0, entry_item)
            
            # Exit date
            self.table.setItem(row, 1, QtWidgets.QTableWidgetItem(trade.exit_timestamp.strftime('%Y-%m-%d')))
            
            # Side
            side_item = QtWidgets.QTableWidgetItem(trade.side.value.upper())
            side_item.setForeground(QtGui.QColor('#00b894') if trade.side.value == 'long' else QtGui.QColor('#e17055'))
            self.table.setItem(row, 2, side_item)
            
            # Entry price
            self.table.setItem(row, 3, QtWidgets.QTableWidgetItem(f"{trade.entry_price:.2f}"))
            
            # Exit price
            self.table.setItem(row, 4, QtWidgets.QTableWidgetItem(f"{trade.exit_price:.2f}"))
            
            # Quantity
            self.table.setItem(row, 5, QtWidgets.QTableWidgetItem(f"{trade.quantity:.4f}"))
            
            # Gross P&L
            gross_item = QtWidgets.QTableWidgetItem(f"{trade.gross_pnl:.2f}")
            gross_item.setForeground(QtGui.QColor('#00b894') if trade.gross_pnl >= 0 else QtGui.QColor('#e17055'))
            self.table.setItem(row, 6, gross_item)
            
            # Net P&L
            net_item = QtWidgets.QTableWidgetItem(f"{trade.net_pnl:.2f}")
            net_item.setForeground(QtGui.QColor('#00b894') if trade.net_pnl >= 0 else QtGui.QColor('#e17055'))
            self.table.setItem(row, 7, net_item)
            
            # Fees
            total_fees = trade.entry_commission + trade.exit_commission + trade.entry_slippage + trade.exit_slippage
            self.table.setItem(row, 8, QtWidgets.QTableWidgetItem(f"{total_fees:.2f}"))
            
            # Return %
            ret_pct = (trade.net_pnl / (trade.entry_price * trade.quantity)) * 100 if trade.quantity > 0 else 0
            ret_item = QtWidgets.QTableWidgetItem(f"{ret_pct:.2f}%")
            ret_item.setForeground(QtGui.QColor('#00b894') if ret_pct >= 0 else QtGui.QColor('#e17055'))
            self.table.setItem(row, 9, ret_item)
            
            # Entry reason
            self.table.setItem(row, 10, QtWidgets.QTableWidgetItem(trade.entry_reason[:50] + "..." if len(trade.entry_reason) > 50 else trade.entry_reason))
            
            # Exit reason
            self.table.setItem(row, 11, QtWidgets.QTableWidgetItem(trade.exit_reason[:50] + "..." if len(trade.exit_reason) > 50 else trade.exit_reason))
        
        # Resize columns
        self.table.resizeColumnsToContents()
        self.table.horizontalHeader().setSectionResizeMode(10, QtWidgets.QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(11, QtWidgets.QHeaderView.ResizeMode.Stretch)
    
    def _apply_filter(self, filter_text: str) -> None:
        """Apply filter to table."""
        for row in range(self.table.rowCount()):
            item = self.table.item(row, 7)  # Net P&L
            if item is None:
                continue
            
            net_pnl = float(item.text())
            show = True
            if filter_text == "Winners":
                show = net_pnl > 0
            elif filter_text == "Losers":
                show = net_pnl <= 0
            
            self.table.setRowHidden(row, not show)
    
    def _update_summary(self, trades: list[Trade]) -> None:
        """Update summary label."""
        if not trades:
            self.summary_label.setText("No trades")
            return
        
        winners = [t for t in trades if t.net_pnl > 0]
        losers = [t for t in trades if t.net_pnl <= 0]
        total_net = sum(t.net_pnl for t in trades)
        total_gross = sum(t.gross_pnl for t in trades)
        total_fees = sum(t.entry_commission + t.exit_commission + t.entry_slippage + t.exit_slippage for t in trades)
        win_rate = len(winners) / len(trades) * 100 if trades else 0
        avg_win = sum(t.net_pnl for t in winners) / len(winners) if winners else 0
        avg_loss = sum(t.net_pnl for t in losers) / len(losers) if losers else 0
        
        self.summary_label.setText(
            f"Trades: {len(trades)} | Winners: {len(winners)} ({win_rate:.1f}%) | "
            f"Net P&L: ${total_net:.2f} | Gross: ${total_gross:.2f} | Fees: ${total_fees:.2f} | "
            f"Avg Win: ${avg_win:.2f} | Avg Loss: ${avg_loss:.2f}"
        )
    
    def _on_selection_changed(self) -> None:
        """Handle selection change."""
        selected = self.table.selectedItems()
        if selected:
            trade = selected[0].data(QtCore.Qt.ItemDataRole.UserRole)
            if trade:
                self.trade_selected.emit(trade)
    
    def _on_double_click(self, index: QtCore.QModelIndex) -> None:
        """Handle double click - emit trade for chart jump."""
        item = self.table.item(index.row(), 0)
        if item:
            trade = item.data(QtCore.Qt.ItemDataRole.UserRole)
            if trade:
                self.trade_selected.emit(trade)
    
    def _export_csv(self) -> None:
        """Export trades to CSV."""
        if not self._trades:
            return
        
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Export Trades", "trades.csv", "CSV Files (*.csv)"
        )
        if path:
            import pandas as pd
            df = pd.DataFrame([t.to_dict() for t in self._trades])
            df.to_csv(path, index=False)
            QtWidgets.QMessageBox.information(self, "Export Complete", f"Exported {len(self._trades)} trades to {path}")


class TradeDetailWidget(QtWidgets.QWidget):
    """Detailed view of a single trade."""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self._trade: Optional[Trade] = None
        self._setup_ui()
    
    def _setup_ui(self) -> None:
        layout = QtWidgets.QVBoxLayout(self)
        
        # Title
        self.title_label = QtWidgets.QLabel("No trade selected")
        self.title_label.setStyleSheet("font-size: 14px; font-weight: bold; color: #ffffff; padding: 8px;")
        layout.addWidget(self.title_label)
        
        # Details grid
        self.details = QtWidgets.QGridLayout()
        layout.addLayout(self.details)
        
        # Add stretch
        layout.addStretch()
    
    def set_trade(self, trade: Optional[Trade]) -> None:
        """Display trade details."""
        self._trade = trade
        
        # Clear existing
        for i in reversed(range(self.details.count())):
            self.details.itemAt(i).widget().setParent(None)
        
        if trade is None:
            self.title_label.setText("No trade selected")
            return
        
        self.title_label.setText(f"Trade Details - {trade.symbol} {trade.side.value.upper()}")
        
        fields = [
            ("Entry Date", trade.entry_timestamp.strftime('%Y-%m-%d %H:%M')),
            ("Exit Date", trade.exit_timestamp.strftime('%Y-%m-%d %H:%M')),
            ("Side", trade.side.value.upper()),
            ("Quantity", f"{trade.quantity:.4f}"),
            ("Entry Price", f"${trade.entry_price:.2f}"),
            ("Exit Price", f"${trade.exit_price:.2f}"),
            ("Entry Commission", f"${trade.entry_commission:.2f}"),
            ("Exit Commission", f"${trade.exit_commission:.2f}"),
            ("Entry Slippage", f"${trade.entry_slippage:.2f}"),
            ("Exit Slippage", f"${trade.exit_slippage:.2f}"),
            ("Total Fees", f"${trade.entry_commission + trade.exit_commission + trade.entry_slippage + trade.exit_slippage:.2f}"),
            ("Gross P&L", f"${trade.gross_pnl:.2f}"),
            ("Net P&L", f"${trade.net_pnl:.2f}"),
            ("Return %", f"{(trade.net_pnl / (trade.entry_price * trade.quantity) * 100):.2f}%"),
            ("Entry Reason", trade.entry_reason),
            ("Exit Reason", trade.exit_reason),
        ]
        
        for row, (label, value) in enumerate(fields):
            lbl = QtWidgets.QLabel(label + ":")
            lbl.setStyleSheet("color: #b2bec3; font-weight: bold;")
            val = QtWidgets.QLabel(str(value))
            val.setStyleSheet("color: #ffffff;")
            val.setWordWrap(True)
            
            # Color P&L
            if "P&L" in label or "Return" in label:
                if trade.net_pnl >= 0:
                    val.setStyleSheet("color: #00b894; font-weight: bold;")
                else:
                    val.setStyleSheet("color: #e17055; font-weight: bold;")
            
            self.details.addWidget(lbl, row, 0)
            self.details.addWidget(val, row, 1)