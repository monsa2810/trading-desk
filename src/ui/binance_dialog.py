"""Dialog for loading Binance public market data."""

from __future__ import annotations

from PyQt6 import QtCore, QtWidgets

from ..core.types import BacktestConfig
from ..data.binance import SUPPORTED_INTERVALS


class BinanceDialog(QtWidgets.QDialog):
    """Collect symbol, interval and date range for a Binance download."""

    def __init__(self, config: BacktestConfig | None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Load Binance Data")
        self.setModal(True)
        self.resize(380, 220)
        self._config = config or BacktestConfig(symbol="BTCUSDT")
        self._setup_ui()

    def _setup_ui(self) -> None:
        layout = QtWidgets.QVBoxLayout(self)
        form = QtWidgets.QFormLayout()

        self.symbol_edit = QtWidgets.QLineEdit(self._config.symbol)
        self.symbol_edit.setPlaceholderText("BTCUSDT")
        form.addRow("Symbol:", self.symbol_edit)

        self.interval_combo = QtWidgets.QComboBox()
        self.interval_combo.addItems(list(SUPPORTED_INTERVALS))
        self.interval_combo.setCurrentText("1d")
        form.addRow("Interval:", self.interval_combo)

        self.start_edit = QtWidgets.QDateEdit()
        self.start_edit.setCalendarPopup(True)
        self.start_edit.setDate(QtCore.QDate.fromString(self._config.start_date, "yyyy-MM-dd"))
        form.addRow("Start:", self.start_edit)

        self.end_edit = QtWidgets.QDateEdit()
        self.end_edit.setCalendarPopup(True)
        self.end_edit.setDate(QtCore.QDate.fromString(self._config.end_date, "yyyy-MM-dd"))
        form.addRow("End:", self.end_edit)

        layout.addLayout(form)

        note = QtWidgets.QLabel(
            "Public market data only. No API key, no account, no orders.\n"
            "Binance may be unavailable on some networks."
        )
        note.setWordWrap(True)
        note.setStyleSheet("color: #888888;")
        layout.addWidget(note)

        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def values(self) -> tuple[str, str, str, str]:
        """Return (symbol, interval, start, end)."""
        symbol = self.symbol_edit.text().strip().upper() or "BTCUSDT"
        interval = self.interval_combo.currentText()
        start = self.start_edit.date().toString("yyyy-MM-dd")
        end = self.end_edit.date().toString("yyyy-MM-dd")
        return symbol, interval, start, end
