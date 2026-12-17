"""Main entry point for Trading Desk GUI."""

from __future__ import annotations
import sys
from PyQt6 import QtWidgets
from PyQt6.QtCore import Qt

from .ui import MainWindow


def main() -> int:
    """Run the Trading Desk application."""
    app = QtWidgets.QApplication(sys.argv)
    app.setApplicationName("Trading Desk")
    app.setApplicationVersion("0.1.0")
    app.setOrganizationName("TradingDesk")
    
    # Set high DPI scaling
    QtWidgets.QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    
    window = MainWindow()
    window.show()
    
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())