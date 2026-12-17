"""Replay control widget."""

from __future__ import annotations
from PyQt6 import QtCore, QtWidgets, QtGui


class ReplayControls(QtWidgets.QWidget):
    """Play/pause/step/reset controls for replay."""
    
    # Signals
    play_clicked = QtCore.pyqtSignal()
    pause_clicked = QtCore.pyqtSignal()
    step_clicked = QtCore.pyqtSignal()
    reset_clicked = QtCore.pyqtSignal()
    speed_changed = QtCore.pyqtSignal(int)  # ms per step
    index_changed = QtCore.pyqtSignal(int)  # manual slider change
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self._playing = False
        self._max_index = 0
        self._setup_ui()
    
    def _setup_ui(self) -> None:
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        
        # Reset button
        self.reset_btn = QtWidgets.QPushButton("⏮ Reset")
        self.reset_btn.clicked.connect(self.reset_clicked.emit)
        self.reset_btn.setFixedWidth(80)
        layout.addWidget(self.reset_btn)
        
        # Play/Pause button
        self.play_btn = QtWidgets.QPushButton("▶ Play")
        self.play_btn.clicked.connect(self._toggle_play)
        self.play_btn.setFixedWidth(80)
        layout.addWidget(self.play_btn)
        
        # Step button
        self.step_btn = QtWidgets.QPushButton("⏭ Step")
        self.step_btn.clicked.connect(self.step_clicked.emit)
        self.step_btn.setFixedWidth(80)
        layout.addWidget(self.step_btn)
        
        # Speed control
        layout.addWidget(QtWidgets.QLabel("Speed:"))
        self.speed_combo = QtWidgets.QComboBox()
        self.speed_combo.addItems(["0.5x", "1x", "2x", "5x", "10x", "Max"])
        self.speed_combo.setCurrentText("1x")
        self.speed_combo.currentTextChanged.connect(self._on_speed_changed)
        self.speed_combo.setFixedWidth(80)
        layout.addWidget(self.speed_combo)
        
        # Progress slider
        self.slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.slider.setRange(0, 0)
        self.slider.setTracking(True)
        self.slider.valueChanged.connect(self._on_slider_changed)
        self.slider.sliderPressed.connect(self._on_slider_pressed)
        self.slider.sliderReleased.connect(self._on_slider_released)
        layout.addWidget(self.slider, 1)  # stretch
        
        # Current index label
        self.index_label = QtWidgets.QLabel("0 / 0")
        self.index_label.setFixedWidth(80)
        self.index_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter)
        layout.addWidget(self.index_label)
        
        # Date label
        self.date_label = QtWidgets.QLabel("")
        self.date_label.setFixedWidth(120)
        self.date_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter)
        self.date_label.setStyleSheet("color: #b2bec3;")
        layout.addWidget(self.date_label)
        
        # Timer for auto-play
        self._timer = QtCore.QTimer()
        self._timer.timeout.connect(self._timer_tick)
        self._slider_pressed = False
    
    def set_max_index(self, max_idx: int) -> None:
        """Set maximum index (number of candles - 1)."""
        self._max_index = max_idx
        self.slider.setRange(0, max_idx)
        self.index_label.setText(f"0 / {max_idx}")
    
    def set_current_index(self, idx: int, date_str: str = "") -> None:
        """Update current index display."""
        if not self._slider_pressed:
            self.slider.blockSignals(True)
            self.slider.setValue(idx)
            self.slider.blockSignals(False)
        self.index_label.setText(f"{idx} / {self._max_index}")
        self.date_label.setText(date_str)
    
    def _toggle_play(self) -> None:
        """Toggle play/pause."""
        self._playing = not self._playing
        if self._playing:
            self.play_btn.setText("⏸ Pause")
            self.play_clicked.emit()
            self._timer.start(self._get_speed_ms())
        else:
            self.play_btn.setText("▶ Play")
            self.pause_clicked.emit()
            self._timer.stop()
    
    def _on_speed_changed(self, text: str) -> None:
        """Handle speed change."""
        speed_map = {"0.5x": 200, "1x": 100, "2x": 50, "5x": 20, "10x": 10, "Max": 1}
        ms = speed_map.get(text, 100)
        self.speed_changed.emit(ms)
        if self._playing:
            self._timer.setInterval(ms)
    
    def _get_speed_ms(self) -> int:
        """Get current speed in ms."""
        text = self.speed_combo.currentText()
        speed_map = {"0.5x": 200, "1x": 100, "2x": 50, "5x": 20, "10x": 10, "Max": 1}
        return speed_map.get(text, 100)
    
    def _timer_tick(self) -> None:
        """Timer tick - step forward."""
        current = self.slider.value()
        if current >= self._max_index:
            self._playing = False
            self.play_btn.setText("▶ Play")
            self._timer.stop()
        else:
            self.step_clicked.emit()
    
    def _on_slider_changed(self, value: int) -> None:
        """Handle slider value change."""
        if self._slider_pressed:
            self.index_changed.emit(value)
    
    def _on_slider_pressed(self) -> None:
        """Handle slider press."""
        self._slider_pressed = True
        if self._playing:
            self._timer.stop()
    
    def _on_slider_released(self) -> None:
        """Handle slider release."""
        self._slider_pressed = False
        self.index_changed.emit(self.slider.value())
        if self._playing:
            self._timer.start(self._get_speed_ms())
    
    def stop(self) -> None:
        """Stop playback."""
        if self._playing:
            self._playing = False
            self.play_btn.setText("▶ Play")
            self._timer.stop()