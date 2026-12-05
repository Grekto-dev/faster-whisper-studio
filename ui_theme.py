"""Modern light and dark QPalette + QSS themes for Faster Whisper Studio (PyQt5)."""

from __future__ import annotations

from PyQt5 import QtGui

DARK_PALETTE = {
    "bg": "#0b0e14",
    "elevated": "#121721",
    "subtle": "#181f2c",
    "hover": "#20293a",
    "border": "#242c3d",
    "border_strong": "#354057",
    "text": "#eef2f7",
    "muted": "#93a0b4",
    "dim": "#6a768a",
    "accent": "#6366f1",
    "accent_hover": "#7578f6",
    "accent_soft": "#1e2246",
    "success": "#10b981",
    "success_soft": "#102d28",
    "danger": "#ef4444",
    "danger_soft": "#32191e",
}

LIGHT_PALETTE = {
    "bg": "#f5f6fa",
    "elevated": "#ffffff",
    "subtle": "#eef1f6",
    "hover": "#e4e8f0",
    "border": "#dce1eb",
    "border_strong": "#c2cad8",
    "text": "#111827",
    "muted": "#4b5563",
    "dim": "#6b7280",
    "accent": "#4f46e5",
    "accent_hover": "#4338ca",
    "accent_soft": "#e7e8fb",
    "success": "#059669",
    "success_soft": "#ddf4eb",
    "danger": "#dc2626",
    "danger_soft": "#fce8e8",
}


def build_palette(theme: str = "dark") -> QtGui.QPalette:
    """Build a complete Qt Fusion QPalette so no system GTK light patches bleed through."""
    p = LIGHT_PALETTE if theme == "light" else DARK_PALETTE
    pal = QtGui.QPalette()

    bg = QtGui.QColor(p["bg"])
    elevated = QtGui.QColor(p["elevated"])
    subtle = QtGui.QColor(p["subtle"])
    text = QtGui.QColor(p["text"])
    muted = QtGui.QColor(p["muted"])
    dim = QtGui.QColor(p["dim"])
    accent = QtGui.QColor(p["accent"])
    hover = QtGui.QColor(p["hover"])

    pal.setColor(QtGui.QPalette.Window, bg)
    pal.setColor(QtGui.QPalette.WindowText, text)
    pal.setColor(QtGui.QPalette.Base, subtle)
    pal.setColor(QtGui.QPalette.AlternateBase, elevated)
    pal.setColor(QtGui.QPalette.ToolTipBase, elevated)
    pal.setColor(QtGui.QPalette.ToolTipText, text)
    pal.setColor(QtGui.QPalette.Text, text)
    pal.setColor(QtGui.QPalette.PlaceholderText, dim)
    pal.setColor(QtGui.QPalette.Button, subtle)
    pal.setColor(QtGui.QPalette.ButtonText, text)
    pal.setColor(QtGui.QPalette.BrightText, QtGui.QColor("#ffffff"))
    pal.setColor(QtGui.QPalette.Highlight, accent)
    pal.setColor(QtGui.QPalette.HighlightedText, QtGui.QColor("#ffffff"))
    pal.setColor(QtGui.QPalette.Light, hover)
    pal.setColor(QtGui.QPalette.Midlight, subtle)
    pal.setColor(QtGui.QPalette.Dark, bg)
    pal.setColor(QtGui.QPalette.Mid, QtGui.QColor(p["border"]))
    pal.setColor(QtGui.QPalette.Shadow, QtGui.QColor("#000000"))

    pal.setColor(QtGui.QPalette.Disabled, QtGui.QPalette.WindowText, dim)
    pal.setColor(QtGui.QPalette.Disabled, QtGui.QPalette.Text, dim)
    pal.setColor(QtGui.QPalette.Disabled, QtGui.QPalette.ButtonText, dim)
    pal.setColor(QtGui.QPalette.Disabled, QtGui.QPalette.Base, bg)
    pal.setColor(QtGui.QPalette.Disabled, QtGui.QPalette.Button, bg)
    pal.setColor(QtGui.QPalette.Disabled, QtGui.QPalette.Window, bg)
    pal.setColor(QtGui.QPalette.Link, accent)
    pal.setColor(QtGui.QPalette.LinkVisited, muted)
    return pal


def build_stylesheet(theme: str = "dark") -> str:
    """Build a crisp, clutter-free QSS stylesheet for the given theme."""
    p = LIGHT_PALETTE if theme == "light" else DARK_PALETTE
    return f"""
    QMainWindow, QDialog, QMessageBox {{
        background-color: {p['bg']};
        color: {p['text']};
        font-family: "Inter", "Segoe UI", "Ubuntu", sans-serif;
        font-size: 13px;
    }}

    QWidget {{
        color: {p['text']};
        font-family: "Inter", "Segoe UI", "Ubuntu", sans-serif;
        font-size: 13px;
    }}

    QWidget#CentralRoot,
    QWidget#TabPage,
    QWidget#ScrollBody,
    QStackedWidget {{
        background-color: {p['bg']};
    }}

    QStackedWidget#OutputStack,
    QWidget#OutputEmpty,
    QWidget#SegmentsBody {{
        background-color: transparent;
    }}

    QScrollArea,
    QScrollArea > QWidget > QWidget {{
        background-color: transparent;
        border: none;
    }}

    QToolTip {{
        background-color: {p['elevated']};
        color: {p['text']};
        border: 1px solid {p['border_strong']};
        border-radius: 6px;
        padding: 6px 8px;
    }}

    QMenu {{
        background-color: {p['elevated']};
        color: {p['text']};
        border: 1px solid {p['border_strong']};
        padding: 4px;
    }}
    QMenu::item:selected {{
        background-color: {p['accent_soft']};
        color: {p['text']};
    }}

    QFrame#TopBar {{
        background-color: {p['elevated']};
        border-bottom: 1px solid {p['border']};
    }}

    QFrame#Card, QFrame#FlagCard {{
        background-color: {p['elevated']};
        border: 1px solid {p['border']};
        border-radius: 12px;
    }}

    QFrame#FlagCard[modified="true"] {{
        border: 1px solid {p['accent']};
    }}

    QFrame#SegmentRow {{
        background-color: transparent;
        border-radius: 6px;
    }}
    QFrame#SegmentRow:hover {{
        background-color: {p['subtle']};
    }}

    QFrame#DropZone {{
        background-color: {p['subtle']};
        border: 1.5px dashed {p['border_strong']};
        border-radius: 10px;
    }}

    QFrame#DropZone[dragOver="true"] {{
        background-color: {p['accent_soft']};
        border: 1.5px dashed {p['accent']};
    }}

    QLabel {{
        background-color: transparent;
    }}

    QLabel#BrandTitle {{
        font-size: 15px;
        font-weight: 600;
        color: {p['text']};
    }}

    QLabel#CardTitle {{
        font-size: 14px;
        font-weight: 600;
        color: {p['text']};
    }}

    QLabel#MutedLabel {{
        color: {p['muted']};
        font-size: 12px;
    }}

    QLabel#FlagTag {{
        background-color: {p['subtle']};
        border: 1px solid {p['border']};
        border-radius: 5px;
        padding: 2px 6px;
        color: {p['muted']};
        font-family: "JetBrains Mono", "Fira Code", monospace;
        font-size: 11px;
    }}

    QLabel#StatusPill {{
        background-color: {p['subtle']};
        border: 1px solid {p['border']};
        border-radius: 14px;
        padding: 4px 12px;
        color: {p['muted']};
        font-size: 12px;
    }}

    QPushButton {{
        background-color: {p['subtle']};
        color: {p['text']};
        border: 1px solid {p['border_strong']};
        border-radius: 8px;
        padding: 7px 13px;
        font-weight: 500;
    }}

    QPushButton:hover {{
        background-color: {p['hover']};
    }}

    QPushButton:disabled {{
        color: {p['dim']};
        border-color: {p['border']};
        background-color: {p['subtle']};
    }}

    QPushButton#PrimaryBtn {{
        background-color: {p['accent']};
        color: #ffffff;
        border: none;
        padding: 10px 16px;
        font-weight: 600;
        font-size: 13.5px;
    }}
    QPushButton#PrimaryBtn:hover {{
        background-color: {p['accent_hover']};
    }}
    QPushButton#PrimaryBtn:disabled {{
        background-color: {p['accent_soft']};
        color: {p['dim']};
    }}

    QPushButton#DangerBtn {{
        background-color: {p['danger_soft']};
        color: {p['danger']};
        border: 1px solid {p['danger']};
        padding: 10px 16px;
        font-weight: 600;
    }}

    QPushButton#GhostBtn {{
        background-color: transparent;
        color: {p['muted']};
        border: 1px solid {p['border']};
        padding: 6px 11px;
    }}
    QPushButton#GhostBtn:hover {{
        color: {p['text']};
        background-color: {p['subtle']};
        border-color: {p['border_strong']};
    }}

    QPushButton#DangerOutlineBtn {{
        background-color: transparent;
        color: {p['danger']};
        border: 1px solid {p['border']};
        padding: 5px 10px;
    }}
    QPushButton#DangerOutlineBtn:hover {{
        background-color: {p['danger_soft']};
        border-color: {p['danger']};
    }}

    QPushButton#NavTabBtn {{
        background-color: transparent;
        color: {p['muted']};
        border: none;
        border-radius: 7px;
        padding: 6px 15px;
        font-weight: 500;
    }}
    QPushButton#NavTabBtn:hover {{
        color: {p['text']};
    }}
    QPushButton#NavTabBtn[active="true"] {{
        background-color: {p['subtle']};
        color: {p['text']};
        border: 1px solid {p['border_strong']};
        font-weight: 600;
    }}

    QPushButton#ChipBtn {{
        background-color: {p['subtle']};
        color: {p['muted']};
        border: 1px solid {p['border']};
        border-radius: 14px;
        padding: 5px 11px;
        font-size: 12px;
    }}
    QPushButton#ChipBtn:hover {{
        color: {p['text']};
        border-color: {p['border_strong']};
    }}
    QPushButton#ChipBtn[active="true"] {{
        background-color: {p['accent_soft']};
        color: {p['accent']};
        border-color: {p['accent']};
        font-weight: 600;
    }}

    QPushButton#TimestampBtn {{
        background-color: transparent;
        color: {p['accent']};
        border: none;
        text-align: left;
        padding: 2px 4px;
        font-family: "JetBrains Mono", "Fira Code", monospace;
        font-size: 12px;
    }}
    QPushButton#TimestampBtn:hover {{
        text-decoration: underline;
    }}

    QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QPlainTextEdit {{
        background-color: {p['subtle']};
        color: {p['text']};
        border: 1px solid {p['border']};
        border-radius: 8px;
        padding: 6px 9px;
        selection-background-color: {p['accent']};
    }}

    QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QPlainTextEdit:focus {{
        border: 1px solid {p['accent']};
    }}

    QComboBox::drop-down {{
        border: none;
        width: 24px;
    }}

    QComboBox QAbstractItemView {{
        background-color: {p['elevated']};
        color: {p['text']};
        border: 1px solid {p['border_strong']};
        selection-background-color: {p['accent_soft']};
        selection-color: {p['text']};
        outline: none;
    }}

    QCheckBox {{
        spacing: 8px;
        color: {p['text']};
        background-color: transparent;
    }}

    QCheckBox::indicator {{
        width: 16px;
        height: 16px;
        border-radius: 4px;
        border: 1px solid {p['border_strong']};
        background-color: {p['subtle']};
    }}

    QCheckBox::indicator:checked {{
        background-color: {p['accent']};
        border-color: {p['accent']};
    }}

    QTableWidget, QAbstractScrollArea {{
        background-color: {p['elevated']};
        color: {p['text']};
        border: 1px solid {p['border']};
        border-radius: 10px;
        gridline-color: {p['border']};
        outline: none;
    }}

    QTableWidget::item {{
        background-color: {p['elevated']};
        color: {p['text']};
        padding: 6px 10px;
        border-bottom: 1px solid {p['border']};
    }}

    QTableCornerButton::section {{
        background-color: {p['subtle']};
        border: none;
    }}

    QHeaderView::section {{
        background-color: {p['subtle']};
        color: {p['muted']};
        border: none;
        border-bottom: 1px solid {p['border']};
        padding: 8px 10px;
        font-weight: 600;
        font-size: 12px;
    }}

    QScrollBar:vertical {{
        background: transparent;
        width: 8px;
        margin: 2px;
    }}
    QScrollBar::handle:vertical {{
        background: {p['border_strong']};
        border-radius: 4px;
        min-height: 28px;
    }}
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
        height: 0px;
    }}

    QScrollBar:horizontal {{
        background: transparent;
        height: 8px;
        margin: 2px;
    }}
    QScrollBar::handle:horizontal {{
        background: {p['border_strong']};
        border-radius: 4px;
        min-width: 28px;
    }}
    QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
        width: 0px;
    }}

    QSplitter::handle {{
        background-color: transparent;
        width: 10px;
    }}
    """
