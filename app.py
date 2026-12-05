#!/usr/bin/env python3
"""Faster Whisper Studio — Native PyQt5 Desktop Application (no backend server)."""

from __future__ import annotations

import json
import mimetypes
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any, Dict, List, Optional

from PyQt5 import QtCore, QtGui, QtWidgets

from formatters import SUPPORTED_FORMATS, build_zip_bundle, format_timestamp, render_output
from model_manager import ModelManager
from transcribe_config import (
    DEFAULT_FLAGS,
    DEFAULT_MODEL_CONFIG,
    FLAG_CATEGORIES,
    FLAG_SCHEMA,
    LANGUAGE_NAMES,
    build_transcribe_kwargs,
    get_system_info,
    serialize_info,
    serialize_segment,
)
from ui_theme import build_palette, build_stylesheet

PREFS_PATH = Path.home() / ".config" / "faster-whisper-studio" / "prefs.json"

MEDIA_EXTENSIONS = {
    ".mp3", ".wav", ".wave", ".m4a", ".aac", ".ogg", ".oga", ".opus", ".flac",
    ".wma", ".aiff", ".aif", ".alac", ".amr", ".caf",
    ".mp4", ".mkv", ".webm", ".mov", ".avi", ".m4v", ".mpeg", ".mpg", ".ts",
    ".mts", ".m2ts", ".3gp", ".flv", ".wmv", ".vob",
}


def is_supported_media_file(path: str) -> bool:
    """Return True if path points to an existing audio/video file."""
    if not path or not os.path.isfile(path):
        return False
    ext = Path(path).suffix.lower()
    if ext in MEDIA_EXTENSIONS:
        return True
    mime, _ = mimetypes.guess_type(path)
    return bool(mime and (mime.startswith("audio/") or mime.startswith("video/")))


def extract_media_path(mime_data: Optional[QtCore.QMimeData]) -> Optional[str]:
    """Extract the first valid local audio/video file path from QMimeData."""
    if mime_data is None:
        return None
    candidates: List[str] = []
    if mime_data.hasUrls():
        for url in mime_data.urls():
            if url.isLocalFile():
                candidates.append(url.toLocalFile())
            elif url.scheme() == "file":
                candidates.append(urllib.parse.unquote(url.path()))
    if not candidates and mime_data.hasText():
        for line in mime_data.text().splitlines():
            line = line.strip()
            if line.startswith("file://"):
                parsed = urllib.parse.urlparse(line)
                candidates.append(urllib.parse.unquote(parsed.path))
            elif line:
                candidates.append(line)
    for path in candidates:
        if os.path.isfile(path):
            return path
    return None


def _format_bytes(size: int) -> str:
    val = float(size)
    for unit in ("B", "KB", "MB", "GB"):
        if val < 1024 or unit == "GB":
            return f"{val:.0f} {unit}" if unit == "B" else f"{val:.1f} {unit}"
        val /= 1024
    return f"{size} B"


class DropZoneFrame(QtWidgets.QFrame):
    """Drag-and-drop card for selecting an audio or video file."""

    file_dropped = QtCore.pyqtSignal(str)
    clicked = QtCore.pyqtSignal()

    def __init__(self, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("DropZone")
        self.setAcceptDrops(True)
        self.setCursor(QtCore.Qt.PointingHandCursor)

    def set_drag_active(self, active: bool) -> None:
        self.setProperty("dragOver", "true" if active else "false")
        self.style().unpolish(self)
        self.style().polish(self)

    def dragEnterEvent(self, event: QtGui.QDragEnterEvent) -> None:
        path = extract_media_path(event.mimeData())
        if path and is_supported_media_file(path):
            self.set_drag_active(True)
            event.acceptProposedAction()
            return
        event.ignore()

    def dragLeaveEvent(self, event: QtGui.QDragLeaveEvent) -> None:
        self.set_drag_active(False)
        super().dragLeaveEvent(event)

    def dropEvent(self, event: QtGui.QDropEvent) -> None:
        self.set_drag_active(False)
        path = extract_media_path(event.mimeData())
        if path and is_supported_media_file(path):
            self.file_dropped.emit(path)
            event.acceptProposedAction()

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() == QtCore.Qt.LeftButton:
            self.clicked.emit()
        super().mousePressEvent(event)


class ModelLoadWorker(QtCore.QThread):
    """Background thread to initialize WhisperModel without blocking the GUI."""

    loaded_ok = QtCore.pyqtSignal(dict)
    failed = QtCore.pyqtSignal(str)

    def __init__(self, manager: ModelManager, config: Dict[str, Any]) -> None:
        super().__init__()
        self.manager = manager
        self.config = dict(config)

    def run(self) -> None:
        try:
            status = self.manager.load_model(self.config)
            self.loaded_ok.emit(status)
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(str(exc))


class TranscribeWorker(QtCore.QThread):
    """Background transcription thread emitting live segments and completion signals."""

    stage_changed = QtCore.pyqtSignal(str)
    info_ready = QtCore.pyqtSignal(dict)
    segment_ready = QtCore.pyqtSignal(dict)
    finished_ok = QtCore.pyqtSignal(dict)
    cancelled = QtCore.pyqtSignal()
    failed = QtCore.pyqtSignal(str)

    def __init__(
        self,
        manager: ModelManager,
        audio_path: str,
        model_config: Dict[str, Any],
        flags: Dict[str, Any],
        output_formats: List[str],
        txt_timestamps: bool,
        output_dir: Optional[str],
    ) -> None:
        super().__init__()
        self.manager = manager
        self.audio_path = audio_path
        self.model_config = dict(model_config)
        self.flags = dict(flags)
        self.output_formats = list(output_formats)
        self.txt_timestamps = txt_timestamps
        self.output_dir = output_dir
        self.cancel_event = threading.Event()

    def request_cancel(self) -> None:
        self.cancel_event.set()

    def run(self) -> None:
        started_at = time.time()
        try:
            batched = bool(self.flags.get("batched_mode", False))
            kwargs = build_transcribe_kwargs(self.flags, batched=batched)

            model_name = self.model_config.get("model_size_or_path", "large-v3-turbo")
            self.stage_changed.emit(f"Carregando modelo ({model_name})...")
            model, batched_pipeline = self.manager.ensure_loaded(self.model_config)

            if self.cancel_event.is_set():
                self.cancelled.emit()
                return

            self.stage_changed.emit("Decodificando áudio e detectando idioma...")
            engine = batched_pipeline if batched else model
            segments_gen, info = engine.transcribe(self.audio_path, **kwargs)
            info_dict = serialize_info(info)
            self.info_ready.emit(info_dict)

            self.stage_changed.emit("Transcrevendo segmentos...")
            collected: List[Dict[str, Any]] = []
            for seg in segments_gen:
                if self.cancel_event.is_set():
                    self.cancelled.emit()
                    return
                seg_dict = serialize_segment(seg)
                collected.append(seg_dict)
                self.segment_ready.emit(seg_dict)

            saved_files: List[str] = []
            if self.output_dir and self.output_dir.strip():
                out_dir = Path(os.path.expanduser(self.output_dir.strip()))
                out_dir.mkdir(parents=True, exist_ok=True)
                stem = Path(self.audio_path).stem or "transcript"
                result_obj = {"info": info_dict, "segments": collected}
                for fmt in self.output_formats:
                    rendered = render_output(result_obj, fmt, txt_timestamps=self.txt_timestamps)
                    target = out_dir / f"{stem}.{fmt}"
                    target.write_text(rendered, encoding="utf-8")
                    saved_files.append(str(target))

            elapsed = round(time.time() - started_at, 2)
            self.finished_ok.emit({"elapsed": elapsed, "saved_files": saved_files})
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(str(exc))


class FasterWhisperStudioWindow(QtWidgets.QMainWindow):
    """Main desktop window organized into Estúdio, Modelos, and Flags."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Faster Whisper Studio")
        icon_path = Path(__file__).resolve().parent / "assets" / "faster-whisper-studio.png"
        if icon_path.is_file():
            self.setWindowIcon(QtGui.QIcon(str(icon_path)))
        self.resize(1380, 880)
        self.setMinimumSize(1020, 680)
        self.setAcceptDrops(True)

        self.model_manager = ModelManager()
        self.system_info = get_system_info()
        self.model_config: Dict[str, Any] = dict(DEFAULT_MODEL_CONFIG)
        self.flags: Dict[str, Any] = dict(DEFAULT_FLAGS)
        self.output_formats: List[str] = ["txt", "srt"]
        self.txt_timestamps: bool = False
        self.output_dir: str = ""
        self.theme: str = "dark"

        self.audio_path: Optional[str] = None
        self.job_info: Optional[Dict[str, Any]] = None
        self.segments: List[Dict[str, Any]] = []
        self.preview_mode: str = "interactive"
        self.active_flag_cat: str = "pipeline"
        self.model_filter: str = "all"

        self._transcribe_worker: Optional[TranscribeWorker] = None
        self._load_worker: Optional[ModelLoadWorker] = None
        self._ffplay_proc: Optional[subprocess.Popen] = None
        self._flag_widgets: Dict[str, QtWidgets.QWidget] = {}
        self._flag_cards: Dict[str, QtWidgets.QFrame] = {}

        self._download_poll_timer = QtCore.QTimer(self)
        self._download_poll_timer.setInterval(1500)
        self._download_poll_timer.timeout.connect(self._poll_downloads)

        self._load_prefs()
        self._build_ui()
        self._apply_theme(self.theme)
        self._sync_ui_from_state()
        self.refresh_models()

    def _load_prefs(self) -> None:
        if not PREFS_PATH.is_file():
            return
        try:
            data = json.loads(PREFS_PATH.read_text(encoding="utf-8"))
            if isinstance(data.get("model_config"), dict):
                self.model_config.update(data["model_config"])
            if isinstance(data.get("flags"), dict):
                self.flags.update(data["flags"])
            if isinstance(data.get("output_formats"), list) and data["output_formats"]:
                self.output_formats = [f for f in data["output_formats"] if f in SUPPORTED_FORMATS] or ["txt"]
            if isinstance(data.get("txt_timestamps"), bool):
                self.txt_timestamps = data["txt_timestamps"]
            if isinstance(data.get("output_dir"), str):
                self.output_dir = data["output_dir"]
            if data.get("theme") in ("dark", "light"):
                self.theme = data["theme"]
        except Exception:
            pass

    def _save_prefs(self) -> None:
        try:
            PREFS_PATH.parent.mkdir(parents=True, exist_ok=True)
            PREFS_PATH.write_text(
                json.dumps(
                    {
                        "model_config": self.model_config,
                        "flags": self.flags,
                        "output_formats": self.output_formats,
                        "txt_timestamps": self.txt_timestamps,
                        "output_dir": self.output_dir,
                        "theme": self.theme,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
        except Exception:
            pass

    def _apply_theme(self, theme: str) -> None:
        self.theme = theme
        qapp = QtWidgets.QApplication.instance()
        qss = build_stylesheet(theme)
        if qapp is not None:
            qapp.setPalette(build_palette(theme))
            qapp.setStyleSheet(qss)
        self.setStyleSheet(qss)
        self.theme_btn.setText("☀ Claro" if theme == "dark" else "☾ Escuro")
        self._save_prefs()

    def dragEnterEvent(self, event: QtGui.QDragEnterEvent) -> None:
        path = extract_media_path(event.mimeData())
        if path and is_supported_media_file(path):
            self.dropzone.set_drag_active(True)
            event.acceptProposedAction()
            return
        event.ignore()

    def dragLeaveEvent(self, event: QtGui.QDragLeaveEvent) -> None:
        self.dropzone.set_drag_active(False)
        super().dragLeaveEvent(event)

    def dropEvent(self, event: QtGui.QDropEvent) -> None:
        self.dropzone.set_drag_active(False)
        path = extract_media_path(event.mimeData())
        if path and is_supported_media_file(path):
            self._switch_main_tab(0)
            self._set_audio_file(path)
            self.stage_label.setText(f"Mídia carregada: {os.path.basename(path)}")
            event.acceptProposedAction()
            return
        if path:
            QtWidgets.QMessageBox.information(
                self,
                "Formato não suportado",
                f"O arquivo '{os.path.basename(path)}' não parece ser um arquivo de áudio ou vídeo suportado.",
            )

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        root = QtWidgets.QWidget()
        root.setObjectName("CentralRoot")
        self.setCentralWidget(root)

        main_layout = QtWidgets.QVBoxLayout(root)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        main_layout.addWidget(self._build_topbar())

        self.stack = QtWidgets.QStackedWidget()
        self.stack.addWidget(self._build_studio_tab())
        self.stack.addWidget(self._build_models_tab())
        self.stack.addWidget(self._build_flags_tab())
        main_layout.addWidget(self.stack, 1)

    def _build_topbar(self) -> QtWidgets.QFrame:
        bar = QtWidgets.QFrame()
        bar.setObjectName("TopBar")
        bar.setFixedHeight(54)

        lay = QtWidgets.QHBoxLayout(bar)
        lay.setContentsMargins(20, 8, 20, 8)
        lay.setSpacing(16)

        brand = QtWidgets.QLabel("●  Faster Whisper Studio")
        brand.setObjectName("BrandTitle")
        lay.addWidget(brand)

        self.nav_buttons: List[QtWidgets.QPushButton] = []
        nav_titles = ["Estúdio", "Modelos", "Flags"]
        for idx, title in enumerate(nav_titles):
            btn = QtWidgets.QPushButton(title)
            btn.setObjectName("NavTabBtn")
            btn.setCursor(QtCore.Qt.PointingHandCursor)
            btn.setProperty("active", "true" if idx == 0 else "false")
            btn.clicked.connect(lambda _=False, i=idx: self._switch_main_tab(i))
            lay.addWidget(btn)
            self.nav_buttons.append(btn)

        lay.addStretch(1)

        gpus = self.system_info.get("gpus") or []
        if gpus:
            g = gpus[0]
            hw_text = f"{g['name'].replace('NVIDIA GeForce ', '')} · CUDA"
        else:
            hw_text = f"CPU · {self.system_info.get('cpu_count', 1)} threads"
        self.hw_pill = QtWidgets.QLabel(hw_text)
        self.hw_pill.setObjectName("StatusPill")
        lay.addWidget(self.hw_pill)

        self.loaded_pill_btn = QtWidgets.QPushButton("Nenhum modelo carregado")
        self.loaded_pill_btn.setObjectName("GhostBtn")
        self.loaded_pill_btn.setCursor(QtCore.Qt.PointingHandCursor)
        self.loaded_pill_btn.clicked.connect(lambda: self._switch_main_tab(1))
        lay.addWidget(self.loaded_pill_btn)

        self.theme_btn = QtWidgets.QPushButton("☀ Claro")
        self.theme_btn.setObjectName("GhostBtn")
        self.theme_btn.setCursor(QtCore.Qt.PointingHandCursor)
        self.theme_btn.clicked.connect(
            lambda: self._apply_theme("light" if self.theme == "dark" else "dark")
        )
        lay.addWidget(self.theme_btn)
        return bar

    def _switch_main_tab(self, idx: int) -> None:
        self.stack.setCurrentIndex(idx)
        for i, btn in enumerate(self.nav_buttons):
            btn.setProperty("active", "true" if i == idx else "false")
            btn.style().unpolish(btn)
            btn.style().polish(btn)

    # ------------------------------------------------------------------
    # TAB 1: STUDIO
    # ------------------------------------------------------------------
    def _build_studio_tab(self) -> QtWidgets.QWidget:
        container = QtWidgets.QWidget()
        container.setObjectName("TabPage")
        outer = QtWidgets.QHBoxLayout(container)
        outer.setContentsMargins(20, 18, 20, 18)
        outer.setSpacing(0)

        splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        splitter.setChildrenCollapsible(False)

        # Left sidebar in scroll area
        left_scroll = QtWidgets.QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setMinimumWidth(455)
        left_scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAsNeeded)
        left_scroll.viewport().setAutoFillBackground(False)

        left_inner = QtWidgets.QWidget()
        left_inner.setObjectName("ScrollBody")
        left_inner.setMinimumWidth(0)
        left_lay = QtWidgets.QVBoxLayout(left_inner)
        left_lay.setContentsMargins(0, 0, 8, 0)
        left_lay.setSpacing(14)

        # Card 1: Media Input
        media_card = QtWidgets.QFrame()
        media_card.setObjectName("Card")
        mc_lay = QtWidgets.QVBoxLayout(media_card)
        mc_lay.setContentsMargins(16, 14, 16, 14)
        mc_lay.setSpacing(10)

        mc_head = QtWidgets.QHBoxLayout()
        mc_title = QtWidgets.QLabel("Mídia de Entrada")
        mc_title.setObjectName("CardTitle")
        mc_head.addWidget(mc_title)
        mc_head.addStretch(1)
        self.browse_media_btn = QtWidgets.QPushButton("Procurar...")
        self.browse_media_btn.setObjectName("GhostBtn")
        self.browse_media_btn.clicked.connect(self._browse_media_file)
        mc_head.addWidget(self.browse_media_btn)
        mc_lay.addLayout(mc_head)

        self.dropzone = DropZoneFrame()
        self.dropzone.setMinimumWidth(0)
        dz_lay = QtWidgets.QVBoxLayout(self.dropzone)
        dz_lay.setContentsMargins(14, 18, 14, 18)
        dz_lay.setSpacing(4)
        self.dz_title = QtWidgets.QLabel("Arraste áudio ou vídeo aqui")
        self.dz_title.setAlignment(QtCore.Qt.AlignCenter)
        self.dz_title.setWordWrap(True)
        self.dz_sub = QtWidgets.QLabel("ou clique para selecionar do computador")
        self.dz_sub.setObjectName("MutedLabel")
        self.dz_sub.setAlignment(QtCore.Qt.AlignCenter)
        self.dz_sub.setWordWrap(True)
        dz_lay.addWidget(self.dz_title)
        dz_lay.addWidget(self.dz_sub)
        self.dropzone.file_dropped.connect(self._set_audio_file)
        self.dropzone.clicked.connect(self._browse_media_file)
        mc_lay.addWidget(self.dropzone)

        play_row = QtWidgets.QHBoxLayout()
        self.play_btn = QtWidgets.QPushButton("▶ Ouvir do início")
        self.play_btn.setObjectName("GhostBtn")
        self.play_btn.setEnabled(False)
        self.play_btn.clicked.connect(lambda: self._play_from(0.0))
        self.stop_play_btn = QtWidgets.QPushButton("⏹ Parar áudio")
        self.stop_play_btn.setObjectName("GhostBtn")
        self.stop_play_btn.setEnabled(False)
        self.stop_play_btn.clicked.connect(self._stop_playback)
        play_row.addWidget(self.play_btn)
        play_row.addWidget(self.stop_play_btn)
        mc_lay.addLayout(play_row)

        left_lay.addWidget(media_card)

        # Card 2: Quick Settings
        quick_card = QtWidgets.QFrame()
        quick_card.setObjectName("Card")
        qc_lay = QtWidgets.QVBoxLayout(quick_card)
        qc_lay.setContentsMargins(16, 14, 16, 14)
        qc_lay.setSpacing(10)

        qc_head = QtWidgets.QHBoxLayout()
        qc_title = QtWidgets.QLabel("Configuração Rápida")
        qc_title.setObjectName("CardTitle")
        qc_head.addWidget(qc_title)
        qc_head.addStretch(1)
        self.flags_shortcut_btn = QtWidgets.QPushButton("Todas as flags →")
        self.flags_shortcut_btn.setObjectName("GhostBtn")
        self.flags_shortcut_btn.clicked.connect(lambda: self._switch_main_tab(2))
        qc_head.addWidget(self.flags_shortcut_btn)
        qc_lay.addLayout(qc_head)

        qgrid = QtWidgets.QGridLayout()
        qgrid.setHorizontalSpacing(10)
        qgrid.setVerticalSpacing(8)
        qgrid.setColumnStretch(0, 1)
        qgrid.setColumnStretch(1, 1)

        def _prep_combo(cb: QtWidgets.QComboBox) -> QtWidgets.QComboBox:
            cb.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
            cb.setMinimumContentsLength(8)
            cb.setMinimumWidth(0)
            return cb

        self.quick_model_combo = _prep_combo(QtWidgets.QComboBox())
        self.quick_model_combo.currentIndexChanged.connect(self._on_quick_model_changed)

        self.quick_lang_combo = _prep_combo(QtWidgets.QComboBox())
        self._populate_language_combo(self.quick_lang_combo)
        self.quick_lang_combo.currentIndexChanged.connect(self._on_quick_lang_changed)

        self.quick_task_combo = _prep_combo(QtWidgets.QComboBox())
        self.quick_task_combo.addItem("Transcrever", "transcribe")
        self.quick_task_combo.addItem("Traduzir (→ EN)", "translate")
        self.quick_task_combo.currentIndexChanged.connect(self._on_quick_task_changed)

        self.quick_mode_combo = _prep_combo(QtWidgets.QComboBox())
        self.quick_mode_combo.addItem("Padrão (WhisperModel)", False)
        self.quick_mode_combo.addItem("Batched (Mais rápido)", True)
        self.quick_mode_combo.currentIndexChanged.connect(self._on_quick_mode_changed)

        qgrid.addWidget(self._labeled("Modelo", self.quick_model_combo), 0, 0)
        qgrid.addWidget(self._labeled("Idioma", self.quick_lang_combo), 0, 1)
        qgrid.addWidget(self._labeled("Tarefa", self.quick_task_combo), 1, 0)
        qgrid.addWidget(self._labeled("Pipeline", self.quick_mode_combo), 1, 1)
        qc_lay.addLayout(qgrid)

        preset_lbl = QtWidgets.QLabel("Presets")
        preset_lbl.setObjectName("MutedLabel")
        qc_lay.addWidget(preset_lbl)

        preset_flow = QtWidgets.QGridLayout()
        preset_flow.setSpacing(7)
        preset_flow.setColumnStretch(0, 1)
        preset_flow.setColumnStretch(1, 1)
        presets = [
            ("Padrão", "default"),
            ("Rápido (Turbo)", "fast"),
            ("Máxima Precisão", "accurate"),
            ("Word-Level", "words"),
            ("Áudio Ruidoso", "noisy"),
        ]
        for idx, (label, pid) in enumerate(presets):
            b = QtWidgets.QPushButton(label)
            b.setObjectName("ChipBtn")
            b.setCursor(QtCore.Qt.PointingHandCursor)
            b.clicked.connect(lambda _=False, p=pid: self._apply_preset(p))
            if idx == len(presets) - 1 and len(presets) % 2 == 1:
                preset_flow.addWidget(b, idx // 2, 0, 1, 2)
            else:
                preset_flow.addWidget(b, idx // 2, idx % 2)
        qc_lay.addLayout(preset_flow)
        left_lay.addWidget(quick_card)

        # Card 3: Output Types
        out_card = QtWidgets.QFrame()
        out_card.setObjectName("Card")
        oc_lay = QtWidgets.QVBoxLayout(out_card)
        oc_lay.setContentsMargins(16, 14, 16, 14)
        oc_lay.setSpacing(10)

        oc_head = QtWidgets.QHBoxLayout()
        oc_title = QtWidgets.QLabel("Tipos de Output")
        oc_title.setObjectName("CardTitle")
        oc_head.addWidget(oc_title)
        oc_head.addStretch(1)
        self.txt_ts_check = QtWidgets.QCheckBox("TXT c/ tempo")
        self.txt_ts_check.stateChanged.connect(self._on_txt_ts_changed)
        oc_head.addWidget(self.txt_ts_check)
        oc_lay.addLayout(oc_head)

        fmt_grid = QtWidgets.QGridLayout()
        fmt_grid.setSpacing(8)
        self.output_checks: Dict[str, QtWidgets.QCheckBox] = {}
        for idx, fmt in enumerate(SUPPORTED_FORMATS):
            cb = QtWidgets.QCheckBox(fmt.upper())
            cb.stateChanged.connect(self._on_output_formats_changed)
            self.output_checks[fmt] = cb
            fmt_grid.addWidget(cb, idx // 3, idx % 3)
        oc_lay.addLayout(fmt_grid)

        dir_row = QtWidgets.QHBoxLayout()
        self.output_dir_edit = QtWidgets.QLineEdit()
        self.output_dir_edit.setPlaceholderText("Salvar automaticamente em pasta (opcional)")
        self.output_dir_edit.editingFinished.connect(self._on_output_dir_changed)
        dir_btn = QtWidgets.QPushButton("Pasta...")
        dir_btn.setObjectName("GhostBtn")
        dir_btn.clicked.connect(self._browse_output_dir)
        dir_row.addWidget(self.output_dir_edit, 1)
        dir_row.addWidget(dir_btn)
        oc_lay.addWidget(self._labeled("Auto-salvar na pasta", self._wrap_layout(dir_row)))
        left_lay.addWidget(out_card)

        # Action Buttons
        self.transcribe_btn = QtWidgets.QPushButton("Iniciar Transcrição")
        self.transcribe_btn.setObjectName("PrimaryBtn")
        self.transcribe_btn.setCursor(QtCore.Qt.PointingHandCursor)
        self.transcribe_btn.clicked.connect(self._start_transcription)
        left_lay.addWidget(self.transcribe_btn)

        self.cancel_btn = QtWidgets.QPushButton("Cancelar Transcrição")
        self.cancel_btn.setObjectName("DangerBtn")
        self.cancel_btn.setVisible(False)
        self.cancel_btn.clicked.connect(self._cancel_transcription)
        left_lay.addWidget(self.cancel_btn)

        left_lay.addStretch(1)
        left_scroll.setWidget(left_inner)
        splitter.addWidget(left_scroll)

        # Right Output Panel
        right_card = QtWidgets.QFrame()
        right_card.setObjectName("Card")
        rc_lay = QtWidgets.QVBoxLayout(right_card)
        rc_lay.setContentsMargins(18, 14, 18, 16)
        rc_lay.setSpacing(12)

        toolbar = QtWidgets.QHBoxLayout()
        toolbar.setSpacing(6)
        self.preview_buttons: Dict[str, QtWidgets.QPushButton] = {}
        preview_modes = [("interactive", "Interativo"), *[(f, f.upper()) for f in SUPPORTED_FORMATS]]
        for key, title in preview_modes:
            pb = QtWidgets.QPushButton(title)
            pb.setObjectName("ChipBtn")
            pb.setCursor(QtCore.Qt.PointingHandCursor)
            pb.setProperty("active", "true" if key == "interactive" else "false")
            pb.clicked.connect(lambda _=False, k=key: self._set_preview_mode(k))
            toolbar.addWidget(pb)
            self.preview_buttons[key] = pb

        toolbar.addStretch(1)
        self.copy_btn = QtWidgets.QPushButton("Copiar")
        self.copy_btn.setObjectName("GhostBtn")
        self.copy_btn.setEnabled(False)
        self.copy_btn.clicked.connect(self._copy_output)
        toolbar.addWidget(self.copy_btn)

        self.save_current_btn = QtWidgets.QPushButton("Salvar...")
        self.save_current_btn.setObjectName("GhostBtn")
        self.save_current_btn.setEnabled(False)
        self.save_current_btn.clicked.connect(self._save_current_output)
        toolbar.addWidget(self.save_current_btn)

        self.export_bundle_btn = QtWidgets.QPushButton("Exportar ZIP")
        self.export_bundle_btn.setEnabled(False)
        self.export_bundle_btn.clicked.connect(self._export_selected_outputs)
        toolbar.addWidget(self.export_bundle_btn)
        rc_lay.addLayout(toolbar)

        # Status / metrics bar
        status_bar = QtWidgets.QHBoxLayout()
        self.stage_label = QtWidgets.QLabel("Pronto para transcrever")
        self.stage_label.setObjectName("MutedLabel")
        self.metrics_label = QtWidgets.QLabel("")
        self.metrics_label.setObjectName("MutedLabel")
        status_bar.addWidget(self.stage_label)
        status_bar.addStretch(1)
        status_bar.addWidget(self.metrics_label)
        rc_lay.addLayout(status_bar)

        # Stacked Output Viewer
        self.output_stack = QtWidgets.QStackedWidget()
        self.output_stack.setObjectName("OutputStack")

        # 0: Empty State
        empty = QtWidgets.QWidget()
        empty.setObjectName("OutputEmpty")
        e_lay = QtWidgets.QVBoxLayout(empty)
        e_lay.setAlignment(QtCore.Qt.AlignCenter)
        e_title = QtWidgets.QLabel("Pronto para transcrever")
        e_title.setObjectName("CardTitle")
        e_title.setAlignment(QtCore.Qt.AlignCenter)
        e_sub = QtWidgets.QLabel("Arraste um arquivo de áudio/vídeo para qualquer lugar desta janela ou escolha à esquerda.")
        e_sub.setObjectName("MutedLabel")
        e_sub.setAlignment(QtCore.Qt.AlignCenter)
        e_sub.setWordWrap(True)
        e_lay.addWidget(e_title)
        e_lay.addWidget(e_sub)
        self.output_stack.addWidget(empty)

        # 1: Interactive Segments
        seg_scroll = QtWidgets.QScrollArea()
        seg_scroll.setWidgetResizable(True)
        seg_scroll.viewport().setAutoFillBackground(False)
        self.segments_container = QtWidgets.QWidget()
        self.segments_container.setObjectName("SegmentsBody")
        self.segments_layout = QtWidgets.QVBoxLayout(self.segments_container)
        self.segments_layout.setContentsMargins(0, 0, 6, 0)
        self.segments_layout.setSpacing(6)
        self.segments_layout.addStretch(1)
        seg_scroll.setWidget(self.segments_container)
        self.output_stack.addWidget(seg_scroll)

        # 2: Raw Formatted Preview
        self.raw_preview = QtWidgets.QPlainTextEdit()
        self.raw_preview.setReadOnly(True)
        self.raw_preview.setAcceptDrops(False)
        mono = QtGui.QFont("JetBrains Mono")
        mono.setStyleHint(QtGui.QFont.Monospace)
        mono.setPointSize(10)
        self.raw_preview.setFont(mono)
        self.output_stack.addWidget(self.raw_preview)

        rc_lay.addWidget(self.output_stack, 1)
        splitter.addWidget(right_card)
        splitter.setSizes([480, 860])
        outer.addWidget(splitter, 1)
        return container

    # ------------------------------------------------------------------
    # TAB 2: MODELS
    # ------------------------------------------------------------------
    def _build_models_tab(self) -> QtWidgets.QWidget:
        scroll = QtWidgets.QScrollArea()
        scroll.setObjectName("TabPage")
        scroll.setWidgetResizable(True)
        scroll.viewport().setAutoFillBackground(False)

        inner = QtWidgets.QWidget()
        inner.setObjectName("ScrollBody")
        lay = QtWidgets.QVBoxLayout(inner)
        lay.setContentsMargins(24, 20, 24, 28)
        lay.setSpacing(16)

        # Card 1: Engine Init Flags
        init_card = QtWidgets.QFrame()
        init_card.setObjectName("Card")
        ic_lay = QtWidgets.QVBoxLayout(init_card)
        ic_lay.setContentsMargins(18, 16, 18, 16)
        ic_lay.setSpacing(12)

        ic_head = QtWidgets.QHBoxLayout()
        head_txt = QtWidgets.QVBoxLayout()
        t = QtWidgets.QLabel("Motor & Inicialização do Modelo (WhisperModel.__init__)")
        t.setObjectName("CardTitle")
        sub = QtWidgets.QLabel("Parâmetros de hardware, precisão e cache local")
        sub.setObjectName("MutedLabel")
        head_txt.addWidget(t)
        head_txt.addWidget(sub)
        ic_head.addLayout(head_txt)
        ic_head.addStretch(1)

        self.preload_btn = QtWidgets.QPushButton("Carregar na Memória")
        self.preload_btn.clicked.connect(self._preload_model)
        self.unload_btn = QtWidgets.QPushButton("Descarregar (Liberar VRAM)")
        self.unload_btn.setObjectName("GhostBtn")
        self.unload_btn.clicked.connect(self._unload_model)
        ic_head.addWidget(self.preload_btn)
        ic_head.addWidget(self.unload_btn)
        ic_lay.addLayout(ic_head)

        grid = QtWidgets.QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(10)

        self.cfg_model_combo = QtWidgets.QComboBox()
        self.cfg_model_combo.setEditable(True)
        self.cfg_model_combo.currentTextChanged.connect(self._on_cfg_changed)

        self.cfg_device_combo = QtWidgets.QComboBox()
        self.cfg_device_combo.addItems(["auto", "cuda", "cpu"])
        self.cfg_device_combo.currentTextChanged.connect(self._on_device_changed)

        self.cfg_compute_combo = QtWidgets.QComboBox()
        self.cfg_compute_combo.currentTextChanged.connect(self._on_cfg_changed)

        self.cfg_device_index_edit = QtWidgets.QLineEdit()
        self.cfg_device_index_edit.setPlaceholderText("0 ou 0,1")
        self.cfg_device_index_edit.editingFinished.connect(self._on_cfg_changed)

        self.cfg_cpu_threads_spin = QtWidgets.QSpinBox()
        self.cfg_cpu_threads_spin.setRange(0, 256)
        self.cfg_cpu_threads_spin.valueChanged.connect(self._on_cfg_changed)

        self.cfg_num_workers_spin = QtWidgets.QSpinBox()
        self.cfg_num_workers_spin.setRange(1, 64)
        self.cfg_num_workers_spin.valueChanged.connect(self._on_cfg_changed)

        dl_row = QtWidgets.QHBoxLayout()
        self.cfg_download_root_edit = QtWidgets.QLineEdit()
        self.cfg_download_root_edit.setPlaceholderText("Padrão Hugging Face")
        self.cfg_download_root_edit.editingFinished.connect(self._on_download_root_changed)
        dl_browse = QtWidgets.QPushButton("...")
        dl_browse.setObjectName("GhostBtn")
        dl_browse.setFixedWidth(36)
        dl_browse.clicked.connect(self._browse_download_root)
        dl_row.addWidget(self.cfg_download_root_edit, 1)
        dl_row.addWidget(dl_browse)

        self.cfg_revision_edit = QtWidgets.QLineEdit()
        self.cfg_revision_edit.setPlaceholderText("Opcional (branch/tag/commit)")
        self.cfg_revision_edit.editingFinished.connect(self._on_cfg_changed)

        self.cfg_token_edit = QtWidgets.QLineEdit()
        self.cfg_token_edit.setEchoMode(QtWidgets.QLineEdit.Password)
        self.cfg_token_edit.setPlaceholderText("Opcional (token HF ou true)")
        self.cfg_token_edit.editingFinished.connect(self._on_cfg_changed)

        grid.addWidget(self._labeled("Modelo ativo (model_size_or_path)", self.cfg_model_combo), 0, 0)
        grid.addWidget(self._labeled("Dispositivo (device)", self.cfg_device_combo), 0, 1)
        grid.addWidget(self._labeled("Precisão (compute_type)", self.cfg_compute_combo), 0, 2)
        grid.addWidget(self._labeled("Índice GPU (device_index)", self.cfg_device_index_edit), 1, 0)
        grid.addWidget(self._labeled("Threads CPU (cpu_threads)", self.cfg_cpu_threads_spin), 1, 1)
        grid.addWidget(self._labeled("Workers (num_workers)", self.cfg_num_workers_spin), 1, 2)
        grid.addWidget(self._labeled("Pasta de Cache (download_root)", self._wrap_layout(dl_row)), 2, 0)
        grid.addWidget(self._labeled("Revisão Git (revision)", self.cfg_revision_edit), 2, 1)
        grid.addWidget(self._labeled("HF Token (use_auth_token)", self.cfg_token_edit), 2, 2)
        ic_lay.addLayout(grid)

        self.cfg_local_only_check = QtWidgets.QCheckBox(
            "Somente arquivos locais (local_files_only) — impede downloads automáticos da internet"
        )
        self.cfg_local_only_check.stateChanged.connect(self._on_cfg_changed)
        ic_lay.addWidget(self.cfg_local_only_check)
        lay.addWidget(init_card)

        # Card 2: Model Catalog & Disk Cache
        cat_card = QtWidgets.QFrame()
        cat_card.setObjectName("Card")
        cc_lay = QtWidgets.QVBoxLayout(cat_card)
        cc_lay.setContentsMargins(18, 16, 18, 16)
        cc_lay.setSpacing(12)

        cc_head = QtWidgets.QHBoxLayout()
        cat_txt = QtWidgets.QVBoxLayout()
        ct = QtWidgets.QLabel("Gerenciar Modelos em Disco")
        ct.setObjectName("CardTitle")
        self.cache_dir_label = QtWidgets.QLabel("Cache local: —")
        self.cache_dir_label.setObjectName("MutedLabel")
        cat_txt.addWidget(ct)
        cat_txt.addWidget(self.cache_dir_label)
        cc_head.addLayout(cat_txt)
        cc_head.addStretch(1)

        self.custom_repo_edit = QtWidgets.QLineEdit()
        self.custom_repo_edit.setFixedWidth(290)
        self.custom_repo_edit.setPlaceholderText("Repo HF (ex: Systran/faster-whisper-small)")
        dl_custom_btn = QtWidgets.QPushButton("Baixar Repo")
        dl_custom_btn.clicked.connect(self._download_custom_repo)
        cc_head.addWidget(self.custom_repo_edit)
        cc_head.addWidget(dl_custom_btn)
        cc_lay.addLayout(cc_head)

        filter_row = QtWidgets.QHBoxLayout()
        self.model_filter_btns: Dict[str, QtWidgets.QPushButton] = {}
        filters = [
            ("all", "Todos"),
            ("downloaded", "Baixados"),
            ("multilingual", "Multilíngue"),
            ("en", "Inglês (.en)"),
            ("distil", "Destilados"),
        ]
        for fk, fl in filters:
            fb = QtWidgets.QPushButton(fl)
            fb.setObjectName("ChipBtn")
            fb.setCursor(QtCore.Qt.PointingHandCursor)
            fb.setProperty("active", "true" if fk == "all" else "false")
            fb.clicked.connect(lambda _=False, k=fk: self._set_model_filter(k))
            filter_row.addWidget(fb)
            self.model_filter_btns[fk] = fb
        filter_row.addStretch(1)
        refresh_btn = QtWidgets.QPushButton("Atualizar")
        refresh_btn.setObjectName("GhostBtn")
        refresh_btn.clicked.connect(self.refresh_models)
        filter_row.addWidget(refresh_btn)
        cc_lay.addLayout(filter_row)

        self.models_table = QtWidgets.QTableWidget(0, 6)
        self.models_table.setHorizontalHeaderLabels(
            ["Modelo", "Categoria", "Parâmetros", "VRAM Est.", "Status / Disco", "Ações"]
        )
        self.models_table.verticalHeader().setVisible(False)
        self.models_table.setSelectionMode(QtWidgets.QAbstractItemView.NoSelection)
        self.models_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.models_table.setShowGrid(False)
        header = self.models_table.horizontalHeader()
        header.setSectionResizeMode(0, QtWidgets.QHeaderView.Stretch)
        header.setSectionResizeMode(1, QtWidgets.QHeaderView.ResizeToContents)
        header.setSectionResizeMode(2, QtWidgets.QHeaderView.ResizeToContents)
        header.setSectionResizeMode(3, QtWidgets.QHeaderView.ResizeToContents)
        header.setSectionResizeMode(4, QtWidgets.QHeaderView.ResizeToContents)
        header.setSectionResizeMode(5, QtWidgets.QHeaderView.Fixed)
        self.models_table.setColumnWidth(5, 190)
        self.models_table.setMinimumHeight(420)
        cc_lay.addWidget(self.models_table)

        lay.addWidget(cat_card)
        scroll.setWidget(inner)
        return scroll

    # ------------------------------------------------------------------
    # TAB 3: ALL FLAGS
    # ------------------------------------------------------------------
    def _build_flags_tab(self) -> QtWidgets.QWidget:
        outer = QtWidgets.QWidget()
        outer.setObjectName("TabPage")
        lay = QtWidgets.QVBoxLayout(outer)
        lay.setContentsMargins(24, 20, 24, 20)
        lay.setSpacing(14)

        card = QtWidgets.QFrame()
        card.setObjectName("Card")
        c_lay = QtWidgets.QVBoxLayout(card)
        c_lay.setContentsMargins(18, 16, 18, 16)
        c_lay.setSpacing(12)

        top = QtWidgets.QHBoxLayout()
        txt_col = QtWidgets.QVBoxLayout()
        title = QtWidgets.QLabel("Todas as Flags Suportadas")
        title.setObjectName("CardTitle")
        sub = QtWidgets.QLabel(
            "Parâmetros completos de WhisperModel.transcribe, BatchedInferencePipeline e VadOptions"
        )
        sub.setObjectName("MutedLabel")
        txt_col.addWidget(title)
        txt_col.addWidget(sub)
        top.addLayout(txt_col)
        top.addStretch(1)

        self.flag_search_edit = QtWidgets.QLineEdit()
        self.flag_search_edit.setFixedWidth(280)
        self.flag_search_edit.setPlaceholderText("Buscar flag (ex: beam, vad, prompt...)")
        self.flag_search_edit.textChanged.connect(self._render_flags_grid)
        top.addWidget(self.flag_search_edit)

        reset_btn = QtWidgets.QPushButton("Restaurar padrões")
        reset_btn.setObjectName("GhostBtn")
        reset_btn.clicked.connect(self._reset_flags)
        top.addWidget(reset_btn)
        c_lay.addLayout(top)

        cat_row = QtWidgets.QHBoxLayout()
        self.flag_cat_btns: Dict[str, QtWidgets.QPushButton] = {}
        for ck, cl in FLAG_CATEGORIES:
            cb = QtWidgets.QPushButton(cl)
            cb.setObjectName("ChipBtn")
            cb.setCursor(QtCore.Qt.PointingHandCursor)
            cb.setProperty("active", "true" if ck == self.active_flag_cat else "false")
            cb.clicked.connect(lambda _=False, k=ck: self._set_flag_category(k))
            cat_row.addWidget(cb)
            self.flag_cat_btns[ck] = cb
        cat_row.addStretch(1)
        c_lay.addLayout(cat_row)

        flags_scroll = QtWidgets.QScrollArea()
        flags_scroll.setWidgetResizable(True)
        flags_scroll.viewport().setAutoFillBackground(False)
        self.flags_grid_host = QtWidgets.QWidget()
        self.flags_grid_host.setObjectName("ScrollBody")
        self.flags_grid = QtWidgets.QGridLayout(self.flags_grid_host)
        self.flags_grid.setContentsMargins(0, 4, 6, 4)
        self.flags_grid.setSpacing(12)
        flags_scroll.setWidget(self.flags_grid_host)
        c_lay.addWidget(flags_scroll, 1)

        lay.addWidget(card, 1)
        self._build_flag_cards()
        return outer

    def _build_flag_cards(self) -> None:
        for f in FLAG_SCHEMA:
            key = f["key"]
            card = QtWidgets.QFrame()
            card.setObjectName("FlagCard")
            fl = QtWidgets.QVBoxLayout(card)
            fl.setContentsMargins(14, 12, 14, 12)
            fl.setSpacing(6)

            head = QtWidgets.QHBoxLayout()
            title_col = QtWidgets.QVBoxLayout()
            lbl = QtWidgets.QLabel(f["label"])
            lbl.setStyleSheet("font-weight: 600;")
            default_txt = "vazio / None" if f["default"] == "" else str(f["default"])
            def_lbl = QtWidgets.QLabel(f"Padrão: {default_txt}")
            def_lbl.setObjectName("MutedLabel")
            title_col.addWidget(lbl)
            title_col.addWidget(def_lbl)
            head.addLayout(title_col, 1)

            tag = QtWidgets.QLabel(key)
            tag.setObjectName("FlagTag")
            head.addWidget(tag, 0, QtCore.Qt.AlignTop)
            fl.addLayout(head)

            desc = QtWidgets.QLabel(f["desc"])
            desc.setObjectName("MutedLabel")
            desc.setWordWrap(True)
            fl.addWidget(desc)

            widget = self._create_flag_input(f)
            fl.addWidget(widget)

            self._flag_widgets[key] = widget
            self._flag_cards[key] = card

        self._render_flags_grid()

    def _create_flag_input(self, f: Dict[str, Any]) -> QtWidgets.QWidget:
        key = f["key"]
        ftype = f["type"]

        if ftype == "bool":
            cb = QtWidgets.QCheckBox("Ativado")
            cb.stateChanged.connect(lambda _s, k=key, w=cb: self._on_flag_widget_changed(k, w.isChecked()))
            return cb

        if ftype == "select":
            combo = QtWidgets.QComboBox()
            combo.addItems(f["options"])
            combo.currentTextChanged.connect(lambda val, k=key: self._on_flag_widget_changed(k, val))
            return combo

        if ftype == "language":
            combo = QtWidgets.QComboBox()
            self._populate_language_combo(combo)
            combo.currentIndexChanged.connect(
                lambda _i, k=key, w=combo: self._on_flag_widget_changed(k, w.currentData())
            )
            return combo

        if ftype == "int":
            spin = QtWidgets.QSpinBox()
            spin.setRange(f.get("min", -10000), f.get("max", 100000))
            spin.setSingleStep(f.get("step", 1))
            spin.valueChanged.connect(lambda val, k=key: self._on_flag_widget_changed(k, int(val)))
            return spin

        if ftype == "float":
            dspin = QtWidgets.QDoubleSpinBox()
            dspin.setDecimals(2)
            dspin.setRange(f.get("min", -100.0), f.get("max", 10000.0))
            dspin.setSingleStep(f.get("step", 0.1))
            dspin.valueChanged.connect(lambda val, k=key: self._on_flag_widget_changed(k, round(float(val), 4)))
            return dspin

        if ftype == "textarea":
            te = QtWidgets.QPlainTextEdit()
            te.setMaximumHeight(64)
            te.setPlaceholderText("Opcional")
            te.textChanged.connect(lambda k=key, w=te: self._on_flag_widget_changed(k, w.toPlainText()))
            return te

        le = QtWidgets.QLineEdit()
        if f["default"] == "":
            le.setPlaceholderText("Vazio (desativado)")
        le.textChanged.connect(lambda val, k=key: self._on_flag_widget_changed(k, val))
        return le

    def _render_flags_grid(self) -> None:
        while self.flags_grid.count():
            item = self.flags_grid.takeAt(0)
            if item.widget():
                item.widget().setParent(None)

        q = self.flag_search_edit.text().strip().lower() if hasattr(self, "flag_search_edit") else ""
        visible = [
            f
            for f in FLAG_SCHEMA
            if (
                (q in f["key"].lower() or q in f["label"].lower() or q in f["desc"].lower())
                if q
                else f["cat"] == self.active_flag_cat
            )
        ]

        for idx, f in enumerate(visible):
            card = self._flag_cards[f["key"]]
            modified = str(self.flags.get(f["key"])) != str(f["default"])
            card.setProperty("modified", "true" if modified else "false")
            card.style().unpolish(card)
            card.style().polish(card)
            self.flags_grid.addWidget(card, idx // 2, idx % 2)
            card.show()

        self.flags_grid.setRowStretch((len(visible) + 1) // 2, 1)

    # ------------------------------------------------------------------
    # Helpers & State Synchronization
    # ------------------------------------------------------------------
    def _labeled(self, title: str, widget: QtWidgets.QWidget) -> QtWidgets.QWidget:
        box = QtWidgets.QWidget()
        box.setMinimumWidth(0)
        v = QtWidgets.QVBoxLayout(box)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(4)
        lbl = QtWidgets.QLabel(title)
        lbl.setObjectName("MutedLabel")
        lbl.setWordWrap(True)
        v.addWidget(lbl)
        v.addWidget(widget)
        return box

    def _wrap_layout(self, layout: QtWidgets.QLayout) -> QtWidgets.QWidget:
        w = QtWidgets.QWidget()
        layout.setContentsMargins(0, 0, 0, 0)
        w.setLayout(layout)
        return w

    def _populate_language_combo(self, combo: QtWidgets.QComboBox) -> None:
        combo.addItem("Detectar automaticamente", "auto")
        langs = sorted(
            self.system_info["languages"],
            key=lambda c: (0 if c in LANGUAGE_NAMES else 1, c),
        )
        for code in langs:
            combo.addItem(LANGUAGE_NAMES.get(code, code), code)

    def _sync_ui_from_state(self) -> None:
        # Output controls
        for fmt, cb in self.output_checks.items():
            cb.blockSignals(True)
            cb.setChecked(fmt in self.output_formats)
            cb.blockSignals(False)
        self.txt_ts_check.blockSignals(True)
        self.txt_ts_check.setChecked(self.txt_timestamps)
        self.txt_ts_check.blockSignals(False)
        self.output_dir_edit.setText(self.output_dir)

        # Model init controls
        self.cfg_device_combo.blockSignals(True)
        self.cfg_device_combo.setCurrentText(self.model_config["device"])
        self.cfg_device_combo.blockSignals(False)
        self._refresh_compute_combo()

        self.cfg_device_index_edit.setText(str(self.model_config["device_index"]))
        self.cfg_cpu_threads_spin.blockSignals(True)
        self.cfg_cpu_threads_spin.setValue(int(self.model_config["cpu_threads"]))
        self.cfg_cpu_threads_spin.blockSignals(False)
        self.cfg_num_workers_spin.blockSignals(True)
        self.cfg_num_workers_spin.setValue(int(self.model_config["num_workers"]))
        self.cfg_num_workers_spin.blockSignals(False)
        self.cfg_download_root_edit.setText(self.model_config.get("download_root") or "")
        self.cfg_revision_edit.setText(self.model_config.get("revision") or "")
        self.cfg_token_edit.setText(str(self.model_config.get("use_auth_token") or ""))
        self.cfg_local_only_check.blockSignals(True)
        self.cfg_local_only_check.setChecked(bool(self.model_config.get("local_files_only", False)))
        self.cfg_local_only_check.blockSignals(False)

        self._sync_flag_widgets_from_state()
        self._sync_quick_from_flags()
        self._update_modified_flags_badge()

    def _sync_flag_widgets_from_state(self) -> None:
        for f in FLAG_SCHEMA:
            key = f["key"]
            w = self._flag_widgets.get(key)
            val = self.flags.get(key, f["default"])
            if w is None:
                continue
            w.blockSignals(True)
            if isinstance(w, QtWidgets.QCheckBox):
                w.setChecked(bool(val))
            elif isinstance(w, QtWidgets.QComboBox):
                if f["type"] == "language":
                    idx = w.findData(val)
                    if idx >= 0:
                        w.setCurrentIndex(idx)
                else:
                    w.setCurrentText(str(val))
            elif isinstance(w, QtWidgets.QSpinBox):
                w.setValue(int(val))
            elif isinstance(w, QtWidgets.QDoubleSpinBox):
                w.setValue(float(val))
            elif isinstance(w, QtWidgets.QPlainTextEdit):
                w.setPlainText(str(val or ""))
            elif isinstance(w, QtWidgets.QLineEdit):
                w.setText(str(val if val is not None else ""))
            w.blockSignals(False)
        self._render_flags_grid()

    def _sync_quick_from_flags(self) -> None:
        self.quick_lang_combo.blockSignals(True)
        idx = self.quick_lang_combo.findData(self.flags.get("language", "auto"))
        if idx >= 0:
            self.quick_lang_combo.setCurrentIndex(idx)
        self.quick_lang_combo.blockSignals(False)

        self.quick_task_combo.blockSignals(True)
        idx = self.quick_task_combo.findData(self.flags.get("task", "transcribe"))
        if idx >= 0:
            self.quick_task_combo.setCurrentIndex(idx)
        self.quick_task_combo.blockSignals(False)

        self.quick_mode_combo.blockSignals(True)
        idx = self.quick_mode_combo.findData(bool(self.flags.get("batched_mode", False)))
        if idx >= 0:
            self.quick_mode_combo.setCurrentIndex(idx)
        self.quick_mode_combo.blockSignals(False)

    def _update_modified_flags_badge(self) -> None:
        count = sum(1 for f in FLAG_SCHEMA if str(self.flags.get(f["key"])) != str(f["default"]))
        flags_tab_btn = self.nav_buttons[2]
        flags_tab_btn.setText(f"Flags ({count})" if count else "Flags")
        self.flags_shortcut_btn.setText(f"Todas as flags ({count}) →" if count else "Todas as flags →")

    def _refresh_compute_combo(self) -> None:
        dev = self.model_config.get("device", "auto")
        opts = self.system_info["supported_compute_types"].get(dev, ["default", "float16", "int8", "float32"])
        self.cfg_compute_combo.blockSignals(True)
        self.cfg_compute_combo.clear()
        self.cfg_compute_combo.addItems(opts)
        cur = self.model_config.get("compute_type", "default")
        self.cfg_compute_combo.setCurrentText(cur if cur in opts else "default")
        self.model_config["compute_type"] = self.cfg_compute_combo.currentText()
        self.cfg_compute_combo.blockSignals(False)

    # ------------------------------------------------------------------
    # Event Handlers — Studio & Flags
    # ------------------------------------------------------------------
    def _browse_media_file(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Selecionar áudio ou vídeo",
            str(Path.home()),
            "Mídia (*.mp3 *.wav *.m4a *.ogg *.flac *.opus *.mp4 *.mkv *.webm *.mov *.avi);;Todos (*.*)",
        )
        if path:
            self._set_audio_file(path)

    def _set_audio_file(self, path: str) -> None:
        self._stop_playback()
        self.audio_path = path
        size_str = _format_bytes(os.path.getsize(path))
        self.dz_title.setText(os.path.basename(path))
        self.dz_sub.setText(f"{size_str} · {os.path.dirname(path)}")
        ffplay_ok = self.system_info.get("ffplay_available", False)
        self.play_btn.setEnabled(ffplay_ok)
        self.stop_play_btn.setEnabled(ffplay_ok)

    def _play_from(self, seconds: float) -> None:
        if not self.audio_path or not shutil.which("ffplay"):
            return
        self._stop_playback()
        try:
            self._ffplay_proc = subprocess.Popen(
                ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", "-ss", str(max(0.0, seconds)), self.audio_path],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except Exception:
            self._ffplay_proc = None

    def _stop_playback(self) -> None:
        if self._ffplay_proc and self._ffplay_proc.poll() is None:
            self._ffplay_proc.terminate()
            try:
                self._ffplay_proc.wait(timeout=1)
            except Exception:
                self._ffplay_proc.kill()
        self._ffplay_proc = None

    def _on_quick_model_changed(self) -> None:
        data = self.quick_model_combo.currentData()
        if data:
            self.model_config["model_size_or_path"] = data
            self.cfg_model_combo.blockSignals(True)
            self.cfg_model_combo.setCurrentText(data)
            self.cfg_model_combo.blockSignals(False)
            self._render_models_table()
            self._save_prefs()

    def _on_quick_lang_changed(self) -> None:
        self.flags["language"] = self.quick_lang_combo.currentData()
        self._sync_flag_widgets_from_state()
        self._update_modified_flags_badge()
        self._save_prefs()

    def _on_quick_task_changed(self) -> None:
        self.flags["task"] = self.quick_task_combo.currentData()
        self._sync_flag_widgets_from_state()
        self._update_modified_flags_badge()
        self._save_prefs()

    def _on_quick_mode_changed(self) -> None:
        batched = bool(self.quick_mode_combo.currentData())
        self.flags["batched_mode"] = batched
        if batched:
            self.flags["vad_filter"] = True
        self._sync_flag_widgets_from_state()
        self._update_modified_flags_badge()
        self._save_prefs()

    def _on_flag_widget_changed(self, key: str, value: Any) -> None:
        self.flags[key] = value
        self._sync_quick_from_flags()
        self._update_modified_flags_badge()
        card = self._flag_cards.get(key)
        schema = next((f for f in FLAG_SCHEMA if f["key"] == key), None)
        if card and schema:
            mod = str(value) != str(schema["default"])
            card.setProperty("modified", "true" if mod else "false")
            card.style().unpolish(card)
            card.style().polish(card)
        self._save_prefs()

    def _set_flag_category(self, cat: str) -> None:
        self.active_flag_cat = cat
        self.flag_search_edit.blockSignals(True)
        self.flag_search_edit.clear()
        self.flag_search_edit.blockSignals(False)
        for k, b in self.flag_cat_btns.items():
            b.setProperty("active", "true" if k == cat else "false")
            b.style().unpolish(b)
            b.style().polish(b)
        self._render_flags_grid()

    def _reset_flags(self) -> None:
        self.flags = dict(DEFAULT_FLAGS)
        self._sync_flag_widgets_from_state()
        self._sync_quick_from_flags()
        self._update_modified_flags_badge()
        self._save_prefs()

    def _apply_preset(self, name: str) -> None:
        self.flags = dict(DEFAULT_FLAGS)
        if name == "fast":
            self.flags.update({"batched_mode": True, "batch_size": 16, "vad_filter": True, "beam_size": 1})
            self.model_config["model_size_or_path"] = "large-v3-turbo"
        elif name == "accurate":
            self.flags.update({"batched_mode": False, "beam_size": 8, "best_of": 8, "patience": 1.5, "vad_filter": True})
            self.model_config["model_size_or_path"] = "large-v3"
        elif name == "words":
            self.flags.update({"word_timestamps": True, "without_timestamps": False, "vad_filter": True})
        elif name == "noisy":
            self.flags.update(
                {
                    "vad_filter": True,
                    "vad.threshold": 0.6,
                    "vad.min_speech_duration_ms": 250,
                    "vad.min_silence_duration_ms": 800,
                    "condition_on_previous_text": False,
                    "hallucination_silence_threshold": "1.5",
                    "no_speech_threshold": "0.5",
                }
            )
        self._sync_ui_from_state()
        self.refresh_models()
        self._save_prefs()
        self.stage_label.setText(f"Preset '{name}' aplicado")

    def _on_output_formats_changed(self) -> None:
        chosen = [fmt for fmt, cb in self.output_checks.items() if cb.isChecked()]
        if not chosen:
            self.output_checks["txt"].blockSignals(True)
            self.output_checks["txt"].setChecked(True)
            self.output_checks["txt"].blockSignals(False)
            chosen = ["txt"]
        self.output_formats = chosen
        self._save_prefs()

    def _on_txt_ts_changed(self) -> None:
        self.txt_timestamps = self.txt_ts_check.isChecked()
        if self.preview_mode == "txt" and self.segments:
            self.raw_preview.setPlainText(
                render_output({"info": self.job_info or {}, "segments": self.segments}, "txt", self.txt_timestamps)
            )
        self._save_prefs()

    def _on_output_dir_changed(self) -> None:
        self.output_dir = self.output_dir_edit.text().strip()
        self._save_prefs()

    def _browse_output_dir(self) -> None:
        folder = QtWidgets.QFileDialog.getExistingDirectory(self, "Selecionar pasta de saída", str(Path.home()))
        if folder:
            self.output_dir = folder
            self.output_dir_edit.setText(folder)
            self._save_prefs()

    # ------------------------------------------------------------------
    # Model Config & Catalog Handlers
    # ------------------------------------------------------------------
    def _on_device_changed(self) -> None:
        self.model_config["device"] = self.cfg_device_combo.currentText()
        self._refresh_compute_combo()
        self._save_prefs()

    def _on_download_root_changed(self) -> None:
        self.model_config["download_root"] = self.cfg_download_root_edit.text().strip()
        self._save_prefs()
        self.refresh_models()

    def _browse_download_root(self) -> None:
        folder = QtWidgets.QFileDialog.getExistingDirectory(self, "Pasta de cache de modelos", str(Path.home()))
        if folder:
            self.cfg_download_root_edit.setText(folder)
            self._on_download_root_changed()

    def _on_cfg_changed(self) -> None:
        self.model_config.update(
            {
                "model_size_or_path": self.cfg_model_combo.currentText().strip() or "large-v3-turbo",
                "device": self.cfg_device_combo.currentText(),
                "compute_type": self.cfg_compute_combo.currentText(),
                "device_index": self.cfg_device_index_edit.text().strip() or "0",
                "cpu_threads": self.cfg_cpu_threads_spin.value(),
                "num_workers": self.cfg_num_workers_spin.value(),
                "download_root": self.cfg_download_root_edit.text().strip(),
                "revision": self.cfg_revision_edit.text().strip(),
                "use_auth_token": self.cfg_token_edit.text().strip(),
                "local_files_only": self.cfg_local_only_check.isChecked(),
            }
        )
        self._sync_quick_model_selection()
        self._render_models_table()
        self._save_prefs()

    def _sync_quick_model_selection(self) -> None:
        target = self.model_config["model_size_or_path"]
        self.quick_model_combo.blockSignals(True)
        idx = self.quick_model_combo.findData(target)
        if idx >= 0:
            self.quick_model_combo.setCurrentIndex(idx)
        self.quick_model_combo.blockSignals(False)

    def refresh_models(self) -> None:
        dl_root = self.model_config.get("download_root") or None
        self._models_data = self.model_manager.list_models(dl_root)
        self.cache_dir_label.setText(f"Cache local: {self._models_data['cache_dir']}")

        loaded = self._models_data.get("loaded")
        if loaded and loaded.get("config"):
            c = loaded["config"]
            self.loaded_pill_btn.setText(f"● {c['model_size_or_path']} ({c['device']}/{c['compute_type']})")
        else:
            self.loaded_pill_btn.setText("Nenhum modelo carregado")

        all_models = [*self._models_data["official"], *self._models_data["custom"]]
        self.quick_model_combo.blockSignals(True)
        self.quick_model_combo.clear()
        for m in all_models:
            mark = "✓" if m["downloaded"] else "↓"
            size = f" ({m['size_on_disk_str']})" if m["downloaded"] else ""
            self.quick_model_combo.addItem(f"{mark} {m['name']}{size}", m["name"])
        cur = self.model_config["model_size_or_path"]
        if self.quick_model_combo.findData(cur) < 0:
            self.quick_model_combo.insertItem(0, f"{cur} (custom)", cur)
        self.quick_model_combo.setCurrentIndex(self.quick_model_combo.findData(cur))
        self.quick_model_combo.blockSignals(False)

        self.cfg_model_combo.blockSignals(True)
        self.cfg_model_combo.clear()
        for m in all_models:
            self.cfg_model_combo.addItem(m["name"])
        self.cfg_model_combo.setCurrentText(cur)
        self.cfg_model_combo.blockSignals(False)

        self._render_models_table()

        downloads = self._models_data.get("downloads") or {}
        if any(d.get("status") == "downloading" for d in downloads.values()):
            if not self._download_poll_timer.isActive():
                self._download_poll_timer.start()
        elif self._download_poll_timer.isActive():
            self._download_poll_timer.stop()

    def _poll_downloads(self) -> None:
        self.refresh_models()

    def _set_model_filter(self, filt: str) -> None:
        self.model_filter = filt
        for k, b in self.model_filter_btns.items():
            b.setProperty("active", "true" if k == filt else "false")
            b.style().unpolish(b)
            b.style().polish(b)
        self._render_models_table()

    def _render_models_table(self) -> None:
        if not hasattr(self, "_models_data"):
            return
        all_models = [*self._models_data["official"], *self._models_data["custom"]]
        filtered = []
        for m in all_models:
            if self.model_filter == "downloaded" and not m["downloaded"]:
                continue
            if self.model_filter == "multilingual" and not m["multilingual"]:
                continue
            if self.model_filter == "en" and m["multilingual"]:
                continue
            if self.model_filter == "distil" and "distil" not in m["name"]:
                continue
            filtered.append(m)

        self.models_table.setRowCount(len(filtered))
        active_name = self.model_config.get("model_size_or_path")

        for row, m in enumerate(filtered):
            self.models_table.setRowHeight(row, 48)
            sel_mark = " ★" if active_name in (m["name"], m["repo_id"]) else ""
            name_item = QtWidgets.QTableWidgetItem(f"{m['name']}{sel_mark}\n{m['repo_id']}")
            self.models_table.setItem(row, 0, name_item)
            self.models_table.setItem(row, 1, QtWidgets.QTableWidgetItem(str(m["tier"])))
            self.models_table.setItem(row, 2, QtWidgets.QTableWidgetItem(str(m["params"])))
            self.models_table.setItem(row, 3, QtWidgets.QTableWidgetItem(str(m["vram_hint"])))

            dl = m.get("download_status")
            if dl and dl.get("status") == "downloading":
                st = "Baixando..."
            elif dl and dl.get("status") == "error":
                st = f"Erro: {dl.get('error', '')[:28]}"
            elif m["loaded"]:
                st = f"Em memória · {m['size_on_disk_str']}"
            elif m["downloaded"]:
                st = f"Em disco · {m['size_on_disk_str']}"
            else:
                st = "Não baixado"
            self.models_table.setItem(row, 4, QtWidgets.QTableWidgetItem(st))

            act_w = QtWidgets.QWidget()
            act_lay = QtWidgets.QHBoxLayout(act_w)
            act_lay.setContentsMargins(4, 4, 4, 4)
            act_lay.setSpacing(6)

            use_btn = QtWidgets.QPushButton("Usar")
            use_btn.setObjectName("GhostBtn")
            use_btn.clicked.connect(lambda _=False, name=m["name"]: self._use_model(name))
            act_lay.addWidget(use_btn)

            if m["downloaded"]:
                del_btn = QtWidgets.QPushButton("Excluir")
                del_btn.setObjectName("DangerOutlineBtn")
                del_btn.clicked.connect(lambda _=False, name=m["name"]: self._delete_model(name))
                act_lay.addWidget(del_btn)
            else:
                dl_btn = QtWidgets.QPushButton("Baixar")
                dl_btn.clicked.connect(lambda _=False, name=m["name"]: self._download_model(name))
                act_lay.addWidget(dl_btn)

            self.models_table.setCellWidget(row, 5, act_w)

    def _use_model(self, name: str) -> None:
        self.model_config["model_size_or_path"] = name
        self.cfg_model_combo.setCurrentText(name)
        self._sync_quick_model_selection()
        self._render_models_table()
        self._save_prefs()

    def _download_model(self, name: str) -> None:
        try:
            self.model_manager.start_download(
                size_or_id=name,
                download_root=self.model_config.get("download_root") or None,
                revision=self.model_config.get("revision") or None,
                use_auth_token=self.model_config.get("use_auth_token") or None,
            )
            self.refresh_models()
        except Exception as exc:  # noqa: BLE001
            QtWidgets.QMessageBox.warning(self, "Erro no download", str(exc))

    def _download_custom_repo(self) -> None:
        repo = self.custom_repo_edit.text().strip()
        if not repo:
            return
        self.custom_repo_edit.clear()
        self._download_model(repo)

    def _delete_model(self, name: str) -> None:
        reply = QtWidgets.QMessageBox.question(
            self,
            "Excluir modelo",
            f"Remover o modelo '{name}' do cache local em disco?",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
        )
        if reply != QtWidgets.QMessageBox.Yes:
            return
        try:
            self.model_manager.delete_model(name, download_root=self.model_config.get("download_root") or None)
            self.refresh_models()
        except Exception as exc:  # noqa: BLE001
            QtWidgets.QMessageBox.warning(self, "Erro ao excluir", str(exc))

    def _preload_model(self) -> None:
        if self._load_worker and self._load_worker.isRunning():
            return
        self.preload_btn.setEnabled(False)
        self.preload_btn.setText("Carregando...")
        self._load_worker = ModelLoadWorker(self.model_manager, self.model_config)
        self._load_worker.loaded_ok.connect(self._on_preload_done)
        self._load_worker.failed.connect(self._on_preload_failed)
        self._load_worker.start()

    def _on_preload_done(self, _status: dict) -> None:
        self.preload_btn.setEnabled(True)
        self.preload_btn.setText("Carregar na Memória")
        self.refresh_models()

    def _on_preload_failed(self, err: str) -> None:
        self.preload_btn.setEnabled(True)
        self.preload_btn.setText("Carregar na Memória")
        QtWidgets.QMessageBox.critical(self, "Falha ao carregar modelo", err)

    def _unload_model(self) -> None:
        self.model_manager.unload_model()
        self.refresh_models()

    # ------------------------------------------------------------------
    # Transcription Execution & Output Views
    # ------------------------------------------------------------------
    def _start_transcription(self) -> None:
        if not self.audio_path or not os.path.isfile(self.audio_path):
            QtWidgets.QMessageBox.information(
                self, "Mídia necessária", "Selecione ou arraste um arquivo de áudio ou vídeo primeiro."
            )
            return
        if self._transcribe_worker and self._transcribe_worker.isRunning():
            return

        self.segments = []
        self.job_info = None
        self._clear_interactive_segments()
        self.raw_preview.clear()
        self.metrics_label.clear()
        self.copy_btn.setEnabled(False)
        self.save_current_btn.setEnabled(False)
        self.export_bundle_btn.setEnabled(False)
        self.transcribe_btn.setVisible(False)
        self.cancel_btn.setVisible(True)
        self._update_output_view()

        self._transcribe_worker = TranscribeWorker(
            manager=self.model_manager,
            audio_path=self.audio_path,
            model_config=self.model_config,
            flags=self.flags,
            output_formats=self.output_formats,
            txt_timestamps=self.txt_timestamps,
            output_dir=self.output_dir or None,
        )
        self._transcribe_worker.stage_changed.connect(self.stage_label.setText)
        self._transcribe_worker.info_ready.connect(self._on_job_info)
        self._transcribe_worker.segment_ready.connect(self._on_segment_ready)
        self._transcribe_worker.finished_ok.connect(self._on_job_finished)
        self._transcribe_worker.cancelled.connect(self._on_job_cancelled)
        self._transcribe_worker.failed.connect(self._on_job_failed)
        self._transcribe_worker.start()

    def _cancel_transcription(self) -> None:
        if self._transcribe_worker and self._transcribe_worker.isRunning():
            self.stage_label.setText("Cancelando...")
            self._transcribe_worker.request_cancel()

    def _on_job_info(self, info: dict) -> None:
        self.job_info = info
        self.refresh_models()
        self._update_metrics()

    def _on_segment_ready(self, seg: dict) -> None:
        self.segments.append(seg)
        self._append_segment_row(seg)
        self._update_metrics()
        self._update_output_view()

    def _on_job_finished(self, summary: dict) -> None:
        self.transcribe_btn.setVisible(True)
        self.cancel_btn.setVisible(False)
        elapsed = summary.get("elapsed", 0.0)
        saved = summary.get("saved_files") or []
        msg = f"Concluído em {elapsed}s"
        if saved:
            msg += f" · {len(saved)} arquivo(s) salvo(s)"
        self.stage_label.setText(msg)
        self._update_metrics(elapsed=elapsed)
        self._update_output_view()
        self.refresh_models()

    def _on_job_cancelled(self) -> None:
        self.transcribe_btn.setVisible(True)
        self.cancel_btn.setVisible(False)
        self.stage_label.setText("Transcrição cancelada")

    def _on_job_failed(self, err: str) -> None:
        self.transcribe_btn.setVisible(True)
        self.cancel_btn.setVisible(False)
        self.stage_label.setText("Erro na transcrição")
        QtWidgets.QMessageBox.critical(self, "Erro na transcrição", err)

    def _update_metrics(self, elapsed: Optional[float] = None) -> None:
        parts = []
        if self.job_info:
            prob = round(self.job_info["language_probability"] * 100)
            parts.append(f"Idioma: {self.job_info['language']} ({prob}%)")
            parts.append(f"Duração: {format_timestamp(self.job_info['duration'])}")
            if self.job_info["duration_after_vad"] < self.job_info["duration"] - 0.1:
                parts.append(f"Após VAD: {format_timestamp(self.job_info['duration_after_vad'])}")
        if self.segments:
            parts.append(f"{len(self.segments)} segmentos")
        if elapsed and self.job_info and self.job_info.get("duration"):
            rtf = self.job_info["duration"] / max(0.01, elapsed)
            parts.append(f"{rtf:.1f}x tempo real")
        self.metrics_label.setText("  ·  ".join(parts))

    def _clear_interactive_segments(self) -> None:
        while self.segments_layout.count() > 1:
            item = self.segments_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

    def _append_segment_row(self, seg: Dict[str, Any]) -> None:
        row = QtWidgets.QFrame()
        row.setObjectName("SegmentRow")
        rl = QtWidgets.QHBoxLayout(row)
        rl.setContentsMargins(8, 5, 8, 5)
        rl.setSpacing(12)

        ts_btn = QtWidgets.QPushButton(
            f"{format_timestamp(seg['start'])} → {format_timestamp(seg['end'])}"
        )
        ts_btn.setObjectName("TimestampBtn")
        ts_btn.setFixedWidth(155)
        ts_btn.setCursor(QtCore.Qt.PointingHandCursor)
        ts_btn.clicked.connect(lambda _=False, t=seg["start"]: self._play_from(t))
        rl.addWidget(ts_btn, 0, QtCore.Qt.AlignTop)

        if seg.get("words"):
            words_str = "".join(w["word"] for w in seg["words"]).strip()
            tooltip_lines = [
                f"{w['word'].strip()}  [{format_timestamp(w['start'])}]  ({round(w['probability'] * 100)}%)"
                for w in seg["words"]
            ]
            txt_lbl = QtWidgets.QLabel(words_str)
            txt_lbl.setToolTip("\n".join(tooltip_lines[:30]))
        else:
            txt_lbl = QtWidgets.QLabel(seg["text"].strip())

        txt_lbl.setWordWrap(True)
        txt_lbl.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        rl.addWidget(txt_lbl, 1)

        insert_pos = max(0, self.segments_layout.count() - 1)
        self.segments_layout.insertWidget(insert_pos, row)

    def _set_preview_mode(self, mode: str) -> None:
        self.preview_mode = mode
        for k, b in self.preview_buttons.items():
            b.setProperty("active", "true" if k == mode else "false")
            b.style().unpolish(b)
            b.style().polish(b)
        self._update_output_view()

    def _update_output_view(self) -> None:
        has_data = len(self.segments) > 0
        self.copy_btn.setEnabled(has_data)
        self.save_current_btn.setEnabled(has_data)
        self.export_bundle_btn.setEnabled(has_data)

        if not has_data:
            self.output_stack.setCurrentIndex(0)
            return

        if self.preview_mode == "interactive":
            self.output_stack.setCurrentIndex(1)
        else:
            result_obj = {"info": self.job_info or {}, "segments": self.segments}
            self.raw_preview.setPlainText(
                render_output(result_obj, self.preview_mode, txt_timestamps=self.txt_timestamps)
            )
            self.output_stack.setCurrentIndex(2)

    def _copy_output(self) -> None:
        if not self.segments:
            return
        fmt = "txt" if self.preview_mode == "interactive" else self.preview_mode
        text = render_output({"info": self.job_info or {}, "segments": self.segments}, fmt, self.txt_timestamps)
        QtWidgets.QApplication.clipboard().setText(text)
        self.stage_label.setText(f"Copiado ({fmt.upper()}) para a área de transferência")

    def _save_current_output(self) -> None:
        if not self.segments:
            return
        fmt = self.output_formats[0] if self.preview_mode == "interactive" else self.preview_mode
        stem = Path(self.audio_path).stem if self.audio_path else "transcript"
        default_path = str(Path(self.audio_path).parent / f"{stem}.{fmt}") if self.audio_path else f"{stem}.{fmt}"
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            f"Salvar {fmt.upper()}",
            default_path,
            f"{fmt.upper()} (*.{fmt});;Todos (*.*)",
        )
        if not path:
            return
        content = render_output({"info": self.job_info or {}, "segments": self.segments}, fmt, self.txt_timestamps)
        Path(path).write_text(content, encoding="utf-8")
        self.stage_label.setText(f"Salvo em {path}")

    def _export_selected_outputs(self) -> None:
        if not self.segments:
            return
        stem = Path(self.audio_path).stem if self.audio_path else "transcript"
        default_dir = str(Path(self.audio_path).parent) if self.audio_path else str(Path.home())
        zip_path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Exportar pacote ZIP com formatos selecionados",
            str(Path(default_dir) / f"{stem}_outputs.zip"),
            "Arquivo ZIP (*.zip)",
        )
        if not zip_path:
            return
        bundle = build_zip_bundle(
            {"info": self.job_info or {}, "segments": self.segments},
            self.output_formats,
            stem,
            txt_timestamps=self.txt_timestamps,
        )
        Path(zip_path).write_bytes(bundle)
        self.stage_label.setText(f"Pacote exportado: {zip_path}")

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        self._stop_playback()
        if self._transcribe_worker and self._transcribe_worker.isRunning():
            self._transcribe_worker.request_cancel()
            self._transcribe_worker.wait(1500)
        super().closeEvent(event)


def main() -> None:
    QtWidgets.QApplication.setAttribute(QtCore.Qt.AA_EnableHighDpiScaling, True)
    QtWidgets.QApplication.setAttribute(QtCore.Qt.AA_UseHighDpiPixmaps, True)
    app = QtWidgets.QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setApplicationName("Faster Whisper Studio")
    app.setDesktopFileName("faster-whisper-studio")
    icon_path = Path(__file__).resolve().parent / "assets" / "faster-whisper-studio.png"
    if icon_path.is_file():
        app.setWindowIcon(QtGui.QIcon(str(icon_path)))
    win = FasterWhisperStudioWindow()
    if len(sys.argv) > 1 and is_supported_media_file(sys.argv[1]):
        win._set_audio_file(sys.argv[1])
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
