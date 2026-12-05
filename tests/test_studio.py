"""Unit and PyQt5 GUI smoke tests for Faster Whisper Studio."""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PyQt5 import QtCore, QtGui, QtWidgets

import app as studio_app
from app import FasterWhisperStudioWindow, extract_media_path, is_supported_media_file
from faster_whisper.transcribe import TranscriptionInfo
from faster_whisper.vad import VadOptions
from formatters import build_zip_bundle, format_lrc, format_srt, format_tsv, format_txt, format_vtt, render_output
from model_manager import ModelManager
from transcribe_config import FLAG_SCHEMA, build_transcribe_kwargs, get_system_info, serialize_info


SAMPLE_RESULT = {
    "info": {
        "language": "pt",
        "language_probability": 0.985,
        "duration": 5.2,
        "duration_after_vad": 4.8,
    },
    "segments": [
        {
            "id": 1,
            "seek": 0,
            "start": 0.0,
            "end": 2.45,
            "text": " Olá mundo.",
            "tokens": [1, 2],
            "avg_logprob": -0.2,
            "compression_ratio": 1.1,
            "no_speech_prob": 0.01,
            "temperature": 0.0,
            "words": None,
        },
        {
            "id": 2,
            "seek": 245,
            "start": 2.5,
            "end": 5.125,
            "text": " Teste de transcrição.",
            "tokens": [3, 4],
            "avg_logprob": -0.18,
            "compression_ratio": 1.2,
            "no_speech_prob": 0.02,
            "temperature": 0.0,
            "words": None,
        },
    ],
}


class TestFormatters(unittest.TestCase):
    def test_txt_plain_and_timestamped(self):
        plain = format_txt(SAMPLE_RESULT["segments"], include_timestamps=False)
        self.assertEqual(plain, "Olá mundo.\nTeste de transcrição.\n")
        ts = format_txt(SAMPLE_RESULT["segments"], include_timestamps=True)
        self.assertIn("[00:00.000 -> 00:02.450] Olá mundo.", ts)

    def test_srt_and_vtt(self):
        srt = format_srt(SAMPLE_RESULT["segments"])
        self.assertIn("1\n00:00:00,000 --> 00:00:02,450\nOlá mundo.", srt)
        vtt = format_vtt(SAMPLE_RESULT["segments"])
        self.assertTrue(vtt.startswith("WEBVTT\n\n"))
        self.assertIn("00:00:02.500 --> 00:00:05.125\nTeste de transcrição.", vtt)

    def test_tsv_lrc_json_and_zip(self):
        tsv = format_tsv(SAMPLE_RESULT["segments"])
        self.assertIn("start\tend\ttext\n0\t2450\tOlá mundo.", tsv)
        lrc = format_lrc(SAMPLE_RESULT["segments"])
        self.assertIn("[00:00.00] Olá mundo.", lrc)
        js = json.loads(render_output(SAMPLE_RESULT, "json"))
        self.assertEqual(js["info"]["language"], "pt")
        self.assertEqual(len(js["segments"]), 2)

        raw_zip = build_zip_bundle(SAMPLE_RESULT, ["txt", "srt", "vtt", "json"], "meu audio")
        with zipfile.ZipFile(io.BytesIO(raw_zip), "r") as zf:
            names = set(zf.namelist())
            self.assertEqual(names, {"meu_audio.txt", "meu_audio.srt", "meu_audio.vtt", "meu_audio.json"})


class TestTranscribeConfig(unittest.TestCase):
    def test_standard_vs_batched_flags(self):
        raw = {
            "language": "auto",
            "task": "transcribe",
            "beam_size": "7",
            "temperature": "0.0, 0.4",
            "suppress_tokens": "-1",
            "compression_ratio_threshold": "",
            "clip_timestamps": "0, 12.5, 15, 30",
            "vad_filter": True,
            "vad.threshold": 0.6,
            "vad.neg_threshold": "",
            "vad.min_speech_duration_ms": 200,
            "vad.max_speech_duration_s": "inf",
            "vad.min_silence_duration_ms": 1000,
            "vad.speech_pad_ms": 300,
            "batch_size": 12,
        }
        std = build_transcribe_kwargs(raw, batched=False)
        self.assertIsNone(std["language"])
        self.assertEqual(std["beam_size"], 7)
        self.assertEqual(std["temperature"], [0.0, 0.4])
        self.assertEqual(std["suppress_tokens"], [-1])
        self.assertIsNone(std["compression_ratio_threshold"])
        self.assertEqual(std["clip_timestamps"], "0, 12.5, 15, 30")
        self.assertNotIn("batch_size", std)
        self.assertEqual(std["vad_parameters"]["max_speech_duration_s"], float("inf"))

        batched = build_transcribe_kwargs(raw, batched=True)
        self.assertEqual(batched["batch_size"], 12)
        self.assertEqual(
            batched["clip_timestamps"],
            [{"start": 0.0, "end": 12.5}, {"start": 15.0, "end": 30.0}],
        )
        self.assertNotIn("max_speech_duration_s", batched["vad_parameters"])

    def test_system_info_and_model_manager(self):
        sys_info = get_system_info()
        self.assertIn("pt", sys_info["languages"])
        self.assertIn("srt", sys_info["output_formats"])

        mm = ModelManager()
        res = mm.list_models(download_root="/tmp/nonexistent_fw_cache_dir_12345")
        self.assertEqual(len(res["official"]), 19)
        self.assertEqual(res["custom"], [])
        self.assertIsNone(res["loaded"])

    def test_serialize_info_handles_dict_and_dataclass_vad_options(self):
        info_with_dict = TranscriptionInfo(
            language="pt",
            language_probability=0.95,
            duration=10.0,
            duration_after_vad=10.0,
            all_language_probs=[("pt", 0.95)],
            transcription_options=None,
            vad_options={"threshold": 0.5, "max_speech_duration_s": float("inf")},
        )
        s1 = serialize_info(info_with_dict)
        self.assertEqual(s1["vad_options"]["threshold"], 0.5)
        self.assertEqual(s1["vad_options"]["max_speech_duration_s"], "inf")
        json.dumps(s1)

        info_with_dc = TranscriptionInfo(
            language="en",
            language_probability=0.99,
            duration=5.0,
            duration_after_vad=4.2,
            all_language_probs=None,
            transcription_options=None,
            vad_options=VadOptions(threshold=0.6),
        )
        s2 = serialize_info(info_with_dc)
        self.assertEqual(s2["vad_options"]["threshold"], 0.6)
        self.assertEqual(s2["vad_options"]["max_speech_duration_s"], "inf")
        json.dumps(s2)


class TestDesktopGUI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.qapp = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        cls.qapp.setStyle("Fusion")

    def test_drag_and_drop_media_detection_and_drop_event(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            orig_prefs = studio_app.PREFS_PATH
            studio_app.PREFS_PATH = Path(tmpdir) / "prefs.json"
            try:
                audio_file = Path(tmpdir) / "meu audio.mp3"
                video_file = Path(tmpdir) / "aula.mp4"
                text_file = Path(tmpdir) / "notas.txt"
                audio_file.write_bytes(b"ID3")
                video_file.write_bytes(b"\x00\x00\x00\x18ftypmp42")
                text_file.write_text("texto", encoding="utf-8")

                self.assertTrue(is_supported_media_file(str(audio_file)))
                self.assertTrue(is_supported_media_file(str(video_file)))
                self.assertFalse(is_supported_media_file(str(text_file)))

                mime = QtCore.QMimeData()
                mime.setUrls([QtCore.QUrl.fromLocalFile(str(video_file))])
                self.assertEqual(extract_media_path(mime), str(video_file))

                win = FasterWhisperStudioWindow()
                win._switch_main_tab(2)
                drop_ev = QtGui.QDropEvent(
                    QtCore.QPointF(200, 200),
                    QtCore.Qt.CopyAction,
                    mime,
                    QtCore.Qt.LeftButton,
                    QtCore.Qt.NoModifier,
                )
                win.dropEvent(drop_ev)
                self.assertTrue(drop_ev.isAccepted())
                self.assertEqual(win.audio_path, str(video_file))
                self.assertEqual(win.stack.currentIndex(), 0)
                win.close()
            finally:
                studio_app.PREFS_PATH = orig_prefs

    def test_window_instantiation_tabs_presets_and_flags(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            orig_prefs = studio_app.PREFS_PATH
            studio_app.PREFS_PATH = Path(tmpdir) / "prefs.json"
            try:
                win = FasterWhisperStudioWindow()
                self.assertEqual(win.stack.count(), 3)
                self.assertEqual(len(win._flag_widgets), len(FLAG_SCHEMA))
                self.assertGreaterEqual(win.models_table.rowCount(), 19)

                # Switch tabs, apply preset, search flags, toggle theme
                win._switch_main_tab(1)
                self.assertEqual(win.stack.currentIndex(), 1)
                win._switch_main_tab(2)
                self.assertEqual(win.stack.currentIndex(), 2)
                win.flag_search_edit.setText("beam")
                win._apply_preset("fast")
                self.assertTrue(win.flags["batched_mode"])
                self.assertEqual(win.flags["beam_size"], 1)
                win._apply_theme("light")
                self.assertEqual(win.theme, "light")
                win._reset_flags()
                self.assertFalse(win.flags["batched_mode"])
                win.close()
            finally:
                studio_app.PREFS_PATH = orig_prefs


if __name__ == "__main__":
    unittest.main()
