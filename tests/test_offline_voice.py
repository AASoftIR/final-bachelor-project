"""Offline Persian TTS wiring, the model downloader, and touching tables in one grid."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import voice


class FakeEngine:
    sample_rate = 24000

    def __init__(self):
        self.calls = []

    def synthesize_text(self, text, wav, pace=1.0):
        self.calls.append((text, Path(wav).name, pace))
        return np.zeros(self.sample_rate, dtype=np.float32)


class OfflineVoiceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        (root / "voices").mkdir()
        (root / "voices" / "female_narration.wav").write_bytes(b"RIFF")
        self.engine = FakeEngine()
        fake_sf = SimpleNamespace(write=lambda path, audio, sr: Path(path).write_bytes(b"W" * 2000))
        for p in (patch.object(voice, "AUDIO_CACHE_DIR", root / "audio"),
                  patch.object(voice, "TTS_VOICES_DIR", root / "voices"),
                  patch.object(voice, "_local_engine", return_value=self.engine),
                  patch.object(voice, "_probe_duration", return_value=1.0),
                  patch.dict("sys.modules", {"soundfile": fake_sf})):
            p.start()
            self.addCleanup(p.stop)

    def test_local_engine_is_used_when_complete(self):
        with (patch.object(voice, "TTS_ENGINE", "auto"), patch.object(voice, "local_tts_missing", return_value=[]),
              patch.object(voice, "_edge_save", side_effect=AssertionError("must stay offline"))):
            path, duration = voice.synthesize_speech("دروس ترم اول [S1] هفت درس است.")
        self.assertEqual(path.suffix, ".wav")
        self.assertEqual(duration, 1.0)
        text, wav, _pace = self.engine.calls[0]
        self.assertEqual(wav, "female_narration.wav")
        self.assertNotIn("[S1]", text)

    def test_incomplete_model_falls_back_to_edge(self):
        async def fake_edge_save(text, selected_voice, rate, output):
            output.write_bytes(b"E" * 1500)
        with (patch.object(voice, "TTS_ENGINE", "auto"),
              patch.object(voice, "local_tts_missing", return_value=["mimi_encoder.onnx"]),
              patch.object(voice, "_edge_tts_available", return_value=True),
              patch.object(voice, "_edge_save", side_effect=fake_edge_save)):
            path, _ = voice.synthesize_speech("سلام")
        self.assertEqual(path.suffix, ".mp3")
        self.assertEqual(self.engine.calls, [])

    def test_local_only_mode_reports_missing_files(self):
        with (patch.object(voice, "TTS_ENGINE", "local"),
              patch.object(voice, "local_tts_missing", return_value=["flow_lm_step.onnx.data (نیمه‌کاره)"])):
            with self.assertRaisesRegex(RuntimeError, "run models"):
                voice.synthesize_speech("سلام")

    def test_long_answers_are_cut_at_a_sentence_end(self):
        text = "این یک جمله است. " * 200
        short = voice._shorten_for_local(text)
        self.assertLessEqual(len(short), voice.TTS_LOCAL_MAX_CHARS)
        self.assertTrue(short.endswith("."))

    def test_status_prefers_the_offline_voice(self):
        with (patch.object(voice, "TTS_ENGINE", "auto"), patch.object(voice, "local_tts_missing", return_value=[])):
            st = voice.voice_status()["tts"]
        self.assertTrue(st["ready"])
        self.assertFalse(st["online"])
        self.assertEqual(st["default_voice"], "local:female_narration")
        self.assertEqual(st["voices"][0]["id"], "local:female_narration")

    def test_partial_download_is_named(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "flow_lm_step.onnx.data.part").write_bytes(b"x")
            with patch.object(voice, "PERSIAN_TTS_DIR", Path(d)):
                self.assertIn("flow_lm_step.onnx.data (نیمه‌کاره)", voice.local_tts_missing())


class DownloaderTests(unittest.TestCase):
    def test_missing_compares_sizes(self):
        import fetch_models
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "a.onnx").write_bytes(b"12345")
            (Path(d) / "b.onnx").write_bytes(b"12")
            todo = fetch_models.missing(Path(d), {"a.onnx": 5, "b.onnx": 9, "c.onnx": 3})
        self.assertEqual(sorted(todo), ["b.onnx", "c.onnx"])


class TouchingTablesTests(unittest.TestCase):
    def test_second_header_inside_one_grid_starts_a_new_table(self):
        from core.pdf_extract import table_chunks
        rows = [
            ["", "ردیف", "نوع درس", "تعداد واحد", "", "", ""],
            ["", "1", "اختیاری", "12", "", "", ""],
            ["", "", "جمع کل واحد", "139", "", "", ""],
            ["دروس زیر به عنوان دروس اختیاری درج می شود."] * 7,
            ["ردیف", "کد درس", "نام درس", "واحد نظری", "واحد عملی", "پیش نیاز", "نوع درس"],
            ["1", "1121050", "شناخت محیط زیست", "2", "", "", "اختیاری"],
        ]
        out = table_chunks(rows, {}, "صفحه 6، جدول 1")
        self.assertEqual(len(out), 2)
        self.assertIn("ستون‌ها: ردیف | نوع درس | تعداد واحد", out[0])
        self.assertIn("نوع درس: جمع کل واحد | تعداد واحد: 139", out[0])
        self.assertIn("بخش: دروس زیر به عنوان دروس اختیاری", out[1])
        self.assertIn("نام درس: شناخت محیط زیست", out[1])
        self.assertNotIn("139", out[1])

    def test_heading_above_the_grid_becomes_the_section(self):
        from core.pdf_extract import table_chunks
        rows = [["Code", "Course", "Units"], ["101", "Neural Networks", "3"]]
        out = table_chunks(rows, {}, "page 5", caption="AI package")
        self.assertIn("بخش: AI package", out[0])


if __name__ == "__main__":
    unittest.main()
