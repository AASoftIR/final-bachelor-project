"""Offline regression cases: boundary validation, audio failures and concurrency."""
from __future__ import annotations

import asyncio
import io
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from fastapi import HTTPException, UploadFile

import api
import voice
from core.security import is_allowed_origin, is_loopback_host


class LocalBoundaryTests(unittest.TestCase):
    def test_loopback_hosts(self):
        for host in ("127.0.0.1:8788", "localhost:8788", "[::1]:8788"):
            self.assertTrue(is_loopback_host(host), host)
        for host in ("evil.example:8788", "127.0.0.1.evil.example:8788", "127.0.0.1@evil.example:8788", "127.0.0.1:bad", "localhost/evil"):
            self.assertFalse(is_loopback_host(host), host)

    def test_origins(self):
        for origin in ("http://127.0.0.1:8788", "http://localhost:8788"):
            self.assertTrue(is_allowed_origin(origin), origin)
        for origin in ("null", "https://localhost:8788", "http://localhost:9999", "http://evil.example:8788", "http://localhost:8788.evil.example", "http://evil.example@localhost:8788"):
            self.assertFalse(is_allowed_origin(origin), origin)

    def test_hidden_pdf_filename_rejected(self):
        with self.assertRaises(HTTPException):
            api._safe_pdf_name(".private.pdf")

    def test_http_middleware_rejects_external_host_and_cross_site(self):
        async def check():
            transport = httpx.ASGITransport(app=api.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8788") as client:
                external = await client.get("/", headers={"host": "sandyar.evil.example"})
                self.assertEqual(external.status_code, 400)
                cross = await client.post("/feedback", headers={"origin": "https://evil.example"}, json={})
                self.assertEqual(cross.status_code, 403)
                local = await client.get("/")
                self.assertEqual(local.status_code, 200)
        asyncio.run(check())


class VoiceReliabilityTests(unittest.TestCase):
    def test_voice_turn_returns_answer_when_tts_fails(self):
        transcript = SimpleNamespace(text="پروژه چند واحد است؟", confidence=0.8, alternatives=[], uncertain_words=[])
        audio = UploadFile(filename="mic.webm", file=io.BytesIO(b"voice bytes"))
        with (patch.object(api, "transcribe_audio", return_value=transcript),
              patch.object(api, "chat_via_n8n", return_value={"ok": True, "answer": "پروژه سه واحد است.", "sources": [{"document": "plan.pdf", "page": 1}]}),
              patch.object(api, "synthesize_speech", side_effect=OSError("TTS offline"))):
            result = asyncio.run(api.voice_turn(audio=audio, top_k=4, speak=True, voice=None, pace=1.0, mode="pack"))
        self.assertEqual(result["answer"], "پروژه سه واحد است.")
        self.assertEqual(result["transcript"], transcript.text)
        self.assertEqual(result["sources"][0]["document"], "plan.pdf")
        self.assertIsNone(result["audio_url"])
        self.assertTrue(result["tts_error"])

    def test_voice_turn_rejects_unbounded_upload(self):
        audio = UploadFile(filename="mic.webm", file=io.BytesIO(b"x" * (12 * 1024 * 1024 + 1)))
        with self.assertRaises(HTTPException) as cm:
            asyncio.run(api.voice_turn(audio=audio, speak=False, top_k=4, voice=None, pace=1.0, mode="pack"))
        self.assertEqual(cm.exception.status_code, 413)

    def test_ffmpeg_output_duration_limit(self):
        big = b"0" * (90 * 16000 * 2 + 2)
        fake = SimpleNamespace(returncode=0, stdout=big, stderr=b"")
        with patch.object(voice, "_ffmpeg_available", return_value=True), patch.object(voice.subprocess, "run", return_value=fake):
            with self.assertRaisesRegex(ValueError, "۹۰"):
                voice.decode_audio(b"audio")

    def test_tts_concurrent_cache_no_temp_race(self):
        async def fake_edge_save(text, selected_voice, rate, output):
            await asyncio.sleep(0.02)
            output.write_bytes(b"X" * 1500)
        with tempfile.TemporaryDirectory() as root:
            with (patch.object(voice, "AUDIO_CACHE_DIR", Path(root)),
                  patch.object(voice, "_edge_tts_available", return_value=True),
                  patch.object(voice, "_edge_save", side_effect=fake_edge_save),
                  patch.object(voice, "_probe_duration", return_value=0.5)):
                with ThreadPoolExecutor(max_workers=3) as pool:
                    futures = [pool.submit(voice.synthesize_speech, "سلام، این یک پاسخ است.") for _ in range(3)]
                    outputs = [f.result() for f in futures]
                self.assertEqual(len({p for p, duration in outputs}), 1)
                self.assertTrue(outputs[0][0].is_file())
                self.assertEqual(list(Path(root).glob("*.part.mp3")), [])

    def test_tts_fallback_not_cached_as_primary(self):
        async def fake_edge_save(text, selected_voice, rate, output):
            if selected_voice == "fa-IR-DilaraNeural":
                raise OSError("unavailable")
            output.write_bytes(b"F" * 1500)
        with tempfile.TemporaryDirectory() as root:
            with (patch.object(voice, "AUDIO_CACHE_DIR", Path(root)),
                  patch.object(voice, "_edge_tts_available", return_value=True),
                  patch.object(voice, "_edge_save", side_effect=fake_edge_save),
                  patch.object(voice, "_probe_duration", return_value=0.5)):
                fallback, _ = voice.synthesize_speech("سلام دوباره")
                direct, _ = voice.synthesize_speech("سلام دوباره", voice="fa-IR-FaridNeural")
                self.assertEqual(fallback, direct)


class DocumentLimitTests(unittest.TestCase):
    def test_upload_caps_file_count_instead_of_silently_dropping(self):
        files = [UploadFile(filename=f"{i}.pdf", file=io.BytesIO(b"")) for i in range(21)]
        with self.assertRaises(HTTPException) as cm:
            asyncio.run(api.upload_documents(files=files, index_now=False, overwrite=False))
        self.assertEqual(cm.exception.status_code, 413)
        for file in files:
            file.file.close()
