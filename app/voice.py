from __future__ import annotations

import hashlib
import asyncio
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv(Path.cwd()/".env")

ROOT = Path.cwd()


def _path(name: str, default: str) -> Path:
    raw = os.getenv(name, default).strip()
    p = Path(raw).expanduser()
    if not p.is_absolute():
        p = ROOT / p
    return p.resolve()


MODELS_DIR = _path("MODELS_DIR", "./models")
VOSK_MODEL_DIR = _path("VOSK_MODEL_DIR", "./models/vosk-model-small-fa-0.42")
EDGE_TTS_DEFAULT_VOICE = os.getenv("EDGE_TTS_VOICE", "fa-IR-DilaraNeural").strip() or "fa-IR-DilaraNeural"
EDGE_TTS_FALLBACK_VOICE = os.getenv("EDGE_TTS_FALLBACK_VOICE", "fa-IR-FaridNeural").strip() or "fa-IR-FaridNeural"
EDGE_TTS_RATE = os.getenv("EDGE_TTS_RATE", "+0%").strip() or "+0%"
EDGE_TTS_VOLUME = os.getenv("EDGE_TTS_VOLUME", "+0%").strip() or "+0%"
EDGE_TTS_PITCH = os.getenv("EDGE_TTS_PITCH", "+0Hz").strip() or "+0Hz"
EDGE_TTS_PROXY = os.getenv("EDGE_TTS_PROXY", os.getenv("AI_HTTP_PROXY", "")).strip() or None
AUDIO_CACHE_DIR = _path("AUDIO_CACHE_DIR", "./data/audio")
# Offline Persian TTS (pocket-tts-farsi-v2, ONNX). "auto" uses it when the
# package is complete and falls back to edge-tts; "local" never goes online;
# "edge" keeps the old online-only behaviour.
TTS_ENGINE = (os.getenv("TTS_ENGINE", "auto").strip().lower() or "auto")
PERSIAN_TTS_DIR = _path("PERSIAN_TTS_DIR", str(MODELS_DIR / "persian-tts-onnx"))
TTS_VOICES_DIR = _path("TTS_VOICES_DIR", str(MODELS_DIR / "voices"))
TTS_LOCAL_VOICE = os.getenv("TTS_LOCAL_VOICE", "female_narration").strip() or "female_narration"
TTS_LOCAL_MAX_CHARS = max(200, int(os.getenv("TTS_LOCAL_MAX_CHARS", "700")))
LOCAL_TTS_FILES = (
    "manifest.json", "flow_lm_step.onnx", "flow_lm_step.onnx.data",
    "mimi_encoder.onnx", "mimi_encoder.onnx.data",
    "mimi_decoder_step_kv.onnx", "mimi_decoder_step_kv.onnx.data",
    "g2p_encoder.onnx", "g2p_decoder.onnx", "g2p_decoder.onnx.data",
    "weights.npz", "decode_state_init.npz", "tokenizer_ph.model", "normalize_fa.py",
)
_LOCAL_TTS: Any | None = None
_LOCAL_TTS_LOCK = threading.Lock()
FFMPEG_BIN = os.getenv("FFMPEG_BIN", "ffmpeg").strip() or "ffmpeg"
STT_SAMPLE_RATE = 16000
STT_MAX_ALTERNATIVES = max(1, min(5, int(os.getenv("STT_MAX_ALTERNATIVES", "3"))))
STT_MIN_CONFIDENCE = float(os.getenv("STT_MIN_CONFIDENCE", "0.30"))

_VOSK_MODEL: Any | None = None
_VOSK_LOCK = threading.Lock()


@dataclass
class Transcript:
    text: str
    confidence: float | None
    alternatives: list[str]
    uncertain_words: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def normalize_fa(text: str) -> str:
    text = (text or "").strip().lower()
    replacements = {
        "ي": "ی",
        "ى": "ی",
        "ك": "ک",
        "ة": "ه",
        "ۀ": "ه",
        "ؤ": "و",
        "إ": "ا",
        "أ": "ا",
        "ٱ": "ا",
        "\u200c": " ",
        "\u200f": " ",
        "\u200e": " ",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    text = re.sub(r"[^\u0600-\u06FFA-Za-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _avg_confidence(words: list[dict[str, Any]]) -> float | None:
    vals = [float(w.get("conf", 0.0)) for w in words if "conf" in w]
    return sum(vals) / len(vals) if vals else None


def _decode_vosk_result(payload: dict[str, Any]) -> tuple[str, list[dict[str, Any]], list[str]]:
    alternatives = payload.get("alternatives") or []
    if alternatives:
        best = alternatives[0] if isinstance(alternatives[0], dict) else {}
        text = normalize_fa(str(best.get("text", "")))
        words = best.get("result") if isinstance(best.get("result"), list) else []
        alts = []
        for item in alternatives[1:STT_MAX_ALTERNATIVES]:
            if isinstance(item, dict):
                t = normalize_fa(str(item.get("text", "")))
                if t and t != text and t not in alts:
                    alts.append(t)
        return text, words, alts
    text = normalize_fa(str(payload.get("text", "")))
    words = payload.get("result") if isinstance(payload.get("result"), list) else []
    return text, words, []


def _ffmpeg_available() -> bool:
    return bool(shutil.which(FFMPEG_BIN))


def decode_audio(audio_bytes: bytes) -> bytes:
    """Decode browser/media audio to mono signed PCM16 at 16 kHz.

    We intentionally use ffmpeg instead of coupling the web path to sounddevice.
    The user's proven Vosk recognizer settings are preserved after decoding.
    """
    if not audio_bytes:
        raise ValueError("فایل صوتی خالی است.")
    if not _ffmpeg_available():
        raise RuntimeError("ffmpeg پیدا نشد. آن را نصب کنید تا صدای مرورگر decode شود.")
    proc = subprocess.run(
        [
            FFMPEG_BIN,
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            "pipe:0",
            "-vn",
            "-t", "91",
            "-ac",
            "1",
            "-ar",
            str(STT_SAMPLE_RATE),
            "-f",
            "s16le",
            "pipe:1",
        ],
        input=audio_bytes,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
        timeout=45,
    )
    if proc.returncode != 0 or not proc.stdout:
        detail = proc.stderr.decode("utf-8", errors="replace")[-800:]
        raise RuntimeError(f"ffmpeg نتوانست صوت را بخواند: {detail}")
    if len(proc.stdout) > 90 * STT_SAMPLE_RATE * 2:
        raise ValueError("مدت گفتار باید حداکثر ۹۰ ثانیه باشد.")
    return proc.stdout


def vosk_model():
    global _VOSK_MODEL
    if _VOSK_MODEL is None:
        with _VOSK_LOCK:
            if _VOSK_MODEL is None:
                if not VOSK_MODEL_DIR.is_dir():
                    raise FileNotFoundError(f"Vosk model not found: {VOSK_MODEL_DIR}")
                from vosk import Model, SetLogLevel

                SetLogLevel(-1)
                _VOSK_MODEL = Model(str(VOSK_MODEL_DIR))
    return _VOSK_MODEL


def transcribe_pcm16(pcm: bytes) -> Transcript:
    from vosk import KaldiRecognizer

    recognizer = KaldiRecognizer(vosk_model(), STT_SAMPLE_RATE)
    recognizer.SetWords(True)
    try:
        recognizer.SetPartialWords(True)
    except AttributeError:
        pass
    recognizer.SetMaxAlternatives(STT_MAX_ALTERNATIVES)
    try:
        # Same endpoint tuning that worked well in the user's standalone script.
        recognizer.SetEndpointerDelays(0.5, 0.30, 10.0)
    except AttributeError:
        pass

    texts: list[str] = []
    words_all: list[dict[str, Any]] = []
    alternatives: list[str] = []

    # 4000 bytes = 125ms at 16kHz, int16 mono, matching the original script.
    for offset in range(0, len(pcm), 4000):
        block = pcm[offset : offset + 4000]
        if not block:
            continue
        if recognizer.AcceptWaveform(block):
            payload = json.loads(recognizer.Result())
            text, words, alts = _decode_vosk_result(payload)
            if text:
                texts.append(text)
            words_all.extend(words)
            for alt in alts:
                if alt not in alternatives:
                    alternatives.append(alt)

    payload = json.loads(recognizer.FinalResult())
    text, words, alts = _decode_vosk_result(payload)
    if text:
        texts.append(text)
    words_all.extend(words)
    for alt in alts:
        if alt not in alternatives:
            alternatives.append(alt)

    final_text = normalize_fa(" ".join(texts))
    confidence = _avg_confidence(words_all)
    uncertain = [
        {"word": str(w.get("word", "")), "confidence": round(float(w.get("conf", 0.0)), 4)}
        for w in words_all
        if float(w.get("conf", 1.0)) < STT_MIN_CONFIDENCE
    ]
    return Transcript(
        text=final_text,
        confidence=round(confidence, 4) if confidence is not None else None,
        alternatives=alternatives[:2],
        uncertain_words=uncertain[:12],
    )


def transcribe_audio(audio_bytes: bytes) -> Transcript:
    return transcribe_pcm16(decode_audio(audio_bytes))



def clean_for_speech(text: str) -> str:
    text = text or ""
    text = re.sub(r"\[(?:S|s)\s*\d+(?:\s*[,،]\s*(?:S|s)?\s*\d+)*\]", "", text)
    text = re.sub(r"(?m)^\s*[•*+\-]\s*", "", text)
    text = re.sub(r"(?m)^\s*[۰-۹0-9]+[.)-]\s*", "", text)
    text = re.sub(r"[`*_#>]", "", text)
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"\s*\n+\s*", "، ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:2200]


def _edge_tts_available() -> bool:
    try:
        import edge_tts  # noqa: F401
        return True
    except Exception:
        return False


def local_voices() -> list[Path]:
    if not TTS_VOICES_DIR.is_dir():
        return []
    return sorted(p for p in TTS_VOICES_DIR.glob("*.wav") if p.is_file())


def local_tts_missing() -> list[str]:
    """What the offline engine still needs (model files, packages, a voice sample)."""
    from importlib.util import find_spec
    out = [name for name in LOCAL_TTS_FILES if not (PERSIAN_TTS_DIR / name).is_file()]
    out = [n + " (نیمه‌کاره)" if (PERSIAN_TTS_DIR / (n + ".part")).is_file() else n for n in out]
    for module, package in (("onnxruntime", "onnxruntime"), ("sentencepiece", "sentencepiece"),
                            ("soundfile", "soundfile"), ("scipy", "scipy"), ("typer", "typer")):
        try:
            found = find_spec(module) is not None
        except (ImportError, ValueError):
            found = module in sys.modules
        if not found:
            out.append(f"Python package: {package}")
    if not local_voices():
        out.append(f"voice sample (*.wav) in {TTS_VOICES_DIR}")
    return out


def list_voices() -> list[dict[str, str]]:
    voices = []
    if TTS_ENGINE != "edge":
        for wav in local_voices():
            voices.append({"id": f"local:{wav.stem}", "name": f"{wav.stem} · آفلاین · فارسی"})
    if TTS_ENGINE != "local":
        voices += [
            {"id": "fa-IR-DilaraNeural", "name": "دلارا · زن · فارسی ایران (آنلاین)"},
            {"id": "fa-IR-FaridNeural", "name": "فرید · مرد · فارسی ایران (آنلاین)"},
        ]
    return voices


def _local_engine():
    global _LOCAL_TTS
    if _LOCAL_TTS is None:
        with _LOCAL_TTS_LOCK:
            if _LOCAL_TTS is None:
                os.environ["PERSIAN_TTS_DIR"] = str(PERSIAN_TTS_DIR)
                from fa_tts.tts_onnx import OnnxTts
                _LOCAL_TTS = OnnxTts(PERSIAN_TTS_DIR)
    return _LOCAL_TTS


def _local_voice_path(voice: str | None) -> Path:
    wavs = {p.stem: p for p in local_voices()}
    name = (voice or "").removeprefix("local:") if (voice or "").startswith("local:") else TTS_LOCAL_VOICE
    if name in wavs:
        return wavs[name]
    if TTS_LOCAL_VOICE in wavs:
        return wavs[TTS_LOCAL_VOICE]
    if wavs:
        return next(iter(wavs.values()))
    raise FileNotFoundError(f"No voice sample in {TTS_VOICES_DIR}")


def _shorten_for_local(text: str) -> str:
    """The offline model reads about as fast as it speaks, so cap long answers at a sentence end."""
    if len(text) <= TTS_LOCAL_MAX_CHARS:
        return text
    cut = text[:TTS_LOCAL_MAX_CHARS]
    end = max(cut.rfind(c) for c in ".!?؟")
    return (cut[: end + 1] if end > TTS_LOCAL_MAX_CHARS // 2 else cut.rsplit(" ", 1)[0]).strip()


def _local_synthesize(speech: str, voice: str | None, pace: float | None) -> tuple[Path, float | None]:
    import uuid
    import soundfile as sf

    wav = _local_voice_path(voice)
    speech = _shorten_for_local(speech)
    pace_value = 1.0 if pace is None else min(1.35, max(0.75, float(pace)))
    if abs(pace_value - 1.0) >= 0.03:
        from importlib.util import find_spec
        if find_spec("pedalboard") is None:
            pace_value = 1.0  # speed control needs pedalboard; read at normal speed
    key = hashlib.sha256(f"local|{wav.name}|{wav.stat().st_mtime}|{pace_value}|{speech}".encode("utf-8")).hexdigest()[:24]
    output = AUDIO_CACHE_DIR / f"{key}.wav"
    if output.is_file() and output.stat().st_size > 1000:
        return output, _probe_duration(output)
    engine = _local_engine()
    with _LOCAL_TTS_LOCK:  # one synthesis at a time: the engine already uses several threads
        audio = engine.synthesize_text(speech, str(wav), pace=pace_value)
    if audio is None or len(audio) < engine.sample_rate // 10:
        raise RuntimeError("خروجی TTS آفلاین خالی بود.")
    tmp = AUDIO_CACHE_DIR / f".{key}.{uuid.uuid4().hex}.part.wav"
    try:
        sf.write(str(tmp), audio, engine.sample_rate)
        tmp.replace(output)
    finally:
        tmp.unlink(missing_ok=True)
    return output, round(len(audio) / engine.sample_rate, 3)


def _pace_to_rate(pace: float | None) -> str:
    if pace is None:
        return EDGE_TTS_RATE
    value = min(1.35, max(0.75, float(pace)))
    percent = round((value - 1.0) * 100)
    return f"{percent:+d}%"


async def _edge_save(text: str, voice: str, rate: str, output: Path) -> None:
    import edge_tts

    communicate = edge_tts.Communicate(
        text=text,
        voice=voice,
        rate=rate,
        volume=EDGE_TTS_VOLUME,
        pitch=EDGE_TTS_PITCH,
        proxy=EDGE_TTS_PROXY,
        connect_timeout=10,
        receive_timeout=45,
    )
    await communicate.save(str(output))


def _probe_duration(path: Path) -> float | None:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return None
    try:
        p = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if p.returncode == 0 and p.stdout.strip():
            return round(float(p.stdout.strip()), 3)
    except Exception:
        pass
    return None


def synthesize_speech(
    text: str,
    *,
    voice: str | None = None,
    pace: float | None = None,
    mode: str | None = None,  # retained for API compatibility; ignored
) -> tuple[Path, float | None]:
    speech = clean_for_speech(text)
    if not speech:
        raise ValueError("متنی برای خواندن وجود ندارد.")
    AUDIO_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    wants_local = TTS_ENGINE == "local" or (voice or "").startswith("local:")
    if TTS_ENGINE != "edge" and (wants_local or not local_tts_missing()):
        try:
            missing = local_tts_missing()
            if missing:
                raise RuntimeError("مدل TTS آفلاین کامل نیست: " + "، ".join(missing[:4]) + " • ./run models")
            return _local_synthesize(speech, voice, pace)
        except Exception:
            if TTS_ENGINE == "local" or not _edge_tts_available():
                raise
            logging.getLogger("sandyar.voice").exception("Offline Persian TTS failed; using edge-tts")
        voice = None  # a local voice id means nothing to edge-tts
    if not _edge_tts_available():
        raise RuntimeError("edge-tts نصب نیست. uv pip install -r requirements.txt را اجرا کن.")

    voice_name = (voice or EDGE_TTS_DEFAULT_VOICE).strip()
    allowed = {"fa-IR-DilaraNeural", "fa-IR-FaridNeural"}
    if voice_name not in allowed:
        voice_name = EDGE_TTS_DEFAULT_VOICE
    rate = _pace_to_rate(pace)
    AUDIO_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    def destination(selected_voice: str) -> Path:
        key = hashlib.sha256(f"edge|{selected_voice}|{rate}|{speech}".encode("utf-8")).hexdigest()[:24]
        return AUDIO_CACHE_DIR / f"{key}.mp3"

    for selected_voice in dict.fromkeys((voice_name, EDGE_TTS_FALLBACK_VOICE)):
        output = destination(selected_voice)
        if output.is_file() and output.stat().st_size > 1000:
            return output, _probe_duration(output)
        # Unique staging files eliminate .part.mp3 write races when callers
        # request the same phrase concurrently. Atomic replace publishes only
        # a complete recording, never a partially-written audio response.
        import uuid
        tmp = AUDIO_CACHE_DIR / f".{output.stem}.{uuid.uuid4().hex}.part.mp3"
        try:
            asyncio.run(_edge_save(speech, selected_voice, rate, tmp))
            if not tmp.is_file() or tmp.stat().st_size < 1000:
                raise RuntimeError("خروجی TTS خالی بود.")
            if output.is_file() and output.stat().st_size > 1000:
                return output, _probe_duration(output)
            tmp.replace(output)
            return output, _probe_duration(output)
        except Exception:
            if selected_voice == EDGE_TTS_FALLBACK_VOICE:
                raise
        finally:
            tmp.unlink(missing_ok=True)
    raise RuntimeError("هیچ صدای فارسی در دسترس نیست.")


def voice_status() -> dict[str, Any]:
    from importlib.util import find_spec
    files_ready = all((VOSK_MODEL_DIR / name).is_file() for name in (
        "am/final.mdl", "conf/model.conf", "conf/mfcc.conf", "graph/HCLr.fst", "graph/Gr.fst"))
    package_ready = find_spec("vosk") is not None
    stt_ready = files_ready and package_ready and _ffmpeg_available()
    local_missing = local_tts_missing() if TTS_ENGINE != "edge" else ["disabled (TTS_ENGINE=edge)"]
    local_ready = not local_missing
    edge_ready = TTS_ENGINE != "local" and _edge_tts_available()
    tts_ready = local_ready or edge_ready
    default_voice = (f"local:{_local_voice_path(None).stem}" if local_ready else EDGE_TTS_DEFAULT_VOICE)
    return {
        "ok": True,
        "ready": stt_ready and tts_ready,
        "stt": {
            "ready": stt_ready,
            "engine": "Vosk",
            "model_files": files_ready,
            "package": package_ready,
            "model": str(VOSK_MODEL_DIR),
            "ffmpeg": _ffmpeg_available(),
            "local": True,
        },
        "tts": {
            "ready": tts_ready,
            "engine": ("pocket-tts-farsi-v2 (آفلاین)" if local_ready else "edge-tts / Microsoft Persian neural voice"),
            "online": not local_ready,
            "mode": TTS_ENGINE,
            "default_voice": default_voice,
            "voices": list_voices(),
            "local": {"ready": local_ready, "model": str(PERSIAN_TTS_DIR), "missing": local_missing,
                      "hint": "" if local_ready else "./run models"},
            "missing": [] if tts_ready else local_missing + ["Python package: edge-tts"],
            "requires_local_model": TTS_ENGINE == "local",
            "proxy": bool(EDGE_TTS_PROXY),
        },
    }
