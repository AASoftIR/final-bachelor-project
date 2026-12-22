from __future__ import annotations

import asyncio
import json
import uuid
from datetime import datetime, timezone
import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from core import live, providers
from typing import Literal
from core.security import LoopbackGuard
from pydantic import BaseModel, Field

from rag import (
    EMBEDDING_DIR, embed_query, search_index, PDF_DIR, Hit, answer_with_kind, pdf_files, db, index_dir, index_pdf,
    invalidate_search_cache, remove_document, search, warm_search_index, refresh_in_background, INDEX_ERRORS, INDEX_VERSION,
)
from voice import (
    AUDIO_CACHE_DIR,
    list_voices,
    synthesize_speech,
    transcribe_audio,
    voice_status,
)

ROOT = Path(__file__).resolve().parent
_DOCUMENT_LOCK = asyncio.Lock()
_FEEDBACK_FILE = Path.cwd() / "data" / "answer-feedback.jsonl"
_FEEDBACK_LOCK = asyncio.Lock()

STATIC_DIR = ROOT.parent / "web"
DIRECT_MODE = os.getenv("SANDYAR_DIRECT") == "1"
DEFAULT_N8N_ASK_WEBHOOK = "http://127.0.0.1:5678/webhook/sandyar-voice-ask"
N8N_ASK_WEBHOOK = os.getenv("N8N_ASK_WEBHOOK", DEFAULT_N8N_ASK_WEBHOOK).strip() or DEFAULT_N8N_ASK_WEBHOOK

logger = logging.getLogger("sandyar.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Rebuild outdated indexes in the background so startup is not blocked by a big book.
    if refresh_in_background():
        logger.info("Checking for outdated document indexes in the background")
    warm_search_index()
    app.state.n8n_client = httpx.Client(timeout=httpx.Timeout(135.0, connect=5.0), trust_env=False)
    try:
        yield
    finally:
        app.state.n8n_client.close()
        providers.close_runtime_clients()


app = FastAPI(title="Sandyar Voice RAG API", version="0.1.0", lifespan=lifespan)

app.add_middleware(LoopbackGuard)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class HistoryItem(BaseModel):
    role: Literal["user","assistant"]
    content: str = Field(max_length=1500)


class Question(BaseModel):
    history: list[HistoryItem] = Field(default_factory=list, max_length=6)
    document: str | None = Field(default=None, max_length=220)
    mode: Literal["auto","general","documents"] = "auto"
    question: str = Field(min_length=1, max_length=4000)
    top_k: int = Field(default=4, ge=1, le=12)


class SpeechRequest(BaseModel):
    text: str = Field(min_length=1, max_length=4000)
    voice: str | None = None
    pace: float = Field(default=1.0, ge=0.6, le=1.5)
    mode: str = Field(default="pack", pattern="^(pack|split)$")


class RenameDocument(BaseModel):
    new_name: str = Field(min_length=1, max_length=180)


class AnswerFeedback(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    answer: str = Field(min_length=1, max_length=32000)
    rating: str = Field(pattern="^(good|bad)$")
    note: str = Field(default="", max_length=1000)
    sources: list[dict] = Field(default_factory=list, max_length=64)


def _source_json(h: Hit, *, full_text: bool = True, source_no: int | None = None) -> dict:
    payload = {
        "document": h.document,
        "page": h.page,
        "score": round(h.final_score, 6),
    }
    if source_no is not None:
        payload["source_no"] = source_no
    text = h.text.strip()
    payload["excerpt"] = text[:520]
    if full_text:
        payload["text"] = text
    return payload


def _safe_pdf_name(name: str) -> str:
    safe = Path(name or "").name.strip()
    if not safe or safe.startswith(".") or safe != (name or "").strip():
        raise HTTPException(status_code=400, detail="نام فایل معتبر نیست.")
    if not safe.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="فقط فایل PDF پشتیبانی می‌شود.")
    if any(ord(ch) < 32 for ch in safe) or len(safe) > 180:
        raise HTTPException(status_code=400, detail="نام فایل معتبر نیست.")
    return safe


def _pdf_path(name: str, *, must_exist: bool = True) -> Path:
    safe = _safe_pdf_name(name)
    root = PDF_DIR.resolve()
    path = (root / safe).resolve()
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="مسیر فایل معتبر نیست.") from exc
    if must_exist and not path.is_file():
        raise HTTPException(status_code=404, detail="فایل PDF پیدا نشد.")
    return path


def _remove_index_for_filename(filename: str) -> bool:
    removed = False
    with db() as conn:
        rows = conn.execute(
            "SELECT id FROM documents WHERE filename=? OR path=?",
            (filename, str((PDF_DIR / filename).resolve())),
        ).fetchall()
        for row in rows:
            remove_document(conn, int(row["id"]))
            removed = True
    if removed:
        invalidate_search_cache()
    return removed


def _document_inventory() -> list[dict]:
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    with db() as conn:
        rows = conn.execute(
            "SELECT d.id,d.path,d.filename,d.sha256,d.page_count,d.indexed_at,d.index_version,"
            "COUNT(c.id) AS chunk_count "
            "FROM documents d LEFT JOIN chunks c ON c.document_id=d.id "
            "GROUP BY d.id ORDER BY d.filename"
        ).fetchall()
    indexed = {str(r["filename"]): dict(r) for r in rows}
    disk = {p.name: p for p in pdf_files(PDF_DIR)}
    names = sorted(set(indexed) | set(disk), key=lambda x: x.casefold())
    result: list[dict] = []
    for name in names:
        row = indexed.get(name)
        path = disk.get(name)
        stat = path.stat() if path and path.exists() else None
        result.append({
            "filename": name,
            "file_exists": bool(path),
            "indexed": row is not None,
            "page_count": int(row["page_count"]) if row else None,
            "chunk_count": int(row["chunk_count"]) if row else 0,
            "indexed_at": row["indexed_at"] if row else None,
            "index_version": int(row["index_version"]) if row else None,
            "index_current": bool(row) and int(row["index_version"]) == INDEX_VERSION,
            "index_error": INDEX_ERRORS.get(name),
            "size_bytes": int(stat.st_size) if stat else None,
            "modified_at": int(stat.st_mtime) if stat else None,
        })
    return result


def _workflow_failure(code: str, message: str):
    raise HTTPException(status_code=502, detail={"code": code, "message": message})


def _call_n8n(question: str, top_k: int) -> dict:
    started = time.perf_counter()
    client: httpx.Client = app.state.n8n_client
    try:
        response = client.post(N8N_ASK_WEBHOOK, json={"question": question, "top_k": top_k})
    except (httpx.ConnectError, httpx.ConnectTimeout):
        _workflow_failure("N8N_CONNECT", "اتصال به n8n برقرار نشد. وضعیت پورت ۵۶۷۸ را بررسی کن.")
    except httpx.TimeoutException:
        _workflow_failure("N8N_TIMEOUT", "مهلت دریافت پاسخ از گردش‌کار تمام شد. گزارش تشخیص را بررسی کن.")
    if response.status_code == 404:
        _workflow_failure("N8N_WEBHOOK", "وب‌هوک تولیدی پرسش ثبت نشده است. مسیر Ask Webhook را بررسی کن.")
    if not response.is_success:
        _workflow_failure("N8N_HTTP", f"گردش‌کار خطای HTTP {response.status_code} داد. دستور ./run check را اجرا کن.")
    try:
        data = response.json()
    except ValueError:
        data = None
    if (not isinstance(data, dict) or data.get("ok") is False
            or not isinstance(data.get("answer"), str) or not data["answer"].strip()
            or not isinstance(data.get("sources", []), list)
            or data.get("question", question) != question):
        _workflow_failure("N8N_RESPONSE", "گردش‌کار پاسخ متنی معتبر نداد. خروجی گره Call Python RAG را بررسی کن.")
    data["via"] = "n8n"
    data.setdefault("total_elapsed_seconds", round(time.perf_counter() - started, 3))
    return data


@app.get("/")
def home():
    return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control":"no-store"})


@app.get("/health")
def health():
    with db() as conn:
        docs = int(conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0])
        chunks = int(conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
    voice = voice_status()
    return {
        "ok": True,
        "version": "0.1.0",
        "documents": docs,
        "chunks": chunks,
        "direct_mode": DIRECT_MODE,
        "e5_files": all((EMBEDDING_DIR / name).is_file() for name in ("modules.json", "model.safetensors", "tokenizer.json")),
        "ai_configured": bool(list(providers.accounts())),
        "table_chunks": search_index().table_chunks,
        "voice_ready": bool(voice.get("ready")),
        "stt_ready": bool(voice.get("stt", {}).get("ready")),
        "tts_ready": bool(voice.get("tts", {}).get("ready")),
        "voice": voice,
    }


@app.get("/documents")
def documents():
    docs = _document_inventory()
    return {
        "ok": True,
        "documents": docs,
        "files": len([d for d in docs if d["file_exists"]]),
        "indexed": len([d for d in docs if d["indexed"]]),
        "chunks": sum(int(d["chunk_count"]) for d in docs),
    }


@app.get("/documents/file/{filename}")
def document_file(filename: str):
    path = _pdf_path(filename)
    return FileResponse(path, media_type="application/pdf")


@app.get("/documents/chunks/{filename}")
def document_chunks(filename: str, page: int | None = None, limit: int = 40):
    safe = _safe_pdf_name(filename)
    limit = max(1, min(120, int(limit)))
    sql = (
        "SELECT c.page,c.chunk_no,c.text FROM chunks c "
        "JOIN documents d ON d.id=c.document_id WHERE d.filename=?"
    )
    params: list[object] = [safe]
    if page is not None:
        sql += " AND c.page=?"
        params.append(max(1, int(page)))
    sql += " ORDER BY c.page,c.chunk_no LIMIT ?"
    params.append(limit)
    with db() as conn:
        rows = conn.execute(sql, params).fetchall()
    return {
        "ok": True,
        "filename": safe,
        "chunks": [
            {"page": int(r["page"]), "chunk_no": int(r["chunk_no"]), "text": str(r["text"])}
            for r in rows
        ],
    }


@app.post("/documents/upload/stream")
async def upload_stream(files: list[UploadFile] = File(...)):
    return live.upload_stream(lambda: upload_documents(files, True, False))


@app.post("/documents/upload")
async def upload_documents(
    files: list[UploadFile] = File(...),
    index_now: bool = Form(True),
    overwrite: bool = Form(False),
):
    """Stage → validate → atomically replace → index, with rollback on failure.

    A staged backup keeps the PDF and search index consistent when indexing fails.
    """
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    max_bytes = min(512, max(1, int(os.getenv("MAX_PDF_UPLOAD_MB", "120")))) * 1024 * 1024
    results: list[dict] = []
    if len(files) > 20:
        raise HTTPException(status_code=413, detail="حداکثر ۲۰ فایل در هر بارگذاری مجاز است.")
    async with _DOCUMENT_LOCK:
        for upload in files:
            tmp: Path | None = None
            backup: Path | None = None
            target: Path | None = None
            try:
                safe = _safe_pdf_name(upload.filename or "")
                target = _pdf_path(safe, must_exist=False)
                if target.exists() and not overwrite:
                    results.append({"ok": False, "filename": safe, "error": "فایلی با این نام از قبل وجود دارد."})
                    continue
                # Unique temporary paths prevent competing requests clobbering uploads.
                suffix = uuid.uuid4().hex
                tmp = target.with_name(f".{target.name}.{suffix}.uploading")
                written = 0
                with tmp.open("xb") as fh:
                    while True:
                        block = await upload.read(1024 * 1024)
                        if not block:
                            break
                        written += len(block)
                        if written > max_bytes:
                            raise ValueError("حجم PDF بیشتر از حد مجاز است.")
                        fh.write(block)
                with tmp.open("rb") as fh:
                    if written < 5 or fh.read(5) != b"%PDF-":
                        raise ValueError("فایل انتخاب‌شده PDF معتبر نیست.")
                import pymupdf
                with pymupdf.open(tmp) as doc:
                    if doc.page_count < 1 or doc.needs_pass:
                        raise ValueError("PDF خالی یا رمزدار است.")
                if target.exists():
                    backup = target.with_name(f".{target.name}.{suffix}.backup")
                    target.replace(backup)
                tmp.replace(target)
                tmp = None
                try:
                    if index_now:
                        state, pages, chunks = await asyncio.to_thread(index_pdf, target, True)
                    else:
                        _remove_index_for_filename(safe)
                        state, pages, chunks = "saved", None, None
                except Exception:
                    # Restore the exact previous PDF when indexing fails. The
                    # transaction-safe index_pdf has not damaged the old index.
                    target.unlink(missing_ok=True)
                    if backup and backup.exists():
                        backup.replace(target)
                        backup = None
                    raise
                if backup:
                    backup.unlink(missing_ok=True)
                    backup = None
                results.append({"ok": True, "filename": safe, "indexed": bool(index_now),
                                "state": state, "pages": pages, "chunks": chunks})
            except Exception as exc:
                # If the atomic move itself failed after moving the old file
                # aside, restore that file even before indexing was attempted.
                if backup and backup.exists() and target and not target.exists():
                    try:
                        backup.replace(target)
                    except OSError:
                        logger.exception("Unable to restore PDF backup %s", backup)
                logger.exception("PDF upload failed for %r", getattr(upload, "filename", ""))
                results.append({"ok": False, "filename": upload.filename or "", "error": str(exc)})
            finally:
                if tmp: tmp.unlink(missing_ok=True)
                # Do not remove an un-restored backup in unexpected failures.
                await upload.close()
    return {"ok": any(r.get("ok") for r in results), "results": results, "documents": _document_inventory()}


@app.post("/documents/reindex/{filename}")
async def reindex_document(filename: str):
    path = _pdf_path(filename)
    try:
        async with _DOCUMENT_LOCK:
            state, pages, chunks = await asyncio.to_thread(index_pdf, path, True)
        return {"ok": True, "filename": path.name, "state": state, "pages": pages, "chunks": chunks}
    except Exception as exc:
        logger.exception("reindex failed for %s", filename)
        raise HTTPException(status_code=500, detail=f"ایندکس فایل ناموفق بود: {exc}") from exc


@app.post("/documents/unindex/{filename}")
async def unindex_document(filename: str):
    safe = _safe_pdf_name(filename)
    async with _DOCUMENT_LOCK:
        removed = _remove_index_for_filename(safe)
    return {"ok": True, "filename": safe, "removed": removed}


@app.patch("/documents/rename/{filename}")
async def rename_document(filename: str, body: RenameDocument):
    async with _DOCUMENT_LOCK:
        old = _pdf_path(filename)
        new_name = body.new_name.strip()
        if not new_name.lower().endswith(".pdf"):
            new_name += ".pdf"
        new_name = _safe_pdf_name(new_name)
        new = _pdf_path(new_name, must_exist=False)
        if new.exists() and new != old:
            raise HTTPException(status_code=409, detail="فایلی با نام جدید از قبل وجود دارد.")
        if new == old:
            return {"ok": True, "filename": old.name}
        old.rename(new)
        try:
            with db() as conn:
                conn.execute("UPDATE documents SET path=?, filename=? WHERE filename=? OR path=?",
                             (str(new), new.name, old.name, str(old)))
        except Exception:
            new.rename(old)
            raise
        invalidate_search_cache()
        return {"ok": True, "filename": new.name}


@app.delete("/documents/delete/{filename}")
async def delete_document(filename: str):
    async with _DOCUMENT_LOCK:
        safe = _safe_pdf_name(filename)
        path = _pdf_path(safe, must_exist=False)
        existed = path.is_file()
        tombstone = path.with_name(f".{path.name}.{uuid.uuid4().hex}.deleted") if existed else None
        if tombstone:
            path.replace(tombstone)
        try:
            indexed = _remove_index_for_filename(safe)
        except Exception:
            if tombstone:
                tombstone.replace(path)
            raise
        if tombstone:
            tombstone.unlink(missing_ok=True)
        if not existed and not indexed:
            raise HTTPException(status_code=404, detail="سند پیدا نشد.")
        return {"ok": True, "filename": safe, "file_removed": existed, "index_removed": indexed}


@app.post("/index")
async def index():
    started = time.perf_counter()
    try:
        async with _DOCUMENT_LOCK:
            summary = await asyncio.to_thread(index_dir, PDF_DIR)
        with db() as conn:
            docs = int(conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0])
            chunks = int(conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
        return {
            "ok": not summary["failed"],
            "documents": docs,
            "chunks": chunks,
            "elapsed_seconds": round(time.perf_counter() - started, 3),
            "index_summary": summary,
        }
    except Exception as exc:
        logger.exception("/index failed")
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc


@app.post("/search")
def retrieve(body: Question):
    started = time.perf_counter()
    try:
        hits = search(body.question, body.top_k)
        return {
            "ok": True,
            "question": body.question,
            "elapsed_seconds": round(time.perf_counter() - started, 3),
            "sources": [
                {
                    **_source_json(h, source_no=i),
                    "semantic_score": round(h.semantic_score, 6),
                    "coverage": round(h.coverage, 6),
                    "strict_rank": h.strict_rank,
                    "lexical_rank": h.lexical_rank,
                }
                for i, h in enumerate(hits, start=1)
            ],
        }
    except Exception as exc:
        logger.exception("/search failed")
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc


@app.post("/ask")
def answer(body: Question):
    return live.resolve(body, _generate)


def _generate(body):
    handle = live.current.set(live.current.get() or live.Turn(body))
    try:
        return _answer(body)
    finally:
        live.current.reset(handle)


def _answer(body):
    started = time.perf_counter()
    try:
        text, hits, kind = answer_with_kind(body.question, body.top_k)
        return {
            "ok": True,
            "question": body.question,
            "answer": text,
            "elapsed_seconds": round(time.perf_counter() - started, 3),
            "answer_kind": kind,
            "sources": [_source_json(h, source_no=i) for i, h in enumerate(hits, start=1)],
        }
    except Exception as exc:
        logger.warning("Generation failed (%s)",type(exc).__name__)
        error = str(exc)
        if error=="AI_KEY":
            code,message="AI_KEY","در runtime/.env یک کلید مدل ثبت کن و سرویس را دوباره اجرا کن."
        elif isinstance(exc, live.Cancelled):
            code,message="CANCELLED","تولید پاسخ متوقف شد."
        elif error.startswith("AI_"):
            reasons={
                "AI_HTTP_413":"ورودی حتی پس از کوچک‌سازی برای سهمیهٔ مدل‌ها بزرگ بود. یک سند مشخص انتخاب کن یا سؤال را دقیق‌تر بپرس.",
                "AI_HTTP_429":"سهمیهٔ همهٔ کلیدها فعلاً تمام شده است. یک دقیقه بعد دوباره امتحان کن.",
                "AI_HTTP_401":"کلیدها پذیرفته نشدند. با ./run keys آن‌ها را بررسی کن.",
                "AI_HTTP_403":"این کلیدها به مدل‌ها دسترسی ندارند. با ./run keys آن‌ها را بررسی کن.",
                "AI_INTERRUPTED":"پاسخ نیمه‌کاره قطع شد. دوباره امتحان کن.",
            }
            code,message=error,reasons.get(error,"هیچ مدلی پاسخ کامل نداد. «مراحل پاسخ» دلیل هر تلاش را نشان می‌دهد.")+" ("+error+")"
        elif error=="MISSING_DOCUMENT":
            code,message=error,"سند انتخابی نمایه ندارد یا تغییر کرده است. آن را از بخش اسناد دوباره نمایه‌سازی کن."
        elif isinstance(exc, (ImportError, OSError)) or "dimension" in error.lower():
            code, message = "LOCAL_MODEL", "بارگذاری مدل یا خواندن نمایه ناموفق بود. ./run check را اجرا کن."
        else:
            code, message = "RAG_ANSWER_FAILED", "پردازش پرسش در پایتون ناموفق بود. data/api.log را بررسی کن."
        raise HTTPException(status_code=500, detail={"code": code, "message": message}) from exc


@app.get("/diagnostics/embedding")
def diagnostics_embedding():
    if not (EMBEDDING_DIR / "modules.json").is_file():
        raise HTTPException(503, detail={"code": "E5_FILES_MISSING"})
    try:
        vector = embed_query("آزمون محلی سندیار")
        matrix = search_index().embeddings
    except Exception as exc:
        logger.exception("Local E5 probe failed")
        raise HTTPException(503, detail={"code": "E5_LOAD_FAILED"}) from exc
    if matrix.size and matrix.shape[1] != len(vector):
        raise HTTPException(503, detail={"code": "E5_DIMENSION_MISMATCH"})
    return {"ok": True, "dimensions": len(vector)}


@app.post("/chat")
def chat_via_n8n(body: Question):
    handle = live.current.set(live.current.get() or live.Turn(body))
    try:
        return _route(body)
    finally:
        live.current.reset(handle)


@app.post("/chat/stream")
async def stream_chat(body: Question):
    return live.stream(body, chat_via_n8n)


def _route(body):
    if DIRECT_MODE:
        live.stage("پردازش مستقیم در پایتون")
        return {**answer(body), "via": "direct", "workflow_error": "MANUAL"}
    try:
        live.stage("ارسال درخواست به n8n")
        return live.through_workflow(live.current.get(), _call_n8n)
    except HTTPException as exc:
        reason = exc.detail["code"]
        logger.warning("Workflow failure: %s", reason)
        if reason in {"N8N_WEBHOOK", "N8N_CONNECT"} and not live.current.get().accepted:
            live.stage("گردش‌کار در دسترس نیست، ادامه در پایتون")
            # Only retry locally when the workflow never accepted this request.
            return {**answer(body), "via": "direct", "workflow_error": reason}
        raise
    except Exception as exc:
        logger.exception("/chat failed via n8n")
        raise HTTPException(
            status_code=502,
            detail={
                "code": "N8N_ASK_FAILED",
                "message": "مسیر پاسخ‌گویی n8n با خطا مواجه شد.",
            },
        ) from exc


# ---------------------------------------------------------------------------
# Voice layer
# ---------------------------------------------------------------------------


@app.post("/feedback")
async def save_answer_feedback(body: AnswerFeedback):
    """Store review signals locally; no third-party telemetry or model training."""
    row = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "rating": body.rating,
        "question": body.question,
        "answer": body.answer,
        "note": body.note,
        "sources": [{"document": str(x.get("document", ""))[:180],
                     "page": x.get("page")} for x in body.sources[:8]],
    }
    async with _FEEDBACK_LOCK:
        _FEEDBACK_FILE.parent.mkdir(parents=True, exist_ok=True)
        await asyncio.to_thread(_append_feedback, row)
    return {"ok": True, "stored_locally": True}


def _append_feedback(row: dict) -> None:
    with _FEEDBACK_FILE.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")


@app.get("/voice/status")
def get_voice_status():
    return voice_status()


@app.get("/voice/voices")
def get_voice_list():
    return {"ok": True, "voices": list_voices()}


@app.post("/voice/transcribe")
async def voice_transcribe(audio: UploadFile = File(...)):
    try:
        raw = await audio.read(12 * 1024 * 1024 + 1)
        if len(raw) > 12 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="صدای ضبط‌شده بیش از حد طولانی است.")
        result = await asyncio.to_thread(transcribe_audio, raw)
        if not result.text:
            raise HTTPException(status_code=422, detail="گفتار قابل تشخیصی پیدا نشد.")
        return {"ok": True, **result.to_dict()}
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("voice transcription failed")
        raise HTTPException(
            status_code=500,
            detail={"code": "STT_FAILED", "message": "تبدیل گفتار به متن ناموفق بود.", "debug": str(exc)},
        ) from exc


@app.post("/voice/speak")
async def voice_speak(body: SpeechRequest):
    started = time.perf_counter()
    try:
        path, duration = await asyncio.to_thread(
            synthesize_speech,
            body.text,
            voice=body.voice,
            pace=body.pace,
            mode=body.mode,
        )
        return {
            "ok": True,
            "audio_url": f"/audio/{path.name}",
            "duration": duration,
            "elapsed_seconds": round(time.perf_counter() - started, 3),
        }
    except Exception as exc:
        logger.exception("voice synthesis failed")
        raise HTTPException(
            status_code=500,
            detail={"code": "TTS_FAILED", "message": "ساخت صدای فارسی ناموفق بود.", "debug": str(exc)},
        ) from exc


@app.post("/voice/turn")
async def voice_turn(
    audio: UploadFile = File(...),
    top_k: int = Form(4),
    speak: bool = Form(False),
    voice: str | None = Form(None),
    pace: float = Form(1.0),
    mode: str = Form("pack"),
):
    """One voice-first turn: browser audio -> Vosk -> n8n RAG -> Persian neural TTS.

    Binary audio never passes through n8n. Once speech becomes text, that text uses
    the same n8n RAG workflow as normal chat, which keeps the workflow simple and
    avoids fragile multipart/binary handling in n8n.
    """
    started = time.perf_counter()
    try:
        raw = await audio.read(12 * 1024 * 1024 + 1)
        if len(raw) > 12 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="صدای ضبط‌شده بیش از حد طولانی است.")
        transcript = await asyncio.to_thread(transcribe_audio, raw)
        if not transcript.text:
            raise HTTPException(status_code=422, detail="چیزی نشنیدم. دوباره کمی واضح‌تر صحبت کن.")

        rag = await asyncio.to_thread(chat_via_n8n, Question(question=transcript.text, top_k=max(1, min(12, int(top_k)))))
        answer_text = str(rag.get("answer", "")).strip()
        audio_url = None
        audio_duration = None
        tts_elapsed = None

        tts_error = None
        if speak and answer_text:
            t0 = time.perf_counter()
            try:
                path, audio_duration = await asyncio.to_thread(
                    synthesize_speech,
                    answer_text,
                    voice=voice,
                    pace=pace,
                    mode=mode,
                )
                audio_url = f"/audio/{path.name}"
            except Exception:
                # A transient online TTS failure must not discard the answer,
                # transcript, or PDF sources that already succeeded.
                logger.exception("TTS unavailable after successful voice RAG turn")
                tts_error = "پاسخ متنی آماده است، اما پخش صدا فعلاً در دسترس نیست."
            finally:
                tts_elapsed = round(time.perf_counter() - t0, 3)

        return {
            **rag,
            "ok": True,
            "transcript": transcript.text,
            "stt_confidence": transcript.confidence,
            "stt_alternatives": transcript.alternatives,
            "uncertain_words": transcript.uncertain_words,
            "audio_url": audio_url,
            "tts_error": tts_error,
            "audio_duration": audio_duration,
            "tts_elapsed_seconds": tts_elapsed,
            "turn_elapsed_seconds": round(time.perf_counter() - started, 3),
        }
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("voice turn failed")
        raise HTTPException(
            status_code=502,
            detail={
                "code": "VOICE_TURN_FAILED",
                "message": "گفت‌وگوی صوتی با خطا مواجه شد.",
            },
        ) from exc


@app.get("/audio/{name}")
def audio_file(name: str):
    safe = Path(name).name
    if safe != name or not (safe.endswith(".mp3") or safe.endswith(".wav")):
        raise HTTPException(status_code=404)
    path = (AUDIO_CACHE_DIR / safe).resolve()
    try:
        path.relative_to(AUDIO_CACHE_DIR.resolve())
    except ValueError:
        raise HTTPException(status_code=404)
    if not path.is_file():
        raise HTTPException(status_code=404)
    media_type = "audio/mpeg" if safe.endswith(".mp3") else "audio/wav"
    return FileResponse(path, media_type=media_type)
