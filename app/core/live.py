"""In-memory bridge between the streaming request and a single n8n callback."""
import asyncio
import json
import secrets
import threading
import time
from contextvars import ContextVar
from fastapi import HTTPException
from fastapi.responses import StreamingResponse

current = ContextVar("turn", default=None)
pending = {}
lock = threading.Lock()
PREFIX = "sandyar:turn:"


class Cancelled(Exception):
    pass


class Turn:
    def __init__(self, body, loop=None):
        self.body = body
        self.loop = loop
        self.queue = asyncio.Queue()
        self.start = time.monotonic()
        self.stop = threading.Event()
        self.error = None
        self.result = None
        self.accepted = False

    def emit(self, kind, **fields):
        if self.stop.is_set():
            raise Cancelled()
        if self.loop:
            event = dict(type=kind, seconds=round(time.monotonic()-self.start, 2), **fields)
            self.loop.call_soon_threadsafe(self.queue.put_nowait, event)


def emit(kind, **fields):
    turn = current.get()
    if turn:
        turn.emit(kind, **fields)


def stage(label):
    emit("stage", label=label)


def through_workflow(turn, call):
    key = PREFIX + secrets.token_urlsafe(30)
    with lock:
        pending[key] = turn
    try:
        result = call(key, turn.body.top_k)
        if turn.result is None or result["answer"] != turn.result["answer"]:
            raise HTTPException(502, {"code":"N8N_RESPONSE","message":"گردش‌کار پاسخ همین درخواست را برنگرداند."})
        return {**turn.result, "via":"n8n"}
    except HTTPException:
        if turn.error:
            raise turn.error
        raise
    finally:
        with lock:
            pending.pop(key, None)


def resolve(body, generate):
    if not body.question.startswith(PREFIX) or len(body.question) != len(PREFIX)+40:
        return generate(body)
    with lock:
        turn = pending.pop(body.question, None)
        if turn:
            turn.accepted = True
    if not turn:
        raise HTTPException(410, "Expired or duplicate workflow turn")
    handle = current.set(turn)
    try:
        stage("دریافت درخواست از n8n")
        turn.result = generate(turn.body)
        return {**turn.result, "question":body.question}
    except HTTPException as error:
        turn.error = error
        raise
    finally:
        current.reset(handle)


def stream(body, route):
    turn = Turn(body, asyncio.get_running_loop())

    def produce():
        handle = current.set(turn)
        try:
            stage("دریافت پرسش")
            result = route(body)
            stage("تکمیل پاسخ و بررسی ارجاع‌ها")
            emit("done", result=result)
        except Cancelled:
            pass
        except Exception as exc:
            detail = getattr(exc, "detail", None)
            if not turn.stop.is_set():
                emit("error", detail=detail if isinstance(detail, dict) else
                     {"message":"پردازش متوقف شد. گزارش سرور را بررسی کن."})
        finally:
            current.reset(handle)

    return response_for(turn, lambda: asyncio.to_thread(produce), True)


# Keep the upload transaction alive until commit/rollback even if a tab closes.
uploads = set()


def upload_stream(run):
    turn = Turn(None, asyncio.get_running_loop())

    async def produce():
        handle = current.set(turn)
        try:
            stage("بررسی فایل PDF")
            result = await run()
            emit("done", result=result)
        except Exception:
            emit("error", detail={"message":"پردازش فایل ناموفق بود."})
        finally:
            current.reset(handle)
    return response_for(turn, produce, False)


def response_for(turn, producer, cancellable):
    async def events():
        task = asyncio.create_task(producer())
        if not cancellable:
            uploads.add(task)
            task.add_done_callback(uploads.discard)
        try:
            while True:
                try:
                    event = await asyncio.wait_for(turn.queue.get(), 8)
                except asyncio.TimeoutError:
                    event = {"type":"ping"}
                yield json.dumps(event, ensure_ascii=False) + "\n"
                if event["type"] in ("error","done"):
                    break
        finally:
            if cancellable:
                turn.stop.set()
                task.cancel()

    return StreamingResponse(events(), media_type="application/x-ndjson",
                             headers={"Cache-Control":"no-store","X-Accel-Buffering":"no"})
