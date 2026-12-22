"""Pick a model, size the request to fit it, and fail over without wasting calls.

Credentials never enter logs, prompts or stage labels.

Failure policy (each one decides what is worth trying next):
  413 / context too long -> shrink the evidence and retry the SAME model once or twice.
                            The learned size cap is shared by every key of that model.
  400 / 404 / 410 / 422        -> the model rejects this request shape: skip it for every key.
  401 / 402 / 403        -> this key is unusable: skip every model on that key.
  429                    -> this key's quota is spent: cool it down (Retry-After), try the next key.
  5xx / timeouts         -> cool the model down briefly and move on.
The last model that answered is tried first next time, so a working setup answers
on the first call instead of walking the whole catalog.
"""
import json
import os
import re
import time
import threading
from contextvars import ContextVar
import httpx
from concurrent.futures import ThreadPoolExecutor
from . import generation, live, prompts

BASE = {"NVIDIA":"https://integrate.api.nvidia.com/v1",
        "GROQ":"https://api.groq.com/openai/v1",
        "OPENROUTER":"https://openrouter.ai/api/v1"}
cache, cooldown = {}, {}
limits = {}        # (provider, model) -> max input tokens (our estimate units)
bad_models = {}    # (provider, model) -> monotonic deadline
winner = {}        # "pair" -> (account, model) that answered last
lock = threading.Lock()
# Request-local metadata: never shared across concurrent conversations.
last_sent = ContextVar("last_sent", default=None)
last_truncated = ContextVar("last_truncated", default=False)
_client = None

# Free Groq tiers count input + max_tokens against a per-minute token budget
# (6k-12k depending on the model). Starting below it avoids a guaranteed 413.
DEFAULT_INPUT_CAP = {"GROQ": 5200, "OPENROUTER": 24000, "NVIDIA": 24000}


def _int_env(name, default):
    try:
        return int(os.getenv(name, "") or default)
    except ValueError:
        return default


def max_output():
    return max(256, _int_env("AI_MAX_OUTPUT_TOKENS", 1800))


def client():
    global _client
    with lock:
        if _client is None:
            read = float(os.getenv("AI_READ_TIMEOUT_SECONDS", os.getenv("NVIDIA_TIMEOUT_SECONDS", "25")))
            _client = httpx.Client(proxy=os.getenv("AI_HTTP_PROXY") or None,
                trust_env=os.getenv("AI_TRUST_ENV","true").lower() not in ("0","false","no"),
                timeout=httpx.Timeout(read, connect=6))
        return _client


def reset():
    """Forget learned limits, cooldowns and the last winner (tests, key changes)."""
    with lock:
        for state in (cache,cooldown,limits,bad_models,winner):
            state.clear()


def close_runtime_clients():
    global _client
    if _client:
        _client.close()
        _client = None


def accounts():
    for name in BASE:
        seen=set()
        for slot in (1,2):
            key=(os.getenv(f"{name}_API_KEY_{slot}") or
                 os.getenv(f"{name}_API_KEY" if slot==1 else f"{name}_API_KEY2","")).strip()
            if key and key not in seen:
                seen.add(key)
                yield name,slot,key


def allowed(name,row,needed):
    mid=row.get("id","")
    if not mid or row.get("active") is False or re.search(
        r"whisper|tts|speech|audio|guard|moderation|embed|rerank|reward|translat|safety|image-gen|flux|stable-diffusion|asr|prompt-shield|compound|gpt-oss-safeguard|^openrouter/auto",mid,re.I):
        return False
    arch=row.get("architecture") or {}
    if "text" not in (arch.get("output_modalities") or ["text"]):
        return False
    if name=="OPENROUTER" and os.getenv("OPENROUTER_ALLOW_PAID","0")!="1":
        if not mid.endswith(":free") and mid!="openrouter/free":
            return False
    ctx=row.get("context_length") or row.get("context_window")
    return not ctx or int(ctx)>=needed


def catalog(account):
    name,slot,key=account
    now=time.monotonic()
    with lock:
        old=cache.get(account)
        if old and old[0]>now:
            return old[1]
    rows=[]
    try:
        res=client().get(BASE[name]+"/models",headers={"Authorization":"Bearer "+key},timeout=5)
        if res.status_code in (401,403,429):
            return [{"status":res.status_code}]
        if res.is_success:
            rows=[r for r in res.json()["data"] if isinstance(r,dict) and isinstance(r.get("id"),str)]
    except (httpx.HTTPError,ValueError,TypeError,KeyError):
        pass
    if not rows:
        rows=[{"id":s} for s in (os.getenv(name+"_MODEL"),os.getenv(name+"_FALLBACK_MODEL"))
              if s and s.lower()!="auto"]
    with lock:
        cache[account]=(now+(600 if rows else 30),rows)
    return rows


def rank(name,row):
    mid=row["id"].lower()
    size=re.search(r"(\d{1,3}(?:\.\d+)?)b\b",mid)
    score=min(float(size[1]),120)/4 if size else 0
    if any(x in mid for x in ("qwen","llama","gemma","gpt-oss","mistral","deepseek","nemotron","gpt-4","claude","gemini","kimi")):
        score+=30
    if re.search("instruct|chat|it$|turbo",mid):score+=8
    if re.search("preview|experimental|reasoning|thinking|coder|vision|tiny|mini",mid):score-=12
    # Giant free models are often overloaded; prefer what answers quickly.
    if size and float(size[1])>200:score-=10
    if mid==os.getenv(name+"_MODEL","").lower():score+=40
    return score+min(int(row.get("context_length") or row.get("context_window") or 0),131072)/32768


def _context(row):
    try:
        return int(row.get("context_length") or row.get("context_window") or 0)
    except (TypeError,ValueError):
        return 0


def candidates(messages):
    active=list(accounts())
    if not active:
        raise RuntimeError("AI_KEY")
    # Evidence is shrunk to fit later, so only demand room for a compact request.
    needed=min(prompts.estimate(messages),6000)+max_output()
    groups=[]
    now=time.monotonic()
    with ThreadPoolExecutor(max_workers=len(active)) as pool:
        for account,rows in zip(active,pool.map(catalog,active)):
            name,slot,key=account
            if rows and rows[0].get("status") in (401,403,429):
                live.stage(f"{name} • کلید {slot} • HTTP {rows[0]['status']}")
                continue
            options=[]
            for row in rows:
                try:
                    if allowed(name,row,needed) and bad_models.get((name,row["id"]),0)<now:
                        options.append((rank(name,row),row["id"],_context(row)))
                except (ValueError,TypeError):
                    continue
            if not options:
                live.stage(f"{name} • کلید {slot} • مدل سازگار پیدا نشد")
            groups.append([(score,account,mid,ctx) for score,mid,ctx in sorted(options,reverse=True)[:3]])
    ordered=[]
    for n in range(3):
        ordered+=sorted((g[n] for g in groups if len(g)>n),key=lambda x:-x[0])
    last=winner.get("pair")
    if last:
        ordered.sort(key=lambda x:(x[1],x[2])!=last)  # stable: the last winner moves to the front
    for _,account,mid,ctx in ordered:
        yield account,mid,ctx


def input_cap(name,mid,ctx):
    caps=[_int_env(name+"_MAX_INPUT_TOKENS",DEFAULT_INPUT_CAP.get(name,24000))]
    if (name,mid) in limits:caps.append(limits[name,mid])
    if ctx:caps.append(ctx-max_output()-512)
    return max(800,min(caps))


def _error_text(res):
    try:
        raw=res.read()[:4000].decode("utf-8","replace")
    except (httpx.HTTPError,RuntimeError):
        return ""
    return re.sub(r"(?i)(bearer\s+|key[=:]\s*|sk-|gsk_|nvapi-)[\w.-]+","[redacted]",raw)


def _retry_after(res):
    try:
        return min(300.0,max(5.0,float(res.headers.get("retry-after","30"))))
    except ValueError:
        return 30.0


def classify(status,text):
    lower=text.lower()
    if status==413 or (status==400 and re.search(r"context.{0,20}(length|window)|too (long|large)|maximum.{0,30}tokens|reduce (the length|your message)",lower)):
        return "too_large"
    if status in (401,402,403):return "auth"
    if status==429:return "rate"
    if status in (400,404,405,410,422):return "model"
    return "server"


def learn_limit(name,mid,sent_estimate,text):
    """Turn a 413 into a smaller cap for every key of this model."""
    found=re.search(r"limit\D{0,3}(\d{3,7})\D{1,20}requested\D{0,3}(\d{3,7})",text,re.I)
    out=max_output()
    if found:
        limit,requested=int(found[1]),int(found[2])
        actual=max(1,requested-out)
        room=limit-out-300
        if room<900:
            return None
        new=int(sent_estimate*room/actual*0.9)
    else:
        new=int(sent_estimate*0.55)
    new=max(800,min(new,sent_estimate-200))
    with lock:
        limits[name,mid]=new
    return new


def _watch(res,done):
    turn=live.current.get()
    if not turn:return
    def run():
        while not done.wait(.25):
            if turn.stop.is_set():
                try:res.close()
                except Exception:pass
                return
    threading.Thread(target=run,daemon=True).start()


def attempt(account,mid,messages,emit=True):
    """One HTTP call. Returns (outcome, text_or_code, error_text, response_or_None)."""
    name,slot,key=account
    payload=dict(model=mid,messages=messages,temperature=0.15,stream=True,max_tokens=max_output())
    # Groq GPT-OSS supports a lower reasoning budget for the bounded checker.
    # Other models do not necessarily support this parameter.
    if not emit and name=="GROQ" and mid in ("openai/gpt-oss-20b","openai/gpt-oss-120b"):
        payload["reasoning_effort"]="low"
    parts=[]
    done=threading.Event()
    try:
        with client().stream("POST",BASE[name]+"/chat/completions",json=payload,
              headers={"Authorization":"Bearer "+key,"Accept":"text/event-stream"}) as res:
            if not res.is_success:
                text=_error_text(res)
                return classify(res.status_code,text),f"AI_HTTP_{res.status_code}",text,res
            _watch(res,done)
            for piece in generation.visible(res):
                if not parts and emit:live.stage("دریافت متن پاسخ")
                parts.append(piece)
                if emit:live.emit("delta",text=piece)
            answer="".join(parts).strip()
            return ("ok",answer,"",res) if answer else ("server","AI_EMPTY","",res)
    except live.Cancelled:
        raise
    except (httpx.HTTPError,ValueError,KeyError,IndexError,TypeError) as exc:
        turn=live.current.get()
        if turn and turn.stop.is_set():
            raise live.Cancelled() from None
        if parts:
            raise RuntimeError("AI_INTERRUPTED") from None
        return "server","AI_"+type(exc).__name__,"",None
    finally:
        done.set()


REASON={"too_large":"ورودی برای سهمیهٔ این مدل بزرگ بود",
        "auth":"کلید پذیرفته نشد",
        "rate":"سهمیهٔ این کلید فعلاً تمام شده",
        "model":"مدل در دسترس نیست یا درخواست را نپذیرفت",
        "server":"سرویس پاسخ نداد"}


def generate(messages,emit=True,seconds=None,attempts=None,require_full=False):
    if emit:
        last_sent.set(None)
        last_truncated.set(False)
        live.stage("انتخاب مدل")
    failure="AI_CATALOG"
    deadline=time.monotonic()+(seconds or float(os.getenv("AI_TOTAL_SECONDS","70")))
    budget=attempts or _int_env("AI_MAX_ATTEMPTS",7)
    blocked=set()
    for account,mid,ctx in candidates(messages):
        name,slot,key=account
        if account in blocked or cooldown.get((account,mid),0)>time.monotonic():
            continue
        for _ in range(3):  # same model, smaller input, after a size rejection
            if bad_models.get((name,mid),0)>time.monotonic():break
            if time.monotonic()>deadline or budget<=0:
                raise RuntimeError(failure)
            budget-=1
            sent,dropped=prompts.fit(messages,input_cap(name,mid,ctx))
            if sent is None or (require_full and sent != messages):
                failure="AI_HTTP_413"
                break
            if dropped:
                live.stage(f"کوچک‌سازی ورودی برای {name} · {dropped} بخش کمتر")
                
            live.stage(f"{name} · {mid} · کلید {slot} · تلاش {_int_env('AI_MAX_ATTEMPTS',7)-budget if attempts is None else attempts-budget} · ورودی تقریبی {prompts.estimate(sent)} توکن")
            if emit:live.emit("context",messages=sent)
            outcome,result,text,res=attempt(account,mid,sent,emit)
            if outcome=="ok" and not emit and res is not None and res.extensions.get("sandyar_truncated"):
                failure="AI_TRUNCATED"
                break
            if outcome=="ok":
                if emit:
                    last_sent.set(sent)
                    last_truncated.set(bool(res is not None and res.extensions.get("sandyar_truncated")))
                winner["pair"]=(account,mid)
                return result
            failure=result
            live.stage(f"{name} · {REASON[outcome]} ({result.removeprefix('AI_')})")
            if outcome=="too_large":
                if learn_limit(name,mid,prompts.estimate(sent),text) is None:
                    bad_models[name,mid]=time.monotonic()+600
                    break
                continue
            if outcome=="auth":
                blocked.add(account)
            elif outcome=="rate":
                cooldown[account,mid]=time.monotonic()+(_retry_after(res) if res is not None else 30)
            elif outcome=="model":
                bad_models[name,mid]=time.monotonic()+600
            else:
                cooldown[account,mid]=time.monotonic()+45
            if winner.get("pair")==(account,mid):
                winner.pop("pair",None)
            break
    raise RuntimeError(failure)


CHECKER = """You are a strict fact checker for a document question-answering system.
You get REFERENCE rows (the only allowed evidence), a QUESTION and a DRAFT answer.
Check the draft against the reference, row by row:
1. Every number, code, name and value in the draft appears in the reference, in the SAME row and column.
2. Every [S#] citation points to a reference row that supports the claim next to it.
3. For list/which/all questions: no reference row that matches the question is missing, and no row from another section or table was added.
4. Nothing is stated that the reference does not support.
Reply with ONLY one JSON object, no prose:
{"verdict":"ok"} if the draft is correct and complete, or
{"verdict":"fix","problems":["short description in the draft's language", ...],"answer":"the full corrected answer, same language and Markdown style, with [S#] citations"}"""


def _json_object(text):
    start,end=text.find("{"),text.rfind("}")
    if start<0 or end<=start:return None
    try:
        value=json.loads(text[start:end+1])
    except ValueError:
        return None
    return value if isinstance(value,dict) else None


def verify(question,draft,messages):
    """Second pass: a checker call compares the draft with the same evidence.

    Returns (answer, problems). On any checker failure the draft is kept as is,
    so verification can only correct an answer, never lose one.
    """
    reference=[m for m in messages if m["role"]=="user" and m["content"].startswith(prompts.REFERENCE_PREFIX)]
    if not reference:
        return draft,[]
    check=[{"role":"system","content":CHECKER},reference[-1],
           {"role":"user","content":f"QUESTION:\n{question}\n\nDRAFT:\n{draft}"}]
    try:
        raw=generate(check,emit=False,seconds=float(os.getenv("AI_VERIFY_SECONDS","35")),attempts=3,require_full=True)
    except RuntimeError:
        live.stage("بررسی دوم انجام نشد؛ پاسخ اول نگه داشته شد")
        return draft,["بررسی دوم کامل نشد؛ پاسخ اولیه نیازمند تطبیق با سند است."]
    verdict=_json_object(raw)
    if not verdict or verdict.get("verdict") not in ("ok","fix"):
        live.stage("پاسخ بررسی دوم قابل خواندن نبود؛ پاسخ اول نگه داشته شد")
        return draft,["خروجی بررسی دوم قابل اعتبارسنجی نبود؛ پاسخ اولیه حفظ شد."]
    if verdict["verdict"]=="ok":
        live.stage("بررسی دوم: پاسخ با منابع مطابقت دارد")
        return draft,[]
    fixed=str(verdict.get("answer") or "").strip()
    items=verdict.get("problems")
    problems=[str(p)[:200] for p in items if str(p).strip()][:4] if isinstance(items,list) else []
    if len(fixed)<20:
        live.stage("بررسی دوم ایراد گرفت ولی پاسخ اصلاح‌شده نداد")
        return draft,problems
    live.stage(f"بررسی دوم: {len(problems) or 1} مورد اصلاح شد")
    live.emit("replace",text=fixed)
    return fixed,problems
