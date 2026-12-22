"""Decode chat completions. Never forward reasoning fields to clients."""
import json
import re
from .live import emit, stage


def chunks(response):
    if "application/json" in response.headers.get("content-type",""):
        choice = response.json()["choices"][0]
        if choice.get("finish_reason") == "length":
            response.extensions["sandyar_truncated"] = True
            stage("پاسخ به سقف طول مدل رسید")
        yield choice["message"]["content"]
        return
    finished = False
    for line in response.iter_lines():
        if not line.startswith("data:"):
            continue
        value = line[5:].strip()
        if value == "[DONE]":
            return
        obj = json.loads(value)
        if "error" in obj:
            raise ValueError("provider")
        for choice in obj.get("choices", []):
            text = choice.get("delta", {}).get("content")
            if text:
                yield text
            if choice.get("finish_reason") == "length":
                response.extensions["sandyar_truncated"] = True
                stage("پاسخ به سقف طول مدل رسید")
            finished |= bool(choice.get("finish_reason"))
    if not finished:
        raise ValueError("incomplete stream")


def visible(response):
    hidden = False
    buffer = ""
    for piece in chunks(response):
        buffer += piece
        while buffer:
            tag = "</think>" if hidden else "<think>"
            pos = buffer.lower().find(tag)
            if pos >= 0:
                if pos and not hidden:
                    yield buffer[:pos]
                hidden = not hidden
                buffer = buffer[pos+len(tag):]
                continue
            keep = max((i for i in range(1,len(tag)) if buffer.lower().endswith(tag[:i])), default=0)
            if not hidden and len(buffer)>keep:
                yield buffer[:len(buffer)-keep]
            buffer = buffer[len(buffer)-keep:]
            break
    if not hidden and buffer:
        yield buffer


_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩٫", "01234567890123456789.")
_NUMBER = re.compile(r"\d+(?:[.,/]\d+)*")


def unsupported_numbers(text, hits, question=""):
    """Numbers the answer states that appear nowhere in the evidence or the question.

    A cheap, deterministic check: it catches invented codes, unit counts and page
    numbers without a second (slow, paid) model call. Single digits are ignored
    because list numbering and small counts create noise.
    """
    body = re.sub(r"\[S\d+\]", " ", text, flags=re.I).translate(_DIGITS)
    pool = (" ".join(getattr(h, "text", str(h)) for h in hits) + " " + question).translate(_DIGITS)
    known = set(_NUMBER.findall(pool))
    known |= {part for n in list(known) for part in re.split(r"[.,/]", n)}
    known |= {str(getattr(h, "page", "")) for h in hits}
    out = []
    for n in _NUMBER.findall(body):
        n = n.strip(".,/")
        if len(re.sub(r"\D", "", n)) < 2 or n in known or n in out:
            continue
        out.append(n)
    return out[:8]


def citations(text, hits):
    used = []
    def replace(match):
        ids = []
        for number in re.findall(r"\d+", match.group()):
            i = int(number)-1
            if 0 <= i < len(hits):
                if i not in used:
                    used.append(i)
                ids.append(f"[S{used.index(i)+1}]")
        return "".join(ids)
    output = re.sub(r"\[S\d{1,4}(?:\s*[,،]\s*S?\d{1,4})*\]",replace,text,flags=re.I)
    return output.strip(), [hits[i] for i in used]
