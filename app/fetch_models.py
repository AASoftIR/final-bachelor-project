"""Download or finish the offline Persian TTS package (pocket-tts-farsi-v2, ONNX).

    ./run models            # fetch what is missing, resume half-finished files
    ./run models --check    # only report what is missing

Files go to PERSIAN_TTS_DIR (default runtime/models/persian-tts-onnx). Each file
is checked against the size Hugging Face reports, a half-downloaded file
(``name.part``) is resumed, and a file only gets its real name once complete.
Set HF_ENDPOINT=https://hf-mirror.com when huggingface.co is blocked, and
HTTPS_PROXY for a proxy.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import httpx

REPO = os.getenv("PERSIAN_TTS_REPO", "Nimaone/pocket-tts-farsi-v2-onnx")
ENDPOINT = os.getenv("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
SKIP = {".gitattributes", "README.md", "README_FA.md"}


def target_dir() -> Path:
    raw = os.getenv("PERSIAN_TTS_DIR") or str(Path(os.getenv("MODELS_DIR", "./models")) / "persian-tts-onnx")
    return Path(raw).expanduser().resolve()


def remote_files(client: httpx.Client) -> dict[str, int]:
    r = client.get(f"{ENDPOINT}/api/models/{REPO}/tree/main")
    r.raise_for_status()
    return {f["path"]: int(f.get("lfs", {}).get("size") or f.get("size") or 0)
            for f in r.json() if f.get("type") == "file" and f["path"] not in SKIP}


def missing(folder: Path, files: dict[str, int]) -> dict[str, int]:
    return {name: size for name, size in files.items()
            if not (folder / name).is_file() or (size and (folder / name).stat().st_size != size)}


def download(client: httpx.Client, folder: Path, name: str, size: int) -> None:
    final, part = folder / name, folder / (name + ".part")
    if final.is_file() and final.stat().st_size != size:
        final.replace(part)  # a wrong-sized file is treated as partial
    have = part.stat().st_size if part.is_file() else 0
    if size and have > size:
        part.unlink()
        have = 0
    headers = {"Range": f"bytes={have}-"} if have else {}
    url = f"{ENDPOINT}/{REPO}/resolve/main/{name}"
    with client.stream("GET", url, headers=headers) as r:
        if r.status_code == 416:  # already complete
            pass
        else:
            r.raise_for_status()
            if have and r.status_code != 206:
                have = 0  # server ignored the range: start over
            with part.open("ab" if have else "wb") as out:
                done = have
                for block in r.iter_bytes(1 << 20):
                    out.write(block)
                    done += len(block)
                    if size:
                        print(f"\r  {name}: {done * 100 // size}% ({done >> 20}/{size >> 20} MB)", end="", flush=True)
            print()
    if size and part.stat().st_size != size:
        raise RuntimeError(f"{name}: got {part.stat().st_size} bytes, expected {size}. Run again to resume.")
    part.replace(final)


def main(argv: list[str]) -> int:
    folder = target_dir()
    folder.mkdir(parents=True, exist_ok=True)
    # The proxy is read here, not via trust_env: a NO_PROXY entry such as "::1" makes httpx fail.
    proxy = next((os.environ[k].strip() for k in ("HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy", "AI_HTTP_PROXY")
                  if os.environ.get(k, "").strip()), None)
    with httpx.Client(follow_redirects=True, timeout=httpx.Timeout(30, read=120), trust_env=False, proxy=proxy,
                      verify=os.environ.get("SSL_CERT_FILE") or True) as client:
        try:
            files = remote_files(client)
        except Exception as exc:
            print(f"Could not list {REPO} on {ENDPOINT}: {exc}\nTip: HF_ENDPOINT=https://hf-mirror.com ./run models")
            return 1
        todo = missing(folder, files)
        if not todo:
            print(f"Persian TTS package complete: {folder}")
            return 0
        total = sum(todo.values()) >> 20
        print(f"Missing in {folder}: {len(todo)} files, about {total} MB")
        for name in todo:
            print("  -", name)
        if "--check" in argv:
            return 2
        for name, size in todo.items():
            download(client, folder, name, size)
    print(f"Done. Persian TTS package complete: {folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
