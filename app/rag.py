from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import re
import sqlite3
import sys
import threading
import time
from collections import defaultdict
from functools import lru_cache
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Iterable

import httpx
import numpy as np
import pymupdf
from dotenv import load_dotenv
from core.text import normalize_text
from core import providers
from core import live, prompts, generation
from core.pdf_extract import extract_page_text, extract_pages_with_records, _ascii_digits, TABLE_PREFIX
if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

load_dotenv(Path.cwd()/".env")

PDF_DIR = Path(os.getenv("PDF_DIR", "./pdfs")).resolve()
DB_PATH = Path(os.getenv("RAG_DB", "./data/rag.db")).resolve()
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-small")
EMBEDDING_DIR = Path(os.getenv("EMBEDDING_DIR", "./data/models/e5-small")).resolve()
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "700"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "100"))
TOP_K = int(os.getenv("TOP_K", "4"))
MAX_CONTEXT_HITS = min(8, max(2, int(os.getenv("MAX_CONTEXT_HITS", "4"))))
FAST_LEXICAL_FIRST = os.getenv("FAST_LEXICAL_FIRST", "true").strip().lower() not in {"0", "false", "no", "off"}
MIN_RELEVANCE_SCORE = min(0.80, max(0.10, float(os.getenv("MIN_RELEVANCE_SCORE", "0.30"))))
INDEX_VERSION = 7

_MODEL: SentenceTransformer | None = None
_PDF_LOCK = threading.Lock()
_MODEL_LOCK = threading.RLock()
_INDEX_CACHE_LOCK = threading.RLock()
_INDEX_CACHE = None
PERSIAN_STOPWORDS = {
    "از", "به", "در", "با", "برای", "که", "را", "این", "آن", "و", "یا", "است", "هست", "بود",
    "چه", "چی", "کدام", "من", "تو", "ما", "شما", "یک", "هر", "هم", "رو", "کرد", "کردم",
    "میشه", "می", "شود", "شده", "درباره", "مورد", "لطفا", "لطفاً", "چند", "لطف", "کن", "بگو",
    "دارم", "داری", "داره", "داریم", "دارید", "دارند", "هستن", "هستش", "چنتا", "چندتا",
}


@dataclass
class Hit:
    chunk_id: int
    document: str
    page: int
    text: str
    semantic_score: float
    lexical_rank: int | None
    strict_rank: int | None
    coverage: float
    phrase_bonus: float
    final_score: float


@dataclass
class SearchIndex:
    ids: np.ndarray
    documents: list[str]
    pages: np.ndarray
    texts: list[str]
    normalized: list[str]
    embeddings: np.ndarray
    table_chunks: int = 0
    id_positions: dict[int, int] = field(default_factory=dict)


_SCHEMA_LOCK = threading.RLock()
_SCHEMA_INITIALIZED_PATH: str | None = None


def _ensure_schema(conn: sqlite3.Connection) -> None:
    """Run migrations once per DB path/process instead of on every request.

    SQLite DDL and schema migrations are guarded by a process-local lock; schema
    creation is idempotent across simultaneous uvicorn workers as well.
    """
    global _SCHEMA_INITIALIZED_PATH
    key = str(DB_PATH)
    if _SCHEMA_INITIALIZED_PATH == key:
        return
    with _SCHEMA_LOCK:
        if _SCHEMA_INITIALIZED_PATH == key:
            return
        conn.execute("PRAGMA journal_mode=WAL")
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY,
                path TEXT NOT NULL UNIQUE,
                filename TEXT NOT NULL,
                sha256 TEXT NOT NULL,
                page_count INTEGER NOT NULL,
                index_version INTEGER NOT NULL DEFAULT 1,
                indexed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY,
                document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                page INTEGER NOT NULL,
                chunk_no INTEGER NOT NULL,
                text TEXT NOT NULL,
                normalized TEXT NOT NULL DEFAULT '',
                embedding BLOB NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_chunks_document ON chunks(document_id);
            CREATE INDEX IF NOT EXISTS idx_chunks_page ON chunks(document_id, page);

            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts
            USING fts5(chunk_id UNINDEXED, text, tokenize='unicode61');
            """
        )
        # Migration for databases with earlier schemas.
        cols = {r[1] for r in conn.execute("PRAGMA table_info(documents)")}
        if "index_version" not in cols:
            conn.execute("ALTER TABLE documents ADD COLUMN index_version INTEGER NOT NULL DEFAULT 1")
        cols = {r[1] for r in conn.execute("PRAGMA table_info(chunks)")}
        if "normalized" not in cols:
            conn.execute("ALTER TABLE chunks ADD COLUMN normalized TEXT NOT NULL DEFAULT ''")
            conn.execute("UPDATE chunks SET normalized=text WHERE normalized='' OR normalized IS NULL")
        conn.commit()
        _SCHEMA_INITIALIZED_PATH = key


@contextlib.contextmanager
def db():
    """A transaction-scoped SQLite connection; always CLOSE it afterward.

    sqlite3.Connection.__exit__ commits/rolls back but does not close. The
    db() leaked one descriptor per request, eventually exhausting SQLite FDs.
    """
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=30.0)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA busy_timeout=30000")
        _ensure_schema(conn)
        try:
            yield conn
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
    finally:
        conn.close()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def extract_pages(path: Path) -> list[str]:
    doc = pymupdf.open(path)
    try:
        return [extract_page_text(page) for page in doc]
    finally:
        doc.close()


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    if size < 1 or not 0 <= overlap < size:
        raise ValueError("Expected size > overlap >= 0")
    text = normalize_text(text)
    if not text:
        return []
    if len(text) <= size:
        return [text]

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + size)
        if end < len(text):
            window = text[start:end]
            cut = max(
                window.rfind("\n\n"), window.rfind("\n"), window.rfind(". "),
                window.rfind("؟ "), window.rfind("! "), window.rfind(" "),
            )
            if cut > size * 0.60:
                end = start + cut + 1
        part = text[start:end].strip()
        if part:
            chunks.append(part)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def prepare_embedding_model() -> None:
    from sentence_transformers import SentenceTransformer

    EMBEDDING_DIR.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading/loading: {EMBEDDING_MODEL}")
    m = SentenceTransformer(EMBEDDING_MODEL, device="cpu")
    m.save(str(EMBEDDING_DIR))
    print(f"Saved local embedding model to: {EMBEDDING_DIR}")


def model() -> SentenceTransformer:
    """Load embedding weights only on first use; one load per process."""
    global _MODEL
    if _MODEL is not None:
        return _MODEL
    with _MODEL_LOCK:
        if _MODEL is None:
            from sentence_transformers import SentenceTransformer
            if EMBEDDING_DIR.exists() and (EMBEDDING_DIR / "modules.json").exists():
                source = str(EMBEDDING_DIR)
                print(f"Loading local embedding model: {source}", file=sys.stderr)
                _MODEL = SentenceTransformer(source, device="cpu", local_files_only=True)
            else:
                print(f"Loading embedding model: {EMBEDDING_MODEL}", file=sys.stderr)
                _MODEL = SentenceTransformer(EMBEDDING_MODEL, device="cpu", local_files_only=True)
    return _MODEL


def embed_passages(texts: list[str]) -> np.ndarray:
    return np.asarray(
        model().encode(
            [f"passage: {t}" for t in texts],
            normalize_embeddings=True,
            show_progress_bar=len(texts) > 8,
            batch_size=16,
        ),
        dtype=np.float32,
    )


@lru_cache(maxsize=128)
def _embed_query_cached(normalized_question: str) -> np.ndarray:
    return np.asarray(
        model().encode(
            [f"query: {normalized_question}"],
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0],
        dtype=np.float32,
    )


def embed_query(question: str) -> np.ndarray:
    # Cache repeated query vectors to reduce local CPU work.
    return _embed_query_cached(normalize_text(question).lower())


def invalidate_search_cache() -> None:
    global _INDEX_CACHE
    with _INDEX_CACHE_LOCK:
        _INDEX_CACHE = None
    _embed_query_cached.cache_clear()


def search_index() -> SearchIndex:
    """Load chunk metadata + normalized embedding matrix once per index revision.

    Cache float32 vectors in RAM for fast cosine search; invalidate after writes.
    """
    global _INDEX_CACHE
    with _INDEX_CACHE_LOCK:
        if _INDEX_CACHE is not None:
            return _INDEX_CACHE
        with db() as conn:
            rows = conn.execute(
                "SELECT c.id,c.page,c.text,c.normalized,c.embedding,d.filename "
                "FROM chunks c JOIN documents d ON d.id=c.document_id ORDER BY c.id"
            ).fetchall()
        if not rows:
            _INDEX_CACHE = SearchIndex(
                ids=np.empty((0,), dtype=np.int64),
                documents=[], pages=np.empty((0,), dtype=np.int32), texts=[], normalized=[],
                embeddings=np.empty((0, 0), dtype=np.float32),
            )
            return _INDEX_CACHE
        # Never mix dimensions from two embedding-model versions. Detect a stale
        # or corrupt index early rather than returning silently wrong neighbors.
        sizes = {len(row["embedding"]) for row in rows}
        if len(sizes) != 1 or min(sizes) == 0 or min(sizes) % 4:
            raise RuntimeError("RAG embeddings have inconsistent dimensions. Reindex PDFs before asking questions.")
        vectors = [np.frombuffer(row["embedding"], dtype=np.float32).copy() for row in rows]
        matrix = np.vstack(vectors).astype(np.float32, copy=False)
        ids = np.asarray([int(row["id"]) for row in rows], dtype=np.int64)
        _INDEX_CACHE = SearchIndex(
            ids=ids,
            documents=[str(row["filename"]) for row in rows],
            pages=np.asarray([int(row["page"]) for row in rows], dtype=np.int32),
            texts=[str(row["text"]) for row in rows],
            normalized=[str(row["normalized"] or search_norm(row["text"])) for row in rows],
            embeddings=matrix,
        )
        _INDEX_CACHE.table_chunks = sum(1 for t in _INDEX_CACHE.texts if t.startswith(TABLE_PREFIX))
        _INDEX_CACHE.id_positions = {int(cid): pos for pos, cid in enumerate(ids)}
        return _INDEX_CACHE


def warm_search_index() -> int:
    return int(search_index().ids.size)


def remove_document(conn: sqlite3.Connection, doc_id: int) -> None:
    chunk_ids = [r[0] for r in conn.execute("SELECT id FROM chunks WHERE document_id=?", (doc_id,))]
    if chunk_ids:
        conn.executemany("DELETE FROM chunks_fts WHERE chunk_id=?", [(str(cid),) for cid in chunk_ids])
    conn.execute("DELETE FROM documents WHERE id=?", (doc_id,))


def index_pdf(path: Path, force: bool = False) -> tuple[str, int, int]:
    """Index one PDF without destroying the previous index until the replacement is ready.

    Unchanged files now return from SHA metadata before opening/extracting every page.
    For changed files, extraction and embedding happen first; only then does one SQLite
    transaction replace the old rows. A failed extraction/embedding therefore leaves the
    last working index intact.
    """
    path = path.resolve()
    digest = sha256_file(path)

    with db() as conn:
        existing = conn.execute(
            "SELECT id,sha256,page_count,index_version FROM documents WHERE path=?", (str(path),)
        ).fetchone()
        if (
            existing
            and existing["sha256"] == digest
            and int(existing["index_version"]) == INDEX_VERSION
            and not force
        ):
            count = int(conn.execute(
                "SELECT COUNT(*) FROM chunks WHERE document_id=?", (existing["id"],)
            ).fetchone()[0])
            return "unchanged", int(existing["page_count"]), count

    # Prepare the full replacement before touching the last working DB rows.
    # Each page contributes its ordinary text plus one chunk per table section,
    # recovered from the PDF grid so every row keeps its columns and heading.
    live.stage("استخراج متن و جدول‌ها")
    with _PDF_LOCK:
        page_payloads = extract_pages_with_records(path)
    pages = [page_text for page_text, _records in page_payloads]
    pending: list[tuple[int, int, str]] = []
    for page_no, (page_text, records) in enumerate(page_payloads, start=1):
        page_chunks = chunk_text(page_text)
        chunk_no = 0
        for chunk in page_chunks:
            pending.append((page_no, chunk_no, chunk))
            chunk_no += 1
        for record in records:
            pending.append((page_no, chunk_no, record))
            chunk_no += 1
    if not pending:
        raise RuntimeError(f"No extractable text in {path.name}. This baseline does not OCR scanned PDFs.")
    live.stage(f"بردارسازی {len(pending)} بخش از {len(pages)} صفحه با E5")
    vectors = embed_passages([p[2] for p in pending])
    live.stage("ذخیرهٔ نمایه در SQLite")

    with db() as conn:
        current = conn.execute("SELECT id FROM documents WHERE path=?", (str(path),)).fetchone()
        if current:
            remove_document(conn, int(current["id"]))
        cur = conn.execute(
            "INSERT INTO documents(path, filename, sha256, page_count, index_version) VALUES(?,?,?,?,?)",
            (str(path), path.name, digest, len(pages), INDEX_VERSION),
        )
        doc_id = int(cur.lastrowid)
        for (page_no, chunk_no, text), vec in zip(pending, vectors, strict=True):
            normalized = search_norm(text)
            c = conn.execute(
                "INSERT INTO chunks(document_id,page,chunk_no,text,normalized,embedding) VALUES(?,?,?,?,?,?)",
                (doc_id, page_no, chunk_no, text, normalized, sqlite3.Binary(vec.tobytes())),
            )
            conn.execute("INSERT INTO chunks_fts(chunk_id,text) VALUES(?,?)", (str(c.lastrowid), normalized))

    invalidate_search_cache()
    return "indexed", len(pages), len(pending)


def pdf_files(directory: Path) -> list[Path]:
    return sorted(path for path in directory.iterdir()
                  if path.is_file() and not path.name.startswith(".") and path.suffix.lower() == ".pdf")


def index_dir(directory: Path = PDF_DIR, force: bool = False) -> dict:
    """Index a collection, returning a per-file summary (including failures)."""
    directory.mkdir(parents=True, exist_ok=True)
    entries = pdf_files(directory)
    result: dict = {"total": len(entries), "indexed": 0, "unchanged": 0, "failed": []}
    for path in entries:
        try:
            state, pages, chunks = index_pdf(path, force=force)
            result[state] = result.get(state, 0) + 1
            print(f"{state:9} {path.name} | pages={pages} chunks={chunks}")
        except Exception as exc:
            detail = {"document": path.name, "error": f"{type(exc).__name__}: {exc}"}
            result["failed"].append(detail)
            print(f"ERROR     {path.name}: {detail['error']}", file=sys.stderr)
    return result


def search_norm(text: str) -> str:
    """One normal form for indexing and queries: Persian letters, ASCII digits, lower case."""
    return _ascii_digits(normalize_text(text)).lower()


_SUFFIXES = ("هایشان", "هایش", "هایی", "های", "ها", "ترین", "تر", "اش", "ام", "ات", "یش")


def _stem(token: str) -> str:
    for suffix in _SUFFIXES:
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            return token[: -len(suffix)]
    return token


def question_terms(question: str) -> list[str]:
    tokens = re.findall(r"\w+", search_norm(question), flags=re.UNICODE)
    result: list[str] = []
    for token in tokens:
        if len(token) < 2 or token in PERSIAN_STOPWORDS or (token.isdigit() and len(token) < 3):
            continue
        for form in dict.fromkeys((token, _stem(token))):
            if form not in result:
                result.append(form)
    return result[:12]


def _fts_ranks(conn: sqlite3.Connection, terms: list[str], operator: str, limit: int = 50) -> dict[int, int]:
    if not terms:
        return {}
    sep = f" {operator} "
    query = sep.join(f'"{t}"' for t in terms)
    try:
        rows = conn.execute(
            "SELECT CAST(chunk_id AS INTEGER) AS cid, bm25(chunks_fts) AS score "
            "FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY score ASC LIMIT ?",
            (query, limit),
        ).fetchall()
    except sqlite3.OperationalError:
        return {}
    return {int(row["cid"]): rank for rank, row in enumerate(rows, start=1)}


def _token_set(text: str) -> set[str]:
    return set(re.findall(r"\w+", search_norm(text), flags=re.UNICODE))


def _coverage(terms: list[str], text: str) -> float:
    if not terms:
        return 0.0
    tokens = _token_set(text)
    found = 0
    for term in terms:
        if term in tokens or any(tok.startswith(term) or term.startswith(tok) for tok in tokens if len(tok) >= 3):
            found += 1
    return found / len(terms)


def _phrase_bonus(terms: list[str], text: str) -> float:
    if len(terms) < 2:
        return 0.0
    ntext = search_norm(text)
    pairs = [f"{a} {b}" for a, b in zip(terms, terms[1:])]
    return 1.0 if any(pair in ntext for pair in pairs) else 0.0


def _jaccard(a: str, b: str) -> float:
    aa, bb = _token_set(a), _token_set(b)
    if not aa or not bb:
        return 0.0
    return len(aa & bb) / max(1, len(aa | bb))


def _prune_hits(scored: list[Hit], top_k: int) -> list[Hit]:
    """Remove obvious retrieval noise and near-duplicate overlapping chunks."""
    if not scored:
        return []
    top = scored[0]
    # Relative threshold is more stable than a single global cosine cutoff.
    floor = max(MIN_RELEVANCE_SCORE, top.final_score - 0.15)
    kept: list[Hit] = []
    per_page: dict[tuple[str, int], int] = defaultdict(int)
    for hit in scored:
        strong_lexical = hit.strict_rank is not None or hit.coverage >= 0.66
        strong_semantic = hit.semantic_score >= max(0.48, top.semantic_score - 0.08)
        if hit.final_score < floor and not strong_lexical and not strong_semantic:
            continue
        page_key = (hit.document, hit.page)
        if per_page[page_key] >= 2:
            continue
        duplicate = any(
            hit.document == prev.document and hit.page == prev.page and _jaccard(hit.text, prev.text) >= 0.76
            for prev in kept
        )
        if duplicate:
            continue
        kept.append(hit)
        per_page[page_key] += 1
        if len(kept) >= top_k:
            break
    return kept


def retrieval_is_weak(hits: list[Hit]) -> bool:
    if not hits:
        return True
    top = hits[0]
    if top.coverage >= 0.67 or (top.strict_rank is not None and top.coverage >= 0.5):
        return False
    return top.final_score < MIN_RELEVANCE_SCORE and top.semantic_score < 0.40


def search(question: str, top_k: int = TOP_K, lexical_only: bool = False, *, ranked=False) -> list[Hit]:
    """Hybrid retrieval optimized for the small/medium local document collection.

    Exact multi-term lexical matches take a fast path and skip E5 entirely. Otherwise
    E5 runs once and all semantic scores are computed as one vectorized matrix multiply.
    """
    top_k = max(1, min(int(top_k), 12))
    live.stage("انتخاب واژه‌ها و جست‌وجو با FTS5")
    terms = question_terms(question)
    idx = search_index()
    if idx.ids.size == 0:
        return []

    with db() as conn:
        strict = _fts_ranks(conn, terms, "AND", limit=50) if len(terms) >= 2 else {}
        broad = _fts_ranks(conn, terms, "OR", limit=80)

    lexical_fast_path = bool(
        FAST_LEXICAL_FIRST and strict and not lexical_only
        and len(terms) >= 3
        and any(_coverage(terms, idx.normalized[p]) >= 0.95
                for p, cid in enumerate(idx.ids) if int(cid) in strict)
    )
    semantic_scores: np.ndarray | None = None
    if not lexical_only and not lexical_fast_path:
        live.stage("محاسبهٔ شباهت معنایی با E5")
        qvec = embed_query(question)
        if idx.embeddings.shape[1] != len(qvec):
            raise RuntimeError("Embedding model dimension changed. Reindex the PDF collection to match the active model.")
        semantic_scores = idx.embeddings @ qvec

    # Score only genuine FTS matches and the strongest semantic candidates.
    # Previously every question re-tokenized every indexed chunk even when the
    # collection grew to thousands of pages, nullifying the vectorized E5 gain.
    id_positions = idx.id_positions or {int(cid): pos for pos, cid in enumerate(idx.ids)}
    candidate_positions = {id_positions[cid] for cid in (*strict, *broad) if cid in id_positions}
    if semantic_scores is not None:
        limit = min(len(semantic_scores), max(128, 24 * top_k))
        if limit == len(semantic_scores):
            candidate_positions.update(range(limit))
        else:
            top_positions = np.argpartition(semantic_scores, -limit)[-limit:]
            candidate_positions.update(int(p) for p in top_positions)
    if not candidate_positions:
        return []
    live.stage(f"رتبه‌بندی {len(candidate_positions)} بخش")
    scored: list[Hit] = []
    has_strict = bool(strict)
    for pos in candidate_positions:
        cid_value = idx.ids[pos]
        cid = int(cid_value)
        text = idx.normalized[pos]
        coverage = _coverage(terms, text)
        phrase = _phrase_bonus(terms, text)
        srank = strict.get(cid)
        brank = broad.get(cid)
        semantic = 0.0 if semantic_scores is None else float(semantic_scores[pos])
        filename_bonus = _coverage(terms, Path(idx.documents[pos]).stem.replace("_", " "))

        strict_bonus = 0.0 if srank is None else max(0.0, 1.0 - (srank - 1) / 50.0)
        broad_bonus = 0.0 if brank is None else max(0.0, 1.0 - (brank - 1) / 80.0)

        if lexical_only or lexical_fast_path:
            final = 0.55 * coverage + 0.28 * strict_bonus + 0.09 * broad_bonus + 0.03 * phrase + 0.05 * filename_bonus
        else:
            final = 0.48 * semantic + 0.26 * coverage + 0.13 * strict_bonus + 0.05 * broad_bonus + 0.03 * phrase + 0.05 * filename_bonus
            if has_strict and srank is None:
                final -= 0.12

        # Avoid ranking totally unrelated chunks just because E5 returns a positive cosine.
        if srank is None and brank is None and coverage == 0 and semantic < 0.34:
            final -= 0.08

        scored.append(Hit(
            chunk_id=cid,
            document=idx.documents[pos],
            page=int(idx.pages[pos]),
            text=idx.texts[pos],
            semantic_score=semantic,
            lexical_rank=brank,
            strict_rank=srank,
            coverage=coverage,
            phrase_bonus=phrase,
            final_score=final,
        ))

    scored.sort(key=lambda h: h.final_score, reverse=True)
    return scored if ranked else _prune_hits(scored, top_k)


PERSIAN_DIGIT_TABLE = str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹")


def persian_digits(value: object) -> str:
    return str(value).translate(PERSIAN_DIGIT_TABLE)



INDEX_ERRORS: dict[str, str] = {}
_REFRESH_GUARD = threading.Lock()
_REFRESH_RUNNING = False


def refresh_in_background() -> bool:
    """Start one background rebuild of outdated indexes. False if one is already running."""
    global _REFRESH_RUNNING
    with _REFRESH_GUARD:
        if _REFRESH_RUNNING:
            return False
        _REFRESH_RUNNING = True

    def run():
        global _REFRESH_RUNNING
        try:
            refresh_outdated_indexes()
        finally:
            with _REFRESH_GUARD:
                _REFRESH_RUNNING = False

    threading.Thread(target=run, daemon=True, name="sandyar-reindex").start()
    return True


def refresh_outdated_indexes() -> int:
    """Reindex only documents created by an older extraction/index format.

    A stored path from an older install (moved folder, migration) used to make the
    row stale forever. When that path is gone but PDF_DIR holds the same file name,
    the row is re-pointed there first.
    """
    with db() as conn:
        rows = conn.execute(
            "SELECT id,path,filename,index_version FROM documents WHERE index_version<>? ORDER BY id",
            (INDEX_VERSION,),
        ).fetchall()
    refreshed = 0
    for row in rows:
        path = Path(str(row["path"]))
        if not path.is_file():
            local = (PDF_DIR / str(row["filename"])).resolve()
            if not local.is_file():
                INDEX_ERRORS[str(row["filename"])] = "فایل PDF این نمایه پیدا نشد."
                continue
            with db() as conn:
                clash = conn.execute("SELECT id FROM documents WHERE path=? AND id<>?", (str(local), row["id"])).fetchone()
                if clash:
                    remove_document(conn, int(row["id"]))
                else:
                    conn.execute("UPDATE documents SET path=? WHERE id=?", (str(local), row["id"]))
            if clash:
                invalidate_search_cache()
                continue
            path = local
        try:
            index_pdf(path, force=False)
            INDEX_ERRORS.pop(path.name, None)
            refreshed += 1
        except Exception as exc:
            INDEX_ERRORS[path.name] = f"{type(exc).__name__}: {exc}"[:300]
            print(f"WARNING: could not refresh {path.name}: {type(exc).__name__}: {exc}", file=sys.stderr)
    return refreshed











def _row_hit(idx,pos,score=0.0):
    return Hit(int(idx.ids[pos]),idx.documents[pos],int(idx.pages[pos]),idx.texts[pos],0,None,None,0,0,score)


def choose_sources(question,idx,explicit):
    names=set(idx.documents)
    if explicit:
        if explicit not in names or not (PDF_DIR/explicit).is_file():
            raise RuntimeError("MISSING_DOCUMENT")
        return {explicit}
    value=normalize_text(question).casefold()
    named={n for n in names if normalize_text(n).casefold() in value}
    if re.search(r"[\w-]+\.pdf\b",value) and not named:
        raise RuntimeError("MISSING_DOCUMENT")
    return named


def full_scope_hint(scope,idx,positions,budget):
    return bool(scope) and len(positions)<=240 and sum(len(idx.texts[i]) for i in positions)<=budget


EVIDENCE_CHARS_SCOPED = int(os.getenv("EVIDENCE_CHARS_SCOPED", "40000"))
EVIDENCE_CHARS_GENERAL = int(os.getenv("EVIDENCE_CHARS_GENERAL", "16000"))
# Generic "give me every X" wording (language, not document format).
_LISTING = re.compile(r"همه|همهٔ|تمام|فهرست|لیست|کدام|کدوم|چندتا|مقایسه|جدول|\ball\b|\blist\b|\bwhich\b|compare", re.I)


def _table_context(text: str) -> tuple[set[str], set[str]]:
    """Content words of a table chunk's section line and title line."""
    section, title = "", ""
    for line in text.splitlines()[1:5]:
        if line.startswith("بخش: "):section=line[5:].split(" › ")[-1]
        elif line.startswith("عنوان: "):title=line[7:]
    return _content_words(section),_content_words(title)


# Ordinal words and their digits are the same thing in a heading ("ترم اول" = "ترم 1" = "term one").
_ORDINALS={w:str(n) for n,ws in enumerate([(),("اول","یکم","یک","first","one","i"),("دوم","دو","second","two","ii"),
    ("سوم","سه","third","three","iii"),("چهارم","چهار","fourth","four","iv"),("پنجم","پنج","fifth","five"),
    ("ششم","شش","sixth","six"),("هفتم","هفت","seventh","seven"),("هشتم","هشت","eighth","eight"),
    ("نهم","ninth","nine"),("دهم","ده","tenth","ten")]) for w in ws}


def _content_words(text:str)->set[str]:
    return {_ORDINALS.get(w,w) for w in _token_set(text) if (len(w)>=2 or w.isdigit()) and w not in PERSIAN_STOPWORDS}


def evidence(question,top_k,explicit=None):
    idx=search_index()
    scope=choose_sources(question,idx,explicit)
    with db() as conn:
        stale={r["filename"] for r in conn.execute("SELECT filename FROM documents WHERE index_version<>?",(INDEX_VERSION,))}
    if stale:
        started=refresh_in_background()
        # The old index is still far better than nothing while the rebuild runs.
        live.stage(("به‌روزرسانی نمایه در پس‌زمینه شروع شد" if started else "به‌روزرسانی نمایه در جریان است")
                   +" • تا پایان، نمایهٔ قبلی استفاده می‌شود: "+"، ".join(sorted(stale)))
    positions=[i for i,d in enumerate(idx.documents) if (not scope or d in scope)]
    budget=EVIDENCE_CHARS_SCOPED if scope else EVIDENCE_CHARS_GENERAL
    if scope:
        with db() as conn:
            digest={r["filename"]:r["sha256"] for r in conn.execute("SELECT filename,sha256 FROM documents")}
        for doc in scope:
            path=PDF_DIR/doc
            if not path.is_file() or digest.get(doc)!=sha256_file(path):
                raise RuntimeError("MISSING_DOCUMENT")
        live.stage("محدودهٔ جست‌وجو • "+"، ".join(sorted(scope)))
    try:
        scored=[] if full_scope_hint(scope,idx,positions,budget) else search(question,top_k,ranked=True)
    except (ImportError,RuntimeError,ValueError,OSError):
        live.stage("ادامه با جست‌وجوی واژگانی بدون E5")
        scored=search(question,top_k,True,ranked=True)
    ranked={h.chunk_id:h.final_score for h in scored}
    turn=live.current.get()
    if turn and not full_scope_hint(scope,idx,positions,budget) and len(question.split())<7:
        previous=next((m.content for m in reversed(turn.body.history) if m.role=="user"),"")
        if previous and previous!=question:
            live.stage("بررسی جداگانهٔ زمینهٔ پرسش قبلی")
            for h in search(previous,top_k,True,ranked=True):
                ranked[h.chunk_id]=ranked.get(h.chunk_id,0)+0.37*h.final_score
    terms=set(question_terms(question))
    need=max(1,(len(terms)+2)//3)
    query=search_norm(question)
    qtokens=_content_words(question)|terms
    qnumbers=set(re.findall(r"\d{3,}",query))
    section_hit=False
    siblings=set()
    docs=defaultdict(list)
    full=full_scope_hint(scope,idx,positions,budget)
    for i in positions:
        text=idx.texts[i]
        doc=idx.documents[i]
        score=ranked.get(int(idx.ids[i]),0)
        norm=idx.normalized[i]
        tokens=set(re.findall(r"\w+",norm))
        tokens|={_stem(t) for t in tokens}
        common=len(terms & tokens)
        if qnumbers and any(re.search(r"(?<!\d)"+n+r"(?!\d)",norm) for n in qnumbers):
            score+=1.5  # an exact code or number from the question
        if text.startswith(TABLE_PREFIX):
            section,title=_table_context(text)
            if section and section<=qtokens:
                score+=2.0  # the question names this table section, so all its rows matter
                section_hit=True
            elif section:
                siblings.add(i)
            elif title and len(title&qtokens)>=max(1,len(title)//2):
                score+=0.4
        stem=search_norm(Path(doc).stem)
        if len(stem)>2 and stem in query:score+=0.55
        if common:score+=0.10*common
        if scope or score>=0.33 or common>=need:
            docs[doc].append((score,i))
    if section_hit:
        # The question named a section; other sections of the tables are noise unless they match on their own.
        docs=defaultdict(list,{d:[(sc,i) for sc,i in rows if i not in siblings or sc>=1.0] for d,rows in docs.items()})
        docs=defaultdict(list,{d:rows for d,rows in docs.items() if rows})
    if not scope and docs:
        # Drop documents that only share a stray word with the question.
        best=max(max(rows)[0] for rows in docs.values())
        docs=defaultdict(list,{d:rows for d,rows in docs.items() if max(rows)[0]>=max(0.33,0.5*best)})
    ordered=sorted(docs,key=lambda d:max(docs[d]),reverse=True)
    queues={d:sorted(docs[d],reverse=True) for d in ordered}
    # Interleave documents so one large table cannot consume every slot.
    picks=[]
    for n in range(max(map(len,queues.values()),default=0)):
        for d in ordered:
            if n>=len(queues[d]):continue
            score,i=queues[d][n]
            if full or n<top_k or score>=1.0:
                picks.append((i,score))
    # Include remaining structured rows for broad comparisons, after priority evidence.
    seen={i for i,_ in picks}
    strong={d for d,rows in docs.items() if max(rows)[0]>=0.45} if (scope or _LISTING.search(question)) and not section_hit else set()
    for i in positions:
        if i not in seen and idx.documents[i] in strong and idx.texts[i].startswith(TABLE_PREFIX):
            picks.append((i,0))
    out=[]
    bypage={}
    counts=defaultdict(int)
    if full:picks.sort(key=lambda p:p[0])
    for i,score in picks:
        h=_row_hit(idx,i,score)
        if len(h.text)>budget:continue
        key=h.document,h.page
        if key in bypage and len(bypage[key].text)+len(h.text)<3600:
            bypage[key].text+="\n\n"+h.text
        elif len(out)<60:
            bypage[key]=h
            out.append(h)
        else:continue
        counts[h.document]+=1
        budget-=len(h.text)
    for d,count in counts.items():
        total=idx.documents.count(d)
        live.stage(f"{d} • {count} از {total} قطعه • "+("کامل" if count==total else "گزیده"))
    if not out:live.stage("شاهد مرتبط پیدا نشد")
    return out, bool(scope)


def answer_with_kind(question,top_k=TOP_K):
    turn=live.current.get()
    mode=turn.body.mode if turn else "auto"
    hits=[]
    if mode!="general":
        hits,scoped=evidence(question,top_k,turn.body.document if turn else None)
        if scoped:mode="documents"
    else:
        live.stage("پرسش عمومی بدون جست‌وجوی فایل")
    payload=prompts.messages(question,hits,mode)
    live.emit("context",messages=payload)
    providers.last_sent.set(None)
    providers.last_truncated.set(False)
    raw=providers.generate(payload)
    actual=providers.last_sent.get() or payload
    ref=next((m["content"] for m in actual if m["content"].startswith(prompts.REFERENCE_PREFIX)),None)
    rows=json.loads(ref[len(prompts.REFERENCE_PREFIX):]) if ref else []
    original_hits=hits
    hits=[replace(h,text=row["text"]) for h,row in zip(hits,rows)]
    reduced=len(hits)<len(original_hits) or any(h.text!=o.text for h,o in zip(hits,original_hits))
    truncated=providers.last_truncated.get()
    problems=[]
    draft=raw
    if not truncated and hits and (mode=="documents" or re.search(r"\[S\d",raw,re.I)) and os.getenv("AI_VERIFY","1")!="0":
        live.stage("بررسی دوم پاسخ با منابع")
        raw,problems=providers.verify(question,raw,actual)
    text,cited=generation.citations(raw,hits)
    if not text:raise RuntimeError("AI_EMPTY")
    if problems:
        text+="\n\n> **"+("بررسی دوم اصلاح کرد" if raw!=draft else "گزارش بررسی دوم")+":** "+"؛ ".join(problems)
    if reduced:
        text+=f"\n\n> **پوشش محدود شواهد:** فقط {persian_digits(len(hits))} از {persian_digits(len(original_hits))} بخش بازیابی‌شده (گاهی با متن کوتاه‌تر) به مدل رسید. کامل بودن فهرست تضمین نمی‌شود."
    if truncated:
        text+="\n\n> **پاسخ ناقص:** مدل به سقف طول رسید و بررسی دوم انجام نشد. سؤال را کوچک‌تر کن."
    if mode=="documents" and not cited:
        text="**هشدار: این پاسخ ارجاع معتبر به سند ندارد.**\n\n"+text
    if hits and (cited or mode=="documents"):
        live.stage("بررسی عددهای پاسخ در برابر منابع")
        missing=generation.unsupported_numbers(text,hits,question)
        if missing:
            shown="، ".join(persian_digits(n) for n in missing)
            text+=f"\n\n> **بررسی خودکار:** این عددها در منابع ارسال‌شده پیدا نشدند: {shown}. پیش از استفاده با سند تطبیق بده."
    return text,cited,"document" if cited else "ai"
