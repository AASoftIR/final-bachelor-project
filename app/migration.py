"""Preflight an index relocation, preserving the complete original in a SQLite backup."""
from collections import defaultdict
from contextlib import closing
from pathlib import Path
import hashlib
import sqlite3
import uuid


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def verify(db):
    if db.execute("PRAGMA quick_check").fetchone() != ("ok",):
        raise ValueError("SQLite quick_check failed")
    if db.execute("PRAGMA foreign_key_check").fetchone():
        raise ValueError("SQLite foreign key check failed")


def rows(db):
    if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='documents'").fetchone():
        return []
    return db.execute("""
        SELECT d.id,d.path,d.filename,d.sha256,d.index_version,
               (SELECT count(*) FROM chunks c WHERE c.document_id=d.id)
          FROM documents d ORDER BY d.id
    """).fetchall()


def plan(records, source, destination):
    groups = defaultdict(list)
    for row in records:
        name = row[2]
        if not name or Path(name).name != name or name in (".", ".."):
            raise ValueError("Unsafe document filename in index")
        file = source / name
        if file.is_symlink():
            raise ValueError("Refusing a linked PDF: " + name)
        if file.is_file():
            groups[name].append(row)

    keep, archive = [], []
    for name, group in groups.items():
        target = str(destination / name)
        actual = digest(source / name)
        # Prefer the exact content, then a populated, up-to-date index.
        best = max(group, key=lambda r: (r[3] == actual, bool(r[5]), r[4], r[5], r[0]))
        stale = best[3] != actual or not best[5]
        keep.append((best[0], target, stale, actual))
        archive.extend(r[0] for r in group if r[0] != best[0])
        if len(group) > 1 or stale:
            print(f"{name}: {len(group)} rows, keeping #{best[0]}; "
                  f"{'reindex required' if stale else 'SHA-256 matched'}")
    targets = {x[1] for x in keep}
    managed = set(archive) | {x[0] for x in keep}
    if any(r[1] in targets and r[0] not in managed for r in records):
        raise ValueError("Conflicting path belongs to a different, missing PDF. No changes made.")
    return keep, archive


def prepare(src, home):
    path = src / "data" / "rag.db"
    if path.is_symlink():
        raise ValueError("Refusing a linked database")
    if not path.exists():
        return None
    backups = path.parent / "backups"
    if backups.is_symlink():
        raise ValueError("Refusing a linked backup directory")
    backups.mkdir(exist_ok=True, mode=0o700)
    backup = backups / ("before-migration-" + uuid.uuid4().hex + ".sqlite3")
    with closing(sqlite3.connect(path.as_uri()+"?mode=ro", uri=True, timeout=10)) as db:
        with closing(sqlite3.connect(backup)) as copy:
            db.backup(copy)
            verify(copy)
            records = rows(copy)
    print("Verified original backup:", backup, flush=True)
    keep, archive = plan(records, src / "pdfs", home / "pdfs")
    return records, keep, archive


def apply(home, prepared):
    if prepared is None:
        return
    original, keep, archive = prepared
    path = home / "data" / "rag.db"
    with closing(sqlite3.connect(path.as_uri()+"?mode=rw", uri=True, timeout=10)) as db:
        db.execute("PRAGMA foreign_keys=ON")
        with db:
            db.execute("BEGIN IMMEDIATE")
            if rows(db) != original:
                raise ValueError("Index changed during preflight. Retry with both services stopped.")
            for _, target, _, expected in keep:
                if digest(Path(target)) != expected:
                    raise ValueError("PDF changed during preflight")
            # Free every destination first, including an already-occupied path.
            prefix = "migration:" + uuid.uuid4().hex + ":"
            db.executemany("UPDATE documents SET path=? WHERE id=?",
                           [(prefix + str(i), i) for i, *_ in keep])
            if archive:
                db.execute("CREATE TEMP TABLE retired(id INTEGER PRIMARY KEY)")
                db.executemany("INSERT INTO retired VALUES (?)", [(i,) for i in archive])
                db.execute("""DELETE FROM chunks_fts WHERE CAST(chunk_id AS INTEGER) IN
                            (SELECT id FROM chunks WHERE document_id IN (SELECT id FROM retired))""")
                db.execute("DELETE FROM chunks WHERE document_id IN (SELECT id FROM retired)")
                db.execute("DELETE FROM documents WHERE id IN (SELECT id FROM retired)")
            for i, target, stale, _ in keep:
                db.execute("""UPDATE documents SET path=?,
                    index_version=CASE WHEN ? THEN 0 ELSE index_version END WHERE id=?""",
                           (target, stale, i))
            if len(rows(db)) != len(original)-len(archive):
                raise ValueError("Unexpected document count after migration")
            verify(db)
