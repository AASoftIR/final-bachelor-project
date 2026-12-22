"""PDF text and generic table extraction (no OCR).

Nothing here knows about a particular document type. Tables are read from the
PDF's own grid: header rows become column names (multi-row headers are merged),
full-width banner rows become section titles that apply to the rows below them,
headers and sections carry over when a table continues on the next page, and
every data row is written as ``column: value`` so its cells stay together.
"""
from __future__ import annotations
import contextlib
import io
import re
import unicodedata
from pathlib import Path
import pymupdf
from .text import normalize_text

def _fa_count(text: str) -> int:
    return len(re.findall(r"[\u0600-\u06FF]", text))


def _latin_count(text: str) -> int:
    return len(re.findall(r"[A-Za-z]", text))


def extract_page_text(page: pymupdf.Page) -> str:
    """Extract text without exploding Persian words into geometric fragments.

    Rebuilding lines from ``get_text("words")`` may insert a space between
    every MuPDF word token.  Some Persian PDFs (including PNU curriculum tables)
    expose one visible word as several adjacent tokens, so strings such as
    ``معماری`` became ``معما ری`` and ``پیش نیاز`` became ``پیش نیا ز``.  That
    directly damaged lexical retrieval.  MuPDF's text spans preserve those words
    much better, so keep the PDF's logical span text here.  Table semantics are
    recovered separately by ``extract_table_chunks`` below.
    """
    text = normalize_text(page.get_text("text", sort=False))
    if text:
        return text
    return normalize_text(page.get_text("text", sort=True))


def _ascii_digits(text: str) -> str:
    return (text or "").translate(str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789"))


def _raw_page_chars(page: pymupdf.Page) -> list[tuple[float, float, str]]:
    chars: list[tuple[float, float, str]] = []
    raw = page.get_text("rawdict")
    for block in raw.get("blocks", []):
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                for char in span.get("chars", []):
                    try:
                        x0, y0, x1, y1 = char["bbox"]
                        chars.append(((float(x0) + float(x1)) / 2.0, (float(y0) + float(y1)) / 2.0, str(char["c"])))
                    except Exception:
                        continue
    return chars



TABLE_PREFIX = "نوع رکورد: جدول"
_CHUNK_CHARS = 2400


def _cell_text_from_chars(
    chars: list[tuple[float, float, str]],
    cell: tuple[float, float, float, float] | None,
    sep: str = " ",
) -> str:
    """Rebuild one cell's text from character centres, per visual line.

    The reading direction is decided per line: right-to-left for Persian/Arabic
    lines (embedded numbers and Latin runs are restored), left-to-right otherwise.
    """
    if not cell:
        return ""
    x0, y0, x1, y1 = map(float, cell)
    selected = [(x, y, c) for x, y, c in chars
                if x0 + 0.20 <= x <= x1 - 0.20 and y0 + 0.20 <= y <= y1 - 0.20]
    if not selected:
        return ""
    groups: list[list[tuple[float, float, str]]] = []
    for item in sorted(selected, key=lambda z: z[1]):
        for candidate in groups:
            if abs(sum(v[1] for v in candidate) / len(candidate) - item[1]) <= 1.6:
                candidate.append(item)
                break
        else:
            groups.append([item])
    visual_lines: list[tuple[bool, str]] = []
    for group in groups:
        text = "".join(c for _x, _y, c in group)
        if _latin_count(text) > _fa_count(text):
            visual_lines.append((False, "".join(c for _x, _y, c in sorted(group, key=lambda z: z[0]))))
        else:
            visual = "".join(c for _x, _y, c in sorted(group, key=lambda z: -z[0]))
            visual = unicodedata.normalize("NFKC", visual)
            visual = re.sub(r"[A-Za-z0-9](?:[A-Za-z0-9.,:/%+-]*[A-Za-z0-9])?", lambda m: m.group(0)[::-1], visual)
            visual = re.sub(r"[۰-۹٠-٩]+", lambda m: m.group(0)[::-1], visual)
            visual_lines.append((True, visual.replace("ـ", "")))
    # Brackets in right-to-left text come out mirrored. Decide once per cell, so a
    # bracket pair split over two lines is fixed consistently.
    rtl_text = "".join(t for rtl, t in visual_lines if rtl)
    first = re.search(r"[()\[\]]", rtl_text)
    flip = bool(first) and first.group(0) in ")]"
    lines: list[str] = []
    for rtl, text in visual_lines:
        if rtl and flip:
            text = text.translate(str.maketrans("()[]", ")(]["))
        text = normalize_text(text)
        if text:
            lines.append(text)
    return normalize_text(sep.join(lines))


def _clean(value: str) -> str:
    value = _ascii_digits(normalize_text(value or ""))
    return "" if value in {"-", "_", "—", "–", "−"} else value


def _numeric(value: str) -> bool:
    return bool(value) and len(re.sub(r"[\d\s.,/%:+\-]", "", value)) <= max(1, len(value) // 5)


def _banner(row: list[str], ncol: int) -> str | None:
    """A full-width title row: one distinct value spread over a wide table."""
    filled = [c for c in row if c]
    if ncol >= 3 and filled and len(set(filled)) == 1 and not _numeric(filled[0]):
        return filled[0]
    return None


def _header_like(row: list[str], ncol: int) -> bool:
    filled = [c for c in row if c]
    return (len(filled) >= max(2, round(ncol * 0.4))
            and not any(_numeric(c) for c in filled)
            and all(len(c) <= 60 for c in filled))


def _spans(row: list[str], j: int) -> bool:
    """Column j sits under a merged header cell.

    PyMuPDF puts a merged cell's text in its first cell and leaves the covered
    cells empty, so a header followed by blanks (or repeated text) spans them.
    """
    n = len(row)
    return (not row[j] or (j + 1 < n and (not row[j + 1] or row[j + 1] == row[j]))
            or (j > 0 and row[j - 1] == row[j]))


def _merge_headers(top: list[str], sub: list[str]) -> list[str]:
    out, carry = [], ""
    for a, b in zip(top, sub):
        carry = a or carry
        parent = a or (carry if b else "")
        out.append(" ".join(x for x in dict.fromkeys((parent, b)) if x))
    return out


def table_chunks(rows: list[list[str]], state: dict, where: str, caption: str = "") -> list[str]:
    """Turn one table (list of rows of cell strings) into self-contained chunks."""
    rows = [[_clean(c) for c in r] for r in rows]
    # A merged cell repeats in every grid row it covers; drop the exact repeats.
    rows = [r for k, r in enumerate(rows) if any(r) and (k == 0 or r != rows[k - 1])]
    if not rows:
        return []
    ncol = max(len(r) for r in rows)
    rows = [r + [""] * (ncol - len(r)) for r in rows]

    header: list[str] | None = None
    pending: list[str] = []  # banner rows since the last data row
    title = caption
    # Find the header: first header-like row, plus one sub-header row under merged cells.
    i = 0
    while i < len(rows) and i < 6:
        b = _banner(rows[i], ncol)
        if b:
            pending.append(b)
            i += 1
            continue
        if _header_like(rows[i], ncol):
            header = rows[i]
            nxt = rows[i + 1] if i + 1 < len(rows) else None
            if (nxt and _banner(nxt, ncol) is None and any(nxt) and nxt != header
                    and all(not c or c == header[j] or _spans(header, j) for j, c in enumerate(nxt))):
                header = _merge_headers(header, rows[i + 1])
                i += 1
            i += 1
        break
    if header is None:
        i = 0
        pending = []
        prev = state.get("header")
        if prev and len(prev) == ncol:  # table continues from the previous page
            header = prev
            title = title or state.get("title", "")
            pending = list(state.get("section", []))
        else:
            header = [f"ستون {j + 1}" for j in range(ncol)]
    elif len(pending) > 1:
        title = " • ".join(x for x in (caption, *pending[:-1]) if x)
        pending = pending[-1:]
    elif not pending and caption:
        # A heading printed just above the grid names this table's section.
        pending, title = [caption], ""
    names = [h or f"ستون {j + 1}" for j, h in enumerate(header)]

    chunks: list[str] = []
    section: list[str] = list(pending)
    body: list[str] = []
    seen_data = False

    def flush():
        if not body:
            return
        head = [TABLE_PREFIX, f"محل: {where}"]
        if title:
            head.append(f"عنوان: {title}")
        if section:
            head.append(f"بخش: {' › '.join(section)}")
        real = [n for j, n in enumerate(names) if header[j]]
        head.append("ستون‌ها: " + " | ".join(real if len(real) >= 2 else names))
        part, size = [], 0
        for line in body:
            if part and size + len(line) > _CHUNK_CHARS:
                chunks.append("\n".join(head + part))
                part, size = [], 0
            part.append(line)
            size += len(line) + 1
        if part:
            chunks.append("\n".join(head + part))
        body.clear()

    after_banner = bool(section) and not seen_data
    for row in rows[i:]:
        b = _banner(row, ncol)
        if b:
            flush()
            if seen_data:
                section, seen_data = [], False
            section.append(b)
            after_banner = True
            continue
        # A new header inside the grid starts another table (two tables drawn touching):
        # it follows a banner, or it names columns the current header leaves empty.
        if row != header and _header_like(row, ncol) and (
                after_banner or sum(1 for a, c in zip(header, row) if c and not a) >= 2):
            flush()
            if not after_banner:
                section = []
            header, seen_data, after_banner = row, False, False
            names[:] = [h or f"ستون {j + 1}" for j, h in enumerate(header)]
            continue
        after_banner = False
        if sum(1 for a, c in zip(header, row) if c and a and c == a) >= max(2, len([c for c in row if c]) * 0.6):
            continue  # the header repeated mid-table
        # One value over several columns (a merged cell) is written once, with all its column names.
        cells, j = [], 0
        while j < ncol:
            k = j
            while k + 1 < ncol and row[k + 1] == row[j]:
                k += 1
            if row[j]:
                label = "/".join(dict.fromkeys(names[j:k + 1]))
                cells.append(f"{label}: {row[j]}")
            j = k + 1
        if cells:
            body.append("• " + " | ".join(cells))
            seen_data = True
    flush()
    state.update(header=header, title=title, section=section)
    return chunks


def _segments(page: pymupdf.Page) -> tuple[list[tuple[float, float, float]], list[tuple[float, float, float]]]:
    """Horizontal (y, x0, x1) and vertical (x, y0, y1) rule segments drawn on the page.

    Rules come as lines, hairline rectangles, or the edges of stroked boxes.
    Curves are ignored: they are handwriting, logos or decorations, not table rules.
    """
    hs, vs = [], []
    for d in page.get_drawings():
        stroked = "s" in (d.get("type") or "")
        for item in d.get("items", []):
            if item[0] == "l":
                a, b = item[1], item[2]
                if abs(a.y - b.y) < 1 and abs(a.x - b.x) > 2:
                    hs.append(((a.y + b.y) / 2, min(a.x, b.x), max(a.x, b.x)))
                elif abs(a.x - b.x) < 1 and abs(a.y - b.y) > 2:
                    vs.append(((a.x + b.x) / 2, min(a.y, b.y), max(a.y, b.y)))
            elif item[0] in ("re", "qu"):
                r = item[1].rect if item[0] == "qu" else item[1]
                if r.width <= 2.5 and r.height > 2:
                    vs.append(((r.x0 + r.x1) / 2, r.y0, r.y1))
                elif r.height <= 2.5 and r.width > 2:
                    hs.append(((r.y0 + r.y1) / 2, r.x0, r.x1))
                elif stroked and r.width > 2 and r.height > 2:
                    hs += [(r.y0, r.x0, r.x1), (r.y1, r.x0, r.x1)]
                    vs += [(r.x0, r.y0, r.y1), (r.x1, r.y0, r.y1)]
    return hs, vs


def _cluster(values: list[float], tol: float = 2.0) -> list[float]:
    out: list[list[float]] = []
    for v in sorted(values):
        if out and v - out[-1][-1] <= tol:
            out[-1].append(v)
        else:
            out.append([v])
    return [sum(g) / len(g) for g in out]


def _covered(spans: list[tuple[float, float]], a: float, b: float) -> bool:
    """True when the segments cover at least 80% of [a, b]."""
    total, cursor = 0.0, a
    for s0, s1 in sorted(spans):
        s0, s1 = max(s0, cursor), min(s1, b)
        if s1 > s0:
            total += s1 - s0
            cursor = s1
    return total >= 0.8 * (b - a)


def ruled_tables(page: pymupdf.Page, tol: float = 2.0) -> list[tuple[pymupdf.Rect, list[list[str]]]]:
    """Rebuild every ruled table from its drawn lines, merged cells included.

    Each cell's text is copied into every grid position the merged cell covers,
    so a value spanning two rows (shared units, a shared note) belongs to both.
    """
    hs, vs = _segments(page)
    if len(hs) < 2 or len(vs) < 2:
        return []
    items = [("h",) + h for h in hs] + [("v",) + v for v in vs]
    parent = list(range(len(items)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, (_k, y, x0, x1) in enumerate(items[:len(hs)]):
        for j in range(len(hs), len(items)):
            _k2, x, y0, y1 = items[j]
            if x0 - tol <= x <= x1 + tol and y0 - tol <= y <= y1 + tol:
                parent[find(i)] = find(j)
    groups: dict[int, list[int]] = {}
    for i in range(len(items)):
        groups.setdefault(find(i), []).append(i)

    chars = _raw_page_chars(page)
    tables = []
    for members in groups.values():
        H = [items[i][1:] for i in members if items[i][0] == "h"]
        V = [items[i][1:] for i in members if items[i][0] == "v"]
        xs, ys = _cluster([v[0] for v in V], tol), _cluster([h[0] for h in H], tol)
        if len(xs) < 3 or len(ys) < 3:
            continue
        def vborder(x, a, b):
            return _covered([(y0, y1) for vx, y0, y1 in V if abs(vx - x) <= tol], a, b)
        def hborder(y, a, b):
            return _covered([(x0, x1) for hy, x0, x1 in H if abs(hy - y) <= tol], a, b)
        nr, nc = len(ys) - 1, len(xs) - 1
        cell = list(range(nr * nc))
        def cfind(i):
            while cell[i] != i:
                cell[i] = cell[cell[i]]
                i = cell[i]
            return i
        for r in range(nr):
            for c in range(nc):
                if c + 1 < nc and not vborder(xs[c + 1], ys[r], ys[r + 1]):
                    cell[cfind(r * nc + c + 1)] = cfind(r * nc + c)
                if r + 1 < nr and not hborder(ys[r + 1], xs[c], xs[c + 1]):
                    cell[cfind((r + 1) * nc + c)] = cfind(r * nc + c)
        regions: dict[int, list[int]] = {}
        for i in range(nr * nc):
            regions.setdefault(cfind(i), []).append(i)
        text_of: dict[int, str] = {}
        for root, idxs in regions.items():
            rows_ = [i // nc for i in idxs]
            cols_ = [i % nc for i in idxs]
            box = (xs[min(cols_)], ys[min(rows_)], xs[max(cols_) + 1], ys[max(rows_) + 1])
            text_of[root] = _cell_text_from_chars(chars, box)
        grid = [[text_of[cfind(r * nc + c)] for c in range(nc)] for r in range(nr)]
        if sum(1 for row in grid for v in row if v) < 2:
            continue
        # Persian/Arabic tables read right to left: put the first column first.
        sample = " ".join(v for row in grid for v in row)
        if _fa_count(sample) > _latin_count(sample):
            grid = [row[::-1] for row in grid]
        tables.append((pymupdf.Rect(xs[0], ys[0], xs[-1], ys[-1]), grid))
    tables.sort(key=lambda t: (t[0].y0, -t[0].x1))
    return tables


def _detected_tables(page: pymupdf.Page) -> list[tuple[pymupdf.Rect, list[list[str]]]]:
    """Fallback for tables without full rules: PyMuPDF's own detector."""
    chars = _raw_page_chars(page)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            found = page.find_tables().tables
    except Exception:
        return []
    out = []
    for table in found:
        rows = [[_cell_text_from_chars(chars, cell) for cell in row.cells] for row in table.rows]
        if len(rows) >= 2 and max(len(r) for r in rows) >= 2:
            out.append((pymupdf.Rect(table.bbox), rows))
    return out


def extract_table_chunks(page: pymupdf.Page, state: dict | None = None, page_no: int | None = None,
                         areas: list | None = None) -> list[str]:
    """Convert every table on the page to chunks (ruled grid first, detector as fallback).

    The bounding boxes of tables that were converted are appended to ``areas`` so
    the page text can leave them out (their rows are already indexed, with structure).
    """
    state = {} if state is None else state
    chars = _raw_page_chars(page)
    if not chars:
        return []
    ruled = ruled_tables(page)
    tables = ruled or _detected_tables(page)
    blocks = page.get_text("blocks") or []
    chunks: list[str] = []
    for t_no, (bbox, rows) in enumerate(tables, start=1):
        x0, y0, x1, y1 = bbox
        # A short text line just above the table is its caption.
        others = [b for b, _rows in tables if b != bbox]
        above = [b for b in blocks if len(b) > 4 and y0 - 45 <= b[3] <= y0 + 1 and b[0] < x1 and b[2] > x0
                 and not any(pymupdf.Rect(b[:4]).intersects(o) for o in others)]
        caption = normalize_text(above[-1][4]) if above else ""
        caption = caption if 0 < len(caption) <= 120 else ""
        where = f"صفحه {page_no}، جدول {t_no}" if page_no else f"جدول {t_no}"
        made = table_chunks(rows, state, where, caption)
        if made and areas is not None:
            # Keep the flattened text as a fallback unless the cells captured nearly all of it.
            # A ruled grid reads every character inside it. For a detected table, keep the
            # flattened text as a fallback unless its cells hold nearly all of that text.
            inside = sum(1 for x, y, c in chars if x0 <= x <= x1 and y0 <= y <= y1 and not c.isspace())
            seen: set = set()
            captured = 0
            for r in rows:
                for v in r:
                    if v and v not in seen:
                        seen.add(v)
                        captured += len(re.sub(r"\s", "", v))
            if ruled or (inside and captured >= 0.85 * inside):
                areas.append(pymupdf.Rect(bbox))
        chunks += made
    return chunks


def text_outside(page: pymupdf.Page, areas: list) -> str:
    """Page text without the regions already captured as tables.

    Each text block is rebuilt from its characters in visual order, so mixed
    Persian/number lines read correctly ("30 واحد", not "واحد30").
    """
    chars = _raw_page_chars(page)
    keep = []
    for block in page.get_text("blocks", sort=True) or []:
        if len(block) < 5 or (len(block) > 6 and block[6] != 0):
            continue
        rect = pymupdf.Rect(block[:4])
        if any((rect & a).get_area() >= 0.6 * max(rect.get_area(), 1e-6) for a in areas or []):
            continue
        text = _block_text(chars, rect) or normalize_text(block[4])
        if text:
            keep.append(text)
    return normalize_text("\n".join(keep)) or ("" if areas else extract_page_text(page))


def _block_text(chars, rect: pymupdf.Rect) -> str:
    """Block text line by line, each line read in its own direction."""
    return _cell_text_from_chars(chars, (rect.x0 - 1.5, rect.y0 - 1.5, rect.x1 + 1.5, rect.y1 + 1.5), sep="\n")


def extract_pages_with_records(path: Path) -> list[tuple[str, list[str]]]:
    doc = pymupdf.open(path)
    try:
        state: dict = {}
        out = []
        for page_no, page in enumerate(doc, start=1):
            areas: list = []
            tables = extract_table_chunks(page, state, page_no, areas)
            out.append((text_outside(page, areas), tables))
        return out
    finally:
        doc.close()
