"""Small, local checks for the real PDF extraction and runtime package."""
import json
import tempfile
import unittest
from pathlib import Path

import pymupdf

from rag import chunk_text, extract_pages

ROOT = Path(__file__).resolve().parents[1]


class DocumentPipelineTests(unittest.TestCase):
    def test_two_page_pdf_preserves_page_boundaries(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixture.pdf"
            doc = pymupdf.open()
            for sentence in ("First page: computer architecture.", "Second page: data retrieval."):
                page = doc.new_page()
                page.insert_text((70, 70), sentence)
            doc.save(path)
            doc.close()
            pages = extract_pages(path)
            self.assertEqual(len(pages), 2)
            self.assertIn("computer architecture", pages[0])
            self.assertNotIn("data retrieval", pages[0])
            self.assertIn("data retrieval", pages[1])

    def test_chunking_respects_nonempty_input(self):
        self.assertEqual(chunk_text("   "), [])
        output = chunk_text("الف ب پ ت ث ج چ ح خ د ذ ر ز ژ س ش ص ض ط ظ", size=18, overlap=3)
        self.assertGreater(len(output), 1)
        self.assertTrue(all(0 < len(s) <= 18 for s in output))

    def test_webhook_matches_configuration(self):
        with (ROOT / "app/workflow.json").open(encoding="utf-8") as file:
            flow = json.load(file)
        triggers = [n for n in flow["nodes"] if n["type"] == "n8n-nodes-base.webhook"]
        self.assertEqual(len(triggers), 1)
        self.assertEqual(triggers[0]["parameters"]["path"], "sandyar-voice-ask")
        self.assertTrue(any(n["type"] == "n8n-nodes-base.httpRequest" for n in flow["nodes"]))


if __name__ == "__main__":
    unittest.main()

import os
import rag
import shutil
import numpy as np
from unittest.mock import patch
from core import prompts

class EvidenceTests(unittest.TestCase):
    @unittest.skipUnless(os.getenv("SANDYAR_TEST_REPORT"),"requires local course resources report")
    def test_real_report_scope(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory=Path(tmp)
            self.addCleanup(rag.invalidate_search_cache)
            rag.invalidate_search_cache()
            self.enterContext(patch.object(rag,"PDF_DIR",directory))
            self.enterContext(patch.object(rag,"DB_PATH",directory/"test.db"))
            self.enterContext(patch.object(rag,"embed_passages",side_effect=lambda rows:np.ones((len(rows),3),dtype=np.float32)))
            self.enterContext(patch.object(rag,"embed_query",side_effect=OSError))
            for key in ("SANDYAR_TEST_REPORT","SANDYAR_TEST_PLAN_PDF"):
                if not os.getenv(key):continue
                source=Path(os.environ[key])
                target=directory/source.name
                shutil.copyfile(source,target)
                rag.index_pdf(target)
            idx=rag.search_index()
            q="برای درس مدارهای الکتریکی و الکترونیکی چه فصل‌هایی را باید بخوانم؟"
            for selected in (None, "حذفیات.pdf"):
                hits,_=rag.evidence(q,5,selected)
                self.assertEqual(prompts.messages(q,hits,"documents")[-1]["content"],q)
                from core.pdf_extract import _ascii_digits
                relevant=_ascii_digits("\n".join(h.text for h in hits if h.document=="حذفیات.pdf" and h.page==5))
                for term in ("مدارهای الکتریکی 1","مبانی الکترونیک جلد1","به جزء روابط","1، 2، 3، 4 و 5 مطالعه شود"):
                    self.assertIn(term,relevant)
                if selected:
                    self.assertTrue(all(h.document==selected for h in hits))
                    context="\n".join(h.text for h in hits)
                    self.assertTrue(all(t in context for d,t in zip(idx.documents,idx.texts) if d==selected))

    def test_unknown_document_fails_closed(self):
        with self.assertRaisesRegex(RuntimeError,"MISSING_DOCUMENT"):
            rag.choose_sources("question",type("Index",(),{"documents":["a.pdf"]}),"b.pdf")


class GenericTableTests(unittest.TestCase):
    """The table reader must work from grid structure alone, for any layout or language."""

    def chunks(self, rows, state=None, caption=""):
        from core.pdf_extract import table_chunks
        return table_chunks(rows, {} if state is None else state, "صفحه 1، جدول 1", caption)

    def test_banner_sections_apply_to_rows_below(self):
        header = ["نوع درس", "پیش نیاز", "واحد عملی", "واحد نظری", "نام درس", "کد درس", "ردیف"]
        rows = [
            ["برنامه ترمی مهندسی کامپیوتر مخصوص ورودی‌های ۹۷ و بعد"] * 7,
            ["ترم اول", "", "", "", "", "", ""],
            header,
            ["اصلی", "کارگاه مبانی (هم نیاز)", "", "۳", "مبانی کامپیوتر", "۱۳۲۲۰۸۷", "۱"],
            ["عمومی", "فقط یک عنوان اخذ شود", "", "۲", "تفسیر قرآن تفسیر نهج البلاغه", "۱۲۲۳۰۲۸ ۱۲۲۳۰۳۹", "۶"],
            ["", "", "", "۱۶", "جمع واحد", "", ""],
            ["ترم دوم", "", "", "", "", "", ""],
            header,
            ["پایه", "ریاضی عمومی ۱", "", "۳", "ریاضی عمومی ۲", "۱۱۱۱۱۰۰", "۴"],
        ]
        out = self.chunks(rows)
        first = next(c for c in out if "بخش: ترم اول" in c)
        second = next(c for c in out if "بخش: ترم دوم" in c)
        self.assertIn("عنوان: برنامه ترمی", first)
        self.assertIn("نام درس: مبانی کامپیوتر | کد درس: 1322087", first)
        self.assertIn("کد درس: 1223028 1223039", first)   # alternatives stay in their own row
        self.assertIn("جمع واحد", first)
        self.assertNotIn("ریاضی عمومی 2", first)
        self.assertIn("نام درس: ریاضی عمومی 2", second)
        self.assertNotIn("ستون‌ها: نوع درس | پیش نیاز | واحد عملی | واحد نظری | نام درس | کد درس | ردیف\n• نوع درس: نوع درس", second)

    def test_english_table_and_two_row_header(self):
        rows = [
            ["Product", "Price", "", "Stock"],
            ["", "2024", "2025", ""],
            ["Widget", "10", "12", "300"],
            ["Gadget", "7.5", "8", "0"],
        ]
        out = self.chunks(rows)[0]
        self.assertIn("ستون‌ها: Product | Price 2024 | Price 2025 | Stock", out)
        self.assertIn("• Product: Widget | Price 2024: 10 | Price 2025: 12 | Stock: 300", out)

    def test_table_continuing_on_next_page_keeps_header_and_section(self):
        state = {}
        self.chunks([["Section A"] * 3, ["Name", "Qty", "Note"], ["a", "1", "x"]], state)
        cont = self.chunks([["b", "2", "y"], ["c", "3", "z"]], state)[0]
        self.assertIn("ستون‌ها: Name | Qty | Note", cont)
        self.assertIn("• Name: b | Qty: 2 | Note: y", cont)

    def test_headerless_table_gets_numbered_columns(self):
        out = self.chunks([["1", "2", "3"], ["4", "5", "6"]])[0]
        self.assertIn("• ستون 1: 1 | ستون 2: 2 | ستون 3: 3", out)

    def test_long_section_splits_and_repeats_context(self):
        rows = [["Part 9"] * 3, ["Name", "Qty", "Note"]] + [[f"item{i}", str(i), "n" * 80] for i in range(60)]
        out = self.chunks(rows)
        self.assertGreater(len(out), 1)
        self.assertTrue(all("بخش: Part 9" in c and "ستون‌ها: Name | Qty | Note" in c for c in out))


class TablePdfEndToEnd(unittest.TestCase):
    """A real PDF grid -> index -> retrieval, without any format-specific code."""

    def make_pdf(self, path):
        doc = pymupdf.open(); page = doc.new_page()
        xs = [50, 150, 330, 410, 500]; state = {"y": 60}
        def row(cells):
            y = state["y"]
            if isinstance(cells, str):
                page.draw_rect(pymupdf.Rect(xs[0], y, xs[-1], y + 22)); page.insert_text((xs[0] + 4, y + 15), cells, fontsize=9)
            else:
                for j, c in enumerate(cells):
                    page.draw_rect(pymupdf.Rect(xs[j], y, xs[j + 1], y + 22)); page.insert_text((xs[j] + 4, y + 15), c, fontsize=9)
            state["y"] += 22
        page.insert_text((50, 50), "Course plan, Computer Engineering", fontsize=11)
        for cells in ("Semester 1", ["Code", "Course", "Units", "Type"], ["1322087", "Intro to Programming", "3", "Core"],
                      ["1111099", "Calculus 1", "3", "Basic"], "Semester 2", ["Code", "Course", "Units", "Type"],
                      ["1111100", "Calculus 2", "3", "Basic"]):
            row(cells)
        doc.save(path); doc.close()

    def test_section_question_gets_that_section_only(self):
        import rag
        from unittest.mock import patch
        import numpy as np
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            self.addCleanup(rag.invalidate_search_cache)
            with (patch.object(rag, "PDF_DIR", d), patch.object(rag, "DB_PATH", d / "t.db"),
                  patch.object(rag, "embed_passages", side_effect=lambda rows: np.ones((len(rows), 3), dtype=np.float32)),
                  patch.object(rag, "embed_query", side_effect=OSError)):
                self.make_pdf(d / "plan.pdf")
                rag.invalidate_search_cache()
                rag.index_pdf(d / "plan.pdf")
                for q in ("which courses are in semester one?", "list semester 1 courses"):
                    hits, _ = rag.evidence(q, 5)
                    text = "\n".join(h.text for h in hits)
                    self.assertIn("Course: Intro to Programming", text, q)
                    self.assertIn("Course: Calculus 1 ", text + " ", q)
                    self.assertNotIn("Calculus 2", text, q)
