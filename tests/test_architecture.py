"""Regression suite for state safety, curriculum accuracy, and DB lifecycle."""
from __future__ import annotations

import asyncio
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pymupdf
from fastapi import UploadFile

import api
import rag
class DocumentSafetyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.pdf_dir = self.root / 'pdfs'
        self.pdf_dir.mkdir()
        self.db_path = self.root / 'data' / 'rag.db'
        self.db_path.parent.mkdir()
        self.prev_pdf_dir = api.PDF_DIR
        self.prev_db = rag.DB_PATH
        api.PDF_DIR = rag.PDF_DIR = self.pdf_dir
        rag.DB_PATH = self.db_path
        self.addCleanup(setattr, api, 'PDF_DIR', self.prev_pdf_dir)
        self.addCleanup(setattr, rag, 'PDF_DIR', self.prev_pdf_dir)
        self.addCleanup(setattr, rag, 'DB_PATH', self.prev_db)
        with rag.db() as conn:
            conn.execute("INSERT INTO documents(path,filename,sha256,page_count,index_version) VALUES(?,?,?,?,?)",
                         (str(self.pdf_dir/'plan.pdf'), 'plan.pdf', 'old', 1, rag.INDEX_VERSION))

    def pdf_bytes(self, text):
        with pymupdf.open() as doc:
            page = doc.new_page()
            page.insert_text((60, 60), text)
            return doc.tobytes()

    def test_failed_overwrite_restores_previous_file_and_index(self):
        original = self.pdf_bytes('old PDF content')
        path = self.pdf_dir/'plan.pdf'
        path.write_bytes(original)
        replacement = self.pdf_bytes('new PDF content')
        uploaded = UploadFile(filename='plan.pdf', file=io.BytesIO(replacement))
        with patch.object(api,'index_pdf', side_effect=RuntimeError('embedding failed')):
            with patch.object(api.logger, 'exception'):
                result = asyncio.run(api.upload_documents(files=[uploaded],index_now=True,overwrite=True))
        self.assertFalse(result['ok'])
        self.assertEqual(path.read_bytes(), original)
        self.assertEqual(list(self.pdf_dir.iterdir()), [path])
        with rag.db() as conn:
            self.assertEqual(conn.execute('SELECT sha256 FROM documents WHERE filename=?',('plan.pdf',)).fetchone()[0], 'old')

    def test_stale_index_with_moved_path_is_rebuilt(self):
        path = self.pdf_dir/'book.pdf'
        path.write_bytes(self.pdf_bytes('project management basics'))
        with rag.db() as conn:
            conn.execute("INSERT INTO documents(path,filename,sha256,page_count,index_version) VALUES(?,?,?,?,?)",
                         ('/old/install/pdfs/book.pdf', 'book.pdf', 'x', 1, rag.INDEX_VERSION-1))
        with patch.object(rag, 'embed_passages', side_effect=lambda rows: np.ones((len(rows),3), dtype=np.float32)):
            self.assertEqual(rag.refresh_outdated_indexes(), 1)
        with rag.db() as conn:
            row = conn.execute("SELECT path,index_version FROM documents WHERE filename='book.pdf'").fetchone()
        self.assertEqual(row['path'], str(path.resolve()))
        self.assertEqual(row['index_version'], rag.INDEX_VERSION)
        rag.invalidate_search_cache()

    def test_connections_are_closed_after_context(self):
        with rag.db() as conn:
            conn.execute('SELECT 1').fetchone()
        with self.assertRaises(Exception):
            conn.execute('SELECT 1').fetchone()

    def test_failed_db_transaction_rolls_back(self):
        with self.assertRaises(RuntimeError):
            with rag.db() as conn:
                conn.execute("INSERT INTO documents(path,filename,sha256,page_count,index_version) VALUES(?,?,?,?,?)",
                             ('dummy', 'dummy.pdf', 'abc', 1, rag.INDEX_VERSION))
                raise RuntimeError('roll back')
        with rag.db() as conn:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM documents WHERE path='dummy'").fetchone()[0],0)


class RetrievalScalingTests(unittest.TestCase):
    def test_only_candidate_chunks_have_lexical_scoring(self):
        from unittest.mock import patch
        total = 4000
        ids = np.arange(1, total+1, dtype=np.int64)
        idx = rag.SearchIndex(
            ids=ids, documents=['plan.pdf']*total,
            pages=np.arange(total, dtype=np.int32)+1,
            texts=['داده های علمی مرتبط با درس']*total,
            normalized=['داده های علمی مرتبط با درس']*total,
            embeddings=np.zeros((total,4), dtype=np.float32),
            id_positions={int(cid): p for p,cid in enumerate(ids)},
        )
        # Prevent DB/LLM access; count text coverage calculations only.
        old = rag._INDEX_CACHE
        rag._INDEX_CACHE = idx
        try:
            with patch.object(rag,'_fts_ranks',return_value={}):
                with patch.object(rag,'embed_query',return_value=np.ones((4,),dtype=np.float32)):
                    with patch.object(rag,'db') as connection:
                        connection.return_value.__enter__.return_value = object()
                        with patch.object(rag,'_coverage',wraps=rag._coverage) as coverage:
                            rag.search('درباره برنامه درسی دانشگاه',top_k=4)
                            self.assertLess(coverage.call_count, 400)
        finally:
            rag._INDEX_CACHE = old


class FeedbackPersistenceTests(unittest.TestCase):
    def test_feedback_is_local_jsonl(self):
        with tempfile.TemporaryDirectory() as folder:
            output=Path(folder)/'local-feedback.jsonl'
            body=api.AnswerFeedback(question='پیش نیاز چیست؟',answer='مدارهای منطقی',rating='bad',
                                    note='منبع مورد تردید',sources=[{'document':'plan.pdf','page':2}])
            with patch.object(api,'_FEEDBACK_FILE',output):
                payload=asyncio.run(api.save_answer_feedback(body))
            self.assertTrue(payload['stored_locally'])
            import json
            entry=json.loads(output.read_text(encoding='utf-8').strip())
            self.assertEqual(entry['rating'],'bad')
            self.assertEqual(entry['sources'][0]['page'],2)


class ExtractedPdfContractTests(unittest.TestCase):
    """Optional real-file fixture: SANDYAR_TEST_PLAN_PDF=..."""
    @unittest.skipUnless(os.getenv('SANDYAR_TEST_PLAN_PDF'), 'set SANDYAR_TEST_PLAN_PDF for real-PDF regression')
    def test_architecture_row_against_original_pdf(self):
        records = rag.extract_pages_with_records(Path(os.environ['SANDYAR_TEST_PLAN_PDF']))
        page_2 = records[1][1]
        line = next(l for c in page_2 for l in c.splitlines() if "معماری کامپیوتر" in l and "1322006" in l)
        self.assertIn("مدارهای منطقی", line)
        self.assertIn("آزمایشگاه معماری کامپیوتر", line)


if __name__ == '__main__':
    unittest.main()
