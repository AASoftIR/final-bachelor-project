import sqlite3
import tempfile
import unittest
from pathlib import Path
from contextlib import closing
import migration


class MigrationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.src = Path(temp.name)/"old"
        self.home = Path(temp.name)/"runtime"
        (self.src/"data").mkdir(parents=True)
        (self.src/"pdfs").mkdir()
        self.name = "حذفیات.pdf"
        self.pdf = self.src/"pdfs"/self.name
        self.pdf.write_bytes(b"current")
        self.target = str(self.home/"pdfs"/self.name)
        self.db = self.src/"data"/"rag.db"
        with closing(sqlite3.connect(self.db)) as db, db:
            db.executescript("""
                CREATE TABLE documents(id INTEGER PRIMARY KEY,path TEXT UNIQUE,filename TEXT,sha256 TEXT,index_version INTEGER);
                CREATE TABLE chunks(id INTEGER PRIMARY KEY,document_id INTEGER REFERENCES documents(id));
                CREATE VIRTUAL TABLE chunks_fts USING fts5(chunk_id UNINDEXED,text);
            """)
            for i, path in enumerate(("/archive/"+self.name, str(self.pdf), self.target), 1):
                db.execute("INSERT INTO documents VALUES(?,?,?,?,4)",(i,path,self.name,migration.digest(self.pdf) if i==2 else "stale"))
                db.execute("INSERT INTO chunks VALUES(?,?)",(i,i))
                db.execute("INSERT INTO chunks_fts VALUES(?,?)",(str(i),"row"+str(i)))

    def test_occupied_target_and_backup(self):
        with closing(sqlite3.connect(self.db)) as db:
            with self.assertRaises(sqlite3.IntegrityError), db:
                db.execute("UPDATE documents SET path=? WHERE id=1",(self.target,))
        plan = migration.prepare(self.src,self.home)
        self.src.rename(self.home)
        migration.apply(self.home,plan)
        with closing(sqlite3.connect(self.home/"data/rag.db")) as db:
            self.assertEqual(db.execute("SELECT id,path FROM documents").fetchall(),[(2,self.target)])
            self.assertEqual(db.execute("SELECT * FROM chunks").fetchall(),[(2,2)])
            self.assertEqual(db.execute("SELECT text FROM chunks_fts").fetchall(),[("row2",)])
        with closing(sqlite3.connect(next((self.home/"data/backups").glob("*.sqlite3")))) as db:
            self.assertEqual(migration.rows(db),plan[0])
            self.assertEqual(db.execute("SELECT count(*) FROM chunks_fts").fetchone(),(3,))

    def test_changed_pdf_requires_reindex(self):
        self.pdf.write_bytes(b"new edition")
        plan = migration.prepare(self.src,self.home)
        self.src.rename(self.home)
        migration.apply(self.home,plan)
        with closing(sqlite3.connect(self.home/"data/rag.db")) as db:
            self.assertEqual(db.execute("SELECT index_version FROM documents").fetchall(),[(0,)])

    def test_sql_failure_rolls_back_every_table(self):
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute("""CREATE TRIGGER fail BEFORE UPDATE OF index_version ON documents
                        BEGIN SELECT RAISE(ABORT,'test failure'); END""")
        plan = migration.prepare(self.src,self.home)
        self.src.rename(self.home)
        with self.assertRaises(sqlite3.IntegrityError):
            migration.apply(self.home,plan)
        with closing(sqlite3.connect(self.home/"data/rag.db")) as db:
            self.assertEqual(migration.rows(db),plan[0])
            self.assertEqual(db.execute("SELECT count(*) FROM chunks_fts").fetchone(),(3,))
            self.assertEqual(db.execute("SELECT count(*) FROM chunks").fetchone(),(3,))
