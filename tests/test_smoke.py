import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from recall.model import Memory, Request
from recall.engine import RecallEngine
from memory_v1.store import MemoryStore
from memory_v1.service import MemoryV1

class SmokeTests(unittest.TestCase):
    def test_recall_empty(self):
        now = datetime.now(timezone.utc)
        result = RecallEngine(()).run(Request("demo", "hello", now))
        self.assertEqual(result.selected, ())
        self.assertEqual(result.context, "")

    def test_recall_budget(self):
        now = datetime.now(timezone.utc)
        records = (Memory("demo-1", "chunk", "Project Atlas uses a local database.", event_at=now),)
        result = RecallEngine(records, max_chars=180).run(Request("demo", "Project Atlas", now))
        self.assertLessEqual(len(result.context), 180)
        self.assertTrue(all(s.memory.owner_id == "local" for s in result.selected))

    def test_isolated_sqlite(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            store = MemoryStore(root / "test.sqlite3", root)
            try:
                self.assertEqual(list(store.all("synthetic-user")), [])
                service = MemoryV1(store)
                self.assertEqual(list(service.facts("synthetic-user")), [])
            finally:
                store.close()

if __name__ == "__main__":
    unittest.main()
