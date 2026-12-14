import tempfile
import unittest
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from recall.model import Memory, Request
from recall.engine import RecallEngine
from memory_v1.store import MemoryStore
from memory_v1.lifecycle import Lifecycle
from memory_v1.model import Observation

class Boundaries(unittest.TestCase):
    def fixture(self):
        now = datetime(2026, 1, 1, tzinfo=timezone.utc)
        topic = '\u4e9a\u7279\u5170\u8ba1\u5212'
        note = topic + '\u4f7f\u7528SQLite\u6570\u636e\u5e93'
        records = (Memory('a','chunk',note,entities=(topic,),event_at=now),
                   Memory('b','chunk',note,entities=(topic,),event_at=now,owner_id='other'))
        return records, Request('demo','\u8fd8\u8bb0\u5f97'+topic+'\u5417',now)

    def test_positive_recall_and_owner_isolation(self):
        records, request = self.fixture()
        result = RecallEngine(records).run(request)
        self.assertEqual([s.memory.id for s in result.selected], ['a'])
        self.assertIn(records[0].text, result.context)

    def test_usage_requires_acknowledgment(self):
        records, request = self.fixture()
        engine = RecallEngine(records)
        result = engine.run(request)
        events = tuple(s.event_key for s in result.selected)
        self.assertTrue(events)
        with self.assertRaises(ValueError):
            engine.confirm_usage(result, events)
        engine.acknowledge_injection(result)
        engine.confirm_usage(result, events)

    def test_foreign_database_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            db = root / 'foreign.db'
            with closing(sqlite3.connect(db)) as conn:
                conn.execute('CREATE TABLE foreign_data(id INTEGER)')
                conn.commit()
            with self.assertRaises(ValueError):
                MemoryStore(db, root)

    def test_pin_persistence_and_owner_isolation(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            db = root / 'memory.db'
            store = MemoryStore(db, root)
            try:
                o = Observation('demo','msg-1','Project Atlas uses SQLite.',datetime.now(timezone.utc),message_id=1)
                result = Lifecycle(store).pin_note(o,o.text,('Atlas',))
                self.assertEqual(result['status'],'created')
                self.assertEqual(len(store.all('demo')),1)
                self.assertEqual(len(store.all('other')),0)
            finally:
                store.close()
            store = MemoryStore(db,root)
            try:
                self.assertEqual(len(store.all('demo')),1)
            finally:
                store.close()
