"""Synthetic Chinese recall example; run from repository root."""
from datetime import datetime, timezone
from recall.model import Memory, Request
from recall.engine import RecallEngine

def main():
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    topic = "\u4e9a\u7279\u5170\u8ba1\u5212"
    note = topic + "\u4f7f\u7528SQLite\u6570\u636e\u5e93"
    record = Memory("example-1", "chunk", note, entities=(topic,), event_at=now)
    engine = RecallEngine((record,), max_chars=400)
    request = Request("demo", "\u8fd8\u8bb0\u5f97" + topic + "\u5417", now)
    result = engine.run(request)
    assert result.selected, "Expected a grounded memory"
    print(result.context)
    engine.finish_request(request)

if __name__ == "__main__":
    main()
