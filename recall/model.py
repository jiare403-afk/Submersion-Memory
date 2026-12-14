from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal

Source = Literal["chunk", "ob", "summary", "anchor"]
Channel = Literal["chunk", "auto_breath", "ob_recall", "vector", "summary", "anchor"]


@dataclass(frozen=True)
class Memory:
    id: str
    source: Source
    text: str
    event_id: str = ""
    entities: tuple[str, ...] = ()
    source_refs: tuple[str, ...] = ()
    event_at: datetime | None = None
    status: str = "active"
    kind: str = "event"
    role: str = "user"
    provenance: str = "observed"
    session_id: int = 1
    end_message_id: int = 0
    strength: float = 1.0
    importance: float = 0.5
    pinned: bool = False
    owner_id: str = "local"


@dataclass(frozen=True)
class Turn:
    role: str
    text: str
    message_id: int
    at: datetime
    provenance: str = "observed"


REQUEST_ROUTES = frozenset({'send', 'retry', 'edit', 'call_connected', 'call_silence'})


@dataclass(frozen=True)
class Request:
    id: str
    text: str
    now: datetime
    turns: tuple[Turn, ...] = ()
    session_id: int = 1
    cutoff: int = 10000
    route: str = "send"
    summary_ids: tuple[str, ...] = ()
    anchor_ids: tuple[str, ...] = ()
    visible_refs: tuple[str, ...] = ()
    owner_id: str = "local"


@dataclass(frozen=True)
class Plan:
    mode: str
    anchors: tuple[str, ...]
    weak_cues: tuple[str, ...]
    explicit: bool
    search_history: bool
    inherited: bool = False
    year: int | None = None
    month: int | None = None
    reason: str = ""
    quote_required: bool = False


@dataclass(frozen=True)
class Candidate:
    memory_id: str
    channel: str
    raw_score: float
    rank: int
    rerank_score: float | None = None


@dataclass(frozen=True)
class Decision:
    candidate: Candidate
    admitted: bool
    reason: str
    coverage: float = 0.0
    evidence: tuple[str, ...] = ()


@dataclass(frozen=True)
class Selected:
    event_key: str
    memory: Memory
    record_ids: tuple[str, ...]
    sources: tuple[str, ...]
    coverage: float
    fused_score: float


@dataclass(frozen=True)
class Result:
    request_id: str
    plan: Plan
    candidates: tuple[Candidate, ...]
    decisions: tuple[Decision, ...]
    selected: tuple[Selected, ...]
    continuity: tuple[Turn, ...]
    context: str
    _ticket: object = field(repr=False, compare=False)
