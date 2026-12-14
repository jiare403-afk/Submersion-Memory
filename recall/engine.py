from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from threading import RLock
from functools import wraps
import math


def synchronized(method):
    @wraps(method)
    def call(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)
    return call
from datetime import datetime, timedelta
import html
from types import MappingProxyType

from .model import REQUEST_ROUTES, Candidate, Decision, Memory, Plan, Request, Result, Selected
from .planner import plan_context
from .signals import PhraseIndex, fingerprint

CHANNELS = frozenset({"chunk", "auto_breath", "ob_recall", "vector", "summary", "anchor"})
SOURCE_QUALITY = {"ob": 4, "chunk": 3, "summary": 2, "anchor": 1}


class UsageLedger:
    """In-memory fixture state. Retrieval cannot call this object's mutation API."""

    def __init__(self, cooldown_seconds: int = 900):
        self._lock = RLock()
        self.cooldown = timedelta(seconds=cooldown_seconds)
        self.exposures: dict[str, datetime] = {}
        self.usage: dict[str, int] = {}
        self.touches: list[str] = []
        self.ripples: list[str] = []  # Intentionally unused: no inferred temporal ripple.
        self._exposure_acks: set[tuple[str, str]] = set()
        self._usage_acks: set[tuple[str, str]] = set()

    @synchronized
    def cooling(self, event_key: str, now: datetime) -> bool:
        previous = self.exposures.get(event_key)
        return previous is not None and timedelta(0) <= now - previous < self.cooldown

    @synchronized
    def acknowledge(self, request_id: str, event_key: str, now: datetime) -> None:
        key = request_id, event_key
        if key not in self._exposure_acks:
            self.exposures[event_key] = max(now, self.exposures.get(event_key, now))
            self._exposure_acks.add(key)

    @synchronized
    def confirm(self, request_id: str, event_key: str) -> None:
        key = request_id, event_key
        if key not in self._usage_acks:
            self.usage[event_key] = self.usage.get(event_key, 0) + 1
            self.touches.append(event_key)
            self._usage_acks.add(key)


def request_key(request):
    return (request.owner_id, request.session_id, request.id)


def scoped_event(request, key):
    return key if request.owner_id == "local" else (request.owner_id, key)


def event_key(record: Memory) -> str:
    if record.event_id:
        return record.event_id
    if record.source_refs:
        return "refs:" + "|".join(sorted(record.source_refs))
    return "text:" + fingerprint(record.text) + (":" + record.event_at.isoformat() if record.event_at else "")


class RecallGate:
    def __init__(self, index: PhraseIndex, ledger: UsageLedger):
        self.index, self.ledger = index, ledger

    def decide(self, request: Request, plan: Plan, candidate: Candidate, allowed_sources=None) -> Decision:
        record = self.index.records.get(candidate.memory_id)

        def reject(reason: str) -> Decision:
            return Decision(candidate, False, reason)

        if candidate.channel not in CHANNELS:
            return reject("unknown_channel")
        if record is None:
            return reject("unknown_record")
        if record.source not in SOURCE_QUALITY:
            return reject("unknown_source")
        binding = {"chunk": {"chunk"}, "auto_breath": {"ob"}, "ob_recall": {"ob"},
                   "vector": {"ob", "chunk"}, "summary": {"summary"}, "anchor": {"anchor"}}
        if record.source not in binding[candidate.channel]:
            return reject("channel_source_mismatch")
        if allowed_sources is not None and record.source not in allowed_sources:
            return reject("entry_source_mismatch")
        if record.owner_id != request.owner_id:
            return reject("owner_mismatch")
        if record.status not in {"active", "archived", "resolved", "digested"}:
            return reject("ineligible_state")
        if record.provenance != "observed":
            return reject("unsupported_provenance")
        if not plan.search_history:
            return reject("no_current_event_intent")
        if record.status in {"hidden", "suppressed", "superseded", "sensitive", "invalid"}:
            return reject("ineligible_state")
        if record.status in {"archived", "resolved", "digested"} and not plan.explicit:
            return reject("historical_state_requires_request")
        if record.kind == "feel" and not plan.explicit:
            return reject("feel_requires_request")
        if record.provenance in {"assistant_history_quote", "inferred", "unverified"}:
            return reject("unsupported_provenance")
        if record.source in {"summary", "anchor"} and not record.source_refs:
            return reject("context_without_evidence_refs")
        if not record.event_id:
            known_events = {r.event_id for r in self.index.records.values()
                            if r.event_id and set(r.source_refs) & set(record.source_refs)}
            if len(known_events) > 1:
                return reject("multi_event_evidence_requires_split")
        if record.session_id == request.session_id and record.end_message_id > request.cutoff:
            return reject("after_message_cutoff")
        if set(record.source_refs) & set(request.visible_refs):
            return reject("already_visible")
        if plan.year is not None and (record.event_at is None or record.event_at.year != plan.year):
            return reject("year_mismatch")
        if plan.month is not None and (record.event_at is None or record.event_at.month != plan.month):
            return reject("month_mismatch")
        evidence = tuple(a for a in plan.anchors if a in self.index.record_anchors[record.id])
        if not evidence:
            return reject("no_grounded_event_overlap")
        total_weight = sum(self.index.weight(a) for a in plan.anchors)
        coverage = sum(self.index.weight(a) for a in evidence) / max(total_weight, 0.001)
        specific_query = [a for a in plan.anchors if self.index.specific(a)]
        specific_hits = [a for a in evidence if self.index.specific(a)]
        weak_overlap = set(plan.weak_cues) & set(self.index.weak(record.text))
        # Weak cues may disambiguate an explicit event request but never admit alone.
        quote_event = plan.quote_required and bool(weak_overlap) and bool(evidence)
        if plan.quote_required and not weak_overlap:
            return reject("requested_quote_mismatch")
        if len(specific_query) >= 2 and len(specific_hits) < 2:
            return reject("insufficient_independent_specific_cues")
        strong_entity = any(self.index.distinctive(a) for a in specific_hits)
        multi_evidence = len(evidence) >= 2 and bool(specific_hits)
        if coverage < 0.70 or not (strong_entity or multi_evidence or quote_event):
            return reject("insufficient_event_evidence")
        if self.ledger.cooling(scoped_event(request, event_key(record)), request.now) and not plan.explicit:
            return reject("repeat_exposure_cooldown")
        return Decision(candidate, True, "grounded_event", coverage, evidence)


class LocalRetriever:
    """Side-effect-free adapters over an immutable SYNTHETIC corpus.

    No MCP client, model client, production DB, or network connection exists here.
    The vector channel is supplied as frozen/adversarial candidates by callers.
    """

    def __init__(self, index: PhraseIndex):
        self.index = index

    def retrieve(self, request: Request, plan: Plan, origin: str = "auto_breath", query_anchors=None, query_weak=None) -> tuple[Candidate, ...]:
        candidates: list[Candidate] = []
        sources = {"auto_breath": (("ob", "auto_breath"),),
                   "ob_recall": (("ob", "ob_recall"),), "chunks": (("chunk", "chunk"),),
                   "aggregate": (("chunk", "chunk"), ("ob", "auto_breath"))}
        anchors = plan.anchors if query_anchors is None else query_anchors
        weak = plan.weak_cues if query_weak is None else query_weak
        for source, channel in sources[origin]:
            scored = []
            if plan.search_history:
                for r in self.index.records.values():
                    if r.source != source or r.owner_id != request.owner_id:
                        continue
                    if query_anchors is not None and not set(anchors) <= set(self.index.record_anchors[r.id]):
                        continue
                    if query_weak and not set(query_weak) <= set(self.index.weak(r.text)):
                        continue
                    score = self.index.bm25(anchors, r.id)
                    if score <= 0:
                        continue
                    if set(weak) & set(self.index.weak(r.text)):
                        score += 0.15
                    rerank = score * (0.97 + 0.03 * max(0, min(1, r.strength)))
                    scored.append((r.id, score, rerank))
            scored.sort(key=lambda row: (-row[2], row[0]))
            candidates.extend(Candidate(mid, channel, score, rank, rerank)
                              for rank, (mid, score, rerank) in enumerate(scored[:30], 1))
        # Current summaries/anchors are candidates even on low-information turns.
        # Thus they exercise the SAME Gate rather than a bypass.
        for ids, channel in (((request.summary_ids, "summary"), (request.anchor_ids, "anchor")) if origin == "aggregate" else ()):
            candidates.extend(Candidate(mid, channel, 1.0, rank)
                              for rank, mid in enumerate(ids, 1))
        return tuple(candidates)


class RecallEngine:
    def __init__(self, records: tuple[Memory, ...], ledger: UsageLedger | None = None,
                 max_events: int = 2, max_chars: int = 1800, max_requests: int = 4096, planner=None, index=None, atomic_blocks=False):
        if max_events < 0 or max_chars < 0 or max_requests < 1:
            raise ValueError("Invalid capacity")
        self._lock = RLock()
        self.max_requests = max_requests
        self.planner = planner if planner is not None else plan_context
        self.atomic_blocks = atomic_blocks
        self._requests = {}
        self._closed = set()
        self._acknowledged = set()
        self.index = index if index is not None else PhraseIndex(records)
        self.ledger = ledger if ledger is not None else UsageLedger()
        if not isinstance(self.index.records,MappingProxyType):self.index.records = MappingProxyType(self.index.records)
        self.gate = RecallGate(self.index, self.ledger)
        self.retriever = LocalRetriever(self.index)
        self.max_events, self.max_chars = max_events, max_chars
        self._issued: dict[object, tuple[Result, Request]] = {}
        self._tool_counts: dict[tuple, int] = defaultdict(int)

    @staticmethod
    def _ranks(candidates: tuple[Candidate, ...]) -> tuple[Candidate, ...]:
        groups: dict[str, list[Candidate]] = defaultdict(list)
        for c in candidates:
            if not math.isfinite(c.raw_score) or (c.rerank_score is not None and not math.isfinite(c.rerank_score)):
                continue
            groups[c.channel].append(c)
        ranked = []
        for channel, members in groups.items():
            # A provider's rerank score controls its own ordering. Raw scores
            # from different channels are never compared.
            members.sort(key=lambda c: (
                0 if c.rerank_score is not None else 1,
                -(c.rerank_score or 0.0) if c.rerank_score is not None else c.rank,
                c.rank, c.memory_id,
            ))
            seen = set()
            for c in members:
                if c.memory_id in seen:
                    continue
                seen.add(c.memory_id)
                ranked.append(Candidate(c.memory_id, channel, c.raw_score, len(seen), c.rerank_score))
        return tuple(ranked)

    def _groups(self, admitted: list[Decision]) -> list[list[Decision]]:
        # Conservative union: event ID, source refs, then exact normalized body.
        # Distinct known event IDs are NEVER collapsed by place or date alone.
        groups: list[list[Decision]] = []
        for d in admitted:
            r = self.index.records[d.candidate.memory_id]
            matching = []
            for i, group in enumerate(groups):
                for other in group:
                    o = self.index.records[other.candidate.memory_id]
                    if r.event_id and o.event_id and r.event_id != o.event_id:
                        continue
                    if ((r.event_id and r.event_id == o.event_id) or
                        (set(r.source_refs) & set(o.source_refs)) or
                        ((r.event_at == o.event_at) and fingerprint(r.text) == fingerprint(o.text))):
                        matching.append(i)
                        break
            if not matching:
                groups.append([d])
            else:
                first = matching[0]
                groups[first].append(d)
                for i in reversed(matching[1:]):
                    groups[first].extend(groups.pop(i))
        return groups

    def _select(self, decisions: tuple[Decision, ...]) -> list[Selected]:
        selected = []
        for group in self._groups([d for d in decisions if d.admitted]):
            records = {d.candidate.memory_id: self.index.records[d.candidate.memory_id] for d in group}
            families: dict[str, float] = {}
            for d in group:
                family = "ob" if d.candidate.channel in {"auto_breath", "ob_recall"} else d.candidate.channel
                families[family] = max(families.get(family, 0.0), 1.0 / (60 + d.candidate.rank))
            primary = max(records.values(), key=lambda r: (SOURCE_QUALITY[r.source], r.id))
            selected.append(Selected(
                event_key(primary), primary, tuple(sorted(records)),
                tuple(sorted({r.source for r in records.values()})),
                max(d.coverage for d in group), sum(families.values()),
            ))
        # Keep full floating-point RRF; never re-sort by int(raw_score) or ID age.
        selected.sort(key=lambda s: (-s.coverage, -s.fused_score, s.event_key))
        return selected[:self.max_events]

    def _render(self, selected: list[Selected]) -> tuple[tuple[Selected, ...], str]:
        lines = ["[Historical Memory Context]"]
        rendered = []
        for s in selected:
            stamp = s.memory.event_at.isoformat() if s.memory.event_at else "unknown"
            prefix = (f'<memory event="{html.escape(s.event_key, quote=True)}" '
                      f'at="{stamp}" source="{s.memory.source}">')
            suffix = "</memory>"
            remaining = self.max_chars - len("\n".join(lines)) - len(prefix) - len(suffix) - 2
            if remaining < 80:
                break
            text = html.escape(s.memory.text)
            if len(text) > remaining:
                if self.atomic_blocks:
                    # V1: never lose a correction, negation or resolution at
                    # the end of a record merely to fit the context budget.
                    continue
                # Escape complete characters first; don't split an HTML entity.
                low, high = 0, len(s.memory.text)
                while low < high:
                    middle = (low + high + 1) // 2
                    if len(html.escape(s.memory.text[:middle]) + "…") <= remaining:
                        low = middle
                    else:
                        high = middle - 1
                text = html.escape(s.memory.text[:low]) + "…"
            lines.append(prefix + text + suffix)
            rendered.append(s)
        return tuple(rendered), "\n".join(lines) if rendered else ""

    def _bind(self, request):
        key = (request.owner_id, request.session_id, request.id)
        if key in self._closed:
            raise ValueError("Request lifecycle closed")
        effective = replace(request, turns=tuple(t for t in request.turns if t.message_id <= request.cutoff and 0 <= (request.now - t.at).total_seconds() <= 1800))
        if key in self._requests and self._requests[key] != effective:
            raise ValueError("Request identity reused with different input")
        if key not in self._requests:
            if len(self._requests) + len(self._closed) >= self.max_requests:
                raise ValueError("Request capacity reached; create a new engine")
            self._requests[key] = effective
        return key

    @synchronized
    def run(self, request: Request, supplied: tuple[Candidate, ...] = (),
            origin: str = "aggregate", query_anchors=None, query_weak=None) -> Result:
        allowed = {"aggregate": frozenset(SOURCE_QUALITY), "auto_breath": {"ob"},
                   "ob_recall": {"ob"}, "chunks": {"chunk"}}
        if origin not in allowed or request.route not in REQUEST_ROUTES:
            raise ValueError("Unsupported retrieval origin/route")
        self._bind(request)
        if len(self._issued) >= self.max_requests * 4:
            raise ValueError("Result capacity reached")
        plan = self.planner(request, self.index)
        if query_anchors is None:
            retrieved = self.retriever.retrieve(request, plan, origin)
        else:
            retrieved = self.retriever.retrieve(request, plan, origin, query_anchors, query_weak)
        # Supplied upstream results cannot bypass refinement or the shared Gate.
        if query_anchors is not None:
            supplied = tuple(c for c in supplied if c.memory_id in self.index.records and
                             set(query_anchors) <= set(self.index.record_anchors[c.memory_id]) and
                             (not query_weak or set(query_weak) <= set(self.index.weak(self.index.records[c.memory_id].text))))
        candidates = self._ranks(retrieved + tuple(supplied))
        decisions = tuple(self.gate.decide(request, plan, c, allowed[origin]) for c in candidates)
        selected, context = self._render(self._select(decisions))
        continuity = tuple(t for t in request.turns
                           if t.message_id <= request.cutoff and t.at <= request.now)
        ticket = object()
        result = Result(request.id, plan, candidates, decisions, selected, continuity, context, ticket)
        self._issued[ticket] = (result, request)
        return result

    def auto_breath(self, request: Request, supplied: tuple[Candidate, ...] = ()) -> Result:
        return self.run(request, supplied, "auto_breath")

    def chunks(self, request: Request, supplied: tuple[Candidate, ...] = ()) -> Result:
        return self.run(request, supplied, "chunks")

    @synchronized
    def ob_recall(self, request: Request, tool_query: str,
                  supplied: tuple[Candidate, ...] = ()) -> Result:
        key = self._bind(request)
        self._tool_counts[key] += 1
        if self._tool_counts[key] > 2:
            raise ValueError("ob_recall per-request limit: 2")
        plan = self.planner(request, self.index)
        anchors = self.index.extract(tool_query)
        weak = self.index.weak(tool_query)
        if not anchors:
            # Produce a normal empty gated result, never an unbounded search.
            return self.run(request, (), "ob_recall", (), ())
        if set(anchors) - set(plan.anchors) or set(weak) - set(plan.weak_cues):
            raise ValueError("tool_query extends current user event scope")
        return self.run(request, supplied, "ob_recall", anchors, weak)

    @synchronized
    def finish_request(self, request: Request):
        key = (request.owner_id, request.session_id, request.id)
        self._bind(request)
        self._closed.add(key)
        self._requests.pop(key, None)
        self._tool_counts.pop(key, None)
        for ticket, (_, req) in list(self._issued.items()):
            if (req.owner_id, req.session_id, req.id) == key:
                self._issued.pop(ticket)
                self._acknowledged.discard(ticket)

    def _owned(self, result: Result) -> Request:
        pair = self._issued.get(result._ticket)
        if pair is None or pair[0] is not result:
            raise ValueError("Result was not issued by this engine")
        return pair[1]

    @synchronized
    def acknowledge_injection(self, result: Result) -> None:
        request = self._owned(result)
        self._acknowledged.add(result._ticket)
        for s in result.selected:
            self.ledger.acknowledge(request_key(request), scoped_event(request, s.event_key), request.now)

    @synchronized
    def confirm_usage(self, result: Result, event_ids: tuple[str, ...]) -> None:
        request = self._owned(result)
        allowed = {s.event_key for s in result.selected}
        if not set(event_ids) <= allowed:
            raise ValueError("Cannot activate rejected, unrendered, or unrelated events")
        if result._ticket not in self._acknowledged:
            raise ValueError("Injection acknowledgment required before usage")
        for eid in set(event_ids):
            self.ledger.confirm(request_key(request), scoped_event(request, eid))

    @property
    def records(self):
        return MappingProxyType(self.index.records)
