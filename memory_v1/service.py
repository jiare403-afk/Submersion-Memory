"""Recall lifecycle over V0.2's existing Gate/retriever/dedup/renderer.

prepare() performs reads only. inject() returns the context and durably records
exposure. confirm_usage() is separate, explicit, version-bound and idempotent.
No lifecycle update is inferred from a model response or a candidate score.
"""
from dataclasses import asdict,replace,fields
from datetime import datetime,timedelta,timezone
from functools import lru_cache
import hashlib
import math
from threading import RLock
import uuid
import re

from recall.engine import RecallEngine,RecallGate,LocalRetriever,UsageLedger,event_key,request_key,scoped_event
from recall.model import REQUEST_ROUTES, Decision,Memory
from recall.planner import plan_context
from recall.signals import PhraseIndex
from .lifecycle import strength,rerank_weight
from .admission import is_pinned
from .model import PreparedRecall,canonical,digest,identity,utc

def serial(value):
    if isinstance(value,datetime):return utc(value).isoformat()
    if isinstance(value,dict):return {k:serial(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [serial(v) for v in value]
    return value

_MEMORY_FIELD_NAMES=tuple(field.name for field in fields(Memory))
_SCALAR_TYPES=frozenset((str,int,float,bool,type(None)))

def serial_record(record):
    # Preserve serial(asdict(record)) byte-for-byte without repeated dataclass
    # introspection, deepcopy or recursive calls for immutable scalar fields.
    names=_MEMORY_FIELD_NAMES if type(record) is Memory else tuple(field.name for field in fields(record))
    result={}
    for name in names:
        value=getattr(record,name)
        result[name]=value if type(value) in _SCALAR_TYPES else serial(value)
    return result


def _encode_record(record):
    return canonical(serial_record(record)).encode('utf-8')


@lru_cache(maxsize=32768)
def _cached_record_json(record, number_identity):
    return _encode_record(record)


def _projection_json(records):
    parts = []
    for record in records:
        # Keep both cache keys and encoded values bounded. This memo stores
        # no source decisions; the current projection always supplies the row.
        metadata = record.entities + record.source_refs
        small = (len(record.text) <= 2000 and len(metadata) <= 16
                 and sum(map(len, metadata)) <= 1000 and len(record.id) <= 200)
        if small and record.source == 'chunk':
            # Python equality merges int/float and signed zeros, unlike JSON.
            numbers = tuple((type(value), math.copysign(1, value) if value == 0 else 0)
                            for value in (record.strength, record.importance))
            parts.append(_cached_record_json(record, numbers))
        else:
            parts.append(_encode_record(record))
    return b'[' + b','.join(parts) + b']'


def current_slot(text):
    if re.search(r'以前|之前|上次|去年|当时|曾经|20\d{2}年|别再提|不要再提|不想聊|别翻|不想提|不是|别说|不想听',text):return None
    if re.search(r'^(?:我(?:现在)?住哪|我的(?:居住地|住所))',text):return 'residence'
    if re.search(r'^(?:我(?:现在)?最喜欢.*(?:饮料|饮品)|我喜欢喝什么|我的饮料偏好)',text):return 'preferred_drink'
    if '生气' in text and re.search(r'怎么.{0,10}(?:哄我|联系我)|(?:说好|约定).{0,10}(?:怎么|什么|怎么办)',text):
        return 'conflict_repair'
    return None

def plan_v1(request,index):
    plan=plan_context(request,index)
    slot=current_slot(request.text)
    if slot:
        anchors=index.extract({'residence':'住在','preferred_drink':'饮料',
                               'conflict_repair':'电话 消息 哄我'}[slot])
        return replace(plan,mode='fact_query',anchors=anchors,weak_cues=(),explicit=True,
                       search_history=bool(anchors),reason='current_user_fact_slot')
    return plan

class V1Gate(RecallGate):
    def __init__(self,index,ledger,atoms):super().__init__(index,ledger);self.atoms=atoms
    def decide(self,request,plan,candidate,allowed_sources=None):
        atom=self.atoms.get(candidate.memory_id)
        if atom is not None:
            if atom.status!='active':return Decision(candidate,False,'domain_state_'+atom.status)
            if atom.confirmed_at>request.now:return Decision(candidate,False,'future_user_information')
            if atom.kind=='event':
                if plan.year is not None and atom.event_year!=plan.year:return Decision(candidate,False,'event_year_mismatch_or_unknown')
                if plan.month is not None and atom.event_month!=plan.month:return Decision(candidate,False,'event_month_mismatch_or_unknown')
                plan=replace(plan,year=None,month=None)
        slot=current_slot(request.text)
        if slot:
            # A bounded current-fact question has its own semantic policy, still
            # inside the ONE gate. Historical snippets cannot assert current facts.
            def no(reason):return Decision(candidate,False,reason)
            record=self.index.records.get(candidate.memory_id)
            if atom is None or atom.predicate!=slot:return no('not_current_authoritative_fact')
            if record.owner_id!=request.owner_id:return no('owner_mismatch')
            if record.source!='ob' or candidate.channel not in {'auto_breath','ob_recall','vector'}:return no('channel_source_mismatch')
            if allowed_sources is not None and 'ob' not in allowed_sources:return no('entry_source_mismatch')
            if record.provenance!='observed' or not record.source_refs:return no('unsupported_provenance')
            if record.session_id==request.session_id and record.end_message_id>request.cutoff:return no('after_message_cutoff')
            if set(record.source_refs)&set(request.visible_refs):return no('already_visible')
            return Decision(candidate,True,'grounded_current_fact_slot',1.0,(slot,))
        decision = super().decide(request,plan,candidate,allowed_sources)
        if (atom is not None and atom.predicate == 'chat_pin' and plan.explicit
                and decision.reason == 'insufficient_event_evidence'):
            # The query itself can put the same topic into a current anchor
            # and make a personal pin look common in a short corpus. When
            # explicitly asked, accept the exact grounded tag overlap.
            anchors = set(plan.anchors)
            record_anchors = set(self.index.record_anchors[candidate.memory_id])
            tag_anchors = {anchor for tag in atom.entities for anchor in self.index.extract(tag)}
            if anchors <= record_anchors and any(self.index.specific(a) for a in anchors & tag_anchors):
                return Decision(candidate, True, 'explicit_pin_topic', 1., plan.anchors)
        return decision

class V1Retriever(LocalRetriever):
    def __init__(self,index,atoms):super().__init__(index);self.atoms=atoms
    def retrieve(self,request,plan,origin='auto_breath',query_anchors=None,query_weak=None):
        rows=super().retrieve(request,plan,origin,query_anchors,query_weak)
        return tuple(replace(c,rerank_score=(c.rerank_score if c.rerank_score is not None else c.raw_score)*rerank_weight(self.atoms[c.memory_id],request.now))
                     if c.memory_id in self.atoms else c for c in rows)

class MemoryV1:
    _reuse_immutable_projection = False

    def __init__(self,store,readers=(),clock=None,max_events=2,max_chars=1800,capacity=1024,ttl_seconds=900,gate_factory=V1Gate):
        self.store=store;self.readers=tuple(readers);self.clock=clock or (lambda:datetime.now(timezone.utc))
        self.gate_factory=gate_factory
        self.max_events=max_events;self.max_chars=max_chars;self.capacity=capacity
        if capacity<1 or ttl_seconds<1:raise ValueError('Capacity/TTL')
        self.ttl=timedelta(seconds=ttl_seconds);self.lock=RLock();self.bundles={};self.issued={};self.snapshots={}

    def _phrase_index(self, records):
        return PhraseIndex(records)

    def _atoms(self, owner):
        return self.store.all(owner)

    def _snapshot(self,owner,now):
        # Cache ONLY immutable owner data/index. Per-request engines, Gate,
        # exposure state, tool budgets and result capabilities remain separate.
        revision=self.store.owner_revision(owner)
        day=now.date().isoformat()
        cached=self.snapshots.get(owner)
        projection=None
        if self._reuse_immutable_projection and len(self.readers)==1 and self.readers[0].owner==owner:
            # The production reader checks SQLite and atom versions before
            # returning the same immutable tuple. Reuse its verified digest.
            projection=self.readers[0].records()
            if (cached and projection is cached['projection']
                    and revision==cached['key'][0] and day==cached['key'][2]):
                return cached['snapshot']
        external={}
        for reader in self.readers:
            if reader.owner!=owner:continue
            for record in projection if projection is not None else reader.records():
                if record.owner_id!=owner or record.id in external:raise ValueError('Source identity collision')
                external[record.id]=record
        if projection is None:
            external_json = canonical([serial_record(r) for r in external.values()]).encode('utf-8')
        else:
            external_json = _projection_json(external.values())
        external_signature = hashlib.sha256(external_json).hexdigest()
        # Age affects ranking, not the immutable text index. Cached projected
        # strengths are rebuilt when the UTC date changes.
        cache_key=(revision,external_signature,day)
        if cached and cached['key']==cache_key:
            cached['projection']=projection
            return cached['snapshot']
        atoms={a.id:a for a in self._atoms(owner)}
        records=[Memory(a.id,'ob',('[助手钉选的笔记，用户事实以所附原话为准]\n' if a.predicate=='chat_pin' else
                                   '[source observed_at='+a.confirmed_at.isoformat()+'; event_year='+str(a.event_year)+'; month='+str(a.event_month)+'; day=unknown]\n' if a.kind=='event' else '')+a.text,event_id=a.id,entities=a.entities,source_refs=a.source_refs,
                        event_at=None if a.kind=='event' else a.occurred_at,status=a.status,kind='fact' if a.kind!='event' else 'event',
                        strength=strength(a,now),importance=a.importance,pinned=is_pinned(a),owner_id=owner,
                        session_id=a.session_id,end_message_id=a.end_message_id) for a in atoms.values() if a.status=='active']
        if set(atoms)&set(external):raise ValueError('Source identity collision')
        records.extend(external.values())
        # Identical canonical JSON to digest({'atoms': ..., 'external': ...}).
        # Hash the two fields without allocating or encoding the corpus twice.
        full = hashlib.sha256(b'{"atoms":')
        full.update(canonical([a.payload() for a in atoms.values()]).encode('utf-8'))
        full.update(b',"external":')
        full.update(external_json)
        full.update(b'}')
        signature = full.hexdigest()
        snapshot=(tuple(records),atoms,signature)
        if owner not in self.snapshots and len(self.snapshots)>=self.capacity:self.snapshots.pop(next(iter(self.snapshots)))
        self.snapshots[owner]={'key':cache_key,'snapshot':snapshot,'index':self._phrase_index(snapshot[0]),'projection':projection}
        return snapshot

    def _request(self,request):
        identity(request.owner_id);identity(request.id)
        if type(request.text) is not str or not 0<len(request.text)<=10000 or len(request.turns)>32:raise ValueError('Request text/turn capacity')
        if type(request.session_id) is not int or type(request.cutoff) is not int or min(request.session_id,request.cutoff)<0:raise ValueError('Request message identity')
        if sum(len(t.text) for t in request.turns)>20000:raise ValueError('Turn text capacity')
        for turn in request.turns:utc(turn.at)
        if request.route not in REQUEST_ROUTES:raise ValueError('Unsupported route')
        request=replace(request,now=utc(request.now))
        now=utc(self.clock())
        if now<request.now or now-request.now>self.ttl:raise ValueError('Expired or future request')
        signature=digest(serial(asdict(request)))
        self.store.request_open(request,signature)
        return request,signature

    def prepare(self,request,supplied=(),origin='aggregate',tool_query=None):
        with self.lock:
            request,signature=self._request(request);key=request_key(request)
            records,atoms,source_signature=self._snapshot(request.owner_id,request.now)
            bundle=self.bundles.get(key)
            if bundle:
                if bundle['signature']!=signature or bundle['source_signature']!=source_signature:raise ValueError('Request input/snapshot changed; use a new request identity')
                engine=bundle['engine']
            else:
                if len(self.bundles)>=self.capacity:raise ValueError('Request capacity; explicitly finish old requests')
                ledger=UsageLedger()
                engine=RecallEngine(records,ledger,max_events=self.max_events,max_chars=self.max_chars,max_requests=self.capacity,planner=plan_v1,index=self.snapshots[request.owner_id]['index'],atomic_blocks=True)
                engine.gate=self.gate_factory(engine.index,ledger,atoms);engine.retriever=V1Retriever(engine.index,atoms)
                bundle={'engine':engine,'signature':signature,'source_signature':source_signature,'request':request,'atoms':atoms}
                self.bundles[key]=bundle
            engine.ledger.exposures={scoped_event(request,k):v for k,v in self.store.exposures(request.owner_id).items()}
            if len(self.issued)>=self.capacity*4:raise ValueError('Prepared-result capacity')
            result=engine.ob_recall(request,tool_query or '',tuple(supplied)) if origin=='ob_recall' else engine.run(request,tuple(supplied),origin)
            token=object();public=PreparedRecall(uuid.uuid4().hex,request.id,result.context,
                                               tuple(s.memory.id for s in result.selected),len(result.candidates),
                                               sum(d.admitted for d in result.decisions),token)
            self.issued[token]={'public':public,'raw':result,'bundle':bundle,'injected':False}
            return public

    def _owned(self,prepared):
        entry=self.issued.get(prepared._token)
        if entry is None or entry['public'] is not prepared:raise ValueError('Forged/closed result')
        bundle=entry['bundle'];request=bundle['request']
        self._request(request)
        _,_,current=self._snapshot(request.owner_id,request.now)
        if current!=bundle['source_signature']:raise ValueError('Memory correction/source update invalidated this result')
        return entry,request

    def decisions(self,prepared):
        with self.lock:return self._owned(prepared)[0]['raw'].decisions

    def evidence(self,prepared):
        """Read-only selected event/source bindings for application receipts."""
        with self.lock:
            entry,_=self._owned(prepared)
            return tuple((selected.event_key,tuple(sorted({ref for mid in selected.record_ids for ref in entry['bundle']['engine'].records[mid].source_refs}))) for selected in entry['raw'].selected)

    def inject(self,prepared):
        with self.lock:
            entry,request=self._owned(prepared);raw=entry['raw'];bundle=entry['bundle']
            if not raw.context:return ''
            domain_versions={mid:bundle['atoms'][mid].version for selected in raw.selected for mid in selected.record_ids if mid in bundle['atoms']}
            events=[s.event_key for s in raw.selected]
            self.store.acknowledge(prepared.id,request,bundle['signature'],domain_versions,events)
            entry['injected']=True
            return raw.context

    def confirm_usage(self,prepared,event_ids):
        with self.lock:
            entry,request=self._owned(prepared)
            if not entry['injected']:raise ValueError('No actual injection receipt')
            # Legacy read-only sources have no authorized write-back adapter.
            # Their activation cannot be simulated as if production touch worked.
            mapping={s.event_key:s.memory.id for s in entry['raw'].selected if s.memory.id in entry['bundle']['atoms']}
            if not set(event_ids)<=set(mapping):raise ValueError('Rejected/unrendered memory or legacy activation adapter missing')
            self.store.confirm(prepared.id,request,entry['bundle']['signature'],mapping,event_ids)

    def finish(self,request):
        with self.lock:
            request=replace(request,now=utc(request.now));signature=digest(serial(asdict(request)));key=request_key(request)
            self.store.finish(request,signature)
            bundle=self.bundles.pop(key,None)
            if bundle:bundle['engine'].finish_request(request)
            for token,entry in list(self.issued.items()):
                if request_key(entry['bundle']['request'])==key:self.issued.pop(token)

    def resume_usage(self,request,receipt_id,event_ids):
        """A durable injected receipt may be confirmed after process restart.

        Caller must supply the same owner/session/request and the opaque receipt.
        Current versions/state, expiry and closed requests are rechecked in SQLite.
        """
        with self.lock:
            request,signature=self._request(request)
            versions=self.store.receipt_versions(request.owner_id,receipt_id)
            self.store.confirm(receipt_id,request,signature,{mid:mid for mid in versions},event_ids)

    def facts(self,owner):return self.store.all(owner)
