from __future__ import annotations
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
import re

def utc(value:datetime)->datetime:
    if not isinstance(value,datetime) or value.tzinfo is None:raise ValueError('Aware UTC timestamp required')
    return value.astimezone(timezone.utc)

def canonical(value)->str:
    return json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False)

def digest(value)->str:
    return hashlib.sha256(canonical(value).encode('utf-8')).hexdigest()

_CONTROL = re.compile(r'[\x00-\x1f]')

def identity(value:str)->str:
    if type(value) is not str or not value or len(value)>200 or _CONTROL.search(value):raise ValueError('Invalid identity')
    return value

@dataclass(frozen=True)
class Observation:
    owner:str
    source_ref:str
    text:str
    at:datetime
    role:str='user'
    provenance:str='observed'
    session_id:int=1
    message_id:int=0

    def validate(self):
        identity(self.owner);identity(self.source_ref)
        if type(self.text) is not str or not 0<len(self.text)<=10000:raise ValueError('Observation text size')
        if type(self.session_id) is not int or type(self.message_id) is not int or min(self.session_id,self.message_id)<0:raise ValueError('Message identity')
        utc(self.at)

    def payload(self):
        self.validate()
        return {**asdict(self),'at':utc(self.at).isoformat()}

@dataclass(frozen=True)
class Admission:
    accepted:bool
    category:str
    reason:str
    subject:str='user'
    predicate:str=''
    value:str=''
    entities:tuple[str,...]=()
    importance:float=0.0
    explicit_update:bool=False
    polarity:bool=True

@dataclass(frozen=True)
class Atom:
    id:str
    owner:str
    key:str
    kind:str
    predicate:str
    value:str
    text:str
    source_refs:tuple[str,...]
    entities:tuple[str,...]
    occurred_at:datetime
    confirmed_at:datetime
    importance:float
    confidence:float=.9
    status:str='active'
    version:int=1
    session_id:int=1
    end_message_id:int=0
    event_year:int|None=None
    event_month:int|None=None
    polarity:bool=True

    def payload(self):
        return {**asdict(self),'occurred_at':utc(self.occurred_at).isoformat(),'confirmed_at':utc(self.confirmed_at).isoformat()}
    @classmethod
    def from_payload(cls,value):
        d=dict(value)
        for k in ('source_refs','entities'):d[k]=tuple(d[k])
        for k in ('occurred_at','confirmed_at'):d[k]=datetime.fromisoformat(d[k])
        return cls(**d)
    def __post_init__(self):
        identity(self.id);identity(self.owner);utc(self.occurred_at);utc(self.confirmed_at)
        if self.kind not in {'fact','preference','event'} or self.status not in {'active','disputed','superseded','forgotten','suppressed'}:raise ValueError('Atom state')
        if not self.source_refs or any(not math.isfinite(x) or not 0<=x<=1 for x in (self.importance,self.confidence)):raise ValueError('Atom evidence/score')
        if type(self.version) is not int or self.version<1:raise ValueError('Atom version')
        if type(self.session_id) is not int or type(self.end_message_id) is not int or min(self.session_id,self.end_message_id)<0:raise ValueError('Atom message identity')
        if self.event_year is not None and (type(self.event_year) is not int or not 1<=self.event_year<=9999):raise ValueError('Atom event year')
        if self.event_month is not None and (type(self.event_month) is not int or not 1<=self.event_month<=12):raise ValueError('Atom event month')
        if type(self.polarity) is not bool:raise ValueError('Atom polarity')

@dataclass(frozen=True)
class WriteResult:
    action:str
    category:str
    memory_ids:tuple[str,...]=()
    reason:str=''

@dataclass(frozen=True)
class PreparedRecall:
    id:str
    request_id:str
    preview:str
    memory_ids:tuple[str,...]
    candidate_count:int
    admitted_count:int
    _token:object=field(repr=False,compare=False)
