from dataclasses import asdict, replace
from datetime import timedelta
import math
import re

from .admission import AdmissionPolicy, EXPLICIT_PIN, normalized, value_key
from .model import Atom, Observation, WriteResult, canonical, digest, identity, utc
from .pin_review import review_pin
from .legacy_math import _decay_schedule_target, _memory_rerank_debug_values

def strength(atom,now):
    now=utc(now)
    if atom.kind in {'fact','preference'}:return .95
    age=max(0,(now-atom.occurred_at).total_seconds()/86400)
    # Keep the verified schedule, cap its late discontinuity, and preserve
    # important episodes with a floor. Exposure/usage NEVER resets age.
    target=_decay_schedule_target(age,180.,365.)[0]
    target=min(target,2**(-max(0,age-14)/180.))
    floor=.35+.2*atom.importance
    return floor+(1-floor)*target

def rerank_weight(atom,now):
    return _memory_rerank_debug_values(strength(atom,now),atom.importance,1.)['memory_weight']

def event_date(text,at,kind):
    # Preserve only stated granularity; observed_at is NOT an occurrence date.
    if kind!='event':return None,None
    year=re.search(r'(20\d{2})年',text)
    value=int(year[1]) if year else at.year-1 if '去年' in text else at.year if '今年' in text or '今天' in text else None
    month=re.search(r'(\d{1,2})月',text)
    return value,int(month[1]) if month and 1<=int(month[1])<=12 else None

def incompatible_preference(atom,predicate,value,polarity):
    return (atom.status in {'active','disputed','suppressed'} and value_key(atom.value)==value_key(value)
            and ((predicate=='likes' and not polarity and atom.predicate=='preferred_drink' and atom.polarity)
                 or (predicate=='preferred_drink' and polarity and atom.predicate=='likes' and not atom.polarity)))

class Lifecycle:
    def __init__(self,store,policy=None):self.store=store;self.policy=policy or AdmissionPolicy()

    def observe_chat(self, observation):
        operation = 'source:' + digest({'ref':observation.source_ref,'owner':observation.owner})
        correction = re.fullmatch(
            r'\s*(?:请)?(?:更正|纠正|修正)\s*(pin:[0-9a-f]{24})\s*(?:[：:]|改成\s*|改为\s*)(.+)\s*',
            observation.text, re.S)
        if not correction:
            return self.observe(observation,operation)
        mid, note = correction[1], correction[2].strip()
        if not note:
            return None
        payload = {'origin': 'chat_pin_correction', 'id': mid, 'observation': observation.payload()}

        def apply():
            atom = self.store.find(observation.owner,mid)
            if (atom is None or atom.predicate != 'chat_pin'
                    or atom.status not in {'active','suppressed'}
                    or utc(observation.at) < atom.confirmed_at):
                return {'status': 'unavailable'}
            updated = replace(
                atom, value=note, text=canonical({'助手笔记': note[:720], '用户原话': observation.text[:300]}),
                entities=tuple(tag for tag in atom.entities if tag in note),
                source_refs=tuple(sorted(set(atom.source_refs + (observation.source_ref,)))),
                confirmed_at=utc(observation.at), version=atom.version+1,
                session_id=observation.session_id,end_message_id=observation.message_id,
            )
            self.store._save(updated,'chat_pin_corrected')
            return {'status': 'updated', 'id': mid}

        return self.store.command(observation.owner,operation,payload,apply)

    def pin_note(self, observation, note, tags, *, eligible=None, review_action='',
                 review_token='', review_bucket_id='', review_reason=''):
        """Save an assistant-authored note alongside its verified chat source."""
        observation.validate()
        if observation.role != 'user' or observation.provenance != 'observed':
            raise ValueError('Direct chat source required')
        note = note.strip()
        if not note or len(note) > 10000:
            raise ValueError('Pin note size')
        key = digest({'predicate': 'chat_pin', 'note': normalized(note).casefold()})
        payload = {'owner': observation.owner, 'key': key, 'source': observation.source_ref}
        mid = 'pin:' + digest(payload)[:24]
        tags = tuple(dict.fromkeys(tag.strip() for tag in tags
                                  if tag.strip() and (tag.strip() in note or tag.strip() in observation.text)))

        def apply():
            matches = [atom for atom in self.store.all(observation.owner)
                       if atom.key == key or (atom.predicate == 'chat_pin'
                           and normalized(atom.value).casefold() == normalized(note).casefold())]
            if any(atom.status in {'forgotten', 'suppressed'} for atom in matches):
                return {'status': 'unavailable'}
            if any(atom.id == mid and atom.status != 'active' for atom in matches):
                return {'status': 'unavailable'}
            existing = next((atom for atom in matches if atom.status == 'active'), None)
            if existing is not None:
                return {'status': 'exists', 'bucket_id': existing.id}
            review = review_pin(
                self.store.all(observation.owner), observation, note, tags, eligible=eligible,
                review_action=review_action, review_token=review_token,
                review_bucket_id=review_bucket_id, review_reason=review_reason)
            if review is not None:
                return review
            at = utc(observation.at)
            record = Atom(
                mid, observation.owner, key, 'event', 'chat_pin', note,
                canonical({'助手笔记': note[:720], '用户原话': observation.text[:300]}),
                (observation.source_ref,), tags, at, at, .9,
                session_id=observation.session_id, end_message_id=observation.message_id)
            self.store._save(record, 'chat_pin')
            return {'status': 'created', 'bucket_id': mid}

        # Reconcile against the live row every time. Replaying a cached success
        # after a forget/suppress would tell the user the pin still exists.
        with self.store.transaction():
            return apply()

    def observe(self,observation,operation_id):
        payload=observation.payload();decision=self.policy.decide(observation)
        # Rejected inputs are not persisted, not even as audit text.
        if not decision.accepted:return WriteResult('rejected',decision.category,reason=decision.reason)
        def apply():
            key=digest({'owner':observation.owner,'subject':decision.subject,'predicate':decision.predicate,
                        'value':value_key(decision.value) if decision.predicate in {'likes','experience'} else ''})
            old=[a for a in self.store.all(observation.owner) if a.key==key]
            if any(a.status=='forgotten' for a in old):return asdict(WriteResult('rejected',decision.category,reason='forgotten_key_tombstone'))
            active=[a for a in old if a.status in {'active','disputed','suppressed'}]
            # A dislike and a favourite drink for the SAME literal object are
            # incompatible across slots. A later direct assertion invalidates
            # the earlier value; it does not invent a replacement favourite.
            incompatible=[a for a in self.store.all(observation.owner) if incompatible_preference(a,decision.predicate,decision.value,decision.polarity)]
            if incompatible and utc(observation.at)<max(a.confirmed_at for a in incompatible):
                return asdict(WriteResult('ignored',decision.category,tuple(a.id for a in incompatible),'older_incompatible_information'))
            same=next((a for a in active if value_key(a.value)==value_key(decision.value) and a.polarity==decision.polarity),None)
            at=utc(observation.at)
            if same:
                if same.status!='active':return asdict(WriteResult('rejected',decision.category,reason='feedback_or_conflict_requires_resolution'))
                if at<same.confirmed_at:return asdict(WriteResult('ignored',decision.category,(same.id,),'older_confirmation'))
                pinned_text = (observation.text if EXPLICIT_PIN.match(normalized(observation.text))
                               else same.text)
                updated=replace(same,text=pinned_text,source_refs=tuple(sorted(set(same.source_refs+(observation.source_ref,)))),
                                confirmed_at=at,version=same.version+1)
                self.store._save(updated,'merge_user_evidence')
                return asdict(WriteResult('merged',decision.category,(same.id,),'same_grounded_fact'))
            if active and at<max(a.confirmed_at for a in active):
                return asdict(WriteResult('ignored',decision.category,tuple(a.id for a in active),'older_information'))
            for other in incompatible:
                self.store._save(replace(other,status='superseded',version=other.version+1),'cross_slot_user_update')
            if active and decision.explicit_update:
                for a in active:self.store._save(replace(a,status='superseded',version=a.version+1),'explicit_user_update')
                state='suppressed' if any(a.status=='suppressed' for a in active) else 'active';action='updated'
            elif active:
                for a in active:self.store._save(replace(a,status='disputed',version=a.version+1),'unresolved_conflict')
                state='disputed';action='conflict'
            else:state='active';action='created'
            mid='m:'+digest({'owner':observation.owner,'key':key,'source':observation.source_ref})[:24]
            event_year,event_month=event_date(observation.text,at,decision.category)
            atom=Atom(mid,observation.owner,key,decision.category,decision.predicate,decision.value,
                      observation.text,(observation.source_ref,),decision.entities,at,at,decision.importance,status=state,
                      session_id=observation.session_id,end_message_id=observation.message_id)
            atom=replace(atom,event_year=event_year,event_month=event_month,polarity=decision.polarity)
            self.store._save(atom,action)
            return asdict(WriteResult(action,decision.category,(mid,),decision.reason))
        result=self.store.command(observation.owner,operation_id,payload,apply)
        result['memory_ids']=tuple(result['memory_ids']);return WriteResult(**result)

    def feedback(self,owner,operation_id,memory_id,action,observation,expected_version):
        if observation.owner!=owner or observation.role!='user' or observation.provenance!='observed':raise ValueError('Direct owner feedback required')
        observation.payload();identity(owner);identity(memory_id)
        if action not in {'forget','suppress','restore','correct','confirm'}:raise ValueError('Unknown feedback')
        cues={'forget':r'忘掉|忘记|删除|别记', 'suppress':r'别再提|不要再提|不想聊|别翻',
              'restore':r'恢复|可以再提|重新记', 'correct':r'更正|记错|其实|改为|改成', 'confirm':r'确认|没错|以这个为准'}
        if not re.search(cues[action],observation.text):raise ValueError('Feedback action not supported by current user text')
        payload={'memory_id':memory_id,'action':action,'observation':observation.payload(),'expected_version':expected_version}
        def apply():
            atom=self.store.get(owner,memory_id)
            if atom.version!=expected_version:raise ValueError('Feedback version conflict')
            if utc(observation.at)<atom.confirmed_at:raise ValueError('Older feedback')
            if atom.status=='forgotten' and action!='restore':raise ValueError('Forgotten memory requires explicit restore')
            if action=='correct':
                decision=self.policy.decide(observation)
                if not decision.accepted or decision.predicate!=atom.predicate:raise ValueError('Correction must name the same factual slot')
                new_key=digest({'owner':owner,'subject':decision.subject,'predicate':decision.predicate,
                                'value':value_key(decision.value) if decision.predicate in {'likes','experience'} else ''})
                new=replace(atom,key=new_key,value=decision.value,text=observation.text,entities=decision.entities,
                            confirmed_at=utc(observation.at),source_refs=tuple(sorted(set(atom.source_refs+(observation.source_ref,)))),
                            status='suppressed' if atom.status=='suppressed' else 'active',version=atom.version+1)
                year,month=event_date(observation.text,utc(observation.at),atom.kind)
                new=replace(new,event_year=year,event_month=month,polarity=decision.polarity)
                # Resolve competing values atomically, retaining all versions.
                for other in self.store.all(owner):
                    if other.id!=atom.id and other.status in {'active','disputed','suppressed'} and (other.key in {atom.key,new_key} or incompatible_preference(other,new.predicate,new.value,new.polarity)):
                        self.store._save(replace(other,status='superseded',version=other.version+1),'correction_resolved_conflict')
            else:
                state={'forget':'forgotten','suppress':'suppressed','restore':'active','confirm':'active'}[action]
                if atom.status=='forgotten' and action!='restore':raise ValueError('Forgotten memory requires explicit restore')
                if action=='restore' and any(a.id!=atom.id and (a.key==atom.key and a.status in {'active','disputed'} or incompatible_preference(a,atom.predicate,atom.value,atom.polarity)) for a in self.store.all(owner)):
                    raise ValueError('Restoring an old value would create a conflict; correct/confirm explicitly')
                if action=='confirm':
                    for other in self.store.all(owner):
                        if other.id!=atom.id and other.status in {'active','disputed','suppressed'} and (other.key==atom.key or incompatible_preference(other,atom.predicate,atom.value,atom.polarity)):
                            self.store._save(replace(other,status='superseded',version=other.version+1),'user_resolved_conflict')
                new=replace(atom,status=state,version=atom.version+1,confirmed_at=utc(observation.at))
            new=replace(new,session_id=observation.session_id,end_message_id=observation.message_id,
                        source_refs=tuple(sorted(set(new.source_refs+(observation.source_ref,)))))
            self.store._save(new,'feedback_'+action)
            return asdict(WriteResult('feedback_'+action,atom.kind,(atom.id,),action))
        result=self.store.command(owner,operation_id,payload,apply)
        result['memory_ids']=tuple(result['memory_ids']);return WriteResult(**result)
