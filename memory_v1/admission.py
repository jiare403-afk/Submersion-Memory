"""Bounded, deterministic intake. No relationship inference from tone/media.

Unknown durable facts are returned as unsupported, not guessed. Extracted values
must be literal user spans. Models/assistant summaries cannot assert user facts.
"""
import re
from functools import lru_cache
import unicodedata
from .model import Admission, Observation, utc

MEDIA=re.compile(r'\[sticker:[^\]]*\]|\[image[^\]]*\]|https?://\S+|(?:/static/|/uploads/)\S+',re.I)
TEMPORARY=re.compile(r'今天|此刻|现在好|好烦|烦死|气死|暂时|这会儿|刚刚好累')
EMOTION=re.compile(r'^(?:我)?(?:好累|好烦|难过|生气|想哭|好困|讨厌你|恨你|不理你|好热|好冷)')
UPDATE=re.compile(r'更正|记错|其实|改成|改为|搬到|改喝|不再|现在(?:住|最喜欢|更喜欢|喜欢|偏好)')
EVENT=re.compile(r'生日|毕业|纪念日|第一次|一起旅行|一起去|露营|约定|搬家|庆祝')
NEGATIVE_EPISODE=re.compile(r'争执|吵架|分手|骂我|冷战')
REPAIR_AGREEMENT = re.compile(
    r'(?:(?:记住|更正|其实)[，,:： ]*)?(?:以后|今后|下次)[，, ]*'
    r'(?:你(?:惹|把)我(?:弄)?生气|我生气)(?:了|的时候|时)?[，, ]*'
    r'(?:你)?(?:就|请|要|先|可以)?(?:先)?'
    r'(?P<method>打电话(?:过来|给我|来)?|给我打电话|发消息(?:过来|给我|来)?|给我发消息)'
    r'(?:来)?(?:哄我|跟我说|和我说)[吧哦啊]?$'
)
EXPLICIT_PIN = re.compile(r'^(?:请|帮我)?(?:记住|钉住)[，,:： ]*')

def normalized(text):return unicodedata.normalize('NFKC',text).strip()
def value_key(text):return ''.join(c for c in normalized(text).casefold() if c.isalnum())

def is_pinned(atom):
    # The existing atom format stays readable by the rollback version.
    return pin_predicate_or_text(atom.predicate, atom.text)

def pin_predicate_or_text(predicate, text):
    return predicate in {'conflict_repair', 'chat_pin'} or bool(EXPLICIT_PIN.match(normalized(text)))

class AdmissionPolicy:
    def decide(self,observation:Observation)->Admission:
        observation.validate()
        if observation.role!='user' or observation.provenance!='observed':
            return Admission(False,'unsupported','direct_user_evidence_required')
        # Admission is a pure grammar decision after validating every source
        # identity, timestamp and provenance. Only text and observed UTC year
        # influence this decision; lifecycle/version checks remain live.
        return _literal_decision(observation.text,utc(observation.at).year)


@lru_cache(maxsize=32768)
def _literal_decision(text,observed_year):
    text=normalized(text)
    body=MEDIA.sub(' ',text).strip()
    if not any(c.isalnum() for c in body):return Admission(False,'media','no_fact_in_media_marker')
    # Do not turn quoted examples, questions or jokes into user assertions.
    if any(c in body for c in ('?','？','「','」','“','”','"')) or body.rstrip('。！! ').endswith(('是什么','住在哪里','住在哪儿','喜欢什么')) or re.search(r'比如|假如|如果|举例|他说|你说|她说|梦见|做梦|虚构|假装',body):
        return Admission(False,'unsupported','quoted_hypothetical_or_question')
    if re.search(r'开玩笑|逗你|闹着玩',body):return Admission(False,'banter','explicit_joke')
    # Emoji/laughter may accompany a real fact/event, never establish one.
    while body and not body[-1].isalnum():body=body[:-1]
    body=re.sub(r'[，, ]*(?:哈哈[哈啊]*|呵呵|嘿嘿)[。！! ]*$','',body).strip()
    agreement = REPAIR_AGREEMENT.fullmatch(body)
    if agreement:
        # The saved text remains the full original user utterance. The value
        # is only the fixed method used to reconcile changes in this slot.
        method = '电话' if '电话' in agreement['method'] else '消息'
        entities = tuple(cue for cue in (method, '哄我', '生气') if cue in body)
        return Admission(True, 'fact', 'explicit_repair_agreement', predicate='conflict_repair',
                         value=method, entities=entities, importance=.95, explicit_update=True)
    body = EXPLICIT_PIN.sub('', body, count=1)
    prefix=r'^(?:更正[，,:： ]*|之前记错了[，,:： ]*|其实[，,:： ]*)?'
    patterns=[
        ('fact','residence',prefix+r'我(?:现在)?住在([^，。！!；;\n]{2,24})[。！!]?$',('居住地','住在'),.8),
        ('preference','preferred_drink',prefix+r'我(?:现在)?最喜欢的(?:饮料|茶|饮品)是([^，。！!；;\n]{2,20})[。！!]?$',('饮料','最喜欢'),.85),
        ('preference','likes',prefix+r'我(?:一直|长期)?(?:很)?喜欢([^，。！!；;\n]{2,24})[。！!]?$',(),.75),
        ('preference','likes',prefix+r'我(?:现在)?(?:不再|不)喜欢([^，。！!；;\n]{2,24}?)(?:了)?[。！!]?$',(),.75),
    ]
    for kind,predicate,pattern,hints,importance in patterns if not TEMPORARY.search(body) and not EMOTION.search(body) else ():
        match=re.search(pattern,body)
        if match:
            value=match[1].strip(' 。！!')
            if MEDIA.search(value) or re.search(r'傻逼|滚|哈哈|呜呜|生气|讨厌|骂人|骂你|吵架',value) or not value_key(value):
                return Admission(False,'banter','not_a_stable_preference')
            entities=tuple(dict.fromkeys((value,*[h for h in hints if h in body])))
            negative=bool(re.search(r'我(?:现在)?(?:不再|不)喜欢',body))
            return Admission(True,kind,'literal_user_assertion',predicate=predicate,value=value,
                             entities=entities,importance=importance,explicit_update=negative or bool(UPDATE.search(body)),polarity=not negative)
    # Important episodes require a shared-event statement and concrete cues.
    resolution='约定' in body and bool(re.search(r'以后|今后|从此',body))
    if re.search(r'我们|咱们|你和我|一起',body) and EVENT.search(body) and (not NEGATIVE_EPISODE.search(body) or resolution):
        stated_year=re.search(r'(20\d{2})年',body)
        if '约定' not in body and (re.search(r'明年|明天|下周|下个月|打算|准备|计划',body) or stated_year and int(stated_year[1])>observed_year):
            return Admission(False,'unsupported','future_plan_is_not_completed_experience')
        place=re.search(r'(?:在|去(?!年))([\u4e00-\u9fffA-Za-z]{2,14}?)(?=一起|庆祝|过生日|露营|旅行|看|参加|毕业)',body)
        year=re.search(r'(?:20\d{2}年|去年|今年|上次|那次|今天)',body)
        achievement='第一次' in body and bool(re.search(r'游戏|开黑|联机',body)) and bool(re.search(r'通关|获胜|胜利',body))
        if place or year or achievement:
            tags=[m.group() for m in EVENT.finditer(body)]
            if place:tags.insert(0,place[1])
            # Add generic event tags.
            tags.extend(p for p in ('露营','旅行','游戏','通关','约定') if p in body)
            return Admission(True,'event','specific_shared_experience',predicate='experience',value=body,
                             entities=tuple(dict.fromkeys(tags)),importance=.9)
    if TEMPORARY.search(body) or EMOTION.search(body):return Admission(False,'transient','temporary_emotion_or_banter')
    return Admission(False,'banter' if re.search(r'傻逼|滚|哈哈|😾|🌚',body) else 'unsupported',
                     'no_supported_durable_assertion')
