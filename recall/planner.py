from __future__ import annotations

from dataclasses import replace

import re

from .model import Plan, Request
from .signals import (
    ASSOCIATION_RE, CN_MONTH, CURRENT_STATE_RE, EXPLICIT_RE, FOLLOWUP_RE, PhraseIndex, clean,
)


def plan_context(request: Request, index: PhraseIndex) -> Plan:
    if request.route in {'call_connected', 'call_silence'}:
        recent = next((turn for turn in reversed(request.turns)
                       if turn.role == 'user' and turn.provenance == 'observed'
                       and turn.message_id <= request.cutoff
                       and 0 <= (request.now - turn.at).total_seconds() <= 1800
                       and clean(turn.text)), None)
        if recent is None:
            return Plan('smalltalk', (), (), False, False, reason='call_event_without_recent_topic')
        hint = plan_context(replace(request, route='send', text=recent.text, turns=()), index)
        return replace(hint, explicit=False, quote_required=False, reason='call_event_recent_user_topic')

    text = clean(request.text)
    if re.match(r"^(?:别再提|不要再提|不想聊|别翻|不要翻|不想提)", text):
        return Plan("smalltalk", (), (), False, False, reason="current_user_topic_suppression")
    correction = re.search(r"不是[^，,。]+[，,]\s*是(.+)", text)
    if correction:
        text = correction[1]
    anchors = index.extract(text)
    weak = index.weak(text)
    explicit = bool(EXPLICIT_RE.search(text))
    association = bool(ASSOCIATION_RE.search(text))
    quote_required = bool(weak and re.search(r"喊|说|骂|原话|叫", text))
    year_match = re.search(r"(20\d{2})年", text)
    year = int(year_match[1]) if year_match else (
        request.now.year - 1 if "去年" in text else request.now.year if "今年" in text else None
    )
    month_match = re.search(r"(\d{1,2}|十一|十二|[一二三四五六七八九十])月", text)
    month = None
    if month_match:
        value = month_match[1]
        month = int(value) if value.isdigit() else CN_MONTH[value]
        if not 1 <= month <= 12:
            month = None

    # Only direct user speech can establish a topic. The latest substantive
    # user turn is a boundary: never skip a topic switch to resurrect older cues.
    inherited = False
    inherited_year, inherited_month = None, None
    if not anchors and (FOLLOWUP_RE.search(text) or explicit):
        for turn in reversed(request.turns[-8:]):
            if turn.message_id > request.cutoff or turn.at > request.now:
                continue
            if (request.now - turn.at).total_seconds() > 1800:
                break
            if turn.role != "user" or turn.provenance != "observed":
                continue
            parent_plan = plan_context(Request(
                request.id + ":parent", turn.text, turn.at, cutoff=turn.message_id
            ), index)
            parent = parent_plan.anchors
            if parent and parent_plan.search_history:
                anchors = parent
                inherited = True
                parent_plan = plan_context(Request(
                    request.id + ":parent", turn.text, turn.at, cutoff=turn.message_id
                ), index)
                inherited_year, inherited_month = parent_plan.year, parent_plan.month
                if not weak:
                    weak = parent_plan.weak_cues
                quote_required = quote_required or parent_plan.quote_required
                break
            if parent_plan.reason == "current_user_topic_suppression":
                break
            if any(c.isalnum() for c in clean(turn.text)) and not index.weak(turn.text):
                break

    specific = any(index.specific(a) for a in anchors)
    # A generic category + exact utterance is useful only in an explicit event
    # request, e.g. game + the quote; the quote alone never initiates retrieval.
    event_request = bool(anchors) and (
        specific or explicit or association or inherited
    )
    if CURRENT_STATE_RE.search(text) and not explicit:
        event_request = False
    if explicit and event_request:
        mode, reason = "explicit_history", "user_event_request"
    elif inherited and event_request:
        mode, reason = "continuation", "direct_user_topic"
    elif event_request:
        mode, reason = "event", "grounded_event_cues"
    elif weak or not any(c.isalnum() for c in text):
        mode, reason = "emotion", "no_independent_event_cue"
    else:
        mode, reason = "smalltalk", "current_turn_only"
    return Plan(mode, tuple(anchors), weak, explicit, event_request, inherited,
                year if year is not None else inherited_year,
                month if month is not None else inherited_month, reason, quote_required)
