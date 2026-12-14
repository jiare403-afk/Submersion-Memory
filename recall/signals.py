"""Grounded phrase index and small explicit alias ontology; no embedding model.

Aliases are configuration, not learned semantic understanding. Unknown paraphrases
are deliberately not claimed as solved. Overlapping query spans yield ONE anchor.
"""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
import math
import re
import unicodedata

from .model import Memory

ALIASES: dict[str, tuple[str, ...]] = {
    "旅行": ("旅游", "出游", "旅程", "trip"),
    "游戏": ("那局", "那一局", "对局", "开黑", "联机", "game"),
    "露营": ("扎营", "camping"),
    "日出": ("朝阳", "sunrise"),
    "流星": ("流星雨", "meteor"),
    "雨伞": ("伞", "umbrella"),
    "车站": ("火车站", "station"),
    "电影": ("影片", "movie"),
    "航班": ("班机", "flight"),
    "音乐": ("歌曲", "music"),
    "夜景": ("夜色",),
    "购物": ("逛街",),
}
DOMAINS = frozenset(ALIASES)
WEAK_CUES = ("傻逼", "傻瓜", "滚", "笨蛋", "哈哈", "呵呵", "嘿嘿", "呜呜", "笑死")
GENERIC = frozenset({
    "sticker", "user", "assistant", "image", "image_url", "记忆", "聊天", "事情",
    "今天", "最近", "昨天", "上次", "以前", "之前", "那个", "这个", "我们",
    "开心", "难过", "生气", "情绪", *WEAK_CUES,
})
MEDIA_RE = re.compile(r"\[sticker:[^\]]*\]|https?://\S+|(?:/static/|/uploads/)\S+", re.I)
EXPLICIT_RE = re.compile(r"还记得|记不记得|上次|那次|以前|之前|当时|哪天|哪年|哪月|叫什么|那局|那一局|原话|几月|几点")
ASSOCIATION_RE = re.compile(r"又想|又去|再去|又路过|想起|那晚|同款|还想|再次|还会")
FOLLOWUP_RE = re.compile(r"^(?:那|当时|后来|然后|就是|还有|你呢|再说|接着)|几点|哪家|什么颜色")
CURRENT_STATE_RE = re.compile(r"最近好热|今天好累|午饭吃什么|晚上吃什么|现在好困|今天好冷")
CN_MONTH = {"一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6,
            "七": 7, "八": 8, "九": 9, "十": 10, "十一": 11, "十二": 12}


def normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", str(text)).casefold()


def clean(text: str) -> str:
    return MEDIA_RE.sub(" ", normalize(text))


def fingerprint(text: str) -> str:
    return "".join(c for c in clean(text) if c.isalnum())


class PhraseExtractionCache:
    """Reuse pure text matches for one exact vocabulary at a time."""

    def __init__(self):
        self.clear()

    def clear(self):
        self.forms = None
        self.extract = None

    def anchors(self, index, records):
        forms = tuple(index.forms.items())
        if self.forms != forms:
            self.forms = forms
            # Capture only the vocabulary, never the request's index/records.
            by_first = index.forms_by_first

            @lru_cache(maxsize=32768)
            def extract(text):
                return PhraseIndex._extract(text, by_first)

            self.extract = extract
        return {r.id: self.extract(r.text) if len(r.text) <= 2000 else index.extract(r.text)
                for r in records}


class PhraseIndex:
    def __init__(self, records: tuple[Memory, ...], extraction_cache=None):
        self.records = {r.id: r for r in records}
        self.forms: dict[str, str] = {}
        # Metadata is only a hint: a phrase/alias must be present in evidence.
        for canonical, aliases in ALIASES.items():
            for form in (canonical, *aliases):
                self.forms[normalize(form)] = canonical
        entity_forms = {}
        for record in records:
            body = None
            for entity in record.entities:
                form = entity_forms.get(entity)
                if form is None:
                    form = entity_forms[entity] = normalize(entity).strip()
                # The prior algorithm could only reassign the same value for
                # an existing form. Its first qualifying occurrence sets order.
                if form in self.forms or form in GENERIC or len(form) < 2:
                    continue
                canonical = form
                forms = (form, normalize(canonical), *map(normalize, ALIASES.get(canonical, ())))
                if body is None:
                    body = clean(record.text)
                if any(f in body for f in forms):
                    self.forms[form] = canonical
        # Skip forms whose first character is absent. Exact span matching,
        # ASCII boundaries and longest-span arbitration remain unchanged.
        self.forms_by_first = {}
        for form, canonical in self.forms.items():
            if canonical not in GENERIC and form not in GENERIC:
                self.forms_by_first.setdefault(form[0], []).append((form, canonical))
        self.record_anchors = (extraction_cache.anchors(self, records) if extraction_cache is not None
                               else {r.id: self.extract(r.text) for r in records})
        events: dict[str, set[str]] = {}
        for r in records:
            key = r.event_id or "|".join(r.source_refs) or fingerprint(r.text)
            events.setdefault(key, set()).update(self.record_anchors[r.id])
        self.event_count = max(1, len(events))
        self.df = Counter(a for anchors in events.values() for a in anchors)
        self.doc_df = Counter(a for anchors in self.record_anchors.values() for a in anchors)
        self.lengths = {k: max(1, len(v)) for k, v in self.record_anchors.items()}
        self.avg_length = sum(self.lengths.values()) / max(1, len(self.lengths))

    def extract(self, text: str) -> tuple[str, ...]:
        return self._extract(text, self.forms_by_first)

    @staticmethod
    def _extract(text: str, forms_by_first) -> tuple[str, ...]:
        body = clean(text)
        matches = []
        for form, canonical in (item for char in set(body) for item in forms_by_first.get(char, ())):
            start = 0
            while True:
                pos = body.find(form, start)
                if pos < 0:
                    break
                # Prevent an English entity being matched inside another word.
                def ascii_word(char: str) -> bool:
                    return char.isascii() and (char.isalnum() or char == "_")
                if form.isascii() and ((pos and ascii_word(body[pos - 1])) or
                                      (pos + len(form) < len(body) and ascii_word(body[pos + len(form)]))):
                    start = pos + 1
                    continue
                matches.append((pos, pos + len(form), canonical))
                start = pos + max(1, len(form))
        occupied: set[int] = set()
        chosen = []
        for start, end, canonical in sorted(matches, key=lambda m: (-(m[1] - m[0]), m[0], m[2])):
            span = set(range(start, end))
            if span & occupied:
                continue
            occupied.update(span)
            chosen.append((start, canonical))
        return tuple(dict.fromkeys(a for _, a in sorted(chosen)))

    def specific(self, anchor: str) -> bool:
        return anchor not in DOMAINS and anchor not in GENERIC

    def distinctive(self, anchor: str) -> bool:
        return self.specific(anchor) and self.df[anchor] <= max(1, self.event_count * 0.35)

    def weight(self, anchor: str) -> float:
        # Corpus frequency groups duplicate source representations by event.
        idf = math.log(1 + (self.event_count + 0.5) / (self.df[anchor] + 0.5))
        return idf * (1.2 if self.specific(anchor) else 0.5)

    def weak(self, text: str) -> tuple[str, ...]:
        body = clean(text)
        # Weak expressions remain usable for narrowing an already grounded event.
        return tuple(w for w in WEAK_CUES if w in body and not (w == "哈哈" and "哈哈" not in body))

    def bm25(self, query_anchors: tuple[str, ...], memory_id: str) -> float:
        matched = set(query_anchors) & set(self.record_anchors[memory_id])
        dl = self.lengths[memory_id]
        score = 0.0
        for a in matched:
            idf = math.log(1 + (len(self.records) - self.doc_df[a] + 0.5) /
                           (self.doc_df[a] + 0.5))
            score += idf * 2.2 / (1 + 1.2 * (0.25 + 0.75 * dl / self.avg_length))
        return score
