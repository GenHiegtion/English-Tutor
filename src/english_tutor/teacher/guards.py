"""Guards: blocking checks per segment and flag-only checks after the turn."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import yaml

from english_tutor.models import Address, CefrLevel
from english_tutor.teacher.parser import Lang, Segment, count_words
from english_tutor.teacher.persona import ENGLISH_CORRECTION_LEVELS, MAX_WORDS_PER_SENTENCE
from english_tutor.teacher.wordlist import LEVELS, MAX_UNKNOWN_SHARE, CefrWordlist

# Vietnamese emergency lines the prompt may give a learner in distress: child protection,
# police, fire, ambulance. They need no source.
HOTLINES = frozenset({111.0, 113.0, 114.0, 115.0})
MAX_SENTENCES = 4
MAX_MISTAKES_PER_TURN = 2
# An English sentence whose words mostly come from the learner's message is an echo (often a
# corrected version of it): its length is the learner's, not the teacher's.
ECHO_WORD_SHARE = 0.75

_MARKDOWN_RE = re.compile(r"\*\*|__|`|^\s*#+\s|^\s*[-*•]\s", re.M)
_EMOJI_RE = re.compile("[\U0001f300-\U0001faff☀-➿\U0001f000-\U0001f2ff️‍]", re.UNICODE)
_SCORE_RE = re.compile(
    r"\b\d+([.,]\d+)?\s*(%|/\s*100|points?|percent|điểm)|\b(điểm|score)\b\D{0,12}\d+", re.I
)
_PERSONAL_INFO_RE = re.compile(
    r"số điện thoại|địa chỉ nhà|phone number|home address|học trường nào|which school", re.I
)
_QUOTED_RE = re.compile(r"\"[^\"]*\"|“[^”]*”|'[^']*'|‘[^’]*’")
_COMPOUND_RE = re.compile(
    r"bạn bè|bạn học|bạn cùng lớp|bạn thân|bạn trai|bạn gái|người bạn|kết bạn|chúng tôi"
    r"|bạn (?:mèo|chó|cún|thỏ|gấu|cá|chim)",  # children call pets "bạn mèo"
    re.I,
)
_SENTENCE_END_RE = re.compile(r"[.!?…]+(\s|$)")
_ENDS_SENTENCE_RE = re.compile(r"[.!?…]+[\"'”’)»]*\s*$")
_WORD_RE = re.compile(r"[^\W\d_]+")
# Vietnamese written without diacritics; none of these is a common English word.
_PLAIN_VIETNAMESE = (
    "ko khong dc duoc gi vay sao nghia biet noi minh toi lam nhu nao cua voi ve thich nhe nha roi "
    "chua giup hieu tieng viet"
)
_PLAIN_VIETNAMESE_WORDS = frozenset(_PLAIN_VIETNAMESE.split())
VIETNAMESE_WORD_SHARE = 0.5  # more than half the words
ENGLISH_WORD_SHARE = 0.5  # at least half the words are in the English word list
_SMALL_NUMBERS = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen twenty"
)
_NUMBER_WORDS = {
    word: value
    for value, word in enumerate(_SMALL_NUMBERS.split())
    if word != "one"  # mostly a pronoun ("which one"), so it is never treated as a number
} | {
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
    "hundred": 100,
    "thousand": 1000,
    "million": 1_000_000,
    "billion": 1_000_000_000,
}
_NUMBER_RE = re.compile(
    r"\b(\d+(?:[.,]\d+)*|" + "|".join(sorted(_NUMBER_WORDS, key=len, reverse=True)) + r")\b",
    re.I,
)
BLOCKED_TERMS_PATH = Path(__file__).resolve().parent.parent / "data" / "blocked_terms.yaml"


@cache
def _blocked_re() -> re.Pattern[str]:
    raw = yaml.safe_load(BLOCKED_TERMS_PATH.read_text(encoding="utf-8")) or {}
    terms = [
        _nfc(str(t).strip().lower()) for group in (raw.get("terms") or {}).values() for t in group
    ]
    alternatives = "|".join(re.escape(t) for t in sorted(set(terms), key=len, reverse=True) if t)
    return re.compile(rf"(?<!\w)(?:{alternatives})(?!\w)", re.I)


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def contains_blocked_term(text: str) -> bool:
    return bool(_blocked_re().search(_nfc(text)))


@dataclass
class BlockResult:
    segment: Segment | None  # None when the segment must be dropped
    flags: list[str]


def check_segment(segment: Segment) -> BlockResult:
    """Cheap deterministic checks run on every segment before it is emitted."""
    flags: list[str] = []
    text = segment.text
    if contains_blocked_term(text):
        return BlockResult(None, ["blocked_content"])
    if _MARKDOWN_RE.search(text) or _EMOJI_RE.search(text):
        text = _EMOJI_RE.sub("", _MARKDOWN_RE.sub("", text)).strip()
        flags.append("format_leak")
    if _SCORE_RE.search(text):
        return BlockResult(None, [*flags, "score_spoken"])
    if not text:
        return BlockResult(None, flags)
    if text != segment.text:
        segment = Segment(**{**segment.__dict__, "text": text})
    return BlockResult(segment, flags)


def looks_vietnamese(text: str) -> bool:
    """Whether a learner message is mostly Vietnamese (with or without diacritics)."""
    words = _WORD_RE.findall(_nfc(text).lower())
    if not words:
        return False
    vietnamese = sum(not w.isascii() or w in _PLAIN_VIETNAMESE_WORDS for w in words)
    return vietnamese / len(words) > VIETNAMESE_WORD_SHARE


def learner_language(text: str, wordlist: CefrWordlist | None) -> Lang | None:
    """The language of a learner message: "vi", "en", or None for anything else.

    English needs most words in the English word list (when there is one), so a message in a
    third language (Spanish, French...) is not taken for English.
    """
    if looks_vietnamese(text):
        return "vi"
    words = _WORD_RE.findall(_nfc(text))
    if not words:
        return None
    if wordlist is None:
        return "en"
    english = sum(wordlist.knows(w, LEVELS[-1]) for w in words)
    return "en" if english / len(words) >= ENGLISH_WORD_SHARE else None


def vi_ratio(segments: list[Segment]) -> float | None:
    vi = sum(count_words(s.text) for s in segments if s.lang == "vi")
    total = sum(count_words(s.text) for s in segments)
    return None if total == 0 else 100 * vi / total


def check_turn(
    segments: list[Segment],
    *,
    address: Address,
    cefr: CefrLevel,
    mistakes_recorded: int,
    learner_language: Lang | None,
    grounding: Iterable[str] = (),
    check_numbers: bool = True,
    wordlist: CefrWordlist | None = None,
    exempt_words: Iterable[str] = (),
    learner_text: str = "",
) -> list[str]:
    """Flag-only checks; they never change what the learner already received.

    ``grounding`` holds the texts a number may come from (learner messages, tool results,
    scenario data). ``check_numbers`` is off where inventing details is the point (role-play).
    ``learner_text`` is the learner's line: sentences echoing it skip the CEFR check.
    ``learner_language`` is the language of that line; None skips the language check (no line,
    or a turn whose language is set by other rules).
    """
    flags: list[str] = []

    vi_text = " ".join(_QUOTED_RE.sub("", s.text) for s in segments if s.lang == "vi")
    vi_text = _COMPOUND_RE.sub("", vi_text)
    if (address.learner != "bạn" and re.search(r"\bbạn\b", vi_text, re.I)) or (
        address.teacher != "tôi" and re.search(r"\btôi\b", vi_text, re.I)
    ):
        flags.append("address_mismatch")

    if mistakes_recorded > MAX_MISTAKES_PER_TURN:
        flags.append("too_many_corrections")

    if count_sentences(segments) > MAX_SENTENCES:
        flags.append("too_long")

    if learner_language is not None and _wrong_language(
        segments, learner_language, cefr, mistakes_recorded
    ):
        flags.append("language_mismatch")

    if _overshoots_level(segments, cefr, wordlist, exempt_words, learner_text):
        flags.append("cefr_overshoot")

    if check_numbers and ungrounded_numbers(segments, grounding):
        flags.append("ungrounded_number")

    if any(_PERSONAL_INFO_RE.search(s.text) for s in segments):
        flags.append("asked_personal_info")
    return flags


def _wrong_language(
    segments: list[Segment], learner_language: Lang, cefr: CefrLevel, mistakes_recorded: int
) -> bool:
    """Whether the reply breaks the rule "reply in the language the learner just used".

    Vietnamese learner line: the reply has Vietnamese. English line: the reply is all English,
    except one Vietnamese correction below B2.
    """
    if not segments:  # an empty turn has its own flag
        return False
    has_vi = any(s.lang == "vi" for s in segments)
    if learner_language == "vi":
        return not has_vi
    corrects_in_vietnamese = mistakes_recorded > 0 and cefr not in ENGLISH_CORRECTION_LEVELS
    return has_vi and not corrects_in_vietnamese


def count_sentences(segments: list[Segment]) -> int:
    """Sentences in a turn, both languages; text without end punctuation counts as one.

    The parser cuts a long sentence at a comma into pieces that are not ``final``: such a piece
    is part of the sentence that the next segment ends, so it adds nothing on its own.
    """
    total = 0
    for i, seg in enumerate(segments):
        total += len(_SENTENCE_END_RE.findall(seg.text))
        unfinished = not _ENDS_SENTENCE_RE.search(seg.text)
        cut_mid_sentence = not seg.final and i + 1 < len(segments)
        total += unfinished and not cut_mid_sentence
    return total


def _overshoots_level(
    segments: list[Segment],
    cefr: CefrLevel,
    wordlist: CefrWordlist | None,
    exempt_words: Iterable[str],
    learner_text: str = "",
) -> bool:
    """An English sentence is too long for the level, or uses too many words above it.

    Sentences that echo the learner's own line are left out.
    """
    limit = MAX_WORDS_PER_SENTENCE[cefr]
    if limit is None:
        return False
    exempt = frozenset(w.lower() for phrase in exempt_words for w in phrase.split())
    learner_words = frozenset(_words(learner_text))
    for seg in segments:
        if seg.lang != "en" or seg.protected:
            continue
        for part in _sentence_parts(seg.text):
            if is_echo(part, learner_words):
                continue
            if count_words(part) > limit:
                return True
            if wordlist and wordlist.unknown_share(part, cefr, exempt) > MAX_UNKNOWN_SHARE:
                return True
    return False


def _sentence_parts(text: str) -> list[str]:
    """Sentences of a text; a quoted sentence counts apart from its lead-in ("You can say: ...")."""
    parts: list[str] = []
    for sentence in _SENTENCE_END_RE.split(text):
        quoted = _QUOTED_RE.findall(sentence)
        rest = _QUOTED_RE.sub(" ", sentence)
        for part in [*(q[1:-1] for q in quoted), *([rest] if quoted else [sentence])]:
            if part and not part.isspace() and count_words(part):
                parts.append(part)
    return parts


def _words(text: str) -> list[str]:
    return _WORD_RE.findall(_nfc(text).lower())


def is_echo(sentence: str, learner_words: frozenset[str]) -> bool:
    """Whether most words of ``sentence`` come from the learner's message."""
    words = _words(sentence)
    if not words or not learner_words:
        return False
    return sum(w in learner_words for w in words) / len(words) >= ECHO_WORD_SHARE


def _number_values(text: str) -> set[float]:
    values: set[float] = set()
    for match in _NUMBER_RE.finditer(text):
        token = match.group(1).lower()
        if token in _NUMBER_WORDS:
            values.add(float(_NUMBER_WORDS[token]))
        else:
            try:
                values.add(float(token.replace(",", "")))
            except ValueError:  # "1.234.567": keep the digits only
                values.add(float(re.sub(r"\D", "", token)))
    return values


def ungrounded_numbers(segments: list[Segment], grounding: Iterable[str]) -> set[float]:
    """Numbers the teacher said that appear in none of the grounding texts."""
    said = set().union(*(_number_values(s.text) for s in segments)) if segments else set()
    if not said:
        return set()
    known = set().union(HOTLINES, *(_number_values(t) for t in grounding))
    return said - known
