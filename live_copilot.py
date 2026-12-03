from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import re

QUESTION_WORDS = {
    "wer", "wie", "was", "wann", "wo", "warum", "wieso", "weshalb",
    "welche", "welcher", "welches", "is", "are", "what", "why", "when",
    "where", "who", "how", "can", "could", "would", "do", "does", "did"
}

NAME_HINTS_DEFAULT = ["alex", "team"]

# Imperative verbs: a command on its own (no addressee needed).
IMPERATIVE_PATTERNS = [
    r"\bschick\b",
    r"\bsende\b",
    r"\bprüf\b",
    r"\bpruef\b",
    r"\bcheck\b",
    r"\bmach\b",
    r"\bkümmere dich\b",
    r"\bkuemmere dich\b",
    r"\bfollow[- ]?up\b",
    r"\bübernimm\b",
    r"\buebernimm\b",
]

# Polite requests ("can you ...") that ask someone to do something.
REQUEST_PATTERNS = [
    r"\bkannst du\b",
    r"\bkönntest du\b",
    r"\bkoenntest du\b",
    r"\bcan you\b",
    r"\bcould you\b",
]

POLITENESS_PATTERNS = [
    r"\bbitte\b",
    r"\bplease\b",
]

# Clear requests for information; these win over request/politeness cues.
QUESTION_PATTERNS = [
    r"\bweißt du\b",
    r"\bweisst du\b",
    r"\b(?:kannst|könntest|koenntest) du (mir )?(?:sagen|erklären|erklaeren)\b",
    r"\b(?:can|could) you (?:tell|explain)\b",
    r"\bdo you know\b",
    r"\bwas meinst du\b",
]

SECOND_PERSON_WORDS = ["du", "dir", "dich", "dein", "deine", "you", "your"]

# Words that can open a sentence followed by a comma without being an addressee.
NON_ADDRESSEE_OPENERS = {
    "ok", "okay", "ja", "nein", "also", "so", "gut", "hey", "hi", "hallo",
    "yes", "no", "well", "right", "und", "aber", "naja", "genau", "übrigens",
    "uebrigens", "ehrlich", "apropos", "moment", "sorry", "danke", "bitte",
    "super", "perfekt", "klar", "stimmt", "schau", "hör", "hoer", "look",
    "listen", "thanks", "sure", "alright", "anyway", "jedenfalls", "egal",
}

# Conjunctions that continue a comma-separated list ("Sarah, Alex, and Tom").
LIST_CONJUNCTIONS = {"and", "und", "or", "oder", "sowie"}

# Words that open a request or question rather than name an addressee ("Can you, ...").
REQUEST_OPENER_WORDS = {"kannst", "könntest", "koenntest", "würdest", "wuerdest"}

# What may directly precede a non-leading imperative: a clause boundary or a
# conjunction, optionally followed by adverbs such as "bitte"/"dann".
IMPERATIVE_CLAUSE_START = (
    r"(?:^|[,;:.!?]|\b(?:und|and|oder|or|dann|then|aber|but))"
    r"(?:\s*\b(?:bitte|please|dann|then|noch|mal|auch|also)\b)*\s*$"
)

IRRELEVANT_PATTERNS = [
    r"^hm+$",
    r"^mhm+$",
    r"^okay$",
    r"^ok$",
    r"^ja$",
    r"^yes$",
    r"^nein$",
    r"^no$",
]


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


@dataclass
class Utterance:
    speaker: str
    text: str
    timestamp: str = ""


@dataclass
class Classification:
    kind: str
    confidence: float
    directed_to_me: bool
    mentions_me: bool
    reason: str


@dataclass
class TrackedItem:
    utterance: Utterance
    classification: Classification


@dataclass
class LiveCopilotState:
    my_names: List[str] = field(default_factory=lambda: NAME_HINTS_DEFAULT.copy())
    history: List[TrackedItem] = field(default_factory=list)
    last_open_question: Optional[TrackedItem] = None
    last_task_for_me: Optional[TrackedItem] = None

    def ingest(self, utterance: Utterance) -> Classification:
        classification = classify_utterance(utterance.text, self.my_names)
        tracked = TrackedItem(utterance=utterance, classification=classification)
        self.history.append(tracked)

        if classification.kind == "question" and classification.confidence >= 0.6:
            self.last_open_question = tracked

        if classification.kind == "task" and classification.directed_to_me and classification.confidence >= 0.6:
            self.last_task_for_me = tracked

        return classification

    def answer_last_question(self) -> Optional[str]:
        if not self.last_open_question:
            return None
        u = self.last_open_question.utterance
        return f"LAST_QUESTION: {u.text}"

    def show_last_task_for_me(self) -> Optional[str]:
        if not self.last_task_for_me:
            return None
        u = self.last_task_for_me.utterance
        return f"LAST_TASK_FOR_ME: {u.text}"

    def search_custom(self, prompt: str) -> str:
        context = self.history[-5:]
        joined = " | ".join(f"{item.utterance.speaker}: {item.utterance.text}" for item in context)
        return f"CUSTOM_SEARCH_PROMPT: {prompt}\nRECENT_CONTEXT: {joined}"


def normalize_names(names: List[str]) -> List[str]:
    return [n for n in (normalize(name) for name in names) if n]


def _name_regex(name: str) -> str:
    return rf"(?<!\w){re.escape(name)}(?!\w)"


def _leading_addressee(text: str) -> Optional[str]:
    """Return the vocative at the start ("Nico, ..."), or None if there is none."""
    m = re.match(r"^\s*([^\W\d_][\w'-]*(?: [^\W\d_][\w'-]*)?)\s*,", text)
    if not m:
        return None
    word = m.group(1)
    if normalize(word) in NON_ADDRESSEE_OPENERS:
        return None
    # "Can you, by Friday, ..." / "Kannst du, ..." open a request, not a vocative.
    opener_words = set(normalize(word).split())
    if opener_words & (QUESTION_WORDS | REQUEST_OPENER_WORDS | set(SECOND_PERSON_WORDS)):
        return None
    return word


def _strip_leading_addressee(norm: str, addressee: Optional[str]) -> str:
    if addressee is None:
        return norm
    return norm.split(",", 1)[1].strip()


def resolve_directed_to_me(text: str, norm: str, names: List[str]) -> bool:
    """Decide whether the utterance addresses me, not merely mentions me."""
    addressee = _leading_addressee(text)
    if addressee is not None:
        if normalize(addressee) in names:
            return True
        # Explicitly addressed to someone else. Lower-case openers are too
        # ambiguous to count as a name, so they fall through.
        if addressee[0].isupper():
            return False

    if any(_has_later_vocative(norm, name) for name in names):
        return True

    # Without an explicit addressee, second-person phrasing is the best signal.
    return any(re.search(rf"\b{word}\b", norm) for word in SECOND_PERSON_WORDS)


def _has_later_vocative(norm: str, name: str) -> bool:
    """Vocative after a comma ("kannst du das machen, Alex?"), not a list entry.

    In "Check the records for Sarah, Alex, and Tom." Alex is only mentioned.
    """
    segments = [seg.strip() for seg in re.sub(r"[.!?\s]+$", "", norm).split(",")]
    for i in range(1, len(segments)):
        if segments[i] != name:
            continue
        prev_seg = segments[i - 1]
        next_seg = segments[i + 1] if i + 1 < len(segments) else None
        # A one-word item before us (not the sentence opener) means a list: "Sarah, Tom, Alex".
        if i - 1 > 0 and len(prev_seg.split()) == 1:
            continue
        if next_seg is not None:
            next_words = next_seg.split()
            if next_words and next_words[0] in LIST_CONJUNCTIONS:
                continue
            if len(next_words) == 1 and next_words[0] not in NON_ADDRESSEE_OPENERS:
                continue
        return True
    return False


def _main_clause(norm: str) -> str:
    """Text before an embedded quote or colon ("... auf die Frage: Was meinst du?")."""
    return re.split(r"[:\"„“«»]", norm, maxsplit=1)[0]


def classify_utterance(text: str, my_names: List[str]) -> Classification:
    norm = normalize(text)
    if not norm:
        return Classification("irrelevant", 0.0, False, False, "empty")

    names = normalize_names(my_names)
    mentions_me = any(re.search(_name_regex(name), norm) for name in names)

    if any(re.match(pattern, norm) for pattern in IRRELEVANT_PATTERNS):
        return Classification("irrelevant", 0.95, False, mentions_me, "short backchannel")

    addressee = _leading_addressee(text)
    body = _strip_leading_addressee(norm, addressee)
    directed_to_me = resolve_directed_to_me(text, norm, names)

    question_score, question_reason, info_seeking = detect_question(body)
    task_score, task_reason = detect_task(body, addressed=addressee is not None)

    # Clear information-seeking questions beat generic request/politeness cues.
    if info_seeking:
        return Classification("question", question_score, directed_to_me, mentions_me, question_reason)

    if task_score >= 0.75:
        return Classification("task", task_score, directed_to_me, mentions_me, task_reason)

    if question_score >= 0.75:
        return Classification("question", question_score, directed_to_me, mentions_me, question_reason)

    if len(norm.split()) <= 3:
        return Classification("irrelevant", 0.6, directed_to_me, mentions_me, "too short and non-actionable")

    return Classification("context", 0.65, directed_to_me, mentions_me, "stored as conversational context")


def detect_question(norm: str) -> Tuple[float, str, bool]:
    """Return (score, reason, info_seeking). ``norm`` has any leading addressee removed."""
    main = _main_clause(norm)
    for pattern in QUESTION_PATTERNS:
        if re.search(pattern, main):
            return 0.9, f"matched question pattern '{pattern}'", True

    first = re.sub(r"\W+$", "", norm.split()[0]) if norm else ""
    wh_word = first in QUESTION_WORDS and first not in {"can", "could", "would", "do", "does", "did", "is", "are"}
    if wh_word:
        return 0.9, f"starts with question word '{first}'", True

    if norm.endswith("?"):
        return 0.85, "question mark", False

    if first in QUESTION_WORDS:
        return 0.8, f"starts with question word '{first}'", False

    return 0.0, "no question signal", False


def detect_task(norm: str, addressed: bool = False) -> Tuple[float, str]:
    """Score a request/command independently of who it is addressed to.

    ``norm`` has any leading addressee removed; ``addressed`` says whether one was present.
    """
    score = 0.0
    reasons = []
    # "Bitte schick ..." still starts with the imperative.
    lead = re.match(r"^(?:(?:bitte|please)\b[\s,]*)?", norm).end()

    def is_command(kind: str, start: int) -> bool:
        # A non-leading imperative spelling only counts at a clause start
        # ("..., und mach ein Follow-up"), not as a verb in a statement
        # ("ich mach das bitte selbst").
        if kind != "imperative" or start == lead:
            return True
        return bool(re.search(IMPERATIVE_CLAUSE_START, norm[:start]))

    for kind, patterns, weight in (
        ("imperative", IMPERATIVE_PATTERNS, 0.6),
        ("request", REQUEST_PATTERNS, 0.6),
    ):
        for pattern in patterns:
            m = next((m for m in re.finditer(pattern, norm) if is_command(kind, m.start())), None)
            if not m:
                continue
            bonus = weight if score == 0 else 0.15
            if m.start() == lead:
                bonus += 0.15
                reasons.append(f"starts with {kind} '{pattern}'")
            else:
                reasons.append(f"matched {kind} pattern '{pattern}'")
            score += bonus
            break

    if score > 0:
        if any(re.search(p, norm) for p in POLITENESS_PATTERNS):
            score += 0.1
            reasons.append("politeness marker")
        if norm.endswith("!"):
            score += 0.1
            reasons.append("exclamation emphasis")
        if addressed:
            score += 0.1
            reasons.append("explicit addressee")
        return min(score, 0.95), ", ".join(reasons)

    return 0.0, "no task signal"


def demo() -> None:
    state = LiveCopilotState()
    samples = [
        Utterance("Alex", "Das ist ein Problem mit der Champions League."),
        Utterance("Sarah", "Nico, kannst du das morgen an den Kunden schicken?"),
        Utterance("Tom", "Wie hoch war der Umsatz letztes Jahr?"),
        Utterance("Mila", "hm"),
        Utterance("Sarah", "Leon, prüf bitte noch den Vertrag und mach ein Follow-up."),
        Utterance("Tom", "Was meintest du mit dem Angebot?"),
        Utterance("Sarah", "Alex, schick mir bitte bis Freitag das Angebot."),
    ]

    for item in samples:
        c = state.ingest(item)
        print(f"[{item.speaker}] {item.text}")
        print(f"  -> kind={c.kind} confidence={c.confidence:.2f} mentions_me={c.mentions_me} directed_to_me={c.directed_to_me}")
        print(f"  -> reason={c.reason}")

    print()
    print(state.answer_last_question() or "LAST_QUESTION: none")
    print(state.show_last_task_for_me() or "LAST_TASK_FOR_ME: none")
    print(state.search_custom("What do I need to answer next?"))


if __name__ == "__main__":
    demo()
