import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from live_copilot import LiveCopilotState, Utterance, classify_utterance  # noqa: E402

NAMES = ["alex", "team"]


@pytest.mark.parametrize(
    "text, kind, directed",
    [
        ("Alex, prüf den Vertrag!", "task", True),
        ("Prüf den Vertrag!", "task", False),
        ("Kannst du das bis morgen schicken?", "task", True),
        ("Nico, kannst du das morgen an den Kunden schicken?", "task", False),
        ("Alex, can you tell me why the build failed, please?", "question", True),
        ("Was meintest du mit dem Angebot?", "question", True),
        ("Wie hoch war der Umsatz letztes Jahr?", "question", False),
        ("Ich mach das morgen fertig, keine Sorge.", "context", False),
        ("Alex hat das gestern schon an den Kunden geschickt.", "context", False),
        ("hm", "irrelevant", False),
        ("", "irrelevant", False),
    ],
)
def test_classification(text, kind, directed):
    c = classify_utterance(text, NAMES)
    assert (c.kind, c.directed_to_me) == (kind, directed), c.reason


def test_name_hints_are_normalized_and_whole_word():
    assert classify_utterance("Alex, prüf den Vertrag!", ["Alex", " ", ""]).mentions_me
    assert not classify_utterance("Wir spielen heute Steam-Spiele.", NAMES).mentions_me
    assert not classify_utterance("Alexander hat angerufen.", NAMES).mentions_me
    assert classify_utterance("Ich frage mal das Team dazu.", NAMES).mentions_me


def test_trailing_vocative_addresses_me():
    c = classify_utterance("Schick das bitte noch heute raus, Alex.", NAMES)
    assert c.kind == "task" and c.directed_to_me


def test_info_question_is_tracked_as_last_question():
    state = LiveCopilotState(my_names=NAMES)
    state.ingest(Utterance("Sarah", "Alex, can you tell me why the build failed, please?"))
    assert state.last_open_question is not None
    assert state.last_task_for_me is None


def test_task_for_someone_else_is_not_mine():
    state = LiveCopilotState(my_names=NAMES)
    state.ingest(Utterance("Sarah", "Alex, schick mir bitte das Angebot."))
    state.ingest(Utterance("Sarah", "Nico, kannst du das morgen schicken?"))
    assert state.last_task_for_me.utterance.text == "Alex, schick mir bitte das Angebot."


@pytest.mark.parametrize(
    "text, kind, directed",
    [
        # could you explain == can you explain (info-seeking, not a task)
        ("Alex, could you explain the discrepancy?", "question", True),
        # request opener before a comma is not an addressee
        ("Can you, by Friday, send the offer?", "task", True),
        ("Kannst du, wenn es geht, das Angebot schicken?", "task", True),
        # question cue inside an embedded clause does not override the command
        ("Alex, schick mir bitte deine Antwort auf die Frage: Was meinst du damit?", "task", True),
        # first-person statement using an imperative spelling is not a command
        ("Alex, ich mach das bitte selbst.", "context", True),
        # a later imperative after a conjunction still counts
        ("Leon, prüf bitte noch den Vertrag und mach ein Follow-up.", "task", False),
    ],
)
def test_audit_regressions(text, kind, directed):
    c = classify_utterance(text, NAMES)
    assert (c.kind, c.directed_to_me) == (kind, directed), c.reason


def test_name_in_list_is_not_direct_address():
    state = LiveCopilotState(my_names=NAMES)
    state.ingest(Utterance("Sarah", "Alex, schick mir bitte das Angebot."))
    c = state.ingest(Utterance("Sarah", "Check the records for Sarah, Alex, and Tom."))
    assert not c.directed_to_me
    assert not classify_utterance("Invite Sarah, Tom, Alex.", NAMES).directed_to_me
    assert classify_utterance("Kannst du, Alex, das machen?", NAMES).directed_to_me
    assert state.last_task_for_me.utterance.text == "Alex, schick mir bitte das Angebot."
