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
