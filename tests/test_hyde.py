from dataclasses import dataclass

import pytest

from kfaas_gaps.hyde import HYDE_PROMPT, hypothetical_passage
from kfaas_gaps.llm import BudgetExceededError


@dataclass
class _Reply:
    content: str


class FakeChat:
    def __init__(self, reply="", error=None):
        self.reply, self.error, self.calls = reply, error, []

    def chat(self, messages, max_tokens=800):
        self.calls.append((messages, max_tokens))
        if self.error:
            raise self.error
        return _Reply(self.reply)


def test_the_passage_is_the_reply_on_one_line():
    chat = FakeChat("Rollout freeze starts Friday.\n\n  Ping #release before merging.")
    passage, problem = hypothetical_passage("When is the freeze?", chat)
    assert (passage, problem) == ("Rollout freeze starts Friday. Ping #release before merging.", None)
    messages, max_tokens = chat.calls[0]
    assert messages[0]["content"] == HYDE_PROMPT
    assert messages[1]["content"] == "When is the freeze?"
    assert max_tokens == 300


def test_an_empty_reply_falls_back_to_the_question():
    assert hypothetical_passage("q?", FakeChat("   ")) == ("q?", "empty passage; searched with the question")


def test_client_errors_reach_the_caller():
    with pytest.raises(BudgetExceededError):
        hypothetical_passage("q?", FakeChat(error=BudgetExceededError("spent")))
