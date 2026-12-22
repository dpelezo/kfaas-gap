"""A scripted stand-in for the model, for the sample report only.

sample/replies.json says which page holds each sample question's answer (none, when no page does).
The stand-in says "yes" when that page is among the documents it's shown, so the real detector,
search and report run end to end with no key and no network. It says nothing about accuracy.
"""

from __future__ import annotations

import json
import os
import re

from kfaas_gaps.detector import COMPLETE_PROMPT, REWRITE_PROMPT
from kfaas_gaps.llm import Reply

SAMPLE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sample")
_SHOWN = re.compile(r"^\[document\] id=(\S+) source=", re.M)


class SampleChat:
    def __init__(self) -> None:
        with open(os.path.join(SAMPLE, "replies.json"), encoding="utf-8") as fh:
            self.page_with_answer: dict[str, str | None] = json.load(fh)

    def chat(self, messages: list[dict[str, str]], max_tokens: int = 800) -> Reply:
        system, user = messages[0]["content"], messages[1]["content"]
        question = user.partition("\n")[0].removeprefix("Question: ")
        page = self.page_with_answer[question]
        if system.startswith(REWRITE_PROMPT[:40]):
            data: dict = {"queries": [question]}
        elif system.startswith(COMPLETE_PROMPT[:200]):
            data = {"adds_needed_facts": []}
        else:
            found = page is not None and page in _SHOWN.findall(user)
            data = {"contains_answer": found, "document_ids": [page] if found else [], "partial_ids": []}
        return Reply(json.dumps(data), {}, "stop", None, 0.0)
