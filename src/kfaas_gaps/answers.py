"""What the agent said, and whether its model was ever given what its search found.

When search found the answer and the agent still got it wrong, one of two things happened: the
text never reached the model, which is a fault in the code, or the model had it and didn't use it,
which is a matter for the prompt or the model. The trace can tell them apart, with no model call:
`reached` looks for the found text, word for word, in the input of the step that wrote the answer.

It compares short runs of words, so spacing, punctuation and JSON escapes don't matter. Text that a
step summarised or translated on the way isn't found, and the report says so.
"""

from __future__ import annotations

import json
import re
from typing import Any

from kfaas_gaps.trace_docs import parsed

RUN = 6  # words compared at a time
FEWEST = 3  # a passage of fewer words could be anywhere by chance
MOST = 0.8  # of a passage's runs, for it to count as given to the model
ANSWER_KEYS = ("answer", "final_answer", "output", "response", "result", "content", "text", "messages")
LONGEST_ANSWER = 800
_WORD = re.compile(r"\w+")
_ESCAPE = re.compile(r"\\(?:u([0-9a-fA-F]{4})|[nrt\"/])")


def _unescaped(found: re.Match[str]) -> str:
    return chr(int(found.group(1), 16)) if found.group(1) else " "


def words(text: str) -> list[str]:
    return _WORD.findall(_ESCAPE.sub(_unescaped, text).casefold())


def same_question(text: str) -> str:
    """One form for a question asked twice in the same words."""
    return " ".join(words(text)) or text


def _strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        value = list(value.values())
    return [s for v in value for s in _strings(v)] if isinstance(value, list) else []


class Given:
    """The words one model step was given, each input text on its own, so words from two messages
    never read as one passage."""

    def __init__(self, texts: list[str]):
        self.texts = [w for w in map(words, texts) if w]
        self._runs: dict[int, set[tuple[str, ...]]] = {}

    def holds(self, run: tuple[str, ...]) -> bool:
        n = len(run)
        if n not in self._runs:
            self._runs[n] = {tuple(t[i : i + n]) for t in self.texts for i in range(len(t) - n + 1)}
        return run in self._runs[n]


def _is_model_step(step: dict) -> bool:
    return str(step.get("run_type") or step.get("type") or "").lower() in ("llm", "generation")


def given_for_answer(steps: list[dict], answer: str) -> Given:
    """What the step that wrote the answer was given. An earlier step, one that plans or summarises,
    may have seen more, and that isn't what the answer was written from. The step is the last whose
    output holds the answer, or else the last by start time. With neither to go by, every model
    step counts."""
    models = [s for s in steps if _is_model_step(s)]
    times = [str(s.get("start_time") or s.get("startTime") or "") for s in models]
    if all(times):
        models = [s for _, s in sorted(zip(times, models, strict=True), key=lambda t: t[0])]
    said = f" {' '.join(words(answer))} "
    wrote = [s for s in models if said.strip() and any(said in f" {' '.join(words(t))} " for t in _output(s))]
    chosen = wrote[-1:] or (models[-1:] if all(times) else models)
    inputs = [s.get("inputs") if "run_type" in s else s.get("input") for s in chosen]
    return Given([text for i in inputs for text in _strings(i)])


def _output(step: dict) -> list[str]:
    return _strings(step.get("outputs") if "run_type" in step else step.get("output"))


def reached(passages: list[str], given: Given | None) -> str:
    """Whether these passages were given to the model: yes, no, partly, or unknown."""
    if not given or not given.texts:
        return "unknown"
    seen = []
    for passage in passages:
        w = words(passage)
        if len(w) < FEWEST:
            continue
        last = max(0, len(w) - RUN)  # the end always gets a run of its own, so a cut end is noticed
        runs = [tuple(w[i : i + RUN]) for i in sorted({*range(0, last, RUN), last})]
        seen.append(sum(map(given.holds, runs)) / len(runs))
    if not seen:
        return "unknown"
    if all(share >= MOST for share in seen):
        return "yes"
    return "partly" if any(seen) else "no"


def answer_of(value: Any, depth: int = 6) -> str:
    """The agent's answer from a trace's output: a string, the usual key of an object, or the last
    thing the assistant said in a list of messages. "" when none is found."""
    value = parsed(value)
    if isinstance(value, str):
        return value.strip()
    if depth == 0:
        return ""
    if isinstance(value, dict):
        inner = value.get("kwargs")
        if isinstance(inner, dict):  # a message as LangChain stores it
            return answer_of(inner, depth - 1)
        for key in ANSWER_KEYS:
            found = answer_of(value[key], depth - 1) if value.get(key) else ""
            if found:
                return found
        only = [v for v in value.values() if isinstance(v, str) and v.strip()]
        return only[0].strip() if len(only) == 1 else ""
    if isinstance(value, list):
        blocks = [
            v.get("text") for v in value if isinstance(v, dict) and v.get("type") in ("text", "output_text")
        ]
        if blocks:
            return " ".join(b.strip() for b in blocks if isinstance(b, str)).strip()
        for message in reversed(value):
            if _by_the_agent(message):
                found = answer_of(message, depth - 1)
                if found:
                    return found
    return ""


def _by_the_agent(message: Any) -> bool:
    if not isinstance(message, dict):
        return False
    inner = message.get("kwargs")
    fields = {**message, **inner} if isinstance(inner, dict) else message
    who = str(fields.get("role") or fields.get("type") or "").lower()
    return who in ("assistant", "ai", "aimessage", "model") or "AIMessage" in json.dumps(message.get("id"))


def short(answer: str) -> str:
    return answer if len(answer) <= LONGEST_ANSWER else answer[:LONGEST_ANSWER].rstrip() + " …"
