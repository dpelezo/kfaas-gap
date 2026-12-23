"""What the agent said, and whether its model was ever given what its search found.

When search found the answer and the agent still got it wrong, one of two things happened: the
text never reached the model, which is a fault in the code, or the model had it and didn't use it,
which is a matter for the prompt or the model. The trace can tell them apart, with no model call:
`reached` looks for the found text, word for word, in the inputs of the trace's model steps.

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


def given_to_model(steps: list[dict]) -> str:
    """Every word the trace's model steps were given, in order. "" when the trace doesn't hold it."""
    kinds = ((s, str(s.get("run_type") or s.get("type") or "").lower()) for s in steps)
    inputs = [s.get("inputs") if "run_type" in s else s.get("input") for s, k in kinds if k in _MODEL]
    return " ".join(w for i in inputs for text in _strings(i) for w in words(text))


_MODEL = ("llm", "generation")


def reached(passages: list[str], given: str) -> str:
    """Whether the model was given these passages: yes, no, partly, or unknown."""
    if not given:
        return "unknown"
    given = f" {given} "
    seen = []
    for passage in passages:
        w = words(passage)
        if len(w) < FEWEST:
            continue
        runs = [w[i : i + RUN] for i in range(0, max(1, len(w) - RUN + 1), RUN)]
        seen.append(sum(f" {' '.join(r)} " in given for r in runs) / len(runs))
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
        blocks = [v.get("text") for v in value if isinstance(v, dict) and v.get("type") == "text"]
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
