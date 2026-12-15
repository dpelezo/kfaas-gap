"""Hypothetical documents for vector search (HyDE): the model writes a short passage that would
answer the question, and that passage, not the question, is embedded and searched.

Semantic questions are worded to share few words with their documents, so neither keyword search
nor the question's own embedding finds them (bench/results: 16 of the 22 tuning questions with no
gold document in the detector's pool are semantic). A passage written like a company document
sits closer to the real one in embedding space. Its invented specifics can be wrong; it's only a
search key, never evidence.

    passage, problem = hypothetical_passage(question, client)
"""

from __future__ import annotations

from typing import Any, Protocol

HYDE_PROMPT = """You help search a company's internal documents (chat messages, tickets, wiki pages, emails,
pull requests, meeting notes).

Write one short passage, about 100 words, as it might appear in such a document and answer the
question. Use the words a colleague would write, with plausible names and specifics. Don't explain,
don't hedge and don't mention the question. Reply with the passage only."""

HYDE_TOKENS = 300


class Chat(Protocol):
    def chat(self, messages: list[dict[str, str]], max_tokens: int = ...) -> Any: ...


def hypothetical_passage(question: str, client: Chat) -> tuple[str, str | None]:
    """The passage, or the question itself and a problem when the reply is empty. Errors from
    the client (a failed call, a spent budget) are raised to the caller."""
    reply = client.chat(
        [{"role": "system", "content": HYDE_PROMPT}, {"role": "user", "content": question}],
        max_tokens=HYDE_TOKENS,
    )
    text = " ".join((reply.content or "").split())
    if not text:
        return question, "empty passage; searched with the question"
    return text, None
