"""Token counting, hard prompt budgets, and multi-stage usage accounting."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, Sequence

from .types import Message, Usage


class TokenCounter(Protocol):
    """Exact or declared token counter for prompt budget enforcement."""

    name: str

    def count(self, text: str) -> int: ...

    def count_messages(self, messages: Sequence[Message]) -> int: ...


class UTF8ByteCounter:
    """Exact UTF-8 byte counter (zero external dependencies)."""

    name = "utf8-byte-v1"

    def count(self, text: str) -> int:
        return len(text.encode("utf-8"))

    def count_messages(self, messages: Sequence[Message]) -> int:
        rendered = "\n".join(f"{m.role}\n{m.content}" for m in messages) + "\nassistant\n"
        return len(rendered.encode("utf-8"))


class CharDiv4Counter:
    """Conservative ceil(len(bytes)/3.5) token estimator when no tokenizer is supplied."""

    name = "approx-char-v1"

    def count(self, text: str) -> int:
        b = len(text.encode("utf-8"))
        return (b * 10 + 34) // 35 if b else 0

    def count_messages(self, messages: Sequence[Message]) -> int:
        # Include 8 tokens overhead per message + 4 priming tokens
        total = 4
        for m in messages:
            total += 8 + self.count(m.role) + self.count(m.content)
        return total


class CallableTokenCounter:
    """Wrap any exact tokenizer callable (e.g. tiktoken encode or HF tokenizer)."""

    def __init__(self, encode_fn, *, name: str = "custom-tokenizer", per_message_overhead: int = 6):
        self._encode = encode_fn
        self.name = name
        self._overhead = per_message_overhead

    def count(self, text: str) -> int:
        return len(self._encode(text))

    def count_messages(self, messages: Sequence[Message]) -> int:
        total = 4
        for m in messages:
            total += self._overhead + self.count(m.role) + self.count(m.content)
        return total


@dataclass(frozen=True)
class PromptBudget:
    """Hard upper bound on reader prompt tokens."""

    max_reader_tokens: int = 800
    target_reader_tokens: int = 720

    def __post_init__(self) -> None:
        if type(self.max_reader_tokens) is not int or self.max_reader_tokens <= 0:
            raise ValueError("max_reader_tokens must be a positive integer")
        if type(self.target_reader_tokens) is not int or self.target_reader_tokens <= 0:
            raise ValueError("target_reader_tokens must be a positive integer")


@dataclass(frozen=True)
class UsageEntry:
    stage: str  # "navigator", "selector", "reader", "oneshot"
    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cached_tokens: int = 0
    reasoning_tokens: int = 0
    latency_ms: float = 0.0


@dataclass
class UsageLedger:
    """Honest stage-separated accounting of all online model calls."""

    entries: list[UsageEntry] = field(default_factory=list)

    def record(
        self,
        stage: str,
        model: str,
        usage: Usage,
        *,
        cached_tokens: int = 0,
        reasoning_tokens: int = 0,
        latency_ms: float = 0.0,
    ) -> None:
        self.entries.append(
            UsageEntry(
                stage=stage,
                model=model,
                prompt_tokens=usage.prompt_tokens,
                completion_tokens=usage.completion_tokens,
                total_tokens=usage.total_tokens,
                cached_tokens=cached_tokens,
                reasoning_tokens=reasoning_tokens,
                latency_ms=latency_ms,
            )
        )

    @property
    def total_online_tokens(self) -> int:
        return sum(e.total_tokens for e in self.entries)

    @property
    def total_prompt_tokens(self) -> int:
        return sum(e.prompt_tokens for e in self.entries)

    @property
    def total_completion_tokens(self) -> int:
        return sum(e.completion_tokens for e in self.entries)

    def by_stage(self) -> dict[str, dict[str, int | float]]:
        out: dict[str, dict[str, int | float]] = {}
        for e in self.entries:
            slot = out.setdefault(
                e.stage,
                {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "latency_ms": 0.0},
            )
            slot["calls"] += 1
            slot["prompt_tokens"] += e.prompt_tokens
            slot["completion_tokens"] += e.completion_tokens
            slot["total_tokens"] += e.total_tokens
            slot["latency_ms"] = round(float(slot["latency_ms"]) + e.latency_ms, 2)
        return out
