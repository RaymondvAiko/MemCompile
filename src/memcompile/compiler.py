"""Deterministic single-pass source-preserving view compiler."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from typing import Iterable

from .provenance import SourceRef
from .views import EXTRACTORS, _line_byte_index

COMPILER_VERSION = "det-v0.3.0"
VALID_VIEWS = ("text", "ui", "diff", "schema", "proc")


@dataclass(frozen=True)
class SourceRecord:
    record_id: str
    raw_bytes: bytes
    thread: str = "default"
    offset: int = 0
    title: str = ""
    role: str = "user"
    revision: str = ""

    @property
    def digest(self) -> str:
        return self.revision or sha256(self.raw_bytes).hexdigest()


@dataclass(frozen=True)
class CompiledUnit:
    unit_id: str
    kind: str
    ref: SourceRef
    searchable_text: str
    compiler_version: str = COMPILER_VERSION
    score: float = 0.0

    @property
    def locator(self) -> str:
        return self.ref.cite()


@dataclass(frozen=True)
class CompilerConfig:
    views: tuple[str, ...] = VALID_VIEWS
    target_text_bytes: int = 1536
    overlap_lines: int = 2
    max_units_per_record: int = 64

    def __post_init__(self) -> None:
        bad = [v for v in self.views if v not in EXTRACTORS]
        if bad:
            raise ValueError(f"Unknown compiler views: {bad}. Valid: {VALID_VIEWS}")


class DeterministicCompiler:
    """Zero-LLM-call source-preserving compiler emitting byte-offset-anchored views."""

    def __init__(self, config: CompilerConfig | None = None) -> None:
        self.config = config or CompilerConfig()

    def compile(self, record: SourceRecord) -> list[CompiledUnit]:
        raw = record.raw_bytes
        if not raw:
            return []
        rev = record.digest
        line_idx = _line_byte_index(raw)
        if not line_idx:
            return []

        units: list[CompiledUnit] = []
        seen_keys: set[tuple[str, int, int]] = set()
        title_prefix = f"[Title: {record.title}] " if record.title else ""

        for view_name in self.config.views:
            if len(units) >= self.config.max_units_per_record:
                break
            extractor = EXTRACTORS[view_name]
            if view_name == "text":
                raw_spans = extractor(
                    raw,
                    line_idx,
                    record_id=record.record_id,
                    thread=record.thread,
                    offset=record.offset,
                    revision=rev,
                    target_bytes=self.config.target_text_bytes,
                    overlap_lines=self.config.overlap_lines,
                )
            else:
                raw_spans = extractor(
                    raw,
                    line_idx,
                    record_id=record.record_id,
                    thread=record.thread,
                    offset=record.offset,
                    revision=rev,
                )

            for sp in raw_spans:
                if len(units) >= self.config.max_units_per_record:
                    break
                key = (sp.kind, sp.ref.start_byte, sp.ref.end_byte)
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                uid_seed = f"{COMPILER_VERSION}|{record.record_id}|{sp.kind}|{sp.ref.start_byte}:{sp.ref.end_byte}"
                uid = f"{sp.kind[:3]}_{sha256(uid_seed.encode()).hexdigest()[:12]}"
                searchable = f"[{sp.kind.upper()} {sp.ref.cite()}] {title_prefix}{sp.searchable_text}".strip()
                units.append(
                    CompiledUnit(
                        unit_id=uid,
                        kind=sp.kind,
                        ref=sp.ref,
                        searchable_text=searchable,
                        compiler_version=COMPILER_VERSION,
                    )
                )
        return units

    def compile_many(self, records: Iterable[SourceRecord]) -> list[CompiledUnit]:
        out: list[CompiledUnit] = []
        for rec in records:
            out.extend(self.compile(rec))
        return out
