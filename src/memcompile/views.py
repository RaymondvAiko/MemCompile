"""Deterministic, source-preserving structural view extractors (zero LLM calls).

Preserves every byte offset, Unicode character, private-use glyph, punctuation mark,
and structural adjacency without benchmark-specific semantic heuristics.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

from .provenance import SourceRef

_UI_LINE_RE = re.compile(
    r"(?:^\s*\[\w[\w-]*\]\s+|\b(?:button|textbox|combobox|checkbox|radio|tab|tablist|menu|menuitem|"
    r"dialog|heading|columnheader|row|grid|link|option|listbox|alert|status|switch|slider)\b)",
    re.I,
)
_DIFF_LINE_RE = re.compile(
    r"(?:^\s*(?:[+-]{1,3}\s|@@\s|CHANGE:|DIFF:|UPDATED:|REVERTED:|ROLLBACK:|BEFORE:|AFTER:|OLD:|NEW:)|"
    r"\b(?:changed\s+from|updated\s+from|reverted\s+to|replaced\s+with|transitioned\s+from|->|=>)\b)",
    re.I,
)
_SCHEMA_LINE_RE = re.compile(
    r"(?:^\s*(?:[A-Za-z0-9_.\-/ ]{1,48}\s*:\s*\S|\"[A-Za-z0-9_.\-]{1,48}\"\s*:|\|[^|]+\|)|"
    r"\b(?:schema|field|column|required|optional|type|constraint|table|enum|default)\b)",
    re.I,
)
_PROC_LINE_RE = re.compile(
    r"(?:^\s*(?:\d+[.)]\s+|step\s+\d+|action\s*:|cmd\s*:|command\s*:|tool\s*:|result\s*:|outcome\s*:|"
    r"\[\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2})|"
    r"\b(?:executed|clicked|navigated|deployed|rolled\s+back|approved|rejected|migrated)\b)",
    re.I,
)


@dataclass(frozen=True)
class RawViewSpan:
    kind: str
    ref: SourceRef
    searchable_text: str


def _line_byte_index(raw_bytes: bytes) -> list[tuple[int, int, str]]:
    """Return list of (start_byte, end_byte, line_text) for 1-based lines preserving exact UTF-8 offsets."""
    lines_b = raw_bytes.splitlines(keepends=True)
    out: list[tuple[int, int, str]] = []
    pos = 0
    for lb in lines_b:
        start = pos
        pos += len(lb)
        text = lb.decode("utf-8", errors="strict")
        out.append((start, pos, text))
    return out


def _group_matching_lines(
    line_idx: Sequence[tuple[int, int, str]],
    matched: Sequence[int],
    *,
    kind: str,
    record_id: str,
    thread: str,
    offset: int,
    revision: str,
    context_radius: int = 1,
    max_span_bytes: int = 1600,
    max_units: int = 16,
) -> list[RawViewSpan]:
    """Merge nearby matching line indices into contiguous verbatim byte spans."""
    if not matched:
        return []
    n = len(line_idx)
    ranges: list[list[int]] = []
    for idx in matched:
        lo = max(0, idx - context_radius)
        hi = min(n - 1, idx + context_radius)
        if ranges and lo <= ranges[-1][1] + 2:
            ranges[-1][1] = max(ranges[-1][1], hi)
        else:
            ranges.append([lo, hi])

    spans: list[RawViewSpan] = []
    for lo, hi in ranges:
        cur_lo = lo
        while cur_lo <= hi and len(spans) < max_units:
            b_start = line_idx[cur_lo][0]
            cur_hi = cur_lo
            while cur_hi + 1 <= hi and (line_idx[cur_hi + 1][1] - b_start) <= max_span_bytes:
                cur_hi += 1
            b_end = line_idx[cur_hi][1]
            excerpt = "".join(line_idx[i][2] for i in range(cur_lo, cur_hi + 1))
            ref = SourceRef(
                record_id=record_id,
                start_byte=b_start,
                end_byte=b_end,
                thread=thread,
                offset=offset,
                line_lo=cur_lo + 1,
                line_hi=cur_hi + 1,
                revision=revision,
            )
            spans.append(RawViewSpan(kind=kind, ref=ref, searchable_text=excerpt))
            cur_lo = cur_hi + 1
    return spans


def extract_text_units(
    raw_bytes: bytes,
    line_idx: Sequence[tuple[int, int, str]],
    *,
    record_id: str,
    thread: str,
    offset: int,
    revision: str,
    target_bytes: int = 1536,
    overlap_lines: int = 2,
) -> list[RawViewSpan]:
    """Full-depth contiguous verbatim text windows covering 100% of source lines."""
    if not line_idx:
        return []
    spans: list[RawViewSpan] = []
    n = len(line_idx)
    i = 0
    while i < n:
        b_start = line_idx[i][0]
        j = i
        while j + 1 < n and (line_idx[j + 1][1] - b_start) <= target_bytes:
            j += 1
        b_end = line_idx[j][1]
        excerpt = "".join(line_idx[k][2] for k in range(i, j + 1))
        ref = SourceRef(
            record_id=record_id,
            start_byte=b_start,
            end_byte=b_end,
            thread=thread,
            offset=offset,
            line_lo=i + 1,
            line_hi=j + 1,
            revision=revision,
        )
        spans.append(RawViewSpan(kind="text", ref=ref, searchable_text=excerpt))
        if j + 1 >= n:
            break
        step = max(1, (j - i + 1) - overlap_lines)
        i += step
    return spans


def extract_ui_units(
    raw_bytes: bytes,
    line_idx: Sequence[tuple[int, int, str]],
    *,
    record_id: str,
    thread: str,
    offset: int,
    revision: str,
) -> list[RawViewSpan]:
    matched = [i for i, (_, _, line) in enumerate(line_idx) if _UI_LINE_RE.search(line)]
    return _group_matching_lines(
        line_idx, matched, kind="ui", record_id=record_id, thread=thread, offset=offset, revision=revision
    )


def extract_diff_units(
    raw_bytes: bytes,
    line_idx: Sequence[tuple[int, int, str]],
    *,
    record_id: str,
    thread: str,
    offset: int,
    revision: str,
) -> list[RawViewSpan]:
    matched = [i for i, (_, _, line) in enumerate(line_idx) if _DIFF_LINE_RE.search(line)]
    return _group_matching_lines(
        line_idx, matched, kind="diff", record_id=record_id, thread=thread, offset=offset, revision=revision
    )


def extract_schema_units(
    raw_bytes: bytes,
    line_idx: Sequence[tuple[int, int, str]],
    *,
    record_id: str,
    thread: str,
    offset: int,
    revision: str,
) -> list[RawViewSpan]:
    matched = [i for i, (_, _, line) in enumerate(line_idx) if _SCHEMA_LINE_RE.search(line)]
    return _group_matching_lines(
        line_idx, matched, kind="schema", record_id=record_id, thread=thread, offset=offset, revision=revision
    )


def extract_proc_units(
    raw_bytes: bytes,
    line_idx: Sequence[tuple[int, int, str]],
    *,
    record_id: str,
    thread: str,
    offset: int,
    revision: str,
) -> list[RawViewSpan]:
    matched = [i for i, (_, _, line) in enumerate(line_idx) if _PROC_LINE_RE.search(line)]
    return _group_matching_lines(
        line_idx, matched, kind="proc", record_id=record_id, thread=thread, offset=offset, revision=revision
    )


EXTRACTORS = {
    "text": extract_text_units,
    "ui": extract_ui_units,
    "diff": extract_diff_units,
    "schema": extract_schema_units,
    "proc": extract_proc_units,
}
