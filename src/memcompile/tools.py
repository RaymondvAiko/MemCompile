"""Minimal tool registry, repaired JSON schema adapter, and source-backed execution."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from .provenance import SourceRef

_FENCE_RE = re.compile(r"^```(?:json)?[ \t]*\r?\n(.*?)\r?\n```$", re.S | re.I)
_TRAILING_COMMA_RE = re.compile(r",(\s*[\]}])")

TOOL_SCHEMAS: dict[str, dict[str, Any]] = {
    "search_units": {
        "description": "Search deterministic compiled views (text, ui, diff, schema, proc) with provenance locators.",
        "required": ["query"],
        "fields": {
            "query": {"type": "str"},
            "unit_type": {"type": "enum", "values": ("text", "ui", "diff", "schema", "proc"), "optional": True},
            "top_k": {"type": "int", "min": 1, "max": 12, "default": 6},
        },
    },
    "grep_raw": {
        "description": "Exact case-insensitive literal substring search across raw archived turns.",
        "required": ["pattern"],
        "fields": {
            "pattern": {"type": "str"},
            "thread": {"type": "str", "optional": True},
            "top_k": {"type": "int", "min": 1, "max": 12, "default": 6},
        },
    },
    "read_turn": {
        "description": "Read exact verbatim lines [line_lo, line_hi] from an archived turn by record_id.",
        "required": ["record_id"],
        "fields": {
            "record_id": {"type": "str"},
            "line_lo": {"type": "int", "min": 1, "max": 200000, "default": 1},
            "line_hi": {"type": "int", "min": 1, "max": 200000, "default": 80},
        },
    },
    "thread_timeline": {
        "description": "List turns in chronological order for a thread (with IDs, titles, and short excerpts).",
        "required": ["thread"],
        "fields": {
            "thread": {"type": "str"},
            "limit": {"type": "int", "min": 1, "max": 40, "default": 16},
        },
    },
}


@dataclass(frozen=True)
class ObservedSpan:
    """An immutable verbatim evidence span observed by the navigator."""

    span_id: str
    kind: str
    ref: SourceRef
    text: str


def _wrap_payload(obj: Any, repairs: list[str]) -> tuple[bool, dict[str, Any] | None, list[str], str]:
    if isinstance(obj, dict):
        if isinstance(obj.get("tool_calls"), list):
            return True, obj, repairs, "ok"
        if isinstance(obj.get("name"), str) and any(k in obj for k in ("arguments", "args", "params", "parameters")):
            return True, {"tool_calls": [obj]}, [*repairs, "wrap_single_call"], "ok"
        return False, None, repairs, "missing_tool_calls"
    if isinstance(obj, list):
        return True, {"tool_calls": obj}, [*repairs, "wrap_bare_array"], "ok"
    return False, None, repairs, "not_object_or_array"


def parse_router_json(raw_text: str) -> tuple[bool, dict[str, Any] | None, list[str], str]:
    """Bounded deterministic syntactic repair for router JSON outputs."""
    repairs: list[str] = []
    if not isinstance(raw_text, str) or not raw_text.strip():
        return False, None, repairs, "empty_output"
    s = raw_text.strip()
    m = _FENCE_RE.match(s)
    if m:
        s = m.group(1).strip()
        repairs.append("strip_fence")
    try:
        return _wrap_payload(json.loads(s), repairs)
    except ValueError:
        pass

    s2 = _TRAILING_COMMA_RE.sub(r"\1", s)
    if s2 != s:
        repairs.append("strip_trailing_comma")
        try:
            return _wrap_payload(json.loads(s2), repairs)
        except ValueError:
            pass

    if s2.startswith(("{", "[")):
        stack: list[str] = []
        in_str = False
        esc = False
        ok_prefix = True
        for ch in s2:
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch in "{[":
                    stack.append("}" if ch == "{" else "]")
                elif ch in "}]":
                    if not stack or stack[-1] != ch:
                        ok_prefix = False
                        break
                    stack.pop()
        if ok_prefix and not in_str and 0 < len(stack) <= 4:
            cand = _TRAILING_COMMA_RE.sub(r"\1", s2 + "".join(reversed(stack)))
            try:
                return _wrap_payload(json.loads(cand), [*repairs, "close_delimiters"])
            except ValueError:
                pass
    return False, None, repairs, "unparseable_json"


def _coerce_int(val: Any) -> tuple[bool, int | None]:
    if isinstance(val, bool):
        return False, None
    if isinstance(val, int):
        return True, val
    if isinstance(val, str) and re.fullmatch(r"-?\d+", val.strip()):
        return True, int(val.strip())
    return False, None


def normalize_tool_call(raw_call: Any) -> dict[str, Any]:
    if not isinstance(raw_call, dict):
        return {"ok": False, "tool_name": "", "arguments": None, "error": "call_not_dict", "repairs": []}
    name = raw_call.get("name")
    if not isinstance(name, str) or name not in TOOL_SCHEMAS:
        return {"ok": False, "tool_name": str(name or ""), "arguments": None, "error": "unknown_tool", "repairs": []}
    schema = TOOL_SCHEMAS[name]
    repairs: list[str] = []

    arg_keys = [k for k in ("arguments", "args", "params", "parameters") if k in raw_call]
    if len(arg_keys) != 1 or not isinstance(raw_call[arg_keys[0]], dict):
        return {"ok": False, "tool_name": name, "arguments": None, "error": "bad_arguments_wrapper", "repairs": repairs}
    if arg_keys[0] != "arguments":
        repairs.append(f"alias_{arg_keys[0]}")
    raw_args = dict(raw_call[arg_keys[0]])

    # Safe field aliases
    if name == "grep_raw" and "query" in raw_args and "pattern" not in raw_args:
        raw_args["pattern"] = raw_args.pop("query")
        repairs.append("alias_query_to_pattern")
    if name == "search_units" and "k" in raw_args and "top_k" not in raw_args:
        raw_args["top_k"] = raw_args.pop("k")
        repairs.append("alias_k_to_top_k")
    if name == "read_turn" and "turn_id" in raw_args and "record_id" not in raw_args:
        raw_args["record_id"] = raw_args.pop("turn_id")
        repairs.append("alias_turn_id_to_record_id")

    norm: dict[str, Any] = {}
    for req in schema["required"]:
        if req not in raw_args or raw_args[req] is None:
            return {"ok": False, "tool_name": name, "arguments": None, "error": f"missing_{req}", "repairs": repairs}

    for field, spec in schema["fields"].items():
        if field not in raw_args or raw_args[field] is None:
            if "default" in spec:
                norm[field] = spec["default"]
            continue
        val = raw_args[field]
        ftype = spec["type"]
        if ftype == "str":
            if not isinstance(val, str) or not val.strip():
                return {"ok": False, "tool_name": name, "arguments": None, "error": f"bad_str_{field}", "repairs": repairs}
            norm[field] = val.strip()
        elif ftype == "enum":
            if not isinstance(val, str) or val.strip() not in spec["values"]:
                return {"ok": False, "tool_name": name, "arguments": None, "error": f"bad_enum_{field}", "repairs": repairs}
            norm[field] = val.strip()
        elif ftype == "int":
            ok_i, iv = _coerce_int(val)
            if not ok_i or iv is None:
                return {"ok": False, "tool_name": name, "arguments": None, "error": f"bad_int_{field}", "repairs": repairs}
            norm[field] = max(spec["min"], min(spec["max"], iv))

    return {"ok": True, "tool_name": name, "arguments": norm, "error": "ok", "repairs": repairs}


class MemoryToolbox:
    """Executes source-backed navigation tools over Store + optional UnitStore."""

    def __init__(self, store, unit_store=None) -> None:
        self.store = store
        self.unit_store = unit_store

    def execute(self, name: str, args: dict[str, Any]) -> tuple[bool, list[ObservedSpan], str]:
        if name == "search_units":
            if self.unit_store is None:
                return False, [], "compilation_not_enabled"
            units = self.unit_store.search(args["query"], unit_type=args.get("unit_type"), top_k=args["top_k"])
            spans: list[ObservedSpan] = []
            for u in units:
                try:
                    raw_text = self.unit_store.resolve(u.ref)
                except (KeyError, ValueError):
                    continue
                spans.append(
                    ObservedSpan(
                        span_id=f"U:{u.unit_id}",
                        kind=u.kind,
                        ref=u.ref,
                        text=raw_text,
                    )
                )
            return True, spans, f"hits={len(spans)}"

        if name == "grep_raw":
            rows = self.store.grep_turns(args["pattern"], thread=args.get("thread"), limit=args["top_k"])
            spans = []
            needle = args["pattern"].casefold()
            for r in rows:
                body_b = r["body"]
                lines = body_b.splitlines(keepends=True)
                pos = 0
                line_bounds = []
                for lb in lines:
                    s = pos
                    pos += len(lb)
                    line_bounds.append((s, pos, lb.decode("utf-8", errors="replace")))
                hit_idxs = [i for i, (_, _, txt) in enumerate(line_bounds) if needle in txt.casefold()]
                if not hit_idxs:
                    continue
                lo = max(0, hit_idxs[0] - 3)
                hi = min(len(line_bounds) - 1, hit_idxs[0] + 4)
                b0, b1 = line_bounds[lo][0], line_bounds[hi][1]
                excerpt = body_b[b0:b1].decode("utf-8", errors="strict")
                ref = SourceRef(
                    record_id=r["id"],
                    start_byte=b0,
                    end_byte=b1,
                    thread=r["thread"],
                    offset=r["offset"],
                    line_lo=lo + 1,
                    line_hi=hi + 1,
                    revision=r["sha256"],
                )
                spans.append(ObservedSpan(span_id=f"G:{r['id']}:L{lo+1}-{hi+1}", kind="raw_grep", ref=ref, text=excerpt))
            return True, spans, f"hits={len(spans)}"

        if name == "read_turn":
            row = self.store.get_turn(args["record_id"])
            if row is None:
                return False, [], "turn_not_found"
            body_b = row["body"]
            lines = body_b.splitlines(keepends=True)
            if not lines:
                return True, [], "empty_turn"
            lo = max(1, min(len(lines), args["line_lo"]))
            hi = max(lo, min(len(lines), args["line_hi"]))
            b0 = sum(len(x) for x in lines[: lo - 1])
            b1 = b0 + sum(len(x) for x in lines[lo - 1 : hi])
            excerpt = body_b[b0:b1].decode("utf-8", errors="strict")
            ref = SourceRef(
                record_id=row["id"],
                start_byte=b0,
                end_byte=b1,
                thread=row["thread"],
                offset=row["offset"],
                line_lo=lo,
                line_hi=hi,
                revision=row["sha256"],
            )
            return True, [ObservedSpan(span_id=f"R:{row['id']}:L{lo}-{hi}", kind="raw_span", ref=ref, text=excerpt)], "ok"

        if name == "thread_timeline":
            rows = self.store.get_thread(args["thread"], limit=args["limit"])
            spans = []
            for r in rows:
                body_b = r["body"]
                cut = min(len(body_b), 400)
                # Ensure valid UTF-8 boundary
                while cut > 0 and (body_b[cut - 1] & 0xC0) == 0x80:
                    cut -= 1
                if cut < len(body_b):
                    try:
                        excerpt = body_b[:cut].decode("utf-8")
                    except UnicodeDecodeError:
                        excerpt = body_b.decode("utf-8", errors="strict")
                        cut = len(body_b)
                else:
                    excerpt = body_b.decode("utf-8", errors="strict")
                ref = SourceRef(
                    record_id=r["id"],
                    start_byte=0,
                    end_byte=cut,
                    thread=r["thread"],
                    offset=r["offset"],
                    line_lo=1,
                    line_hi=max(1, excerpt.count("\n") + 1),
                    revision=r["sha256"],
                )
                spans.append(ObservedSpan(span_id=f"T:{r['id']}", kind="timeline", ref=ref, text=excerpt))
            return True, spans, f"turns={len(spans)}"

        return False, [], "unknown_tool"
