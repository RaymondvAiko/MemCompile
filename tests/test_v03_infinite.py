"""Regression and contract tests for MemCompile v0.3.0 invisible infinite context."""
from __future__ import annotations

import json
import os
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

from memcompile import (
    AdaptiveNavigator,
    BudgetExceededError,
    CapabilityError,
    CharDiv4Counter,
    DeterministicCompiler,
    ExtractiveBridge,
    InfiniteContext,
    Memory,
    NavigationConfig,
    PromptBudget,
    SourceRecord,
    SourceRef,
    Usage,
)


class MockBackend:
    def __init__(self, model: str, replies: list[str]) -> None:
        self.model = model
        self._replies = list(replies)
        self.calls: list[list[dict]] = []

    def complete_chat(self, messages, *, max_tokens: int = 512, temperature: float = 0.0):
        self.calls.append([{"role": m.role, "content": m.content} for m in messages])
        text = self._replies.pop(0) if self._replies else ""
        pt = sum(len(m.content) // 4 + 4 for m in messages)
        ct = max(1, len(text) // 4)
        return text, Usage(pt, ct, pt + ct), {"cached_tokens": 0, "reasoning_tokens": 0, "latency_ms": 1.0}


class TestV03InfiniteContext(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.db_path = Path(self._tmp.name) / "v03.sqlite"
        env = patch.dict(os.environ, XDG_CACHE_HOME=self._tmp.name, XDG_DATA_HOME=self._tmp.name, MEMCOMPILE_DB_PATH="")
        env.start()
        self.addCleanup(env.stop)

    def _open_mem(self, path=None):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = Memory(path or self.db_path)
        self.addCleanup(m.__exit__, None, None, None)
        return m

    def test_unicode_and_private_use_glyph_preservation(self):
        """Exact byte-offset round trip preserves private-use glyphs like \\uf1ddOwner without semantic hacks."""
        raw = "Form Fields:\n[101] textbox '\uf1ddOwner' required\n[102] textbox 'Alias' optional\n状态: 已启用 🚀\n"
        rec = SourceRecord(record_id="rec-1", raw_bytes=raw.encode("utf-8"), thread="form")
        comp = DeterministicCompiler()
        units = comp.compile(rec)
        self.assertTrue(any(u.kind == "ui" for u in units))
        self.assertTrue(any(u.kind == "text" for u in units))
        for u in units:
            resolved = u.ref.resolve(rec.raw_bytes)
            self.assertEqual(resolved.encode("utf-8"), rec.raw_bytes[u.ref.start_byte : u.ref.end_byte])
            if "\uf1ddOwner" in u.searchable_text:
                self.assertIn("\uf1ddOwner", resolved)
                self.assertTrue(u.ref.verify(rec.raw_bytes, "\uf1ddOwner"))

    def test_legacy_db_reopening_and_idempotent_backfill(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with Memory(self.db_path) as m1:
                m1.add("CHANGE: timeout updated from 30s -> 90s for billing-api", id="t1", thread="ops")
                m1.add("Step 1: deployed billing-api v2.4\nResult: healthy", id="t2", thread="ops")
        m2 = self._open_mem(self.db_path)
        n1 = m2.enable_compilation(backfill=True)
        self.assertGreater(n1, 0)
        n2 = m2.enable_compilation(backfill=True)
        self.assertEqual(n2, 0)  # Idempotent!
        diffs = m2.search_units("billing-api timeout", unit_type="diff")
        self.assertTrue(diffs)
        self.assertIn("30s -> 90s", m2.resolve(diffs[0].ref))

    def test_forged_and_stale_spans_rejected_by_bridge(self):
        m = self._open_mem()
        m.enable_compilation()
        m.ingest("Service alpha-gateway port: 8443\nCHANGE: alpha-gateway timeout 10s -> 45s", id="s1", thread="net")
        nav_backend = MockBackend("strong", ['{"tool_calls": []}'])  # Early commit at step 1!
        # Selector tries one forged quote + one verbatim quote
        sel_backend = MockBackend(
            "strong",
            [
                json.dumps(
                    {
                        "spans": [
                            {"span_id": "U:fake_id", "quote": "fabricated text"},
                            {"span_id": "s1:L1-2", "quote": "alpha-gateway timeout 10s -> 999s"},  # forged!
                            {"span_id": "s1:L1-2", "quote": "alpha-gateway timeout 10s -> 45s"},   # verbatim!
                        ]
                    }
                )
            ],
        )
        reader_backend = MockBackend("small", ["45s"])
        ctx = InfiniteContext(
            m,
            reader=reader_backend,
            navigator=AdaptiveNavigator(nav_backend, NavigationConfig(max_steps=4)),
            bridge=ExtractiveBridge(sel_backend, budget=PromptBudget(800, 720), counter=CharDiv4Counter()),
            max_reader_tokens=800,
        )
        res = ctx.ask("What is alpha-gateway timeout?", mode="bridge", return_trace=True)
        self.assertEqual(res.answer, "45s")
        self.assertTrue(res.early_commit)
        self.assertEqual(res.navigation_steps, 1)
        self.assertLessEqual(res.reader_prompt_tokens, 800)
        self.assertEqual(res.brief.verified_count, 1)
        self.assertEqual(res.brief.rejected_count, 2)
        self.assertFalse(res.used_fallback)
        self.assertNotIn("999s", res.brief.rendered_evidence)
        self.assertIn("10s -> 45s", res.brief.rendered_evidence)
        # Accounting includes navigator + selector + reader
        stages = res.ledger.by_stage()
        self.assertEqual(set(stages.keys()), {"navigator", "selector", "reader"})

    def test_bridge_fallback_and_budget_overflow_fail_closed(self):
        m = self._open_mem()
        m.enable_compilation()
        m.ingest("Schema field: max_retries: 7 (required)", id="sc1")
        nav_backend = MockBackend("strong", ['{"tool_calls": []}'])
        sel_backend = MockBackend("strong", ["not valid json at all!"])
        reader_backend = MockBackend("small", ["7"])
        ctx = InfiniteContext(
            m,
            reader=reader_backend,
            navigator=AdaptiveNavigator(nav_backend),
            bridge=ExtractiveBridge(sel_backend, budget=PromptBudget(800, 720), counter=CharDiv4Counter()),
            max_reader_tokens=800,
        )
        res = ctx.ask("What is max_retries?", mode="bridge", return_trace=True)
        self.assertTrue(res.used_fallback)
        self.assertEqual(res.verified_spans, 1)
        self.assertLessEqual(res.reader_prompt_tokens, 800)

        # Fail closed when question itself exceeds budget
        tiny_ctx = InfiniteContext(
            m,
            reader=MockBackend("small", ["x"]),
            navigator=AdaptiveNavigator(MockBackend("strong", ['{"tool_calls": []}'])),
            bridge=ExtractiveBridge(None, budget=PromptBudget(20, 16), counter=CharDiv4Counter()),
            max_reader_tokens=20,
        )
        with self.assertRaises(BudgetExceededError):
            tiny_ctx.ask("A very long question " * 20, mode="bridge")

    def test_multi_step_tool_drilldown_and_max_steps(self):
        m = self._open_mem()
        m.enable_compilation()
        m.ingest("Incident INC-42 opened for payment-core", id="d1", thread="inc")
        m.ingest("Step 1: investigated\nStep 2: root cause token=ZX991-OK", id="d2", thread="inc")
        # Step 1 uses repaired alias 'args' + 'query' -> grep_raw; Step 2 commits!
        nav_backend = MockBackend(
            "strong",
            [
                '{"tool_calls": [{"name": "grep_raw", "args": {"query": "ZX991-OK"}}]}',
                '{"tool_calls": []}',
            ],
        )
        reader_backend = MockBackend("strong", ["ZX991-OK"])
        ctx = InfiniteContext(
            m,
            reader=reader_backend,
            navigator=AdaptiveNavigator(nav_backend, NavigationConfig(max_steps=4)),
        )
        res = ctx.ask("What was the root cause token for INC-42?", mode="adaptive", return_trace=True)
        self.assertEqual(res.answer, "ZX991-OK")
        self.assertEqual(res.navigation_steps, 2)
        self.assertEqual(res.stop_reason, "explicit_stop")
        self.assertFalse(res.early_commit)
        self.assertIn("ZX991-OK", res.navigation.working_packet)

    def test_batch_ingest_and_oneshot_mode(self):
        m = self._open_mem()
        m.enable_compilation()
        ids = m.ingest_many(
            [
                {"id": f"e{i}", "thread": "batch", "text": f"Record {i}: service=svc-{i} port={8000+i}"}
                for i in range(50)
            ]
        )
        self.assertEqual(len(ids), 50)
        reader_backend = MockBackend("nano", ["8037"])
        ctx = InfiniteContext(m, reader=reader_backend, max_reader_tokens=800)
        res = ctx.ask("What port does svc-37 use?", mode="oneshot", return_trace=True)
        self.assertEqual(res.answer, "8037")
        self.assertEqual(res.navigation_steps, 0)
        self.assertLessEqual(res.reader_prompt_tokens, 800)
        self.assertIn("8037", res.brief.rendered_evidence)

    def test_source_ref_revision_guard(self):
        raw = b"hello world"
        ref = SourceRef("r1", 0, 5, revision="deadbeef")
        with self.assertRaises(ValueError):
            ref.resolve(raw)
        self.assertFalse(ref.verify(raw, "hello"))


if __name__ == "__main__":
    unittest.main()
