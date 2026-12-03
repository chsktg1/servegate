import json
import sys
import unittest
import urllib.request
import urllib.error
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from servegate.gateway import (
    Gateway, GuardrailConfig, GuardrailError, BudgetExhaustedError,
    estimate_tokens,
)
from servegate.providers import (
    ExtractiveSummarizer, KeywordClassifier, FailingProvider, split_sentences,
)
from servegate.server import serve

DOC = (
    "Cats are small domestic animals. Cats sleep for many hours each day. "
    "Dogs require daily walks and training. Cats groom themselves with their "
    "tongues and sleep in warm places. Birds can fly over long distances."
)
FINANCE_TEXT = "The bank reported revenue and profit growth as the stock market rose and loan interest increased."
TECH_TEXT = "Deploy the software to the cloud server and configure the database api for the model."


def make_gateway(**kw):
    gw = Gateway(guardrail=GuardrailConfig(
        max_input_length=kw.get("max_input_length", 5000),
        blocked_terms=tuple(kw.get("blocked_terms", ("forbiddenword",))),
    ))
    return gw


class RoutingTests(unittest.TestCase):
    def test_routing_summarize_picks_summarizer(self):
        gw = make_gateway()
        r = gw.run("c1", "summarize", DOC)
        self.assertEqual(r["provider"], "extractive-summarizer")
        self.assertFalse(r["fallback_used"])

    def test_routing_classify_picks_classifier(self):
        gw = make_gateway()
        r = gw.run("c1", "classify", FINANCE_TEXT)
        self.assertEqual(r["provider"], "keyword-classifier")
        self.assertEqual(r["output"], "finance")

    def test_per_client_routing_override(self):
        gw = make_gateway()
        gw.register_client("vip", routing={"summarize": "first-sentence-summarizer"})
        r = gw.run("vip", "summarize", DOC)
        self.assertEqual(r["provider"], "first-sentence-summarizer")

    def test_unknown_task_rejected(self):
        gw = make_gateway()
        with self.assertRaises(Exception):
            gw.run("c1", "translate", DOC)


class BudgetTests(unittest.TestCase):
    def test_budget_exhaustion_blocks_next_request(self):
        gw = make_gateway()
        # Budget only big enough for roughly the first request's input.
        budget = estimate_tokens(DOC)
        gw.register_client("tight", token_budget=budget)
        r = gw.run("tight", "summarize", DOC)
        self.assertGreater(r["tokens_charged"], 0)
        with self.assertRaises(BudgetExhaustedError) as ctx:
            gw.run("tight", "summarize", DOC + " Extra unique sentence here.")
        self.assertEqual(ctx.exception.status, 429)

    def test_usage_accounting(self):
        gw = make_gateway()
        gw.register_client("acct", token_budget=10000)
        r = gw.run("acct", "classify", FINANCE_TEXT)
        usage = gw.usage("acct")
        self.assertEqual(usage["tokens_used"], r["tokens_charged"])
        self.assertEqual(usage["tokens_remaining"], 10000 - r["tokens_charged"])
        self.assertEqual(usage["request_count"], 1)


class CacheTests(unittest.TestCase):
    def test_cache_hit_does_not_double_charge(self):
        gw = make_gateway()
        gw.register_client("cachey", token_budget=10000)
        first = gw.run("cachey", "summarize", DOC)
        used_after_first = gw.usage("cachey")["tokens_used"]
        second = gw.run("cachey", "summarize", DOC)
        self.assertTrue(second["cache_hit"])
        self.assertEqual(second["tokens_charged"], 0)
        self.assertEqual(second["output"], first["output"])
        self.assertEqual(gw.usage("cachey")["tokens_used"], used_after_first)

    def test_different_input_is_not_cache_hit(self):
        gw = make_gateway()
        gw.run("c1", "summarize", DOC)
        r = gw.run("c1", "summarize", DOC + " Another brand new sentence appears.")
        self.assertFalse(r["cache_hit"])


class FallbackTests(unittest.TestCase):
    def test_provider_failure_falls_back_and_is_audited(self):
        gw = make_gateway()
        gw.register_provider(FailingProvider())
        gw.set_route("summarize", ["failing-provider", "first-sentence-summarizer"])
        r = gw.run("c1", "summarize", DOC)
        self.assertEqual(r["provider"], "first-sentence-summarizer")
        self.assertTrue(r["fallback_used"])
        self.assertTrue(r["output"])
        entry = gw.audit[-1]
        self.assertTrue(entry["fallback_used"])
        self.assertEqual(entry["provider"], "first-sentence-summarizer")
        self.assertEqual(entry["status"], "ok")


class GuardrailTests(unittest.TestCase):
    def test_guardrail_rejects_blocked_term(self):
        gw = make_gateway()
        with self.assertRaises(GuardrailError) as ctx:
            gw.run("c1", "summarize", "This text has a ForbiddenWord inside it.")
        self.assertIn("blocked term", str(ctx.exception))

    def test_guardrail_rejects_oversized_input(self):
        gw = make_gateway(max_input_length=20)
        with self.assertRaises(GuardrailError) as ctx:
            gw.run("c1", "summarize", "x" * 21)
        self.assertIn("exceeds max length", str(ctx.exception))

    def test_guardrail_rejection_not_charged(self):
        gw = make_gateway()
        gw.register_client("g", token_budget=10000)
        with self.assertRaises(GuardrailError):
            gw.run("g", "classify", "forbiddenword everywhere")
        self.assertEqual(gw.usage("g")["tokens_used"], 0)


class AuditTests(unittest.TestCase):
    def test_audit_entries_complete(self):
        gw = make_gateway()
        gw.run("alice", "summarize", DOC)
        gw.run("alice", "classify", FINANCE_TEXT)
        self.assertEqual(len(gw.audit), 2)
        for entry in gw.audit:
            for field_name in ("id", "timestamp", "client_id", "task", "provider",
                               "tokens", "latency_ms", "latency_bucket",
                               "cache_hit", "fallback_used", "status"):
                self.assertIn(field_name, entry)
            self.assertEqual(entry["client_id"], "alice")
            self.assertGreater(entry["tokens"], 0)
            self.assertIn(entry["latency_bucket"],
                          ("<5ms", "5-25ms", "25-100ms", ">=100ms"))


class ProviderTests(unittest.TestCase):
    def test_summarizer_output_is_extractive(self):
        s = ExtractiveSummarizer(max_sentences=2)
        out = s.run("summarize", DOC)
        input_sentences = set(split_sentences(DOC))
        for sent in split_sentences(out):
            self.assertIn(sent, input_sentences)
        self.assertLessEqual(len(split_sentences(out)), 2)

    def test_classifier_deterministic(self):
        c = KeywordClassifier()
        results = {c.run("classify", TECH_TEXT) for _ in range(20)}
        self.assertEqual(results, {"technology"})
        self.assertEqual(c.run("classify", FINANCE_TEXT), "finance")
        self.assertEqual(c.run("classify", "The weather is pleasant today."), "general")

    def test_summarizer_deterministic(self):
        s = ExtractiveSummarizer()
        self.assertEqual(s.run("summarize", DOC), s.run("summarize", DOC))


class HttpApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gw = make_gateway()
        cls.gw.register_client("http-client", token_budget=100000)
        cls.server = serve(host="127.0.0.1", port=0, gateway=cls.gw)
        cls.port = cls.server.server_address[1]
        import threading
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def _get(self, path):
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}{path}") as r:
            return r.status, json.loads(r.read())

    def _post(self, payload):
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/v1/run",
            data=json.dumps(payload).encode(), method="POST",
            headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def test_health(self):
        status, body = self._get("/health")
        self.assertEqual(status, 200)
        self.assertEqual(body["status"], "ok")
        self.assertIn("extractive-summarizer", body["providers"])

    def test_run_usage_and_audit_over_http(self):
        status, body = self._post({"client_id": "http-client", "task": "classify",
                                   "text": FINANCE_TEXT})
        self.assertEqual(status, 200)
        self.assertEqual(body["output"], "finance")
        status, usage = self._get("/v1/clients/http-client/usage")
        self.assertEqual(status, 200)
        self.assertGreater(usage["tokens_used"], 0)
        status, audit = self._get("/audit?client_id=http-client")
        self.assertEqual(status, 200)
        self.assertGreaterEqual(audit["count"], 1)
        self.assertEqual(audit["entries"][-1]["client_id"], "http-client")

    def test_http_guardrail_returns_400_with_reason(self):
        status, body = self._post({"client_id": "http-client", "task": "classify",
                                   "text": "has forbiddenword in it"})
        self.assertEqual(status, 400)
        self.assertEqual(body["reason"], "guardrail")

    def test_http_budget_returns_429(self):
        self.gw.register_client("http-tight",
                                token_budget=estimate_tokens(DOC))
        status, _ = self._post({"client_id": "http-tight", "task": "summarize",
                                "text": DOC})
        self.assertEqual(status, 200)
        status, body = self._post({"client_id": "http-tight", "task": "summarize",
                                   "text": DOC + " A different ending sentence."})
        self.assertEqual(status, 429)
        self.assertEqual(body["reason"], "budget_exhausted")


if __name__ == "__main__":
    unittest.main()
