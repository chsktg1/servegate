"""ServeGate core: routing, budgets, cache, fallback, guardrails, audit."""
from __future__ import annotations

import hashlib
import math
import time
from dataclasses import dataclass, field

from .providers import (
    BaseProvider,
    ExtractiveSummarizer,
    FirstSentenceSummarizer,
    KeywordClassifier,
    KeywordFallbackClassifier,
    ProviderError,
)


class GatewayError(Exception):
    status = 400


class GuardrailError(GatewayError):
    status = 400


class BudgetExhaustedError(GatewayError):
    status = 429


class UnknownTaskError(GatewayError):
    status = 400


def estimate_tokens(text: str) -> int:
    """Rough token estimate: ~4 characters per token, at least 1.

    This is an estimate for accounting demos, not a real tokenizer.
    """
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 4))


def latency_bucket(latency_ms: float) -> str:
    if latency_ms < 5:
        return "<5ms"
    if latency_ms < 25:
        return "5-25ms"
    if latency_ms < 100:
        return "25-100ms"
    return ">=100ms"


@dataclass
class GuardrailConfig:
    max_input_length: int = 5000
    blocked_terms: tuple[str, ...] = ()


@dataclass
class ClientConfig:
    client_id: str
    token_budget: int = 10000
    # Per-client routing override: task -> primary provider name.
    routing: dict[str, str] = field(default_factory=dict)
    tokens_used: int = 0
    request_count: int = 0


class Gateway:
    def __init__(self, guardrail: GuardrailConfig | None = None):
        self.guardrail = guardrail or GuardrailConfig()
        self.providers: dict[str, BaseProvider] = {}
        self._routes: dict[str, list[str]] = {}  # task -> [primary, fallback...]
        self.clients: dict[str, ClientConfig] = {}
        self.cache: dict[str, dict] = {}
        self.audit: list[dict] = []
        self._register_defaults()

    def _register_defaults(self):
        for p in (
            ExtractiveSummarizer(),
            FirstSentenceSummarizer(),
            KeywordClassifier(),
            KeywordFallbackClassifier(),
        ):
            self.register_provider(p)
        self.set_route("summarize", ["extractive-summarizer",
                                      "first-sentence-summarizer"])
        self.set_route("classify", ["keyword-classifier",
                                     "keyword-fallback-classifier"])

    # -- configuration -----------------------------------------------------
    def register_provider(self, provider: BaseProvider):
        self.providers[provider.name] = provider

    def set_route(self, task: str, provider_names: list[str]):
        for n in provider_names:
            if n not in self.providers:
                raise GatewayError(f"unknown provider {n!r}")
        self._routes[task] = list(provider_names)

    def register_client(self, client_id: str, token_budget: int = 10000,
                        routing: dict[str, str] | None = None) -> ClientConfig:
        cfg = ClientConfig(client_id=client_id, token_budget=token_budget,
                           routing=dict(routing or {}))
        self.clients[client_id] = cfg
        return cfg

    def get_client(self, client_id: str) -> ClientConfig:
        if client_id not in self.clients:
            # Auto-provision with defaults: client id is the only credential
            # in this demo (see README honest limits).
            return self.register_client(client_id)
        return self.clients[client_id]

    # -- guardrails ---------------------------------------------------------
    def _check_guardrails(self, text: str):
        if len(text) > self.guardrail.max_input_length:
            raise GuardrailError(
                f"input length {len(text)} exceeds max length "
                f"{self.guardrail.max_input_length}")
        lowered = text.lower()
        for term in self.guardrail.blocked_terms:
            if term.lower() in lowered:
                raise GuardrailError(f"input contains blocked term: {term}")

    # -- main entry point ---------------------------------------------------
    def run(self, client_id: str, task: str, text: str) -> dict:
        if not client_id:
            raise GatewayError("client_id is required")
        if not isinstance(text, str) or not text:
            raise GatewayError("text is required")
        self._check_guardrails(text)
        if task not in self._routes:
            raise UnknownTaskError(f"unknown task {task!r}")

        client = self.get_client(client_id)
        route = list(self._routes[task])
        if task in client.routing:  # per-client primary override
            primary = client.routing[task]
            if primary not in self.providers:
                raise GatewayError(f"unknown provider {primary!r} for client")
            route = [primary] + [n for n in route if n != primary]

        primary_name = route[0]
        cache_key = hashlib.sha256(
            f"{primary_name}\x00{task}\x00{text}".encode("utf-8")).hexdigest()

        if cache_key in self.cache:
            cached = self.cache[cache_key]
            entry = self._audit(client_id, task, cached["provider"], 0,
                                0.0, cache_hit=True, status="ok",
                                fallback_used=cached.get("fallback_used", False))
            client.request_count += 1
            return {**cached, "tokens_charged": 0, "cache_hit": True,
                    "audit_id": entry["id"]}

        input_tokens = estimate_tokens(text)
        if client.tokens_used + input_tokens > client.token_budget:
            self._audit(client_id, task, primary_name, 0, 0.0,
                        cache_hit=False, status="budget_exhausted")
            raise BudgetExhaustedError(
                f"client {client_id} token budget exhausted: "
                f"used {client.tokens_used}/{client.token_budget}, "
                f"request needs ~{input_tokens}")

        started = time.perf_counter()
        output, used_provider, fallback_used, last_err = None, None, False, None
        for i, name in enumerate(route):
            try:
                output = self.providers[name].run(task, text)
                used_provider, fallback_used = name, i > 0
                break
            except Exception as exc:  # provider failure -> try next in route
                last_err = exc
        latency_ms = (time.perf_counter() - started) * 1000.0

        if used_provider is None:
            self._audit(client_id, task, primary_name, 0, latency_ms,
                        cache_hit=False, status="provider_error")
            raise GatewayError(f"all providers failed for task {task!r}: {last_err}")

        charged = input_tokens + estimate_tokens(output)
        # If output pushed us over budget we still charge for work done; the
        # *next* request will be rejected. Input-side check above is the gate.
        client.tokens_used += charged
        client.request_count += 1

        result = {
            "client_id": client_id, "task": task, "provider": used_provider,
            "output": output, "tokens_charged": charged, "cache_hit": False,
            "fallback_used": fallback_used,
        }
        self.cache[cache_key] = dict(result)
        entry = self._audit(client_id, task, used_provider, charged, latency_ms,
                            cache_hit=False, status="ok",
                            fallback_used=fallback_used)
        result["audit_id"] = entry["id"]
        return result

    # -- audit / usage --------------------------------------------------------
    def _audit(self, client_id, task, provider, tokens, latency_ms,
               cache_hit, status, fallback_used=False) -> dict:
        entry = {
            "id": len(self.audit) + 1,
            "timestamp": time.time(),
            "client_id": client_id,
            "task": task,
            "provider": provider,
            "tokens": tokens,
            "latency_ms": round(latency_ms, 3),
            "latency_bucket": latency_bucket(latency_ms),
            "cache_hit": cache_hit,
            "fallback_used": fallback_used,
            "status": status,
        }
        self.audit.append(entry)
        return entry

    def usage(self, client_id: str) -> dict:
        c = self.get_client(client_id)
        return {
            "client_id": c.client_id,
            "tokens_used": c.tokens_used,
            "token_budget": c.token_budget,
            "tokens_remaining": max(0, c.token_budget - c.tokens_used),
            "request_count": c.request_count,
        }
