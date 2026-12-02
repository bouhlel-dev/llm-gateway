from __future__ import annotations

from prometheus_client import Counter, Histogram

REQUESTS = Counter(
    "gateway_requests_total",
    "Completed gateway HTTP requests.",
    ("method", "path", "status", "language", "cache"),
)
REQUEST_LATENCY = Histogram(
    "gateway_request_latency_seconds",
    "Gateway HTTP request latency.",
    ("method", "path", "language", "cache"),
)
CACHE_LOOKUPS = Counter(
    "gateway_cache_lookups_total",
    "Gateway cache lookups.",
    ("result", "language"),
)
PROVIDER_REQUESTS = Counter(
    "gateway_provider_requests_total",
    "Provider completion attempts.",
    ("provider", "outcome"),
)
PROVIDER_LATENCY = Histogram(
    "gateway_provider_latency_seconds",
    "Provider completion attempt latency.",
    ("provider",),
)
TOKENS = Counter(
    "gateway_tokens_total",
    "Tokens reported by providers or cache responses.",
    ("type", "provider", "language", "cache"),
)
COST_USD = Counter(
    "gateway_cost_usd_total",
    "Calculated upstream LLM cost in USD.",
    ("provider", "language"),
)
ERRORS = Counter(
    "gateway_errors_total",
    "Gateway errors by response status.",
    ("status", "language"),
)
