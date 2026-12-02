from __future__ import annotations


class GatewayError(Exception):
    """An error safe to expose through the gateway's OpenAI-shaped API."""

    def __init__(
        self,
        message: str,
        status_code: int = 502,
        code: str = "provider_error",
        headers: dict[str, str] | None = None,
    ) -> None:
        self.message = message
        self.status_code = status_code
        self.code = code
        self.headers = headers
        super().__init__(message)


class ProviderUnavailable(GatewayError):
    def __init__(self, message: str = "All configured providers are unavailable.") -> None:
        super().__init__(message, status_code=503, code="providers_unavailable")


class AuthenticationError(GatewayError):
    def __init__(self, message: str = "Invalid or missing API key.") -> None:
        super().__init__(message, status_code=401, code="invalid_api_key")


class RateLimitExceeded(GatewayError):
    def __init__(self, retry_after_seconds: int) -> None:
        super().__init__(
            "Rate limit exceeded.",
            status_code=429,
            code="rate_limit_exceeded",
            headers={"Retry-After": str(max(1, retry_after_seconds))},
        )


class BudgetExceeded(GatewayError):
    def __init__(self, budget_type: str) -> None:
        super().__init__(
            f"Monthly {budget_type} budget exceeded.",
            status_code=429,
            code=f"monthly_{budget_type}_budget_exceeded",
        )
