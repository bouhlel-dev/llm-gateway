from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
from dataclasses import dataclass
from decimal import Decimal
from typing import Protocol

from app.api.schemas import Usage
from app.core.errors import AuthenticationError, BudgetExceeded, RateLimitExceeded
from app.db.models import APIKeyModel
from app.services.limits import Limiter


class KeyRepository(Protocol):
    async def get_api_key(self, key_id: str) -> APIKeyModel | None: ...
    async def touch_api_key(self, key_id: object) -> None: ...
    async def monthly_usage(self, key_id: object) -> tuple[int, Decimal]: ...
    async def record_usage(self, **kwargs: object) -> None: ...


@dataclass(frozen=True)
class AuthenticatedKey:
    id: object
    key_id: str
    rate_limit_per_minute: int
    monthly_token_budget: int
    monthly_cost_budget_usd: Decimal


class APIKeyHasher:
    """scrypt hashes one-way key secrets; a random salt prevents hash reuse."""

    @staticmethod
    def hash(secret: str) -> str:
        salt = secrets.token_bytes(16)
        derived = hashlib.scrypt(secret.encode("utf-8"), salt=salt, n=2**14, r=8, p=1, dklen=32)
        return "scrypt$" + base64.urlsafe_b64encode(salt + derived).decode("ascii")

    @staticmethod
    def verify(secret: str, encoded: str) -> bool:
        try:
            algorithm, packed = encoded.split("$", 1)
            raw = base64.urlsafe_b64decode(packed.encode("ascii"))
            if algorithm != "scrypt" or len(raw) != 48:
                return False
            candidate = hashlib.scrypt(secret.encode("utf-8"), salt=raw[:16], n=2**14, r=8, p=1, dklen=32)
            return hmac.compare_digest(candidate, raw[16:])
        except (ValueError, TypeError):
            return False


def create_api_key_material() -> tuple[str, str, str]:
    key_id = "gwk_" + secrets.token_urlsafe(9)
    secret = "gws_" + secrets.token_urlsafe(32)
    return f"{key_id}.{secret}", key_id, APIKeyHasher.hash(secret)


class AuthService:
    def __init__(
        self,
        repository: KeyRepository,
        limiter: Limiter,
        *,
        input_cost_per_million_usd: Decimal,
        output_cost_per_million_usd: Decimal,
    ) -> None:
        self.repository = repository
        self.limiter = limiter
        self.input_cost_per_million_usd = input_cost_per_million_usd
        self.output_cost_per_million_usd = output_cost_per_million_usd

    async def authenticate(self, authorization: str | None) -> AuthenticatedKey:
        if not authorization or not authorization.startswith("Bearer "):
            raise AuthenticationError()
        raw_key = authorization.removeprefix("Bearer ").strip()
        key_id, separator, secret = raw_key.partition(".")
        if not separator or not key_id or not secret:
            raise AuthenticationError()
        record = await self.repository.get_api_key(key_id)
        if not record or not record.active or not APIKeyHasher.verify(secret, record.secret_hash):
            raise AuthenticationError()
        rate = await self.limiter.consume(f"gateway:ratelimit:{record.id}", record.rate_limit_per_minute)
        if not rate.allowed:
            raise RateLimitExceeded(rate.retry_after_seconds)
        used_tokens, used_cost = await self.repository.monthly_usage(record.id)
        if record.monthly_token_budget and used_tokens >= record.monthly_token_budget:
            raise BudgetExceeded("token")
        if record.monthly_cost_budget_usd and used_cost >= record.monthly_cost_budget_usd:
            raise BudgetExceeded("cost")
        await self.repository.touch_api_key(record.id)
        return AuthenticatedKey(
            id=record.id,
            key_id=record.key_id,
            rate_limit_per_minute=record.rate_limit_per_minute,
            monthly_token_budget=record.monthly_token_budget,
            monthly_cost_budget_usd=Decimal(record.monthly_cost_budget_usd),
        )

    def cost_for(self, usage: Usage) -> Decimal:
        return (
            Decimal(usage.prompt_tokens) * self.input_cost_per_million_usd
            + Decimal(usage.completion_tokens) * self.output_cost_per_million_usd
        ) / Decimal(1_000_000)

    async def record_usage(
        self,
        key: AuthenticatedKey,
        provider: str,
        model: str,
        usage: Usage,
        *,
        cached: bool = False,
        language: str = "unknown",
    ) -> Decimal:
        cost = Decimal("0") if cached else self.cost_for(usage)
        await self.repository.record_usage(
            key_id=key.id,
            provider=provider,
            model=model,
            language=language,
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            cost_usd=cost,
        )
        return cost
