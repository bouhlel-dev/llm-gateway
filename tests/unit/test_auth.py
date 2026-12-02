from __future__ import annotations

import uuid
from decimal import Decimal

import pytest

from app.api.schemas import Usage
from app.core.errors import AuthenticationError, BudgetExceeded, RateLimitExceeded
from app.db.models import APIKeyModel
from app.services.auth import APIKeyHasher, AuthService, create_api_key_material
from app.services.limits import LimitResult


class FakeRepository:
    def __init__(self, record: APIKeyModel, used_tokens: int = 0, used_cost: Decimal = Decimal("0")) -> None:
        self.record = record
        self.used_tokens = used_tokens
        self.used_cost = used_cost
        self.saved: list[dict[str, object]] = []

    async def get_api_key(self, key_id: str) -> APIKeyModel | None:
        return self.record if key_id == self.record.key_id else None

    async def touch_api_key(self, key_id: object) -> None:
        return None

    async def monthly_usage(self, key_id: object) -> tuple[int, Decimal]:
        return self.used_tokens, self.used_cost

    async def record_usage(self, **kwargs: object) -> None:
        self.saved.append(kwargs)


class FakeLimiter:
    def __init__(self, result: LimitResult | None = None) -> None:
        self.result = result or LimitResult(True)

    async def consume(self, key: str, capacity_per_minute: int) -> LimitResult:
        return self.result


def build_service(
    *,
    limit: LimitResult | None = None,
    used_tokens: int = 0,
    used_cost: Decimal = Decimal("0"),
) -> tuple[AuthService, str, FakeRepository]:
    raw_key, key_id, secret_hash = create_api_key_material()
    record = APIKeyModel(
        id=uuid.uuid4(),
        key_id=key_id,
        secret_hash=secret_hash,
        name="test",
        active=True,
        rate_limit_per_minute=2,
        monthly_token_budget=10,
        monthly_cost_budget_usd=Decimal("1"),
    )
    repository = FakeRepository(record, used_tokens, used_cost)
    return (
        AuthService(
            repository,
            FakeLimiter(limit),
            input_cost_per_million_usd=Decimal("2"),
            output_cost_per_million_usd=Decimal("4"),
        ),
        raw_key,
        repository,
    )


def test_key_hash_is_one_way_and_verifiable():
    encoded = APIKeyHasher.hash("secret")
    assert "secret" not in encoded
    assert APIKeyHasher.verify("secret", encoded)
    assert not APIKeyHasher.verify("wrong", encoded)


async def test_authentication_and_usage_recording():
    service, raw_key, repository = build_service()
    key = await service.authenticate(f"Bearer {raw_key}")
    await service.record_usage(key, "gemini", "gemini-2.0-flash", Usage(prompt_tokens=5, completion_tokens=3, total_tokens=8))
    assert repository.saved[0]["prompt_tokens"] == 5
    assert repository.saved[0]["completion_tokens"] == 3
    assert repository.saved[0]["cost_usd"] == Decimal("0.000022")


async def test_invalid_key_is_rejected():
    service, _, _ = build_service()
    with pytest.raises(AuthenticationError):
        await service.authenticate("Bearer gwk_nope.gws_nope")


async def test_rate_limit_is_rejected():
    service, raw_key, _ = build_service(limit=LimitResult(False, 30))
    with pytest.raises(RateLimitExceeded) as error:
        await service.authenticate(f"Bearer {raw_key}")
    assert error.value.headers == {"Retry-After": "30"}


@pytest.mark.parametrize(
    ("used_tokens", "used_cost"),
    [(10, Decimal("0")), (0, Decimal("1"))],
)
async def test_exhausted_monthly_budget_is_rejected(used_tokens: int, used_cost: Decimal):
    service, raw_key, _ = build_service(used_tokens=used_tokens, used_cost=used_cost)
    with pytest.raises(BudgetExceeded):
        await service.authenticate(f"Bearer {raw_key}")
