from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Protocol

from redis.asyncio import Redis


@dataclass(frozen=True)
class LimitResult:
    allowed: bool
    retry_after_seconds: int = 0


class Limiter(Protocol):
    async def consume(self, key: str, capacity_per_minute: int) -> LimitResult: ...


class RedisTokenBucket:
    """Atomic Redis token bucket. The Redis key expires after two refill windows."""

    _SCRIPT = """
local tokens = tonumber(redis.call('HGET', KEYS[1], 'tokens'))
local updated = tonumber(redis.call('HGET', KEYS[1], 'updated'))
local now = tonumber(ARGV[1])
local capacity = tonumber(ARGV[2])
local refill = tonumber(ARGV[3])
if not tokens then tokens = capacity end
if not updated then updated = now end
tokens = math.min(capacity, tokens + math.max(0, now - updated) * refill)
if tokens < 1 then
  redis.call('HSET', KEYS[1], 'tokens', tokens, 'updated', now)
  redis.call('EXPIRE', KEYS[1], tonumber(ARGV[4]))
  return {0, math.ceil((1 - tokens) / refill)}
end
redis.call('HSET', KEYS[1], 'tokens', tokens - 1, 'updated', now)
redis.call('EXPIRE', KEYS[1], tonumber(ARGV[4]))
return {1, 0}
"""

    def __init__(self, client: Redis) -> None:
        self.client = client

    async def consume(self, key: str, capacity_per_minute: int) -> LimitResult:
        refill_per_second = capacity_per_minute / 60
        allowed, retry_after = await self.client.eval(
            self._SCRIPT,
            1,
            key,
            time.time(),
            capacity_per_minute,
            refill_per_second,
            120,
        )
        return LimitResult(bool(allowed), math.ceil(float(retry_after)))
