from __future__ import annotations

from fastapi import Request

from app.services.auth import AuthenticatedKey


async def require_api_key(request: Request) -> AuthenticatedKey:
    return await request.app.state.auth.authenticate(request.headers.get("Authorization"))
