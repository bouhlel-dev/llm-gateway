from __future__ import annotations

import argparse
import asyncio
from decimal import Decimal

from app.core.config import get_settings
from app.db.models import APIKeyModel
from app.db.repository import GatewayRepository
from app.db.session import Database
from app.services.auth import create_api_key_material


async def _create_key(args: argparse.Namespace) -> None:
    settings = get_settings()
    database = Database(settings.database_url)
    await database.initialize()
    raw_key, key_id, secret_hash = create_api_key_material()
    try:
        await GatewayRepository(database).create_api_key(
            APIKeyModel(
                key_id=key_id,
                secret_hash=secret_hash,
                name=args.name,
                rate_limit_per_minute=args.rate_limit or settings.default_rate_limit_per_minute,
                monthly_token_budget=args.monthly_token_budget
                if args.monthly_token_budget is not None
                else settings.default_monthly_token_budget,
                monthly_cost_budget_usd=Decimal(str(args.monthly_cost_budget))
                if args.monthly_cost_budget is not None
                else Decimal(str(settings.default_monthly_cost_budget_usd)),
            )
        )
    finally:
        await database.close()
    print("API key created. Store this value now; it cannot be recovered:")
    print(raw_key)


def main() -> None:
    parser = argparse.ArgumentParser(prog="gateway-key")
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("create", help="Create a client API key")
    create.add_argument("--name", required=True)
    create.add_argument("--rate-limit", type=int)
    create.add_argument("--monthly-token-budget", type=int)
    create.add_argument("--monthly-cost-budget", type=float)
    args = parser.parse_args()
    if args.command == "create":
        asyncio.run(_create_key(args))


if __name__ == "__main__":
    main()
