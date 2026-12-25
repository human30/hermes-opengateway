"""The one route the Desktop half asks: what the active profile's OpenGateway key can spend.

Hermes runs each request in the scope of the profile it is for, so the provider resolves
that profile's own key. The answer holds the amount only, never the key or an error body.
"""

from __future__ import annotations

import asyncio
import logging

from fastapi import APIRouter

logger = logging.getLogger(__name__)
router = APIRouter()


def _balance() -> str | None:
    try:
        from providers import get_provider_profile

        return get_provider_profile("opengateway").balance_text()
    except Exception as exc:
        logger.debug("OpenGateway: no balance for the model list: %s", type(exc).__name__)
        return None


@router.get("/balance")
async def balance() -> dict[str, str | None]:
    return {"balance": await asyncio.to_thread(_balance)}
