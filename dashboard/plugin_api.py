"""What the Desktop half asks: what the active profile's OpenGateway key can spend, and the current prices.

Hermes runs each request in the scope of the profile it is for, so the provider resolves
that profile's own key. The answers hold amounts only, never the key or an error body.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from fastapi import APIRouter

logger = logging.getLogger(__name__)
router = APIRouter()


def _ask(question: str) -> Any | None:
    try:
        from providers import get_provider_profile

        return getattr(get_provider_profile("opengateway"), question)()
    except Exception as exc:
        logger.debug("OpenGateway: no %s for the model list: %s", question, type(exc).__name__)
        return None


@router.get("/balance")
async def balance() -> dict[str, str | None]:
    return {"balance": await asyncio.to_thread(_ask, "balance_text")}


@router.get("/prices")
async def prices() -> dict[str, Any]:
    return await asyncio.to_thread(_ask, "price_labels") or {"prices": None}
