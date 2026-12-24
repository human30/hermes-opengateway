"""Unified OpenGateway plugin for Hermes Agent.

Registers native TTS, STT, image generation/editing, and video generation
providers under ``"opengateway"`` plus tools for Decisions API, embeddings,
credits, model catalog inspection, and generation cost lookup.

Probe-safe: no network I/O or background threads run on import or ``register(ctx)``.
"""

from __future__ import annotations

if __package__:
    from .providers import (
        _HAS_IMAGE_GEN,
        _HAS_TRANSCRIPTION,
        _HAS_TTS,
        _HAS_VIDEO_GEN,
        OpenGatewayImageGenProvider,
        OpenGatewayTranscriptionProvider,
        OpenGatewayTTSProvider,
        OpenGatewayVideoGenProvider,
    )
    from .tools import (
        CREDITS_SCHEMA,
        DECIDE_SCHEMA,
        EMBED_SCHEMA,
        GENERATION_COST_SCHEMA,
        MODELS_SCHEMA,
        check_opengateway_available,
        handle_credits,
        handle_decide,
        handle_embed,
        handle_generation_cost,
        handle_models,
    )
else:
    from providers import (
        _HAS_IMAGE_GEN,
        _HAS_TRANSCRIPTION,
        _HAS_TTS,
        _HAS_VIDEO_GEN,
        OpenGatewayImageGenProvider,
        OpenGatewayTranscriptionProvider,
        OpenGatewayTTSProvider,
        OpenGatewayVideoGenProvider,
    )
    from tools import (
        CREDITS_SCHEMA,
        DECIDE_SCHEMA,
        EMBED_SCHEMA,
        GENERATION_COST_SCHEMA,
        MODELS_SCHEMA,
        check_opengateway_available,
        handle_credits,
        handle_decide,
        handle_embed,
        handle_generation_cost,
        handle_models,
    )


def register(ctx) -> None:
    """Register all OpenGateway providers and tools without performing I/O."""
    if ctx is None:
        return

    if _HAS_TTS and callable(getattr(ctx, "register_tts_provider", None)):
        ctx.register_tts_provider(OpenGatewayTTSProvider())

    if _HAS_TRANSCRIPTION and callable(getattr(ctx, "register_transcription_provider", None)):
        ctx.register_transcription_provider(OpenGatewayTranscriptionProvider())

    if _HAS_IMAGE_GEN and callable(getattr(ctx, "register_image_gen_provider", None)):
        ctx.register_image_gen_provider(OpenGatewayImageGenProvider())

    if _HAS_VIDEO_GEN and callable(getattr(ctx, "register_video_gen_provider", None)):
        ctx.register_video_gen_provider(OpenGatewayVideoGenProvider())

    if callable(getattr(ctx, "register_tool", None)):
        for name, schema, handler in (
            ("opengateway_decide", DECIDE_SCHEMA, handle_decide),
            ("opengateway_embed", EMBED_SCHEMA, handle_embed),
            ("opengateway_credits", CREDITS_SCHEMA, handle_credits),
            ("opengateway_models", MODELS_SCHEMA, handle_models),
            ("opengateway_generation_cost", GENERATION_COST_SCHEMA, handle_generation_cost),
        ):
            ctx.register_tool(
                name=name,
                toolset="opengateway",
                schema=schema,
                handler=handler,
                check_fn=check_opengateway_available,
                requires_env=[],
                is_async=False,
            )
