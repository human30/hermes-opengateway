"""OpenGateway agent tools: Decisions, Embeddings, Credits, Models, and Generation Cost."""

from __future__ import annotations

import json
import math
import os
import time
from typing import Any

import httpx

if __package__:
    from .client import (
        DEFAULT_TIMEOUT,
        MAX_SINGLE_MEDIA_BYTES,
        MAX_TOTAL_MEDIA_BYTES,
        allowlist_hint,
        auth_headers,
        extract_error_message,
        fetch_models,
        load_image_data_url,
        post_when_free,
        resolve_endpoint,
        retry_delay_s,
        unit_price,
    )
else:
    from client import (
        DEFAULT_TIMEOUT,
        MAX_SINGLE_MEDIA_BYTES,
        MAX_TOTAL_MEDIA_BYTES,
        allowlist_hint,
        auth_headers,
        extract_error_message,
        fetch_models,
        load_image_data_url,
        post_when_free,
        resolve_endpoint,
        retry_delay_s,
        unit_price,
    )

DEFAULT_DECISION_TEXT_MODEL = "sionic-ai/decider-4b"
DEFAULT_DECISION_OMNI_MODEL = "sionic-ai/jev-omni"
DEFAULT_EMBED_MODEL = "sionic-ai/comsat-embed-ko-8b-preview"

_MAX_DECISION_QUESTIONS = 64
_MAX_DECISION_IMAGES = 8
_MAX_DECISION_VIDEOS = 1
_MAX_VIDEO_FRAMES = 16
_VALID_QUESTION_TYPES = frozenset({"noul", "choice", "score"})
# POST /v1/embeddings takes at most this many inputs per request.
_MAX_EMBED_INPUTS = 128
_MAX_RANKINGS_RETURNED = 128
_MAX_EMBED_PREVIEWS = 32
# Above this many matches, opengateway_models returns IDs and endpoints only.
_MAX_DETAILED_MODELS = 20
_GENERATION_RETRY_CODES = frozenset({"generation_pending", "generation_not_found"})


def check_opengateway_available() -> bool:
    """Return True when an OpenGateway API key is configured in the active profile."""
    return bool(resolve_endpoint()[1])


def _json_err(error: str, *, code: str = "error", **extra: Any) -> str:
    payload: dict[str, Any] = {"success": False, "error": error, "code": code}
    payload.update(extra)
    return json.dumps(payload, ensure_ascii=False)


def _json_ok(payload: dict[str, Any]) -> str:
    out = {"success": True}
    out.update(payload)
    return json.dumps(out, ensure_ascii=False)


def _require_endpoint() -> tuple[str, str]:
    base_url, key = resolve_endpoint()
    if not key:
        raise RuntimeError(
            "No OpenGateway key: run `hermes opengateway login` or set OPENGATEWAY_API_KEY"
        )
    return base_url, key


def _vector_norm(vec: list[float]) -> float:
    return math.sqrt(sum(float(x) * float(x) for x in vec))


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    denom = _vector_norm(a) * _vector_norm(b)
    if denom == 0.0:
        return 0.0
    return sum(float(x) * float(y) for x, y in zip(a, b)) / denom


def _guard_local_write(path: str) -> None:
    try:
        from agent.file_safety import get_write_denied_error, is_write_denied

        denied = get_write_denied_error(path, verb="Embedding write")
        if denied:
            raise PermissionError(denied)
        if is_write_denied(path):
            raise PermissionError(f"Embedding write denied for path: {path}")
    except ImportError:
        return


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------
DECIDE_SCHEMA: dict[str, Any] = {
    "name": "opengateway_decide",
    "description": (
        "Evaluate structured judgments against a state via OpenGateway POST /v1/decisions. "
        "Returns typed probabilities (noul yes/no, choice argmax + probs, score expected level) "
        "with no prose. Supports text (sionic-ai/decider-4b) and images/video frames "
        "(sionic-ai/jev-omni, auto-selected when images or videos are provided)."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "state": {
                "description": "Content to judge: string, JSON object, or JSON array (must not be null).",
            },
            "questions": {
                "type": "object",
                "description": (
                    "Map of 1-64 non-blank question IDs to question objects: "
                    "{type: 'noul'|'choice'|'score', instructions: str|obj|arr, criteria?: obj|arr}."
                ),
            },
            "model": {
                "type": "string",
                "description": (
                    "Optional model ID. Defaults to sionic-ai/jev-omni when images/videos are given, "
                    "otherwise sionic-ai/decider-4b."
                ),
            },
            "images": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Optional up to 8 local file paths, HTTP(S) URLs, or data URLs (20 MiB max each, 32 MiB total).",
            },
            "videos": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "frames": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "1-16 frame file paths, URLs, or data URLs.",
                        },
                        "fps": {"type": "number"},
                    },
                    "required": ["frames"],
                },
                "description": "Optional up to 1 video object with frames for sionic-ai/jev-omni.",
            },
            "fallbacks": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Optional explicit fallback model IDs (extra.fallbacks).",
            },
            "debug": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Optional debug categories: normalizations, deprecations, routing.",
            },
        },
        "required": ["state", "questions"],
    },
}

EMBED_SCHEMA: dict[str, Any] = {
    "name": "opengateway_embed",
    "description": (
        "Generate text embeddings via OpenGateway POST /v1/embeddings "
        "(default sionic-ai/comsat-embed-ko-8b-preview, 4096 dims). "
        "Pass either 'input' (string or list of strings) to embed directly, "
        "or 'query' + 'documents' to compute cosine-similarity rankings without flooding context."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "input": {
                "description": "String or list of strings to embed (required unless query + documents are supplied).",
            },
            "query": {
                "type": "string",
                "description": "Optional search query string for similarity ranking mode (embedded with input_type='query').",
            },
            "documents": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Optional list of document strings to rank against query (embedded with input_type='document').",
            },
            "model": {
                "type": "string",
                "description": "Embedding model ID (default: sionic-ai/comsat-embed-ko-8b-preview).",
            },
            "input_type": {
                "type": "string",
                "enum": ["document", "query"],
                "description": "Embedding input type sent as extra.input_type (default: 'document').",
            },
            "dimensions": {
                "type": "integer",
                "description": "Optional requested output dimensions if supported by the model.",
            },
            "output_path": {
                "type": "string",
                "description": "Optional local file path to save the full embedding JSON payload.",
            },
            "include_vectors": {
                "type": "boolean",
                "description": (
                    "Include full raw float vectors in the tool response (default: false). One "
                    "4096-dim vector is about 90,000 characters, so prefer output_path."
                ),
            },
        },
    },
}

CREDITS_SCHEMA: dict[str, Any] = {
    "name": "opengateway_credits",
    "description": (
        "Check OpenGateway account balance, available balance, model-specific credits, "
        "and API key spending limits via GET /v1/credits (free, read-only)."
    ),
    "parameters": {
        "type": "object",
        "properties": {},
    },
}

MODELS_SCHEMA: dict[str, Any] = {
    "name": "opengateway_models",
    "description": (
        "List and filter OpenGateway models from GET /v1/models (cached 5 min). "
        "Defaults to scope='key' (models allowed for the active API key); pass scope='public' "
        "to browse the full catalog. Modalities, context window and pricing are included when "
        "at most 20 models match, or with details=true."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "endpoint": {
                "type": "string",
                "description": (
                    "Filter by endpoint name (e.g. audio_speech, audio_transcriptions, "
                    "images_generations, images_edits, videos, decisions, embeddings, "
                    "chat_completions, messages, responses)."
                ),
            },
            "output_modality": {
                "type": "string",
                "description": "Filter by output modality (e.g. text, image, audio, video, decision, embedding).",
            },
            "input_modality": {
                "type": "string",
                "description": "Filter by input modality (e.g. text, image, audio, video).",
            },
            "search": {
                "type": "string",
                "description": "Case-insensitive substring match against model ID.",
            },
            "scope": {
                "type": "string",
                "enum": ["key", "public"],
                "description": "'key' (default) returns models allowed for the active API key; 'public' returns all catalog models.",
            },
            "include_retired": {
                "type": "boolean",
                "description": "Include retired models (default: false).",
            },
            "details": {
                "type": "boolean",
                "description": "Include modalities, context window and pricing however many models match (default: false).",
            },
        },
    },
}

GENERATION_COST_SCHEMA: dict[str, Any] = {
    "name": "opengateway_generation_cost",
    "description": (
        "Look up confirmed ledger charge (USD) and token usage for a generation ID via "
        "GET /v1/generation?id=<id> (free, read-only). Retries briefly while a new charge is not recorded yet."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "generation_id": {
                "type": "string",
                "description": "Client-visible generation ID from a Chat Completions, Messages, or Responses call.",
            },
            "wait_for_settlement": {
                "type": "boolean",
                "description": "Retry up to 3 times honoring Retry-After on 404 generation_pending or generation_not_found (default: true).",
            },
        },
        "required": ["generation_id"],
    },
}


# ---------------------------------------------------------------------------
# Handlers
# ---------------------------------------------------------------------------
def handle_decide(args: dict[str, Any], **kwargs: Any) -> str:
    try:
        base_url, key = _require_endpoint()
    except RuntimeError as exc:
        return _json_err(str(exc), code="missing_api_key")

    if "state" not in args or args["state"] is None:
        return _json_err("'state' is required and must not be null", code="invalid_request")
    if args.get("audio"):
        return _json_err(
            "No current OpenGateway Decisions model accepts audio input",
            code="invalid_request",
        )
    questions = args.get("questions")
    if not isinstance(questions, dict) or not (1 <= len(questions) <= _MAX_DECISION_QUESTIONS):
        return _json_err(
            f"'questions' must be an object with 1 to {_MAX_DECISION_QUESTIONS} entries",
            code="invalid_request",
        )
    for qid, qspec in questions.items():
        if not isinstance(qid, str) or not qid.strip():
            return _json_err("All question IDs must be non-blank strings", code="invalid_request")
        if not isinstance(qspec, dict):
            return _json_err(f"Question '{qid}' must be an object", code="invalid_request")
        qtype = str(qspec.get("type") or "").strip().lower()
        if qtype not in _VALID_QUESTION_TYPES:
            return _json_err(
                f"Question '{qid}' has invalid type {qspec.get('type')!r} (expected noul, choice, or score)",
                code="invalid_request",
            )
        if qspec.get("instructions") is None:
            return _json_err(
                f"Question '{qid}' must include non-null 'instructions'",
                code="invalid_request",
            )

    raw_images = args.get("images") or []
    raw_videos = args.get("videos") or []
    if not isinstance(raw_images, list) or len(raw_images) > _MAX_DECISION_IMAGES:
        return _json_err(
            f"'images' must be a list with at most {_MAX_DECISION_IMAGES} items",
            code="invalid_request",
        )
    if not isinstance(raw_videos, list) or len(raw_videos) > _MAX_DECISION_VIDEOS:
        return _json_err(
            f"'videos' must be a list with at most {_MAX_DECISION_VIDEOS} item",
            code="invalid_request",
        )

    has_media = bool(raw_images or raw_videos)
    model = str(
        args.get("model")
        or (DEFAULT_DECISION_OMNI_MODEL if has_media else DEFAULT_DECISION_TEXT_MODEL)
    ).strip()

    total_bytes = 0
    body: dict[str, Any] = {
        "model": model,
        "state": args["state"],
        "questions": questions,
    }

    try:
        if raw_images:
            encoded_images: list[str] = []
            for ref in raw_images:
                data_url, nbytes = load_image_data_url(str(ref), max_bytes=MAX_SINGLE_MEDIA_BYTES)
                total_bytes += nbytes
                if total_bytes > MAX_TOTAL_MEDIA_BYTES:
                    return _json_err(
                        f"Combined media size exceeds {MAX_TOTAL_MEDIA_BYTES} bytes",
                        code="media_too_large",
                    )
                encoded_images.append(data_url)
            body["images"] = encoded_images

        if raw_videos:
            encoded_videos: list[dict[str, Any]] = []
            for vid in raw_videos:
                if not isinstance(vid, dict) or not isinstance(vid.get("frames"), list):
                    return _json_err(
                        "Each video entry must be an object with a non-empty 'frames' list",
                        code="invalid_request",
                    )
                frames = vid["frames"]
                if not (1 <= len(frames) <= _MAX_VIDEO_FRAMES):
                    return _json_err(
                        f"Each video must contain 1 to {_MAX_VIDEO_FRAMES} frames",
                        code="invalid_request",
                    )
                enc_frames: list[str] = []
                for frame in frames:
                    data_url, nbytes = load_image_data_url(str(frame), max_bytes=MAX_SINGLE_MEDIA_BYTES)
                    total_bytes += nbytes
                    if total_bytes > MAX_TOTAL_MEDIA_BYTES:
                        return _json_err(
                            f"Combined media size exceeds {MAX_TOTAL_MEDIA_BYTES} bytes",
                            code="media_too_large",
                        )
                    enc_frames.append(data_url)
                vid_obj: dict[str, Any] = {"frames": enc_frames}
                if vid.get("fps") is not None:
                    vid_obj["fps"] = float(vid["fps"])
                encoded_videos.append(vid_obj)
            body["videos"] = encoded_videos

        extra: dict[str, Any] = {}
        fallbacks = args.get("fallbacks")
        if isinstance(fallbacks, list) and fallbacks:
            extra["fallbacks"] = [str(x).strip() for x in fallbacks if str(x).strip()]
        debug = args.get("debug")
        if isinstance(debug, list) and debug:
            extra["debug"] = [str(x).strip() for x in debug if str(x).strip()]
        if extra:
            body["extra"] = extra

        response = post_when_free(
            f"{base_url}/decisions",
            headers=auth_headers(key),
            json=body,
            timeout=DEFAULT_TIMEOUT,
        )
        if response.status_code != 200:
            code, msg = extract_error_message(response)
            return _json_err(
                f"OpenGateway /decisions HTTP {response.status_code}: {allowlist_hint(model, code, msg)}",
                code=code or f"http_{response.status_code}",
            )
        data = response.json()
        result: dict[str, Any] = {
            "model": data.get("model", model),
            "answers": data.get("answers", {}),
            "usage": data.get("usage", {}),
        }
        if "debug" in data:
            result["debug"] = data["debug"]
        return _json_ok(result)
    except Exception as exc:
        return _json_err(f"OpenGateway decision failed: {exc}", code="request_failed")


def _call_embeddings(
    base_url: str,
    key: str,
    *,
    model: str,
    texts: list[str],
    input_type: str,
    dimensions: Any = None,
) -> tuple[list[list[float]], dict[str, Any]]:
    """Embed ``texts`` in order, in as many requests as the API's input limit needs."""
    vectors: list[list[float]] = []
    usage: dict[str, Any] = {}
    for start in range(0, len(texts), _MAX_EMBED_INPUTS):
        batch = texts[start : start + _MAX_EMBED_INPUTS]
        batch_vectors, batch_usage = _call_embeddings_batch(
            base_url, key, model=model, texts=batch, input_type=input_type, dimensions=dimensions
        )
        vectors.extend(batch_vectors)
        if any(len(vector) != len(vectors[0]) for vector in batch_vectors):
            raise RuntimeError("OpenGateway /embeddings returned vectors of different dimensions")
        for name, value in batch_usage.items():
            if isinstance(value, (int, float)) and isinstance(usage.get(name, 0), (int, float)):
                usage[name] = usage.get(name, 0) + value
            else:
                usage.setdefault(name, value)
    return vectors, usage


def _checked_vector(raw: Any, index: int) -> list[float]:
    """``raw`` as a non-empty list of finite numbers; raises ``RuntimeError`` when it is anything else."""
    if not isinstance(raw, list) or not raw:
        raise RuntimeError(f"OpenGateway /embeddings returned no vector for input {index}")
    try:
        vector = [float(value) if type(value) in (int, float) else math.nan for value in raw]
    except OverflowError:
        vector = [math.nan]
    if not all(map(math.isfinite, vector)):
        raise RuntimeError(f"OpenGateway /embeddings returned a vector with invalid numbers for input {index}")
    return vector


def _checked_vectors(payload: Any, count: int) -> list[list[float]]:
    """The reply's vectors in input order; raises unless each of ``count`` inputs has exactly one."""
    items = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(items, list):
        raise RuntimeError("OpenGateway /embeddings returned an unexpected response shape")
    if len(items) != count:
        raise RuntimeError(f"OpenGateway /embeddings returned {len(items)} vectors for {count} inputs")
    vectors: dict[int, list[float]] = {}
    for item in items:
        index = item.get("index") if isinstance(item, dict) else None
        if type(index) is not int or not 0 <= index < count or index in vectors:
            raise RuntimeError(
                f"OpenGateway /embeddings returned a missing, repeated or unknown index for {count} inputs"
            )
        vectors[index] = _checked_vector(item.get("embedding"), index)
    return [vectors[index] for index in range(count)]


def _call_embeddings_batch(
    base_url: str,
    key: str,
    *,
    model: str,
    texts: list[str],
    input_type: str,
    dimensions: Any = None,
) -> tuple[list[list[float]], dict[str, Any]]:
    body: dict[str, Any] = {
        "model": model,
        "input": texts if len(texts) > 1 else texts[0],
        "extra": {"input_type": input_type},
    }
    if dimensions is not None:
        body["dimensions"] = int(dimensions)
    response = post_when_free(
        f"{base_url}/embeddings",
        headers=auth_headers(key),
        json=body,
        timeout=DEFAULT_TIMEOUT,
    )
    if response.status_code != 200:
        code, msg = extract_error_message(response)
        raise RuntimeError(
            f"OpenGateway /embeddings HTTP {response.status_code}"
            f"{f' ({code})' if code else ''}: {allowlist_hint(model, code, msg)}"
        )
    payload = response.json()
    vectors = _checked_vectors(payload, len(texts))
    usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
    return vectors, usage


def _checked_output_path(path: str) -> str:
    abs_path = os.path.abspath(os.path.expanduser(path))
    _guard_local_write(abs_path)
    if os.path.isdir(abs_path):
        raise IsADirectoryError(f"Embedding output_path is a directory: {abs_path}")
    return abs_path


def _write_json_file(path: str, data: dict[str, Any]) -> str:
    # Keep the write-time check; the policy or destination can change during the request.
    abs_path = _checked_output_path(path)
    parent = os.path.dirname(abs_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(abs_path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False)
    return abs_path


def handle_embed(args: dict[str, Any], **kwargs: Any) -> str:
    try:
        base_url, key = _require_endpoint()
    except RuntimeError as exc:
        return _json_err(str(exc), code="missing_api_key")

    model = str(args.get("model") or DEFAULT_EMBED_MODEL).strip()
    dimensions = args.get("dimensions")
    output_path = str(args.get("output_path") or "").strip()
    query = args.get("query")
    documents = args.get("documents")

    try:
        # Reject partial ranking mode explicitly instead of silently falling back to 'input'.
        if (query is not None) != (documents is not None):
            return _json_err(
                "Both 'query' and 'documents' must be provided together for ranking mode",
                code="invalid_request",
            )

        if output_path:
            # Reject a known unusable destination before making any billable requests.
            output_path = _checked_output_path(output_path)

        # Mode 1: Semantic similarity ranking (query + documents).
        if query is not None and documents is not None:
            if not isinstance(query, str) or not query.strip():
                return _json_err("'query' must be a non-blank string", code="invalid_request")
            if not isinstance(documents, list) or not documents:
                return _json_err("'documents' must be a non-empty list of strings", code="invalid_request")
            docs = [str(d) for d in documents]
            q_vecs, q_usage = _call_embeddings(
                base_url, key, model=model, texts=[query], input_type="query", dimensions=dimensions
            )
            d_vecs, d_usage = _call_embeddings(
                base_url, key, model=model, texts=docs, input_type="document", dimensions=dimensions
            )
            q_vec = q_vecs[0]
            if len(q_vec) != len(d_vecs[0]):
                raise RuntimeError(
                    f"the query has {len(q_vec)} dimensions but the documents have {len(d_vecs[0])}"
                )
            rankings = []
            for idx, (doc, d_vec) in enumerate(zip(docs, d_vecs)):
                rankings.append(
                    {
                        "index": idx,
                        "score": round(_cosine_similarity(q_vec, d_vec), 6),
                        "text_preview": doc[:160],
                    }
                )
            rankings.sort(key=lambda item: item["score"], reverse=True)
            total_usage = {
                "prompt_tokens": int(q_usage.get("prompt_tokens", 0)) + int(d_usage.get("prompt_tokens", 0)),
                "total_tokens": int(q_usage.get("total_tokens", 0)) + int(d_usage.get("total_tokens", 0)),
            }
            out: dict[str, Any] = {
                "model": model,
                "dimensions": len(q_vec),
                "rankings": rankings[:_MAX_RANKINGS_RETURNED],
                "usage": total_usage,
            }
            if len(rankings) > _MAX_RANKINGS_RETURNED:
                out["note"] = (
                    f"Showing the best {_MAX_RANKINGS_RETURNED} of {len(rankings)} documents; "
                    "output_path saves the full ranking."
                )
            if output_path:
                saved = _write_json_file(
                    output_path,
                    {
                        "model": model,
                        "query": query,
                        "query_embedding": q_vec,
                        "documents": docs,
                        "document_embeddings": d_vecs,
                        "rankings": rankings,
                        "usage": total_usage,
                    },
                )
                out["output_path"] = saved
            if args.get("include_vectors") is True:
                out["query_embedding"] = q_vec
                out["document_embeddings"] = d_vecs
            return _json_ok(out)

        # Mode 2: Direct text embedding.
        raw_input = args.get("input")
        if isinstance(raw_input, str):
            texts = [raw_input]
        elif isinstance(raw_input, list) and raw_input:
            texts = [str(item) for item in raw_input]
        else:
            return _json_err(
                "Provide 'input' (string or list of strings) or both 'query' and 'documents'",
                code="invalid_request",
            )
        input_type = str(args.get("input_type") or "document").strip().lower()
        if input_type not in ("document", "query"):
            return _json_err("'input_type' must be 'document' or 'query'", code="invalid_request")

        vectors, usage = _call_embeddings(
            base_url, key, model=model, texts=texts, input_type=input_type, dimensions=dimensions
        )
        out = {
            "model": model,
            "input_type": input_type,
            "count": len(vectors),
            "dimensions": len(vectors[0]) if vectors else 0,
            "usage": usage,
        }
        if output_path:
            out["output_path"] = _write_json_file(
                output_path,
                {
                    "model": model,
                    "input_type": input_type,
                    "data": [
                        {"index": i, "embedding": vec} for i, vec in enumerate(vectors)
                    ],
                    "usage": usage,
                },
            )
        if args.get("include_vectors") is True:
            out["embeddings"] = [
                {"index": i, "embedding": vec} for i, vec in enumerate(vectors)
            ]
        else:
            out["embeddings"] = [
                {
                    "index": i,
                    "dimensions": len(vec),
                    "norm": round(_vector_norm(vec), 6),
                    "preview": [round(x, 6) for x in vec[:8]],
                }
                for i, vec in enumerate(vectors[:_MAX_EMBED_PREVIEWS])
            ]
            if not output_path:
                out["note"] = "Previews only; pass output_path to save the full vectors."
        return _json_ok(out)
    except Exception as exc:
        return _json_err(f"OpenGateway embedding failed: {exc}", code="request_failed")


def handle_credits(args: dict[str, Any], **kwargs: Any) -> str:
    try:
        base_url, key = _require_endpoint()
        response = httpx.get(
            f"{base_url}/credits",
            headers=auth_headers(key),
            timeout=DEFAULT_TIMEOUT,
        )
        if response.status_code != 200:
            code, msg = extract_error_message(response)
            return _json_err(
                f"OpenGateway /credits HTTP {response.status_code}: {msg}",
                code=code or f"http_{response.status_code}",
            )
        data = response.json()
        if isinstance(data, dict):
            return _json_ok(data)
        return _json_err("Unexpected /credits response shape", code="invalid_response")
    except Exception as exc:
        return _json_err(f"OpenGateway credits check failed: {exc}", code="request_failed")


def handle_models(args: dict[str, Any], **kwargs: Any) -> str:
    scope = str(args.get("scope") or "key").strip().lower()
    if scope not in ("key", "public"):
        return _json_err("'scope' must be 'key' or 'public'", code="invalid_request")
    endpoint = str(args.get("endpoint") or "").strip()
    out_mod = str(args.get("output_modality") or "").strip().lower()
    in_mod = str(args.get("input_modality") or "").strip().lower()
    search = str(args.get("search") or "").strip().lower()
    include_retired = bool(args.get("include_retired", False))

    try:
        catalog = fetch_models(scope=scope)
    except Exception as exc:
        return _json_err(f"OpenGateway models fetch failed: {exc}", code="request_failed")

    filtered: list[dict[str, Any]] = []
    for item in catalog:
        status = str(item.get("status") or "").lower()
        if not include_retired and status == "retired":
            continue
        mid = str(item.get("id") or "")
        if search and search not in mid.lower():
            continue
        eps = item.get("endpoints") or []
        if endpoint and endpoint not in eps:
            continue
        mods = item.get("modalities") if isinstance(item.get("modalities"), dict) else {}
        if out_mod and out_mod not in [str(x).lower() for x in (mods.get("output") or [])]:
            continue
        if in_mod and in_mod not in [str(x).lower() for x in (mods.get("input") or [])]:
            continue
        pricing = item.get("pricing")
        per_unit = unit_price(item)
        if per_unit is not None:
            # Without the zeros, which would tell the agent that a paid model is free.
            pricing = {"per_unit": per_unit or f"not in the catalog, see https://opengateway.ai/models/{mid}"}
        filtered.append(
            {
                "id": mid,
                "status": status,
                "endpoints": eps,
                "modalities": mods,
                "context_window": item.get("context_window"),
                "pricing": pricing,
            }
        )

    out: dict[str, Any] = {"scope": scope, "count": len(filtered)}
    if len(filtered) > _MAX_DETAILED_MODELS and args.get("details") is not True:
        filtered = [{"id": m["id"], "status": m["status"], "endpoints": m["endpoints"]} for m in filtered]
        out["note"] = (
            "IDs and endpoints only. Narrow the list with endpoint, search or a modality "
            "to see context windows and prices, or pass details=true."
        )
    out["models"] = filtered
    return _json_ok(out)


def handle_generation_cost(args: dict[str, Any], **kwargs: Any) -> str:
    try:
        base_url, key = _require_endpoint()
    except RuntimeError as exc:
        return _json_err(str(exc), code="missing_api_key")

    generation_id = str(args.get("generation_id") or "").strip()
    if not generation_id:
        return _json_err("'generation_id' is required", code="invalid_request")
    wait = bool(args.get("wait_for_settlement", True))
    max_attempts = 4 if wait else 1

    try:
        for attempt in range(max_attempts):
            response = httpx.get(
                f"{base_url}/generation",
                headers=auth_headers(key),
                params={"id": generation_id},
                timeout=DEFAULT_TIMEOUT,
            )
            if response.status_code == 200:
                payload = response.json()
                data = payload.get("data") if isinstance(payload, dict) else None
                return _json_ok({"data": data if isinstance(data, dict) else payload})
            code, msg = extract_error_message(response)
            if (
                response.status_code == 404
                and code in _GENERATION_RETRY_CODES
                and attempt < max_attempts - 1
            ):
                time.sleep(retry_delay_s(response, 2.0, cap=10.0))
                continue
            return _json_err(
                f"OpenGateway /generation HTTP {response.status_code}: {msg}",
                code=code or f"http_{response.status_code}",
            )
        return _json_err("Generation cost lookup exhausted retries", code="generation_pending")
    except Exception as exc:
        return _json_err(f"OpenGateway generation lookup failed: {exc}", code="request_failed")
