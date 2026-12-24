# hermes-opengateway

Unified [OpenGateway](https://opengateway.ai) plugin for [Hermes Agent](https://github.com/NousResearch/hermes-agent).

Supersedes `human30/hermes-opengateway-tts` by exposing all OpenGateway non-chat capabilities under a single plugin and provider name (`opengateway`):

- **TTS** (`tts.provider: opengateway`) — `POST /v1/audio/speech` (`sionic-ai/qwen3-tts-1.7b`), sends `language` explicitly (unlike Hermes' built-in `openai` TTS which sends `lang_code`).
- **STT** (`stt.provider: opengateway`) — `POST /v1/audio/transcriptions` (`sionic-ai/qwen3-asr-1.7b`).
- **Image Generation & Editing** (`image_gen.provider: opengateway`) — `POST /v1/images/generations` and `POST /v1/images/edits` (supports active Flux, SenseNova, GPT Image, Gemini Image, and MiniMax Image models).
- **Video Generation** (`video_gen.provider: opengateway`) — `POST /v1/videos` → poll → `GET /v1/videos/{id}/content` (`minimax/MiniMax-H3`).
- **Decisions API tool** (`opengateway_decide`) — `POST /v1/decisions` (`sionic-ai/decider-4b` text, `sionic-ai/jev-omni` text/image/video frames).
- **Embeddings tool** (`opengateway_embed`) — `POST /v1/embeddings` (`sionic-ai/comsat-embed-ko-8b-preview`), supporting direct embeddings, `output_path` saving, and `query` + `documents` cosine-similarity ranking.
- **Account & Catalog tools** — `opengateway_credits` (`GET /v1/credits`), `opengateway_models` (`GET /v1/models`), and `opengateway_generation_cost` (`GET /v1/generation`).

## Install

If you previously installed `opengateway-tts`, uninstall it first so the `"opengateway"` TTS provider does not collide:

```bash
hermes plugins uninstall opengateway-tts
hermes plugins install human30/hermes-opengateway --enable
```

## API Key Resolution

Uses the first credential found in the active Hermes profile scope:

1. `providers.opengateway.api_key` in `config.yaml`
2. The secret named by `providers.opengateway.key_env`
3. `OPENGATEWAY_API_KEY` in `.env`

Base URL resolves from `providers.opengateway.base_url`, then `OPENGATEWAY_BASE_URL`, then `https://apis.opengateway.ai/v1`. Bare hosts (e.g. `https://apis.opengateway.ai`) automatically receive `/v1`.

> **Model allowlists**: If your OpenGateway API key restricts allowed models, ensure the models you call (e.g. `sionic-ai/qwen3-tts-1.7b`, `sionic-ai/qwen3-asr-1.7b`, `sionic-ai/flux-3-image-klein`, `minimax/MiniMax-H3`, `sionic-ai/decider-4b`, `sionic-ai/jev-omni`, `sionic-ai/comsat-embed-ko-8b-preview`) are enabled in the OpenGateway console.

## Provider Configuration

Existing `tts.provider: opengateway` and `tts.opengateway.*` settings continue to work unchanged.

```yaml
tts:
  provider: opengateway
  opengateway:
    model: sionic-ai/qwen3-tts-1.7b
    voice: ryan          # aiden, dylan, eric, ono_anna, ryan, serena, sohee, uncle_fu, vivian
    language: Korean     # Auto, Korean, English, Chinese, Japanese, ...

stt:
  provider: opengateway
  opengateway:
    model: sionic-ai/qwen3-asr-1.7b
    language: ko         # optional; falls back to stt.language

image_gen:
  provider: opengateway
  opengateway:
    model: sionic-ai/flux-3-image-klein

video_gen:
  provider: opengateway
  opengateway:
    model: minimax/MiniMax-H3
```

## Tools (`toolset: opengateway`)

| Tool | Endpoint | Notes |
| --- | --- | --- |
| `opengateway_decide` | `POST /v1/decisions` | Supports `noul`, `choice`, `score` (1–64 questions). Auto-selects `sionic-ai/jev-omni` when `images` or `videos` are supplied. Enforces 20 MiB per item / 32 MiB combined. |
| `opengateway_embed` | `POST /v1/embeddings` | Direct mode (`input`) or ranking mode (`query` + `documents` cosine similarity). Supports `input_type` (`document`/`query`), optional `dimensions`, and `output_path`. |
| `opengateway_credits` | `GET /v1/credits` | Free balance, model credits, and key spending-limit lookup. |
| `opengateway_models` | `GET /v1/models` | 5-minute cached catalog (key-scoped by default, or `scope: "public"`), filterable by `endpoint`, modalities, `search`, and `include_retired`. |
| `opengateway_generation_cost` | `GET /v1/generation` | Free confirmed USD ledger lookup; retries briefly on `generation_pending`. |

## License

MIT
