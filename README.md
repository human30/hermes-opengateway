**English** | [한국어](README.ko.md)

# hermes-opengateway

Unified [OpenGateway](https://opengateway.ai) plugin for [Hermes Agent](https://github.com/NousResearch/hermes-agent).

> About OpenGateway: https://opengateway.ai/?ref=EY8ZB6QM — this is a referral link. My share is 0%, and the referrer takes 100% with this code.

Supersedes `human30/hermes-opengateway-tts` by exposing all OpenGateway capabilities — **including automatic LLM endpoint registration** — under a single plugin and provider name (`opengateway`):

- **LLM Provider** (`llm_provider/`, via `provides_model_providers`) — automatically registers `opengateway` in Hermes' model picker and `hermes status`, listing every model from `GET /v1/models` that has not been retired and that Hermes can chat with (TTS/STT/image/video/decision/embedding-only models are left out). Models that OpenGateway serves only on `/v1/responses`, such as `openai/gpt-6.3-astra`, use the Responses API automatically. Needs Hermes 1.1.0 or later; on older versions everything else still works. See [Chat features](#chat-features) for thinking levels, fallback models, costs and limits.
- **TTS** (`tts.provider: opengateway`) — `POST /v1/audio/speech` (`sionic-ai/qwen3-tts-1.7b`), sends `language` explicitly (unlike Hermes' built-in `openai` TTS which sends `lang_code`).
- **STT** (`stt.provider: opengateway`) — `POST /v1/audio/transcriptions` (`sionic-ai/qwen3-asr-1.7b`).
- **Image Generation & Editing** (`image_gen.provider: opengateway`) — `POST /v1/images/generations` and `POST /v1/images/edits` (supports active Flux, SenseNova, GPT Image, Gemini Image, and MiniMax Image models).
- **Video Generation** (`video_gen.provider: opengateway`) — `POST /v1/videos` → poll → `GET /v1/videos/{id}/content` (`minimax/MiniMax-H3`). Renders at 480p, 768p or 2K. A brief API error does not lose a paid video: status checks and the download are retried, and if a job still cannot be fetched the error names it, so `hermes opengateway video <job-id>` can get it later. Redirect downloads strip `Authorization` and enforce SSRF checks.
- **Web Search** (`web.search_backend: opengateway`) — Hermes' `web_search` tool through `POST /v1/responses`, where a model runs the search (`deepseek/deepseek-v4.1-flash-eco` unless you set another, with `openai/gpt-6-luna` standing in when it can't). Each search is billed, so it is used only when the config names it.
- **Decisions API tool** (`opengateway_decide`) — `POST /v1/decisions` (`sionic-ai/decider-4b` text, `sionic-ai/jev-omni` text/image/video frames).
- **Embeddings tool** (`opengateway_embed`) — `POST /v1/embeddings` (`sionic-ai/comsat-embed-ko-8b-preview`), supporting direct embeddings, `output_path` saving (write-safety guarded), and `query` + `documents` cosine-similarity ranking.
- **Account & Catalog tools** — `opengateway_credits` (`GET /v1/credits`), `opengateway_models` (`GET /v1/models`), and `opengateway_generation_cost` (`GET /v1/generation`).

## Install

If you previously installed `opengateway-tts`, uninstall it first so the `"opengateway"` TTS provider does not collide:

```bash
hermes plugins uninstall opengateway-tts
hermes plugins install human30/hermes-opengateway --enable
```

## API Key Setup (One Key Enables Everything)

Enter your `OPENGATEWAY_API_KEY` once using any of these supported surfaces:

1. **CLI login (recommended — verifies the key against `/v1/credits`, then lists its models from `/v1/models`; if only the list fails, the key is saved with a warning)**:
   ```bash
   hermes opengateway login
   # or non-interactive:
   printf '%s' "$KEY" | hermes opengateway login --api-key-stdin
   ```
2. **Plugin settings UI / CLI**:
   - **Desktop / Dashboard**: Plugins → OpenGateway → **OpenGateway API Key** (`config_schema` secret field stored in `.env`)
   - **CLI**: `hermes plugins config opengateway`
3. **`hermes tools` / Capabilities picker**: every OpenGateway media provider declares `OPENGATEWAY_API_KEY` via `get_setup_schema()`.
4. **Environment file (`.env`)**: set `OPENGATEWAY_API_KEY=...` (and optionally `OPENGATEWAY_BASE_URL=...`) in your Hermes profile's `.env`.

Check status and available models at any time:

```bash
hermes opengateway status
hermes opengateway models --endpoint chat_completions
hermes opengateway models --public
hermes opengateway prices           # current discounts and when they change
hermes opengateway video <job-id>   # download the video of a job that was already submitted
```

`status` also shows the key's daily, weekly and monthly spending limits and the credits that only pay for some models.

In chat sessions, `/opengateway` displays a read-only balance and capability summary (it refuses API keys pasted into chat so secrets never enter transcripts).

### Credential Resolution Order

Uses the first credential found in the active Hermes profile scope:

1. `providers.opengateway.api_key` in `config.yaml` (if defined)
2. The secret named by `providers.opengateway.key_env` / `api_key_env`
3. `OPENGATEWAY_API_KEY` in `.env`

Base URL resolves from `providers.opengateway.base_url`, `plugins.entries.opengateway.settings.base_url`, `OPENGATEWAY_BASE_URL`, then `https://apis.opengateway.ai/v1`. Bare hosts (e.g. `https://apis.opengateway.ai`) automatically receive `/v1`.

*(For the companion LLM provider `opengateway`, `OPENGATEWAY_API_KEY` is checked first, then any existing `providers.opengateway` entry.)*

> **Model allowlists**: If your OpenGateway API key restricts allowed models, ensure the models you call (e.g. `sionic-ai/qwen3-tts-1.7b`, `sionic-ai/qwen3-asr-1.7b`, `sionic-ai/flux-3-image-klein`, `minimax/MiniMax-H3`, `sionic-ai/decider-4b`, `sionic-ai/jev-omni`, `sionic-ai/comsat-embed-ko-8b-preview`) are enabled in the OpenGateway console.

## Multiple Profiles

A profile uses only its own key. When one gateway serves several profiles, a profile without an OpenGateway key has no OpenGateway access; it never falls back to the key of the profile that started the gateway.

## Local Files

Images are checked by content before upload, so a key or `.env` file is refused whatever it is named. Speech-to-text refuses text files and credential files. Paths may start with `~`.

## Chat Features

- **Thinking level**: the level you choose in Hermes (`/reasoning high`, or off) is sent as `reasoning_effort`. Without a choice the model keeps its own default. When the catalog lists the levels a model takes, the nearest weaker one is used. If there is none, no level is sent and the model keeps its own default; a stronger level than you chose is never requested. If a model refuses a level, Hermes leaves it out and tries again.
- **Fallback models**: name up to two models that OpenGateway tries, in order, when the chosen model fails before it starts to answer. An answer from a fallback model is billed at that model's price. This works for models on Chat Completions; Hermes has no way to add it to models that are served only on the Responses API.

  ```yaml
  plugins:
    entries:
      opengateway:
        settings:
          fallback_models:
            - z-ai/glm-5.3-flash-ultrafast
            - openai/gpt-5.4-mini
  ```

- **Auto-route**: `deepseek/deepseek-v4.1-flash-autoroute` is in the model picker when your key can use both of its tiers. OpenGateway then picks Eco or UltraFast for each request.
- **Context window**: taken from OpenGateway's catalog, so Hermes compacts a long chat at the right point (`moonshotai/kimi-k3-ultrafast` has 262,144 tokens here, not 1,048,576).
- **Cost**: Hermes shows the amount OpenGateway reports for each call (`usage.cost`), including scheduled prices and long-context surcharges.
- **`/usage`**: shows the balance, model credits and the key's spending limits.
- **Balance in the model list**: Hermes Desktop can show the balance once, beside the provider's name: `OpenGateway · $12.34`. There is nothing to set up but the switch: turn on **OpenGateway balance and prices** in **Capabilities → Plugins** (press **Rescan** there if it is not listed yet).
  - It is the balance of the agent whose chat is in focus, read with that agent's own key from `GET /v1/credits`, which is free.
  - With a remote Hermes, install the plugin on the computer that runs the Desktop app too.
- **Prices in the model list**: the same switch gives every OpenGateway model its price per million input and output tokens, where Hermes shows the prices of OpenRouter's models: `$0.75/$4.50 ·$0.075`. The third figure is the price of cached input. A model that is discounted now has a green tag in its place, `$0.18/$0.72 −70%`, so that its name still fits.
  - Hermes shows prices only while **Settings → Appearance → Model pricing** is on. It is off by default.
  - A change that OpenGateway has announced shows at its time, also in a list that is already open.
  - It is the price in OpenGateway's catalog, `GET /v1/models`. Surcharges for long inputs and discounts of your own team are not in it. The cost that Hermes records is always the amount OpenGateway reports for the call.
- **When these figures are read**: when you open the list, in the background, so the list never waits. Figures read within the last minute are used again, and nothing is read while the list is closed. A figure that can't be read, or is more than ten minutes old, is not shown.
  - Hermes has no entry point for either figure, so the plugin fills them into the Desktop's own copy of the list. In a Hermes where that doesn't work, each model's row gets a label instead: the discount and price of a discounted model, and the balance on all others.
- **Prompt cache**: a cached DeepSeek token costs a fiftieth of a new one, and Hermes can keep idle DeepSeek chats cached. See [Prompt cache tuning](#prompt-cache-tuning).
- **`/opengateway prices`** (in a terminal, `hermes opengateway prices`): the models that are discounted or about to change price, with the list price, when the price ends, and what comes next.
- **Percentage beside the provider name** (optional): Hermes can draw only percentages there, such as `80% left`, so it needs something to measure against. One of these is enough; with both, the badge shows the one closer to its end:
  - a daily, weekly or monthly spending limit on the API key, set in the OpenGateway console, or
  - `full_balance_usd`, the balance you count as full, such as your usual top-up. With `50` and $12.50 left, the badge says `25% left` and the tooltip `Balance $12.50 of $50.00`. It is off by default.

  ```yaml
  plugins:
    entries:
      opengateway:
        settings:
          full_balance_usd: 50
  ```

  Hermes reads this one at most every two minutes while you open the list.

When OpenGateway answers that it is too busy to start a request (`429 concurrency_limit_exceeded` or `529`), image, speech-to-text, decision, embedding and web search requests wait for `Retry-After` and try again, up to three times in total. A spent budget is reported at once.

## Prompt Cache Tuning

Hermes can keep an idle chat cached by sending its last request again with one token of output, when that is cheaper than losing the cache. On OpenGateway that never happened. This plugin makes it work for DeepSeek models (`deepseek/…`), with `opengateway` and with a custom provider entry that has OpenGateway's address:

- **Prices**: Hermes 1.1.1 fails to read OpenGateway's catalog, so it knows no price and never keeps a cache warm. With the prices it also shows what a chat costs, for every model.
- **DeepSeek only**: with the prices, Hermes would keep every model with a cache price warm. On a dear model that is money lost whenever you don't come back to the chat, so other models get no keep-alives, also when you change the model in the middle of a chat. Your `fallback_models` are left out of keep-alives, so that no other model answers one.
- **Idle compaction**: Hermes summarises a large chat when its keep-alives run out. For DeepSeek on OpenGateway that costs more than reading the chat again, so it is left out. Other models have no keep-alives that could run out. Compaction of a chat that is getting too long works as before.

Hermes sends a keep-alive after 25 minutes, up to three per message. While a tool runs or a long answer is being written they are not counted, but all of them together cost at most what losing the cache once would. OpenGateway documents a cache lifetime of five minutes, but Eco and UltraFast still had every probed prompt after 58 minutes (measured on 2026-12-25), so the plugin leaves that timing alone. If the lifetime ever drops, Hermes stops the keep-alives after repeated misses.

`hermes opengateway cache` (in a chat, `/opengateway cache`) shows the share of cached input per model and what it saved. Add `--days 7` for another period.

What still costs a full read of the chat, because the start of the prompt changes:

- Another **thinking level**, unless both are in the same group: `minimal` and `low`; `medium`, `high`, `xhigh` and the default; `none`; `max` (measured on Eco and UltraFast on 2026-12-25).
- Another model, also between Eco and UltraFast, or another set of tools.

The tuning has no public entry point in Hermes, so the plugin wraps four internal functions. It leaves out any that a Hermes version does not have. Without the one that limits keep-alives to DeepSeek it leaves the prices out too, so that no other model is kept warm by accident. To turn it off at once, without a restart:

```bash
hermes config set plugins.entries.opengateway.settings.cache_tuning false
```

## Provider Configuration

Existing `tts.provider: opengateway` and `tts.opengateway.*` settings continue to work unchanged.

```yaml
# LLM — automatically available as provider "opengateway" once the key is set:
#   /model opengateway:deepseek/deepseek-v4.1-flash-eco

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
  # Hermes stores the model picked in `hermes tools` as image_gen.model, and that one
  # wins over image_gen.opengateway.model. Remove it to use the setting below.
  opengateway:
    model: sionic-ai/flux-3-image-klein
    # Optional. Each one applies only to models that support it.
    # quality: high              # auto, low, medium, high
    # output_format: webp        # png, jpeg, webp
    # output_compression: 80     # 0-100, for jpeg and webp
    # background: transparent    # auto, transparent, opaque
    # moderation: low            # auto, low (not for edits)
    # fallbacks: [openai/gpt-image-2]   # up to two, not for edits

video_gen:
  provider: opengateway
  opengateway:
    model: minimax/MiniMax-H3

web:
  search_backend: opengateway    # optional and billed per search; leaves web_extract as it is
  opengateway:
    # The default. Any model on /v1/responses that can search the web works, for example
    # openai/gpt-5.4-mini, the default before 0.8.3.
    model: deepseek/deepseek-v4.1-flash-eco
    # Who searches when that model is blocked or can't search. Up to two. Without this line,
    # openai/gpt-6-luna stands in for the default model ($0.010 a search instead of $0.007 on
    # 2026-12-29) and nobody for another one. An empty list switches it off.
    # fallbacks: [openai/gpt-6-luna]
```

## Media prices

Hermes shows a price beside the image and video models in `hermes tools` and in its settings. OpenGateway's catalog has prices per token and per second of video only, and says 0 for a model that is billed by another unit. Those models are not free. For the ones known so far, the plugin shows the price on the model's own page, read on 2026-12-26:

| Model | Price |
| --- | --- |
| `sionic-ai/flux-3-image-klein` (the default image model) | $0.01 per image |
| `sionic-ai/sensenova-u1.6` | $0.03 per image |
| `sionic-ai/qwen3-tts-1.7b` | $10 per 1M characters |
| `sionic-ai/qwen3-asr-1.7b` | $0.002 per minute |

A newer model of this kind shows no price until it is added here. Current prices are on [opengateway.ai/models](https://opengateway.ai/models).

## Tools (`toolset: opengateway`)

| Tool | Endpoint | Notes |
| --- | --- | --- |
| `opengateway_decide` | `POST /v1/decisions` | Supports `noul`, `choice`, `score` (1–64 questions). Auto-selects `sionic-ai/jev-omni` when `images` or `videos` are supplied. Enforces 20 MiB per item / 32 MiB combined. |
| `opengateway_embed` | `POST /v1/embeddings` | Direct mode (`input`) or ranking mode (`query` + `documents` cosine similarity). Supports `input_type` (`document`/`query`), optional `dimensions`, and write-guarded `output_path`. Splits more than 128 inputs over several requests. Raw vectors are returned only with `include_vectors: true`. |
| `opengateway_credits` | `GET /v1/credits` | Free balance, model credits, and key spending-limit lookup. |
| `opengateway_models` | `GET /v1/models` | 5-minute cached catalog (key-scoped by default, or `scope: "public"`), filterable by `endpoint`, modalities, `search`, and `include_retired`. Context window and prices are included when at most 20 models match, or with `details: true`. For a model billed per image, character or minute, the price is the one on its page (see [Media prices](#media-prices)). |
| `opengateway_generation_cost` | `GET /v1/generation` | Free confirmed USD ledger lookup; retries briefly while a new charge is not recorded yet. |

## License

MIT
