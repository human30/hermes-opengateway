[English](README.md) | **한국어**

# hermes-opengateway

[Hermes Agent](https://github.com/NousResearch/hermes-agent)용 통합 [OpenGateway](https://opengateway.ai) 플러그인입니다.

> OpenGateway 소개: https://opengateway.ai/?ref=EY8ZB6QM — 이 링크는 추천(레퍼럴) 링크예요. 내 쉐어는 0%이고, 레퍼러가 100% 가져가는 코드예요.

`human30/hermes-opengateway-tts`를 대체하며, **자동 LLM 엔드포인트 등록을 포함해** OpenGateway의 모든 기능을 단일 플러그인과 프로바이더 이름(`opengateway`)으로 제공합니다:

- **LLM 프로바이더** (`llm_provider/`, `provides_model_providers` 경유) — Hermes의 모델 선택기와 `hermes status`에 `opengateway`를 자동으로 등록하고, `GET /v1/models`에서 아직 종료되지 않았으며 Hermes로 채팅할 수 있는 모든 모델을 나열합니다(TTS/STT/이미지/동영상/결정/임베딩 전용 모델은 제외). `openai/gpt-6.3-astra`처럼 OpenGateway가 `/v1/responses`에서만 제공하는 모델은 Responses API를 자동으로 사용합니다. Hermes 1.1.0 이상이 필요하며, 이전 버전에서는 나머지 기능이 그대로 동작합니다. 사고 수준, 폴백 모델, 비용과 한도는 [채팅 기능](#채팅-기능)을 보세요.
- **TTS** (`tts.provider: opengateway`) — `POST /v1/audio/speech` (`sionic-ai/qwen3-tts-1.7b`), `lang_code`를 보내는 Hermes 내장 `openai` TTS와 달리 `language`를 명시적으로 보냅니다.
- **STT** (`stt.provider: opengateway`) — `POST /v1/audio/transcriptions` (`sionic-ai/qwen3-asr-1.7b`).
- **이미지 생성 및 편집** (`image_gen.provider: opengateway`) — `POST /v1/images/generations`와 `POST /v1/images/edits` (활성 Flux, SenseNova, GPT Image, Gemini Image, MiniMax Image 모델 지원).
- **동영상 생성** (`video_gen.provider: opengateway`) — `POST /v1/videos` → 폴링 → `GET /v1/videos/{id}/content` (`minimax/MiniMax-H3`). 480p, 768p 또는 2K로 렌더링합니다. 일시적인 API 오류로 유료 동영상을 잃지 않습니다: 상태 확인과 다운로드를 재시도하고, 그래도 작업을 가져오지 못하면 오류에 작업 이름이 표시되어 나중에 `hermes opengateway video <job-id>`로 가져올 수 있습니다. 리디렉션 다운로드에서는 `Authorization`을 제거하고 SSRF 검사를 적용합니다.
- **웹 검색** (`web.search_backend: opengateway`) — Hermes의 `web_search` 도구를 `POST /v1/responses`로 실행하며, 모델이 검색을 수행합니다(따로 정하지 않으면 `deepseek/deepseek-v4.1-flash-eco`, 이 모델이 못 하면 `openai/gpt-6-luna`). 검색마다 요금이 부과되므로 설정에서 지정한 경우에만 사용합니다.
- **Decisions API 도구** (`opengateway_decide`) — `POST /v1/decisions` (`sionic-ai/decider-4b` 텍스트, `sionic-ai/jev-omni` 텍스트/이미지/동영상 프레임).
- **임베딩 도구** (`opengateway_embed`) — `POST /v1/embeddings` (`sionic-ai/comsat-embed-ko-8b-preview`), 직접 임베딩, `output_path` 저장(쓰기 안전 가드 적용), `query` + `documents` 코사인 유사도 순위 매기기를 지원합니다.
- **계정 및 카탈로그 도구** — `opengateway_credits` (`GET /v1/credits`), `opengateway_models` (`GET /v1/models`), `opengateway_generation_cost` (`GET /v1/generation`).

## 설치

이전에 `opengateway-tts`를 설치했다면, `"opengateway"` TTS 프로바이더가 충돌하지 않도록 먼저 제거하세요:

```bash
hermes plugins uninstall opengateway-tts
hermes plugins install human30/hermes-opengateway --enable
```

## API 키 설정 (키 하나로 전부 활성화)

지원되는 표면 중 하나로 `OPENGATEWAY_API_KEY`를 한 번 입력하세요:

1. **CLI 로그인 (권장 — `/v1/credits`로 키를 검증한 뒤 `/v1/models`에서 모델을 조회하며, 모델 조회만 실패하면 경고를 표시하고 키를 저장)**:
   ```bash
   hermes opengateway login
   # or non-interactive:
   printf '%s' "$KEY" | hermes opengateway login --api-key-stdin
   ```
2. **플러그인 설정 UI / CLI**:
   - **데스크톱 / 대시보드**: Plugins → OpenGateway → **OpenGateway API Key** (`config_schema` 비밀 필드, `.env`에 저장)
   - **CLI**: `hermes plugins config opengateway`
3. **`hermes tools` / Capabilities 선택기**: 모든 OpenGateway 미디어 프로바이더가 `get_setup_schema()`로 `OPENGATEWAY_API_KEY`를 선언합니다.
4. **환경 파일 (`.env`)**: Hermes 프로필의 `.env`에 `OPENGATEWAY_API_KEY=...`를 설정하세요(선택적으로 `OPENGATEWAY_BASE_URL=...`도).

언제든 상태와 사용 가능한 모델을 확인하세요:

```bash
hermes opengateway status
hermes opengateway models --endpoint chat_completions
hermes opengateway models --public
hermes opengateway prices           # current discounts and when they change
hermes opengateway video <job-id>   # download the video of a job that was already submitted
```

`status`는 키의 일일, 주간, 월간 지출 한도와 일부 모델에만 사용할 수 있는 크레딧도 보여줍니다.

채팅 세션에서는 `/opengateway`가 읽기 전용 잔액과 기능 요약을 표시합니다(비밀이 대화 기록에 들어가지 않도록 채팅에 붙여넣은 API 키는 거부합니다).

### 자격 증명 확인 순서

활성 Hermes 프로필 범위에서 처음 발견된 자격 증명을 사용합니다:

1. `config.yaml`의 `providers.opengateway.api_key` (정의된 경우)
2. `providers.opengateway.key_env` / `api_key_env`가 지정하는 비밀
3. `.env`의 `OPENGATEWAY_API_KEY`

기본 URL은 `providers.opengateway.base_url`, `plugins.entries.opengateway.settings.base_url`, `OPENGATEWAY_BASE_URL`, 그다음 `https://apis.opengateway.ai/v1` 순으로 확인합니다. 호스트만 있는 주소(예: `https://apis.opengateway.ai`)에는 `/v1`이 자동으로 붙습니다.

*(동반 LLM 프로바이더 `opengateway`의 경우 `OPENGATEWAY_API_KEY`를 먼저 확인한 뒤 기존 `providers.opengateway` 항목을 확인합니다.)*

> **모델 허용 목록**: OpenGateway API 키가 허용 모델을 제한한다면, 호출하는 모델(예: `sionic-ai/qwen3-tts-1.7b`, `sionic-ai/qwen3-asr-1.7b`, `sionic-ai/flux-3-image-klein`, `minimax/MiniMax-H3`, `sionic-ai/decider-4b`, `sionic-ai/jev-omni`, `sionic-ai/comsat-embed-ko-8b-preview`)이 OpenGateway 콘솔에서 활성화되어 있는지 확인하세요.

## 여러 프로필

프로필은 자기 키만 사용합니다. 하나의 게이트웨이가 여러 프로필을 제공할 때, OpenGateway 키가 없는 프로필은 OpenGateway에 접근할 수 없습니다; 게이트웨이를 시작한 프로필의 키로 대체되는 일은 결코 없습니다.

## 로컬 파일

이미지는 업로드 전에 내용으로 검사하므로, 키 파일이나 `.env` 파일은 이름이 무엇이든 거부됩니다. 음성-텍스트 변환은 텍스트 파일과 자격 증명 파일을 거부합니다. 경로는 `~`로 시작할 수 있습니다.

## 채팅 기능

- **사고 수준**: Hermes에서 선택한 수준(`/reasoning high`, 또는 끄기)은 `reasoning_effort`로 전송됩니다. 선택하지 않으면 모델의 기본값을 유지합니다. 카탈로그에 모델이 받는 수준이 나열되어 있으면 가장 가까운 약한 수준을 사용합니다. 더 약한 수준이 없으면 수준을 보내지 않고 모델의 기본값을 유지하며, 선택한 것보다 강한 수준은 결코 요청하지 않습니다. 모델이 수준을 거부하면 Hermes가 이를 빼고 다시 시도합니다.
- **폴백 모델**: 선택한 모델이 답변을 시작하기 전에 실패했을 때 OpenGateway가 순서대로 시도할 모델을 최대 두 개까지 지정하세요. 폴백 모델의 답변은 그 모델의 가격으로 청구됩니다. 이는 Chat Completions 모델에서 동작합니다; Responses API에서만 제공되는 모델에는 Hermes가 이를 추가할 방법이 없습니다.

  ```yaml
  plugins:
    entries:
      opengateway:
        settings:
          fallback_models:
            - z-ai/glm-5.3-flash-ultrafast
            - openai/gpt-5.4-mini
  ```

- **자동 라우팅**: `deepseek/deepseek-v4.1-flash-autoroute`는 키가 두 티어 모두를 사용할 수 있을 때 모델 선택기에 나타납니다. 그러면 OpenGateway가 요청마다 Eco 또는 UltraFast를 선택합니다.
- **컨텍스트 윈도우**: OpenGateway 카탈로그에서 가져오므로 Hermes가 긴 채팅을 적절한 시점에 압축합니다(여기서 `moonshotai/kimi-k3-ultrafast`는 1,048,576이 아닌 262,144 토큰입니다).
- **비용**: Hermes는 예약 가격과 긴 컨텍스트 추가 요금을 포함해 OpenGateway가 각 호출에 대해 보고하는 금액(`usage.cost`)을 표시합니다.
- **`/usage`**: 잔액, 모델 크레딧, 키의 지출 한도를 표시합니다.
- **모델 목록의 잔액**: Hermes Desktop은 프로바이더 이름 옆에 잔액을 한 번 표시할 수 있습니다: `OpenGateway · $12.34`. 스위치 외에 설정할 것은 없습니다: **Capabilities → Plugins**에서 **OpenGateway balance and prices**를 켜세요(아직 목록에 없으면 그곳에서 **Rescan**을 누르세요).
  - 초점이 있는 채팅의 에이전트 잔액이며, 그 에이전트 자신의 키로 무료인 `GET /v1/credits`에서 읽습니다.
  - 원격 Hermes의 경우 Desktop 앱을 실행하는 컴퓨터에도 플러그인을 설치하세요.
- **모델 목록의 가격**: 같은 스위치는 모든 OpenGateway 모델에 입력 및 출력 토큰 백만 개당 가격을, Hermes가 OpenRouter 모델 가격을 표시하는 위치에 표시합니다: `$0.75/$4.50 ·$0.075`. 세 번째 숫자는 캐시된 입력의 가격입니다. 현재 할인 중인 모델은 그 자리에 녹색 태그가 있어 `$0.18/$0.72 −70%`처럼 표시되므로 이름이 여전히 들어갑니다.
  - Hermes는 **Settings → Appearance → Model pricing**이 켜져 있을 때만 가격을 표시합니다. 기본값은 꺼짐입니다.
  - OpenGateway가 발표한 변경은 그 시점에 표시되며, 이미 열려 있는 목록에서도 마찬가지입니다.
  - OpenGateway 카탈로그 `GET /v1/models`의 가격입니다. 긴 입력에 대한 추가 요금과 자기 팀의 할인은 포함되지 않습니다. Hermes가 기록하는 비용은 항상 OpenGateway가 호출에 대해 보고하는 금액입니다.
- **이 숫자를 읽는 시점**: 목록을 열 때 백그라운드에서 읽으므로 목록이 기다리는 일은 없습니다. 지난 1분 이내에 읽은 숫자는 다시 사용하고, 목록이 닫혀 있는 동안에는 아무것도 읽지 않습니다. 읽을 수 없거나 10분이 넘은 숫자는 표시하지 않습니다.
  - Hermes에는 어느 숫자에 대해서도 진입점이 없어서 플러그인이 Desktop 자체 목록 사본에 이를 채워 넣습니다. 그것이 동작하지 않는 Hermes에서는 각 모델 행에 대신 레이블이 붙습니다: 할인 모델에는 할인과 가격, 그 외 모든 모델에는 잔액입니다.
- **프롬프트 캐시**: 캐시된 DeepSeek 토큰은 새 토큰의 50분의 1 비용이며, Hermes는 유휴 DeepSeek 채팅을 캐시 상태로 유지할 수 있습니다. [프롬프트 캐시 튜닝](#프롬프트-캐시-튜닝)을 보세요.
- **`/opengateway prices`** (터미널에서는 `hermes opengateway prices`): 할인 중이거나 곧 가격이 바뀌는 모델을 정가, 가격이 끝나는 시점, 다음에 오는 가격과 함께 보여줍니다.
- **프로바이더 이름 옆 백분율** (선택 사항): Hermes는 그곳에 `80% left` 같은 백분율만 그릴 수 있어 측정 기준이 필요합니다. 다음 중 하나면 충분합니다; 둘 다 있으면 배지는 끝에 더 가까운 쪽을 표시합니다:
  - OpenGateway 콘솔에서 설정한 API 키의 일일, 주간 또는 월간 지출 한도, 또는
  - `full_balance_usd`, 가득 찬 것으로 간주하는 잔액(예: 평소 충전 금액). `50`이고 $12.50가 남으면 배지는 `25% left`, 툴팁은 `Balance $12.50 of $50.00`라고 표시합니다. 기본값은 꺼짐입니다.

  ```yaml
  plugins:
    entries:
      opengateway:
        settings:
          full_balance_usd: 50
  ```

  Hermes는 목록을 여는 동안 이를 최대 2분에 한 번 읽습니다.

OpenGateway가 요청을 시작하기에 너무 바쁘다고 응답하면(`429 concurrency_limit_exceeded` 또는 `529`), 이미지, 음성-텍스트 변환, 결정, 임베딩, 웹 검색 요청은 `Retry-After`만큼 기다린 뒤 다시 시도하며, 총 최대 세 번까지 시도합니다. 소진된 예산은 즉시 보고됩니다.

## 프롬프트 캐시 튜닝

Hermes는 캐시를 잃는 것보다 저렴할 때 마지막 요청을 출력 토큰 하나로 다시 보내 유휴 채팅을 캐시 상태로 유지할 수 있습니다. OpenGateway에서는 그런 일이 결코 일어나지 않았습니다. 이 플러그인은 DeepSeek 모델(`deepseek/…`)에 대해, `opengateway`와 OpenGateway 주소를 가진 사용자 지정 프로바이더 항목 모두에서 이를 동작하게 합니다:

- **가격**: Hermes 1.1.1은 OpenGateway 카탈로그를 읽지 못해 가격을 알지 못하고 캐시를 따뜻하게 유지하지 않습니다. 가격과 함께 모든 모델에 대해 채팅 비용도 표시합니다.
- **DeepSeek만**: 가격과 함께라면 Hermes는 캐시 가격이 있는 모든 모델을 따뜻하게 유지하려 할 것입니다. 비싼 모델에서는 채팅으로 돌아오지 않을 때마다 돈을 잃으므로, 채팅 중간에 모델을 바꿀 때도 다른 모델은 keep-alive를 받지 않습니다. `fallback_models`는 다른 모델이 응답하지 않도록 keep-alive에서 제외됩니다.
- **유휴 압축**: Hermes는 keep-alive가 소진되면 큰 채팅을 요약합니다. OpenGateway의 DeepSeek에서는 채팅을 다시 읽는 것보다 비용이 더 들므로 제외됩니다. 다른 모델에는 소진될 keep-alive가 없습니다. 너무 길어지는 채팅의 압축은 이전과 같이 동작합니다.

Hermes는 25분 뒤 keep-alive를 보내며, 메시지당 최대 세 번입니다. 도구가 실행 중이거나 긴 답변이 작성 중일 때는 세지 않지만, 모두 합쳐도 캐시를 한 번 잃는 비용을 넘지 않습니다. OpenGateway는 캐시 수명을 5분으로 문서화했지만 Eco와 UltraFast는 58분 뒤에도 조사한 모든 프롬프트를 보유하고 있어(2026-12-25 측정), 플러그인은 그 타이밍을 그대로 둡니다. 수명이 언젠가 떨어지면 Hermes는 반복된 미스 뒤 keep-alive를 중단합니다.

`hermes opengateway cache`(채팅에서는 `/opengateway cache`)는 모델별 캐시된 입력 비율과 절약액을 보여줍니다. 다른 기간은 `--days 7`을 추가하세요.

프롬프트 시작이 바뀌어 여전히 채팅 전체를 읽어야 하는 경우:

- 다른 **사고 수준**. 단, 둘 다 같은 그룹에 있으면 제외: `minimal`과 `low`; `medium`, `high`, `xhigh`와 기본값; `none`; `max` (2026-12-25 Eco와 UltraFast에서 측정).
- Eco와 UltraFast 사이를 포함해 다른 모델, 또는 다른 도구 집합.

튜닝에는 Hermes의 공개 진입점이 없어 플러그인이 내부 함수 네 개를 감쌉니다. Hermes 버전에 없는 함수는 제외합니다. keep-alive를 DeepSeek로 제한하는 함수가 없으면 다른 모델이 실수로 따뜻하게 유지되지 않도록 가격도 제외합니다. 재시작 없이 즉시 끄려면:

```bash
hermes config set plugins.entries.opengateway.settings.cache_tuning false
```

## 프로바이더 설정

기존 `tts.provider: opengateway`와 `tts.opengateway.*` 설정은 변경 없이 계속 동작합니다.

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

## 미디어 가격

Hermes는 `hermes tools`와 설정에서 이미지 및 동영상 모델 옆에 가격을 표시합니다. OpenGateway 카탈로그에는 토큰당 가격과 동영상 초당 가격만 있으며, 다른 단위로 청구되는 모델은 0이라고 표시합니다. 그런 모델은 무료가 아닙니다. 지금까지 알려진 모델에 대해 플러그인은 2026-12-26에 읽은 모델 자체 페이지의 가격을 표시합니다:

| 모델 | 가격 |
| --- | --- |
| `sionic-ai/flux-3-image-klein` (기본 이미지 모델) | $0.01 per image |
| `sionic-ai/sensenova-u1.6` | $0.03 per image |
| `sionic-ai/qwen3-tts-1.7b` | $10 per 1M characters |
| `sionic-ai/qwen3-asr-1.7b` | $0.002 per minute |

이런 종류의 새 모델은 여기에 추가될 때까지 가격이 표시되지 않습니다. 현재 가격은 [opengateway.ai/models](https://opengateway.ai/models)에 있습니다.

## 도구 (`toolset: opengateway`)

| 도구 | 엔드포인트 | 비고 |
| --- | --- | --- |
| `opengateway_decide` | `POST /v1/decisions` | `noul`, `choice`, `score`를 지원합니다(질문 1–64개). `images`나 `videos`가 제공되면 `sionic-ai/jev-omni`를 자동 선택합니다. 항목당 20 MiB / 합계 32 MiB를 적용합니다. |
| `opengateway_embed` | `POST /v1/embeddings` | 직접 모드(`input`) 또는 순위 모드(`query` + `documents` 코사인 유사도). `input_type`(`document`/`query`), 선택적 `dimensions`, 쓰기 가드가 적용된 `output_path`를 지원합니다. 입력이 128개를 넘으면 여러 요청으로 나눕니다. 원시 벡터는 `include_vectors: true`일 때만 반환됩니다. |
| `opengateway_credits` | `GET /v1/credits` | 무료 잔액, 모델 크레딧, 키 지출 한도 조회. |
| `opengateway_models` | `GET /v1/models` | 5분 캐시 카탈로그(기본값은 키 범위, 또는 `scope: "public"`), `endpoint`, 모달리티, `search`, `include_retired`로 필터링할 수 있습니다. 일치하는 모델이 최대 20개이거나 `details: true`일 때 컨텍스트 윈도우와 가격이 포함됩니다. 이미지, 문자 또는 분 단위로 청구되는 모델의 가격은 그 페이지에 있는 가격입니다([미디어 가격](#미디어-가격) 참조). |
| `opengateway_generation_cost` | `GET /v1/generation` | 무료 확정 USD 원장 조회; 새 청구가 아직 기록되지 않았으면 잠시 재시도합니다. |

## 라이선스

MIT
