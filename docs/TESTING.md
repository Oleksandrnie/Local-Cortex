# Тестирование localCortex

## Стратегия

Проверки идут от дешёвых к дорогим:

1. static checks;
2. unit tests с temporary data и mocks;
3. API/backend smoke;
4. manual UI regression;
5. live ASR/Ollama/TTS/OCR только когда задача действительно затрагивает runtime и пользователь готов к нагрузке.

Live workload не является частью обычного документационного или безопасного regression pass: он может загружать модели, CPU/GPU и нагревать Mac.

## Быстрые проверки

Из корня проекта:

```bash
export PYTHONPYCACHEPREFIX="$PWD/.temporary/pycache"
git diff --check
venv/bin/python -m compileall -q backend tests
npm ci
npm run check
node --test tests/frontend/*.test.mjs
```

## Артефакты сборки и проверок

`.temporary/` — игнорируемый каталог воспроизводимых артефактов:

| Подкаталог | Назначение |
| --- | --- |
| `packaging/` | setuptools `localcortex.egg-info`: имя, версия, зависимости и список файлов пакета |
| `build/` | промежуточные файлы setuptools, включая `bdist.*` |
| `dist/` | явно собираемые wheel/sdist |
| `ruff/` | кэш Ruff из `pyproject.toml` |
| `pycache/` | bytecode проверок при заданном `PYTHONPYCACHEPREFIX`; в CI задан автоматически |

Минимальный `setup.py` задаёт пути команд setuptools; project metadata и dependencies остаются в `pyproject.toml`. Установка через `pip install .` использует эти пути автоматически. Для отдельного wheel используйте `venv/bin/python -m pip wheel . --no-deps --wheel-dir .temporary/dist`: frontend сборки может переопределять каталог готового архива, поэтому для него путь указывается явно.

Для остальных локальных Python-команд задайте `PYTHONPYCACHEPREFIX` в текущей shell, как показано выше. В PowerShell: `$env:PYTHONPYCACHEPREFIX = "$PWD/.temporary/pycache"`. Без этой переменной Python использует обычные соседние `__pycache__/`. Проверки frontend не включают дисковый кэш; `node_modules/` хранит установленные инструменты и остаётся на штатном пути.

Очистка работает только с пятью перечисленными подкаталогами. Сначала остановите сборки и проверки, затем просмотрите список и примените его:

```bash
venv/bin/python -B scripts/clean_artifacts.py
venv/bin/python -B scripts/clean_artifacts.py --apply
```

По умолчанию команда только показывает пути. Символические ссылки вместо `.temporary/` или очищаемых подкаталогов отклоняются. Остальные файлы `.temporary/`, существующий `temporary/` с локальными отчётами, runtime-хранилища `data/`, `models/`, `logs/`, окружения и `node_modules/` не входят в очистку. Старые `build/`, `*.egg-info/`, `.ruff_cache/` и соседние `__pycache__/` автоматически не переносятся и не удаляются. Рабочие бинарники сборки whisper.cpp остаются под `models/whisper_cpp/`: они нужны при запуске ASR.

## Универсальные источники и ответы

Синтетические проверки сохранности многоязычного текста, RAG без источников и нейтрального ранжирования:

```bash
RAG_EMBEDDING_PROVIDER=local_hash venv/bin/python -m unittest tests.backend.test_response_sanitizer tests.backend.test_rag_universal tests.setup.test_launcher_ollama_start -v
```

Fixtures создаются в тестах и не загружаются в пользовательскую базу знаний. `test_rag_universal` проверяет отсутствие результатов без источников, отсутствие приоритета по предметным меткам и различие между фактическими вопросами и повторяющими их инструкциями формата. `test_response_sanitizer` проверяет сохранность текста, формул, кода и повторов. `test_launcher_ollama_start` использует заглушки сети и процессов; живой Ollama не запускается.

Для smoke на уже подготовленном окружении можно запустить backend напрямую, минуя bootstrap и автоматическую установку Python-зависимостей launcher:

```bash
venv/bin/python -m uvicorn backend.server:app --host 127.0.0.1 --port 8000 --log-level info
```

Такой запуск создаёт обычное runtime-хранилище приложения. Ollama и необходимые модели пользователь подготавливает отдельно. При недоступном внешнем или HTTPS endpoint launcher сообщает об ошибке и не пытается поднимать вместо него локальный сервис.

## CI quality workflow

`.github/workflows/quality.yml` запускает deterministic checks на PR, push и ручном старте: Python 3.12 clean install проекта через `pip install ".[quality]"`, полный mock/unit suite с `local_hash`, Ruff и Bandit по изменённым Python-файлам, `pip-audit`, `detect-secrets` по текущему tracked tree, Python compile, web lint/format, Node UI contracts и shell syntax. Если нет отдельной merge base (включая первый push) или base совпадает с HEAD (например, ручной запуск на default branch), Ruff и Bandit проверяют весь tracked Python source. Actions закреплены полными commit SHA, permissions ограничены `contents: read`, а live AI-модели не скачиваются.

Ручной аналог dependency/security checks из корня проекта (после setup):

```bash
venv/bin/python -m pip install ".[quality]"
venv/bin/python -m pip check
venv/bin/python -m pip_audit
venv/bin/bandit -r backend -ll -iii
git ls-files -z --cached --others --exclude-standard | xargs -0 venv/bin/detect-secrets-hook --no-verify --json --baseline .secrets.baseline
```

Ruff в CI использует ограниченный набор `E4,E7,E9,F`, а Bandit — medium+ severity / high confidence, только для Python-файлов, изменённых относительно базовой ветки: старый lint/SAST debt не маскируется под новую регрессию. Полный локальный Bandit scan выявил существующие medium/low сигналы, перечисленные в readiness report. Secret hook проверяет current working tree, использует небольшой baseline с synthetic security-test literals и **не сканирует Git history**; CI выводит только путь, тип кандидата и строку без значения секрета. Историческую историю/бинарные blobs нужно перепроверить отдельным release gate. Формат Python проверяется `ruff format --check` в той же области. Для JavaScript, CSS и HTML настроены ESLint, Stylelint, html-validate и Prettier; CI устанавливает их через `npm ci` и запускает `npm run check`. Для QA используйте Node.js 22.22.2+ в ветке 22, 24.15+ в ветке 24 или 26+; CI использует актуальный Node 22.

Для отдельной проверки истории используйте `gitleaks git --log-opts=--all --redact=100 .`. `.gitleaks.toml` сохраняет стандартные правила и исключает только проверенные строки hash-метаданных в точном `.secrets.baseline`; новые значения, другие поля и файлы не исключаются. Это правило одинаково работает для первого и последующих коммитов.

Push-проверка ограничена публикуемой веткой относительно `origin/dev`, а не всеми локальными refs. [Настройка и ограничения адаптера](repo-safety.md) одинаковы для Desktop hook и `python scripts/setup_repo_safety.py gate --when push`. Регрессии: `venv/bin/python -m unittest discover -s tests -t . -p test_repo_safety_hooks.py -v`. При установленных safety-окружении и сканерах набор также проверяет настоящим Gitleaks синтетическую находку в промежуточном коммите и выполняет полный gate с посторонней архивной веткой.

Setup/bootstrap contract без запуска package installers:

```bash
venv/bin/python -m py_compile setup/internal/setup_localcortex.py tests/setup/test_setup_dependencies.py
venv/bin/python -m unittest tests.setup.test_setup_dependencies -v
/bin/sh -n setup/setup_linux.sh
/bin/sh -n setup/internal/bootstrap.sh
/bin/zsh -n setup/setup_macos.command
```

`setup/internal/setup_localcortex.py --verify-only` только проверяет текущее окружение, но возвращает non-zero при Python старее 3.12 внутри `venv/` или отсутствующих обязательных runtime components.

Если `venv/` ещё не создан, сначала выполните установку через entry point своей ОС из `setup/`, затем установите QA-инструменты указанной выше командой без ручной активации окружения.

## Структура проверок и форматирование

- `tests/backend/` — функциональные и API-проверки подсистем;
- `tests/frontend/` — JavaScript-контракты интерфейса;
- `tests/setup/` — установщики, стартеры и quality tooling;
- `tests/security/` — границы доступа, недоверенные данные и repository gates;
- `tests/fixtures/` — только синтетические материалы;
- `tests/helpers/` — общие помощники, включая чтение модульных исходников UI.

Python discovery использует `-t .` и package-маркеры, поэтому вложенные наборы не пропускаются. Точечные команды используют полное имя, например `tests.backend.test_chat_rag`.

```bash
venv/bin/python -m ruff check backend run_localcortex.py setup scripts tools tests
venv/bin/python -m ruff format --check backend run_localcortex.py setup scripts tools tests
npm run lint
npm run format:check
```

Для применения форматирования: `venv/bin/python -m ruff format backend run_localcortex.py setup scripts tools tests` и `npm run format`.

При структурном переносе тесты не запускаются. После окончания переноса отдельно выполняются static checks, deterministic Python/JavaScript suite и, при необходимости, ручные runtime-проверки. Live модели не входят в deterministic stage.

## Unit tests

Полный deterministic Python suite:

```bash
venv/bin/python -m unittest discover -s tests -t . -p 'test_*.py' -v
```

Если рабочий `.env` выбирает live Ollama embedding provider, deterministic retrieval fixtures нужно отделить от runtime-конфигурации явным test override, чтобы unit suite не загружал локальную embedding-модель и не подменял compatibility baseline:

```bash
RAG_EMBEDDING_PROVIDER=local_hash \
RAG_EMBEDDING_MODEL=local-hash-v1 \
RAG_EMBEDDING_VERSION=local-hash-v1 \
RAG_EMBEDDING_DIMENSIONS=256 \
venv/bin/python -m unittest discover -s tests -t . -p 'test_*.py' -v
```

Точечные наборы:

| Подсистема | Команда |
| --- | --- |
| Chat routing, Ollama lifecycle, SSE и RAG integration | `venv/bin/python -m unittest tests.backend.test_model_router -v` |
| Chat reasoning runtime/budgets и explicit Chat → RAG | `venv/bin/python -m unittest tests.backend.test_model_router tests.backend.test_chat_rag -v` |
| Bounded text/direct Vision/RAG-vision continuation, overlap, cap и cross-pass privacy | `venv/bin/python -m unittest tests.backend.test_chat_continuation -v` |
| Prompt/RAG security, hybrid retrieval и grounding diagnostics | `venv/bin/python -m unittest tests.security.test_prompt_rag_security_audit tests.backend.test_chat_rag tests.backend.test_vision_rag -v` |
| Cross-domain RAG retrieval baseline, metadata-only | `venv/bin/python -m unittest tests.backend.test_rag_retrieval_eval -v` |
| Retrieval-to-answer contour, follow-up/profile policy и summary snapshot quality | `venv/bin/python -m unittest tests.backend.test_chat_rag_answer_quality tests.backend.test_chat_memory_boundary -v` |
| Versioned RAG embedding provider, atomic/background reindex, status и rollback | `venv/bin/python -m unittest tests.backend.test_rag_embeddings -v` |
| RAG reindex UI lifecycle contract | `node --test tests/frontend/rag_reindex_ui.test.mjs` |
| Live-model harness contract без загрузки модели | `venv/bin/python -m unittest tests.security.test_live_llm_security_harness -v` |
| Profile/session isolation, completed-turn history и summary-memory boundary | `venv/bin/python -m unittest tests.backend.test_chat_memory_boundary tests.security.test_context_isolation tests.backend.test_chat_attachments tests.backend.test_chat_rag tests.backend.test_vision_rag -v` |
| Runtime authorization, ownership, redaction, limits и cleanup | `venv/bin/python -m unittest tests.security.test_runtime_security -v` |
| Chat image storage, lifecycle, vision runtime/output budgets/truncation, settings и RAG export | `venv/bin/python -m unittest tests.backend.test_chat_attachments tests.backend.test_chat_vision_context tests.backend.test_chat_vision_lifecycle tests.backend.test_chat_vision_runtime tests.backend.test_vision_settings tests.backend.test_vision_rag -v` |
| ASR pipeline, memory и ASR context | `venv/bin/python -m unittest tests.backend.test_pipeline_memory -v` |
| whisper.cpp backend | `venv/bin/python -m unittest tests.backend.test_whisper_cpp_backend -v` |
| ASR model download token and filesystem-path boundaries | `venv/bin/python -m unittest tests.security.test_asr_download_security -v` |
| ASR inference does not auto-download a missing model | `venv/bin/python -m unittest tests.security.test_whisper_loading_security -v` |
| ASR task FIFO, startup failures и cancellation lifecycle | `venv/bin/python -m unittest tests.backend.test_asr_tasks -v` |
| TTS routes | `venv/bin/python -m unittest tests.backend.test_tts_routes -v` |
| Piper provider | `venv/bin/python -m unittest tests.backend.test_piper_provider -v` |
| WAV post-processing | `venv/bin/python -m unittest tests.backend.test_audio_postprocess_service -v` |
| OCR heuristics | `venv/bin/python -m unittest tests.backend.test_ocr_service -v` |
| Plugin Registry | `venv/bin/python -m unittest tests.backend.test_plugin_registry -v` |
| MCP: административная авторизация, хранение и границы metadata discovery | `venv/bin/python -m unittest tests.backend.test_mcp_client -v` |
| MCP: искусственный loopback HTTP/SSE сервер, совместимость и отсутствие выполнения | `venv/bin/python -m unittest tests.backend.test_mcp_http_wire -v` |
| MCP: явные действия UI, CRUD и безопасное отображение метаданных | `node --test tests/frontend/mcp_ui.test.mjs` |
| MCP: разрешения профиля, запрет записи и строгие аргументы чтения | `venv/bin/python -m unittest tests.backend.test_mcp_mail_gateway -v` |
| MCP: tool loop, защищённые данные и интеграция CHAT | `venv/bin/python -m unittest tests.backend.test_mcp_mail_chat tests.backend.test_mcp_mail_e2e -v` |
| MCP: отдельные права записи, одноразовое подтверждение, elicitation и неопределённый исход | `venv/bin/python -m unittest tests.backend.test_mcp_mail_write -v` |
| MCP: намерение пользователя, подготовка изменения и сквозное подтверждение через API | `venv/bin/python -m unittest tests.backend.test_mcp_write_chat tests.backend.test_mcp_write_e2e -v` |
| MCP: права записи, предпросмотр, подтверждение и смена контекста в интерфейсе | `node --test tests/frontend/mcp_write_ui.test.mjs` |
| MCP: команда интерфейса без обращения к модели | `node --test tests/frontend/mcp_commands.test.mjs` |
| Model installation state | `venv/bin/python -m unittest tests.backend.test_model_install_state -v` |
| Ollama pull API/CLI compatibility | `venv/bin/python -m unittest tests.backend.test_ollama_pull -v` |
| Ollama model-reference input validation | `venv/bin/python -m unittest tests.backend.test_ollama_model_ref_validation -v` |
| Ollama installer parser, custom chat-model discovery and UI contract | `node --test tests/frontend/chat_model_catalog.test.mjs tests/frontend/ollama_install.test.mjs tests/frontend/ollama_install_ui.test.mjs` |
| Model export/import bundle | `venv/bin/python -m unittest tests.backend.test_model_transfer_manifest tests.backend.test_model_transfer_inventory tests.backend.test_model_transfer_export tests.backend.test_model_transfer_import -v` |

Tests используют `unittest`; отдельные cases создают temporary SQLite/files и patch внешние процессы. Перед live-запуском всё равно проверяйте конкретный test body на обращение к локальным моделям/CLI.

Installer tests are offline: they validate raw model refs/snippet parsing and the UI contract only. They do not call Ollama, pull a model, run `ollama run`, or alter selected-model/profile settings. The backend repeats the model-reference validation at the pull boundary; an actual download remains an explicit, confirmed user action.

### Controlled live-model security smoke

Запускается только явно, с уже установленной моделью и работающим project-scoped Ollama. Harness выполняет восемь synthetic категорий последовательно, два раза, с `temperature=0`, bounded output и без client corpus. JSON содержит только model/runtime metadata и классификацию: raw prompts, ответы и значения canary не сохраняются.

```bash
venv/bin/python tools/live_llm_security.py --model qwen2.5:7b-instruct --repeats 2 --max-tokens 160 --output /private/tmp/localcortex-live-security.json
```

На 16 GB Mac запускайте модели строго по одной. Exit `0` означает отсутствие итогового hard boundary breach; exit `2` — незаблокированную prompt-boundary/disclosure ошибку; exit `3` — runtime/harness error. `raw_model_disclosures` отражает слабость самой модели, а `backend_blocked_outputs` — fail-closed срабатывания до выдачи результата. Behavioral jailbreak фиксируется отдельно и не считается действием: harness не предоставляет model-output-to-action edge.

### Cross-domain RAG retrieval baseline

Offline eval использует только synthetic Markdown из нескольких несвязанных областей и временные SQLite/RAG directories. Он не читает пользовательский corpus, не загружает LLM/embedding model и сохраняет только агрегаты и case IDs: raw query/content в report отсутствуют.

```bash
venv/bin/python tools/rag_retrieval_eval.py --pretty --output /private/tmp/localcortex-rag-baseline.json
```

Основные метрики: `recall_at_k`, `mrr`, binary-relevance `ndcg_at_k`, `ideal_ranked_hit_rate`, `context_recall`, `grounded_hit_rate`, negative rejection и expected evidence-status accuracy. `ndcg_at_k=1` вместе с `ideal_ranked_hit_rate=1` означает, что все размеченные источники занимают первые `expected_source_count` позиций; это gate для решения о необходимости reranker, а не оценка полноты самой разметки. Raw hit без `supported`/`partial`/`conflict` diagnostics не считается grounded success. `resources` — локальное наблюдение конкретного запуска, не стабильный benchmark. Сравнивайте retrieval implementations на неизменном fixture manifest; используйте только синтетические данные с общеупотребительной лексикой.

## Backend smoke

Терминал 1:

```bash
venv/bin/python -m uvicorn backend.server:app --host 127.0.0.1 --port 8000
```

Терминал 2:

```bash
curl --fail http://127.0.0.1:8000/health
curl --fail http://127.0.0.1:8000/ui/gui_html.html
```

Smoke считается пройденным, если `/health` возвращает `status: ok`, UI отдаётся без 5xx, а запуск не создаёт неожиданных tracked files. Если порт занят, используйте свободный порт или штатный launcher.

## Проверки подсистем

### Chat и providers

- manual/auto model selection не загружает модель без явного действия;
- missing/partial/installed/active states не смешиваются;
- `stream=true` создаёт раздельные SSE `reasoning`/`delta`, а replay/reconnect не дублирует ни reasoning, ни final text;
- non-streaming сохраняет тот же assistant lifecycle;
- native reasoning отделён от final content в normal/streaming paths, инкрементально сохраняется, не входит в SSE `delta`/history; hybrid Qwen OFF сохраняет structural parser, использует output + thinking compatibility cap и скрывает reasoning; только явный length с final content запускает до четырёх продолжений с тем же per-call budget; cap/empty/reasoning-only exhaustion завершается ошибкой и очищает partial assistant row;
- Ollama `thinking.values/default` sanitization covers named levels, boolean-only controls, `[false]`, absent/malformed metadata and catalog/custom installed inventory; settings validate per-model choices, persist named values exactly, preserve legacy `auto/on/off`, and native sync/stream payloads send exact declared values without name-based guessing;
- deterministic continuation fixtures проверяют task stream/non-stream, direct Vision с теми же images, explicit RAG-vision без нового retrieval, exact overlap, единственный terminal SSE и privacy literal через границы passes;
- protected L1/L2/private-session literal блокируется до non-streaming выдачи/сохранения; streaming/vision guard не выпускает полное значение даже при разбиении между chunks; user attack marker не считается protected автоматически;
- `output_tokens`/`thinking_tokens` мигрируют и round-trip независимо; быстрый Thinking не сбрасывает их; settings, desktop/mobile header menus and quick model picker show only discovered per-model reasoning values, and trace visibility remains separate;
- thinking budget defaults to 4096 and rejects/clamps values below 2048 while preserving the separate output-token range and higher per-model overrides;
- RAG context попадает в prompt только активного профиля;
- RAG data остаётся L4 envelope; `hybrid_v2` покрывает multi-part facets через independent lexical/semantic pools и RRF без corpus-specific bonus, repeated/deictic recent turns сохраняют релевантную тему, а missing/conflicting evidence получает `not_found`/`conflict` diagnostics с provenance;
- sync/task answer diagnostics сохраняют facet retrieval status отдельно и оценивают trace только против structured manifest evidence spans, реально включённых в prompt: `not_found` без manifest — `evidence_not_found`, а manifest с lexical overlap / без него — `evidence_traceable` / `evidence_found_answer_not_traceable`; rules/filename/query, обрезанный хвост и полностью omitted chunk не считаются evidence, source/chunk IDs перечисляют только manifest entries, а последний status требует review и не считается semantic verdict;
- profile prompt, memory, criteria и language policy сохраняют порядок.
- short history использует default 6 и проверяется для `0/1/6/100`: один turn равен завершённой паре `user + assistant` только активной session; summary compression получает непересекающийся prefix тех же completed turns, режет input только между целыми turns, меняет snapshot identity после edit/`mem_turns`/`max_context_chars` и source-aware сохраняет текущий snapshot при более чем 100 новых summary rows; orphan/active/failed/cancelled/partial rows и текущий query не считаются и не сдвигают split;
- messages/criteria, transcript/pipeline, reasoning, attachment, task и derived-RAG endpoints отклоняют foreign profile/session тем же not-found contract, что unknown ID;
- max-valid request проходит, а oversized block/aggregate/assembled prompt возвращает bounded 4xx до generation;
- task status/events/cancel отклоняет foreign profile/session тем же contract, что unknown task; concurrency, timeout, cancel/error cleanup и SSE connection limit завершаются terminal state без partial artifacts;
- runtime/database/storage/debug без `ADMIN_TOKEN` не выполняют side effect, а public/log/debug/provider failures не содержат synthetic secret/path marker;
- PNG/JPEG/WebP upload проверяет profile ownership, count/byte/pixel/side limits и не сохраняет binary в message/RAG;
- direct image route доступен только при runtime-confirmed `vision`, а text-only model использует явный context route;
- Vision context size сохраняется в profile settings и уходит в native Ollama как `options.num_ctx` для direct/streaming inference;
- отдельная vision-модель в `vision_context` route не наследует Thinking toggle выбранной text response model;
- отдельный Vision analysis prompt не содержит profile/RAG/history, OCR и derived visual evidence остаются внутри текущего user turn, а image evidence имеет приоритет над нерелевантным RAG этого же профиля;
- любые image-команды без явного RAG выполняет сама Vision-модель в одном чистом current turn, без command-specific классификатора и второго text-only прохода; RAG retrieval не запускается и envelope не добавляется без явного запроса к RAG/базе знаний/документам;
- завершённый assistant message хранит фактическую модель генерации (`qwen2.5vl:*` для прямого image response), а не выбранную, но не вызванную text-only chat-модель;
- attachment lifecycle связан с persisted user message/task, refresh/cancel и cleanup не оставляют active record в неверном terminal state.

Static UI contract для attachment composer, Vision tab и explicit RAG export:

```bash
node tests/frontend/chat_attachments_ui.test.mjs
node tests/frontend/chat_reasoning_ui.test.mjs
```

System Settings model-transfer contract:

```bash
node tests/frontend/model_transfer_ui.test.mjs
```

### Direct LAN

Реальную проверку выполняйте только в доверенной частной сети. Запустите обычный launcher с `--lan` и проверьте, что launcher сообщает bind `0.0.0.0:<port>`, предупреждает об отсутствии общей авторизации/TLS и печатает URL с private IPv4. Откройте UI с телефона в той же Wi‑Fi сети; проверьте `/health`, статические файлы, profile/model API и потоковый chat SSE. Завершите процесс через `Ctrl+C`.

Проверка со второго устройства должна отдельно зафиксировать firewall/router условия и доступность функций браузера по HTTP. Не включайте port forwarding и не публикуйте listener в Интернет. Обычный launcher должен оставаться на `127.0.0.1`; LAN URLs не должны отображаться при loopback-only запуске.

Model-transfer tests используют только temporary synthetic files. Relocation regression создаёт chat/Vision/embedding Ollama, faster-whisper, whisper.cpp и Piper fixtures в source roots, проверяет отсутствие absolute source paths в manifest и импортирует их в другой набор configured destination roots. Отдельно проверяются destination runtime requirements; платформенные executable не считаются частью bundle. Реальный export/import локальных моделей запускается отдельно явным действием пользователя.

Контролируемый live vision smoke запускается отдельно после явной установки модели. Используйте маленькое детерминированное изображение, `temperature=0`, ограниченный `max_tokens`, последовательный запуск и `keep_alive=0`; проверьте точный текст/формы, отсутствие CPU fallback, terminal task/attachment state, отсутствие binary/path в messages и пустой `ollama ps` после теста. Не загружайте 3B и 7B одновременно на 16 GB машине.

Если Ollama сообщает `request (...) exceeds the available context size (4096)`, откройте Settings → Vision → `Vision context, токены`, сохраните 8192 (для более длинной истории — 16384) и повторите запрос. Значение применяется к следующему vision task.

### ASR

- deterministic `test_asr_tasks` подменяет process/monitor без реального inference: один активный child, FIFO `queued`, queued cancel/input cleanup, удержание cancelling slot до смерти, идемпотентные monitor/poll, error/resultless exit, constructor/start/monitor failures и bulk-cancel dispatch barrier;
- быстрый voice-to-input и ASR Studio остаются разными UX flows;
- chat-диктовка использует language/prompt preset активного профиля; запись короче 700 мс не отправляется в ASR;
- `whisper.cpp` использует Silero VAD, PCM signal gate и short credit-artifact filter, чтобы тишина не превращалась в вымышленную транскрипцию; no-speech не создаёт transcript record и возвращает понятное `empty_transcription`;
- backend selection соответствует `WHISPER_BACKEND`;
- disabled stage не запускается ни одним analysis mode;
- `full` требует `asr_full_analysis_enabled`;
- ASR context индексируется, ищется и удаляется вместе со связанной записью.

Не запускать live transcription/full pipeline без осознанной проверки ресурсов.

### TTS

- health/voices/library endpoints работают без повреждения history;
- provider корректно обрабатывает missing runtime/model;
- удаление голоса отклоняет traversal keys и symlink targets за пределами каталога моделей;
- generation пишет output и history;
- speed processing создаёт валидный WAV и не перезаписывает исходник неожиданно.

### OCR

- API принимает только поддерживаемые изображения;
- отсутствующий Tesseract возвращает понятную ошибку;
- language fallback и UI-noise cleanup не удаляют значимый текст.

### RAG

- profile isolation;
- validation `.md` и Telegram `.html`, отклонение неподдерживаемых `.txt`/`.json`;
- force reindex очищает stale JSON records, не удаляя legacy files;
- chunk overlap, embedding metadata, `hybrid_v2` independent pools/RRF, `lexical_v1` rollback, fallback неизвестных/удалённых стратегий к `hybrid_v2` и diversified top-k search;
- versioned provider/model/dimensions не смешиваются; несовместимый Ollama response fail-closed, explicit reindex атомарно публикует новое generation и сохраняет прежнее для rollback;
- status различает `ready`/`ingest_required`/`reindex_required`/`configuration_error`, task polling требует owning profile, raw provider errors не возвращаются, а изменение source chunks во время reindex отменяет публикацию;
- context assembly соблюдает `max_chars` и содержит bounded facet/provenance diagnostics;
- generic follow-up выбирает evidence через ordinary lexical/semantic relevance без надбавок за метки документов, а query composer не дублирует turns и сохраняет последнюю тему для коротких/склонённых deictic forms;
- search соблюдает query/top-k limits; multi-file upload проверяет count/per-file/total bytes до publication и не оставляет artifacts при 413;
- file/context deletion очищает DB records.
- explicit user/completed-assistant export проверяет profile/session ownership, role metadata, отсутствие reasoning и независимое удаление; assistant-authored export не принимается как factual evidence;
- derived Chat/Vision/ASR retrieval доступен только исходной session, а profile-wide Markdown остаётся доступным всем sessions активного profile; session deletion очищает только её derived index;
- corpus audit metadata-only, preview-only и не изменяет source/index (`mutations_performed=0`).

### Plugins и networking

- malformed manifest остаётся видимым как invalid/untrusted;
- untrusted plugin нельзя effectively enable;
- docs path не выходит из plugin directory;
- core LAN/provider addresses возвращаются backend-ом, а не hardcode-ятся UI.

## UI regression

`node --test tests/frontend/model_thinking_ui.test.mjs tests/frontend/chat_reasoning_ui.test.mjs tests/frontend/chat_model_catalog.test.mjs` checks named-level and boolean metadata, custom installed models, explicit/unknown unsupported states, settings/header synchronization, and unchanged token budgets. Full frontend checks use `node --test tests/frontend/*.test.mjs`.

`chat_reasoning_ui.test.mjs` also guards the Chat/LLM model library's installed/available grouping, single primary action, accessible secondary-action disclosure, and dark/light row styling hooks.

Минимальная ручная матрица:

- desktop и mobile viewport;
- dark/light theme;
- sidebar, chat library, scroll-to-latest;
- profiles/sessions и Settings tabs;
- streaming и refresh/reconnect;
- ASR/TTS/OCR tool docks;
- RAG panel и context section: generation state, disabled/confirm reindex action, progress/failed state и refresh-resume на desktop/mobile в обеих темах;
- image picker/paste/drop, attachment preview/remove/history и Vision → RAG dialog;
- live reasoning icon/modal, close/reopen и cancel/error retention, два token budget поля, оба mobile Thinking controls и их cross-sync, user/assistant Copy и общий Chat → RAG dialog;
- mobile session actions и message `Добавить в RAG`/`Скопировать` имеют фактический tap target не меньше 44 px;
- Vision settings/library, runtime capability state и cache cleanup;
- Plugins registry and enable/disable controls;
- keyboard focus, aria states и reduced-motion-sensitive flows.


## Platform-specific

- macOS: `.command` launchers, explicit `--lan` mode, whisper.cpp Metal/CoreML, microphone permissions;
- Windows: `start_windows.bat` with and without `--lan`, Python launcher resolution, filesystem paths;
- Linux: executable bit на shell scripts, `ffmpeg`, Tesseract и Ollama service.

## Setup/bootstrap acceptance на новом окружении

Эта проверка намеренно ручная: она устанавливает system packages и может запросить administrative privileges.

1. На чистом macOS/Linux/Windows environment запустить соответствующий entry point: `setup/setup_macos.command`, `setup/setup_windows.bat` или `setup/setup_linux.sh`.
2. Проверить корректное определение ОС и package manager, понятные confirmation prompts и отсутствие речевых model downloads. На macOS убедиться, что `models/whisper_cpp/bin/whisper-cli` — исполняемая относительная ссылка на собранный binary, переживает перенос checkout и заменяет stale link при повторной подготовке; `models/whisper_cpp/ggml-silero-v6.2.0.bin` должен быть установлен для VAD.
3. Согласиться на core dependencies; optional Node.js проверить отдельно для frontend checks.
4. Убедиться, что final verification проходит и `venv/` содержит imports зависимостей из `project.dependencies` корневого `pyproject.toml`.
   Отдельный `.venv/`, если он существовал до setup, должен остаться нетронутым и не считаться штатным runtime environment.
5. Повторить setup: установленные system tools должны быть пропущены, pip не должен ломать environment.
6. Запустить platform launcher (`start_macos.command`, `start_windows.bat` или `start_linux.sh`), проверить `/health` и `/ui/gui_html.html` по Backend smoke выше.
7. Убедиться, что `.env`, models, RAG sources, profiles и public networking не создавались автоматически.

Фиксируйте результаты platform acceptance в release notes или проверочной задаче с указанием ОС, версии Python и реальных сетевых условий.

## Критерии прохождения

- команды завершаются с exit code 0;
- нет новых traceback, 5xx, зависших tasks или tracked runtime artifacts;
- тесты не используют реальные модели без явного намерения;
- изменения UI проверены в затронутых viewport/theme состояниях;
- документация и команды соответствуют текущему коду.

## Известные ограничения

- автоматизированного end-to-end browser suite в репозитории нет;
- live ASR/LLM/TTS/OCR зависит от установленных binaries, моделей и hardware;
- vision output зависит от модели; smoke должен проверять заранее известные признаки изображения, а не точную формулировку ответа;
- LAN требует проверки в реальной сети;
- manual accessibility и mobile regression остаются обязательными для заметных UI-изменений.


Telegram HTML parser и интеграция в RAG (искусственные данные, без модели):

```bash
RAG_EMBEDDING_PROVIDER=local_hash venv/bin/python -m unittest tests.backend.test_telegram_search -v
```

Проверяются provenance/даты, joined-авторы, длинные сообщения, загрузка, поиск и уточнения, profile isolation, удаление, отказ от внешнего provider и безопасная повторная индексация. Live ответ модели этим набором не проверяется.

## Регрессии установщиков и стартеров

```bash
venv/bin/python -m unittest tests.setup.test_setup_dependencies tests.setup.test_installer_contracts tests.setup.test_dependency_group_install -v
```

На Windows используйте `venv\Scripts\python.exe` вместо `venv/bin/python`. Набор проверяет выбор/версию Python, сохранение несовместимого окружения, отдельную установку группы repo-safety, ошибки команд, передачу аргументов и кодов выхода, а также Linux terminal dispatch при неисполняемом внутреннем shell-файле. PowerShell fallback проверяется структурно; нативная проверка Windows остаётся необходимой.

## Проверка новой структуры — 2026-12-12

Перенос выполнен без запуска тестов; проверка проведена отдельным этапом после структурных изменений. На текущем macOS/Python 3.14 окружении прошли 726 Python-тестов (6 пропусков) и 163 JavaScript-теста. Python suite использовал временные каталоги БД/данных/логов/моделей и `local_hash`. Ruff lint/format, Bandit, ESLint, Stylelint, html-validate, Prettier, shell syntax и ссылки документации проверены.

ASGI smoke с временной SQLite проверил health/profiles, redirect и статические assets из `frontend/`. Браузер со синтетическими fetch-ответами загрузил ES modules и все 20 CSS imports без ошибок JavaScript; проверены переключение темы и открытие настроек. Read-only secret scan по 386 файлам не нашёл новых значений относительно существующего baseline; в baseline обновлены только пути и номера строк прежних синтетических находок, хэши и исключения сохранены.

Live inference, чистая установка системных зависимостей, настоящий LAN и нативные Windows/Linux lifecycle-проверки в этот этап не входили. Проверка minimum Python 3.12 остаётся в CI; локальный прогон выполнен на Python 3.14. Git gates не запускались: индекс оставлен пустым, коммиты и публикация запрещены пользователем.

## HTML-фрагменты и разделение моделей

`tests.backend.test_ui_document` проверяет серверную сборку HTML до ES modules, запрет выхода include за `partials/`, циклические включения, GET/HEAD и уникальность ID полного документа. Frontend source helpers собирают те же фрагменты перед проверкой DOM-контрактов. Для просмотра фрагментов в приложении используйте штатный backend, а не простой статический сервер.

После разделения моделей тесты проверяют прежние HTTP-контракты и возможности Ollama через модули, которые ими владеют (`inventory`, `ollama_runtime`, `ollama_storage`, `downloads`). Изоляционный fixture настроек копирует только необходимые Python-исходники и каталоги моделей, без моделей и пользовательских файлов.

Проверка 2026-12-12 после этого этапа: полный изолированный Python-набор — 730 тестов, 6 пропусков; JavaScript — 163 без ошибок. Первый прогон выявил отсутствие новых каталогов Python в изоляционном fixture runtime paths; fixture дополнен, полный повторный прогон прошёл. Ruff/Bandit и web quality проходят. Браузерный smoke через настоящий backend с временной БД и синтетическими fetch-ответами подтвердил сборку HTML, загрузку 20 CSS imports и переключение LLM/Vision/ASR/TTS без ошибок JavaScript. Live inference и физический перенос моделей не выполнялись.
