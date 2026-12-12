# Зависимости localCortex

Этот документ фиксирует результат аудита runtime-зависимостей. Источники проверки: Python imports и subprocess-вызовы в `backend/`, активный launcher `run_localcortex.py`, статический frontend, plugin manifests, `.env.example`, networking/build scripts и test commands.

## Уровни зависимостей

| Уровень | Компонент | Версия / контракт | Для чего нужен | До setup |
| --- | --- | --- | --- | --- |
| Setup / bootstrap | macOS, Linux или Windows | native Terminal/PowerShell и Python 3.12+ для общего core | запуск platform entry point и `setup/internal/setup_localcortex.py` | entry point предлагает установить Python при отсутствии; на Linux может потребоваться отдельная установка Python 3.12+ если версия дистрибутива старее |
| Core | Homebrew, apt, dnf, pacman, zypper или winget | актуальная поддерживаемая версия | установка отсутствующих системных пакетов | определяется автоматически; Homebrew может быть установлен интерактивно |
| Core | Python | 3.12+ | launcher, FastAPI backend, providers, RAG и plugins | устанавливается через пакетный менеджер ОС |
| Core | `venv`, `pip` | из выбранного Python | изолированное Python-окружение | создаётся/обновляется setup |
| Core LLM runtime | Ollama CLI/service | актуальная поддерживаемая версия с `/api/chat`, `/api/pull`, `/api/ps` | chat, model discovery/download и vision | устанавливается интерактивно; модели не загружаются |
| Media | FFmpeg | 6+; проверен проектный host 8.1.1 | ASR audio conversion, OCR video-frame extraction, TTS speed processing | устанавливается интерактивно |
| OCR | Tesseract | 5+; проверен project host 5.5.2 | image OCR; недоступные language packs отбрасываются runtime-ом | устанавливается интерактивно |
| ASR build | Git, CMake, Apple Command Line Tools, curl, unzip | Git 2+, CMake 3.20+ | macOS-сборка `whisper-cli` и Silero VAD; получение ASR artifacts по явному действию пользователя | на macOS setup собирает CLI и загружает VAD без речевой модели; Homebrew packages ставятся интерактивно, CLT запрашиваются macOS |
| QA only | Node.js | 22.22.2+ / 24.15+ / 26+ | линтеры, форматтер, `node --check` и `.mjs` tests | отдельное интерактивное согласие; frontend runtime Node не использует |

Жёсткий minimum для Ollama и Homebrew не зафиксирован кодом или manifest-ом проекта. Setup (bootstrap) поэтому проверяет работоспособный CLI и устанавливает текущую stable-версию package manager-а, не имитируя неподтверждённую совместимость со старыми версиями.

## Поддержка платформ: заявлено vs проверено

Наличие launcher/setup entry point не является подтверждением поддержки платформы. На дату этого аудита нет записи о clean end-to-end install → model setup → run → restart → shutdown для всех систем.

| Платформа | Entry point в репозитории | Проверка в этой задаче | Статус для публичного release |
| --- | --- | --- | --- |
| macOS | `setup/setup_macos.command`, `start_macos.command`; отдельная сборка whisper.cpp на macOS | Статические/контрактные и unit проверки на текущем Darwin 27.0.0 arm64 host; чистый bootstrap и live model smoke не выполнялись | Требует clean install и lifecycle validation на чистой машине |
| Linux | `setup/setup_linux.sh`, `start_linux.sh` и общий Python setup | Только source/contract tests и CI-контракты; полноценная установка системных пакетов не запускалась | Не объявлять поддерживаемой до clean install и lifecycle проверки |
| Windows | `setup/setup_windows.bat`, `start_windows.bat`, внутренний PowerShell adapter и общий Python setup | Только source/contract tests; Windows install, API run и restart не выполнялись | Не объявлять поддерживаемой до clean install и lifecycle проверки |

Project Python minimum — 3.12+. Текущий host для аудита имел Python 3.14.6 и Node 26.11.1; это не заменяет проверку минимальной версии Python. RAM, VRAM и минимальный объём диска не определены: они зависят от выбранных моделей, количества параллельных задач и локального кэша. Не утверждаются универсальная GPU-необходимость или фиксированная производительность.

## Python packages

Канонический список прямых runtime Python-зависимостей — `project.dependencies` в корневом [`pyproject.toml`](../pyproject.toml). Setup и launcher устанавливают проект командой `pip install .`. Версии закреплены по проверенному окружению проекта, чтобы новый computer не собирал произвольную комбинацию несовместимых latest-релизов.

| Пакет | Использование |
| --- | --- |
| FastAPI, Uvicorn, python-multipart | HTTP API, static UI, uploads/forms |
| python-dotenv | `.env` parsing |
| HTTPX | ASR model metadata и downloads |
| faster-whisper, huggingface-hub | ASR fallback и model artifact downloads |
| piper-tts, pydub | TTS runtime и audio handling |
| Pillow | image validation, normalization, thumbnails и OCR preprocessing |
| openpyxl | criteria import from `.xlsx` |

Transitive packages (`pydantic`, `starlette`, `ctranslate2`, `onnxruntime`, `numpy`, `av` и другие) устанавливаются resolver-ом из закреплённых direct requirements. Frontend использует browser-native HTML/CSS/ES modules без сборки. Корневой `package.json` содержит только инструменты разработки: `npm ci` устанавливает линтеры и форматтер; для обычного запуска приложения Node.js не нужен.

## Модели и данные не являются setup-зависимостями

Setup не устанавливает:

- Ollama text/vision models;
- GGML или faster-whisper models и CoreML encoder;
- Piper voices;
- RAG sources, profile/user configuration или databases.

Речевые model artifacts загружаются только после явного действия в UI или отдельной model-specific команде. На macOS setup отдельно собирает native `whisper-cli` и устанавливает маленький Silero VAD-фильтр для тишины, но не загружает GGML-модель и CoreML encoder; для Linux и Windows он пока не запускает непроверенную native-сборку.

## Переменные окружения

Обязательных пользовательских переменных для первого локального запуска нет: defaults позволяют создать storage и поднять backend. `.env` опционален и setup его не создаёт и не меняет.

Основные группы overrides полностью перечислены в [`.env.example`](../.env.example):

- model/storage paths: `MODELS_DIR`, `OLLAMA_MODELS_DIR`, `WHISPER_MODELS_DIR`, `WHISPER_CPP_MODELS_DIR`, `TTS_MODELS_DIR`, `PIPER_MODELS_DIR`, cache/data paths;
- providers: `LOCAL_BASE_URL`, `LOCAL_MODEL`, `OLLAMA_HOST`, ASR/TTS/OCR settings;
- runtime/networking: `LOCALCORTEX_HOST`, `LOCALCORTEX_PORT` и CORS overrides;
- optional download/auth overrides: Hugging Face tokens/endpoints and whisper.cpp repository/path settings.

Secrets и machine-specific paths не должны попадать в Git.

## Что уже автоматизировано

- `run_localcortex.py` создаёт `venv/`, устанавливает проект через `pip install .` при изменении hash `pyproject.toml`, создаёт runtime directories, запускает Ollama service и backend.
- UI/provider flows по явному действию скачивают выбранные Ollama, ASR и Piper models.
- `setup/internal/setup_localcortex.py` отвечает за OS/package-manager detection, интерактивную установку системных компонентов, project dependencies и итоговую проверку; на macOS он также строит и проверяет `models/whisper_cpp/bin/whisper-cli` и `models/whisper_cpp/ggml-silero-v6.2.0.bin` для VAD, без загрузки речевой GGML-модели или CoreML encoder. Публичные entry points — `setup/setup_macos.command`, `setup/setup_windows.bat`, `setup/setup_linux.sh`; внутренние adapters находятся в `setup/internal/`; они вычисляют корень проекта от собственного пути, поэтому не зависят от текущего рабочего каталога.

Launcher запуска приложения не должен подменять setup системных пакетов: после первого setup обычный старт остаётся быстрым и идемпотентным.

## Публичная поставка и provenance

- Direct Python requirements имеют версии, но transitive dependency lock/constraints file не создан. `pip-audit` проверяет известные advisory для заявленных requirements на момент запуска, но не обеспечивает воспроизводимую сборку.
- `setup/internal/setup_localcortex.py` содержит официальный `curl | sh` installer path; macOS build script клонирует/обновляет default branch whisper.cpp без заданного commit. VAD и некоторые другие скачиваемые assets не закреплены проверяемым checksum/signature в source manifest.
- `piper-tts==1.4.2` — прямой runtime dependency под GPL-3.0-or-later. Piper voice/model files не входят в исходный snapshot и скачиваются отдельно по выбору пользователя; проверяйте условия каждого точного артефакта и его `MODEL_CARD`. Ryan low card указывает CC BY-NC-SA 4.0 для training dataset, а Hugging Face metadata помечает repository как MIT; эти сведения сами по себе не разрешают включать модельный файл в комплект. См. [upstream Piper license](https://github.com/OHF-Voice/piper1-gpl/blob/v1.4.2/COPYING) и [Ryan low model card](https://huggingface.co/rhasspy/piper-voices/blob/main/en/en_US/ryan/low/MODEL_CARD).
- Python QA tools (Ruff, Bandit, pip-audit, detect-secrets) объявлены в extra `quality`, а AI Repo Safety — в extra `repo-safety` корневого `pyproject.toml`. QA-инструменты устанавливаются через `venv/bin/python -m pip install ".[quality]"`. Repo-safety подготавливается командой `python3 scripts/setup_repo_safety.py install`: внутренний сценарий читает только extra `repo-safety` и устанавливает его в `.repo-safety-venv/`, без зависимостей приложения. Обычный runtime эти инструменты не требует. Node.js устанавливается отдельно для UI checks.

## Проверка переноса установки (2026-12-12)

Python 3.12: pip dry-run разрешил runtime-зависимости; на локальном Python 3.14 разрешены также extras quality и repo-safety. PyAV закреплён на 18.1.1: версия 18.1.0 отозвана upstream. Установленные пакеты и модели в рамках проверки не обновлялись.

На macOS после исправлений установщиков прошли 722 Python-теста (6 пропусков), 163 JavaScript-теста, shell syntax, CLI `--help`, синтетическая передача аргументов/кодов выхода и ignore-проверки. Проверка не выполняла чистую установку системных пакетов или полную установку/запуск на Windows и Linux. PowerShell проверен структурно, нативное выполнение недоступно.
