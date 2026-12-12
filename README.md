# localCortex

localCortex — local-first приложение для чата, транскрибации, синтеза речи, OCR и RAG. При работе с локальными providers пользовательские данные, модели и runtime-артефакты по умолчанию сохраняются на этом компьютере; настроенные внешние providers, package managers и загрузчики моделей могут передавать запросы или скачивать файлы по сети.

RAG поставляется без предустановленной базы знаний. Документы и другие источники пользователь добавляет самостоятельно; локальные материалы и индексы не входят в репозиторий.

## Возможности

- чат с профилями, историей, streaming-ответами, image attachments и локальными text/vision Ollama-моделями;
- Auto / Smart Router для выбора chat-модели по типу запроса;
- ASR Studio и быстрый voice-to-input через whisper.cpp или faster-whisper;
- анализ транскриптов: быстрое саммари, умное саммари и явно разрешаемый полный pipeline;
- Voice Studio на базе Piper с локальной библиотекой голосов и историей;
- OCR изображений через Tesseract;
- profile-scoped RAG для Markdown и HTML-выгрузок Telegram, включая ASR context и явно сохраняемый text-only Vision context;
- перенос complete Ollama, faster-whisper, whisper.cpp и Piper моделей между установками через один `.localcortex-models` bundle;
- metadata-only Plugin Registry v0;
- сохранение и административная проверка локальных HTTP MCP-серверов, чтение почты и подтверждаемые изменения из чата по разрешениям профиля;
- локальный доступ по умолчанию и явно включаемый LAN-доступ.

## Стек

- Python, FastAPI, Uvicorn, SQLite;
- native Ollama `/api/chat` для Chat/Vision; произвольный OpenAI-compatible endpoint не поддерживается;
- whisper.cpp и faster-whisper для ASR;
- Piper для TTS;
- Tesseract для OCR;
- статический Web UI на HTML, CSS и JavaScript;
- параметр `--lan` обычного launcher-а для доступа из доверенной локальной сети;

## Архитектура

```mermaid
flowchart LR
    Setup["setup / launcher"] --> Runner["run_localcortex.py"] --> API["FastAPI · backend.server:app"]
    Browser["Static Web UI"] <--> API
    API --> Features["backend/apps/*"]
    Features --> Providers["Ollama · ASR · Piper · Tesseract"]
    API --> Shared["backend/core · storage · security"]
    Features --> Data["local models, RAG files, attachments"]
    Providers --> Network["optional remote APIs / downloads"]
```

Обычный запуск слушает localhost; внешний provider или загрузчик подключается только в соответствующем настроенном/явно запущенном сценарии. Подробности data flows — в [ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Первый запуск проекта

В репозитории есть platform entry points для macOS, Linux и Windows. Скрипт определяет ОС/package manager, открывает Terminal/PowerShell, показывает недостающие компоненты и запрашивает согласие перед каждой установкой. Наличие entry point не означает подтверждённую поддержку: см. [DEPENDENCIES.md](docs/DEPENDENCIES.md).

Проверки этого исходного снимка выполнялись на macOS (Darwin arm64). Чистая установка и полный сценарий запуска на macOS, Linux и Windows не проводились; для Linux и Windows нет нативной проверки. Подробности — в [матрице платформ](docs/DEPENDENCIES.md).

macOS — двойной клик по `setup/setup_macos.command` или команда:

```bash
./setup/setup_macos.command
```

Linux:

```bash
./setup/setup_linux.sh
```

Windows — двойной клик по `setup\setup_windows.bat`. Он откроет PowerShell и продолжит установку там.

Setup (технически — bootstrap):

- при необходимости устанавливает Python и поддерживаемый package manager;
- ставит обязательные system/runtime tools и закреплённые Python packages в `venv/`;
- отдельно предлагает опциональный Node.js;
- на macOS собирает штатный `whisper-cli` и небольшой Silero VAD-фильтр от распознавания тишины, но не загружает ASR-модели и CoreML-артефакты;
- безопасно пропускает уже найденные компоненты и пригоден для повторного запуска;
- не скачивает речевые/LLM-модели или RAG-данные, не создаёт `.env` и не включает LAN-доступ localCortex;
- для установки недостающих Python/system components использует настроенный package manager и может обращаться к официальным download endpoints.

Канонический список runtime Python packages находится в `project.dependencies` корневого [`pyproject.toml`](pyproject.toml). Дополнительные инструменты объявлены в extras `quality` и `repo-safety`. Setup создаёт штатный `venv/`. Если ранее было вручную создано `.venv/`, оно останется нетронутым, но localCortex его не использует.

После успешной финальной проверки запускайте localCortex обычным launcher-ом из следующего раздела. Полный подтверждённый inventory, версии и назначение компонентов: [Зависимости localCortex](docs/DEPENDENCIES.md).

## Требования и ограничения

Для runtime используются:

- Python 3.12+;
- достаточно свободного диска под выбранные модели;
- Ollama для LLM-функций.

По используемым функциям:

- `ffmpeg` — конвертация аудио и часть ASR/TTS сценариев;
- `whisper-cli` (собирается setup-ом на macOS) и GGML-модель — для backend `whisper_cpp`;
- Tesseract — для OCR;

## Обычный запуск

1. При необходимости создайте локальную конфигурацию:

   ```bash
   cp .env.example .env
   ```

   Задайте в `.env` непустой случайный `ADMIN_TOKEN`, если нужны restart/shutdown, database cleanup/reset, изменение model storage paths или защищённая prompt/runtime diagnostics. Web UI запрашивает его только при такой операции и хранит лишь до закрытия browser session.

2. Запустите приложение:

   macOS — двойной клик по `start_macos.command` или команда:

   ```bash
   ./start_macos.command
   ```

   Linux:

   ```bash
   ./start_linux.sh
   ```

   Windows:

   ```bat
   start_windows.bat
   ```

Launcher повторно использует подготовленный `venv/`, при изменении `pyproject.toml` обновляет packages из корня проекта через `pip install .`, проверяет Ollama, выбирает свободный backend-порт и запускает `backend.server:app` на `127.0.0.1` по умолчанию. LAN listener не поднимается при обычном запуске. Если порт занят, launcher выбирает следующий свободный.

Команда `python3 run_localcortex.py` также поддерживается: если системный `python3` старее 3.12, launcher автоматически продолжит через подготовленный `venv/bin/python`. Системный Python при этом не изменяется.

Полезные варианты:

```bash
venv/bin/python run_localcortex.py --no-browser
venv/bin/python run_localcortex.py --no-reload
venv/bin/python run_localcortex.py --host 127.0.0.1 --port 8000 --strict-port
```

Параметры окружения, `ADMIN_TOKEN`, model paths, CORS и ASR/TTS настройки перечислены в [`.env.example`](.env.example).

## LAN-доступ

Чтобы открыть localCortex на телефоне или другом устройстве в той же Wi‑Fi сети, остановите обычный сервер и добавьте параметр `--lan` к обычному запуску:

```bash
./start_linux.sh --lan
```

На macOS из терминала: `./start_macos.command --lan`; на Windows: `start_windows.bat --lan`. Launcher явно привязывает backend к `0.0.0.0` и печатает адрес вида `http://192.168.x.x:8000/ui/gui_html.html`. Откройте этот URL на телефоне, подключённом к той же сети. Номер порта и локальный IP могут отличаться — используйте именно URL из терминала.

**В приложении нет общей авторизации и TLS для этого режима. `0.0.0.0` слушает все сетевые интерфейсы; любое устройство, которое может подключиться к порту, сможет читать и изменять данные localCortex. Запускайте его только в доверенной частной сети и не открывайте порт в публичный Интернет.** Используйте обычный launcher, когда доступ с других устройств не нужен. При прямом HTTP некоторые браузерные функции, например доступ к микрофону, могут быть недоступны. Подробности: [сетевая документация](docs/subsystems/networking.md).

## Данные и модели

Основные локальные пути:

- `models/ollama/` — chat-модели;
- `models/whisper/` и `models/whisper_cpp/` — ASR;
- `models/tts/piper/` — Piper voices;
- `models/hf_cache/` и `models/ctranslate2_cache/` — кэши;
- `data/db/localcortex.db` — SQLite;
- `data/rag_sources/profile_<id>_<slug>/` — документы профиля (slug формируется из имени профиля);
- `data/chat_attachments/profile-<id>/` — оригиналы и thumbnails chat-изображений;
- `data/tts/` и `.temporary/logs/` — runtime-артефакты.

Эти runtime-пути создаются автоматически и игнорируются Git. Настройки `LOCALCORTEX_DATA_DIR`, `LOCALCORTEX_LOG_DIR`, `LOCALCORTEX_DB_PATH` и `MODELS_DIR` меняют соответствующие корни. Прежние каталоги `app/data/`, `app/db/`, `tmp_logs/` и `rag_sources/` автоматически не удаляются; новая установка использует пути выше. Пустая `LOCAL_MODEL` допустима: приложение запускается без chat-модели, а загрузка выполняется только по явному действию пользователя.

Артефакты Python-сборки и кэш Ruff создаются в игнорируемом `.temporary/`. Python-кэши проверок направляются туда в CI и при локальном запуске с `PYTHONPYCACHEPREFIX`. Просмотр очистки: `venv/bin/python -B scripts/clean_artifacts.py`; удаление перечисленных артефактов после остановки сборок и проверок: та же команда с `--apply`. Подробности и границы очистки — в [документации проверок](docs/TESTING.md#артефакты-сборки-и-проверок).

## Локальная демонстрация и пример сценария

После обычного запуска откройте напечатанный launcher-ом URL. Backend health можно проверить на `http://127.0.0.1:<port>/health`, а UI — на `http://127.0.0.1:<port>/ui/gui_html.html`.

Пример локального сценария:

1. Установите Ollama и выберите совместимую модель в Settings → System; загрузка начинается только после явного действия.
2. Создайте профиль и выполните обычный чат-запрос.
3. Добавьте Markdown-файл в профильный RAG, затем явно попросите ответить по документам.
4. В ASR Studio выберите локальный backend и установленную модель для транскрипции; при необходимости сохраните результат в историю или RAG.

В репозитории пока нет подготовленного screenshot или отдельного публичного demo-сервера. Для минимальной проверки без модели используйте `/health` и UI; полный AI-запрос требует предварительно настроенного локального provider/model.

## Privacy и безопасность

- Обычный launcher слушает только localhost. Параметр `--lan` явно включает прямой HTTP bind на все интерфейсы.
- У LAN-доступа нет общей аутентификации клиентов и TLS: любое устройство, которое может достичь порта, может читать и изменять данные. Используйте LAN-режим только в доверенной сети и не публикуйте backend в Internet.
- `ADMIN_TOKEN` защищает выбранные administrative/runtime/database/storage/debug операции; он не является глобальной авторизацией для всех API endpoints.
- При локальных providers inference может оставаться на устройстве. Внешний Ollama endpoint, пакетные установщики, Hugging Face/model downloads и явно включённый LAN-режим создают внешние сетевые соединения.
- SQLite, документы RAG, изображения, аудио и модели не шифруются localCortex at rest; защищайте системную учётную запись и диск средствами ОС.
- Local-first не означает гарантированную offline-работу или приватность от выбранного внешнего provider-а.

## Ограничения, troubleshooting и roadmap

- Заявленный minimum Python — 3.12+. Полная чистая установка не проверена на всех ОС: см. платформенную матрицу в [DEPENDENCIES.md](docs/DEPENDENCIES.md).
- Минимальные RAM/VRAM/disk значения не установлены; они зависят от выбранных моделей. Модели, Piper voices и их лицензии нужно проверять отдельно.
- Для Chat/Vision требуется доступный Ollama service и установленная совместимая модель; для ASR/TTS/OCR нужны соответствующие модели, native binaries или language packs.
- Если backend не стартует, запустите сначала setup, проверьте `venv/bin/python --version`, Ollama health и свободный порт. Для OCR проверьте `tesseract --version`; для ASR — состояние backend/model в ASR Library. При сетевой ошибке проверьте, выбран ли локальный или внешний provider и ожидаем ли доступ в сеть.

## Лицензия

Copyright (C) 2025–2026 Oleksandr Niemchenko.

Исходный код localCortex распространяется по лицензии [GNU GPL-3.0-or-later](LICENSE). Зависимости устанавливаются отдельно и сохраняют собственные лицензии. Piper voices и модели не входят в репозиторий: они загружаются отдельно, и условия каждого артефакта нужно проверять в его `MODEL_CARD` перед использованием или распространением.

## Документация

- [Индекс документации](docs/README.md)
- [Архитектура](docs/ARCHITECTURE.md)
- [Тестирование](docs/TESTING.md)
- [Зависимости и setup](docs/DEPENDENCIES.md)

Подробности подсистем находятся в [`docs/subsystems/`](docs/subsystems/). Runtime prompt остаётся рядом с кодом: [`backend/prompts/system_base.md`](backend/prompts/system_base.md).


## Настройка поиска по смыслу

В панели «Знания» доступна установка локальной embedding-модели через Ollama: «Установить модель» → дождаться загрузки → «Включить семантический поиск». Последний шаг строит индекс только выбранного профиля. До успешного завершения работает прежний индекс; другие профили не переключаются. При первом запуске интерфейс предложит эту настройку, но загрузка весов и обработка источников выполняются после подтверждения. Редактировать `.env` или добавлять веса модели в Python-зависимости не требуется.

### Расположение служебных файлов

`venv/` — штатное окружение приложения, `.repo-safety-venv/` — окружение Git hooks. Setup и стартеры используют эти пути. `node_modules/` создаётся рядом с корневым `package.json`.

`.temporary/` содержит артефакты сборки, проверок и новые логи. `scripts/clean_artifacts.py` очищает только перечисленные артефакты сборки и проверок; логи сохраняются. Старый `temporary/` игнорируется для всех клонов.

`data/` содержит пользовательские данные, `models/` — модели и их кэши. Старые `app/`, `rag_sources/`, `tmp_logs/` и `logs/` следует проверять перед локальной очисткой. Заданный в `.env` путь `LOCALCORTEX_LOG_DIR` имеет приоритет над новым значением по умолчанию. Существующие логи автоматически не переносятся.
