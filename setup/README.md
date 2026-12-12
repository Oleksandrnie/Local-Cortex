# Первичная настройка localCortex

Эта папка содержит platform entry points и внутреннюю реализацию первичной настройки localCortex (Python 3.12+):

- `setup_macos.command` — двойной клик или Terminal entry для macOS;
- `setup_linux.sh` — shell entry для Linux;
- `setup_windows.bat` — двойной клик или `cmd.exe` entry для Windows;
- `internal/setup_localcortex.py` — общий interactive core для macOS, Linux и Windows;
- `internal/bootstrap.ps1` и `internal/bootstrap.sh` — внутренние bootstrap adapters.

Из корня проекта используйте один platform entry point:

- macOS — `./setup/setup_macos.command`;
- Linux — `./setup/setup_linux.sh`;
- Windows — `setup\setup_windows.bat`.

Setup читает `project.dependencies` корневого [`pyproject.toml`](../pyproject.toml), устанавливает проект через `pip install .` и создаёт `venv/`, который затем использует `run_localcortex.py`. Ручная активация окружения не нужна. Если существующий `venv/` повреждён или использует Python старее 3.12, он сохраняется в `venv-backup-*/`, а штатное окружение создаётся заново. Эти резервные папки игнорируются Git. Окружение `.venv/`, созданное вручную, не подменяется и не удаляется.

В Git-клоне setup дополнительно один раз предлагает настроить developer safeguards. После подтверждения он создаёт отдельное окружение `.repo-safety-venv/` только с зависимостями repo-safety, устанавливает недостающие инструменты безопасности и включает hooks для commit/push. В упакованной версии без Git-метаданных этот шаг автоматически пропускается. Требования и поведение описаны в [`docs/repo-safety.md`](../docs/repo-safety.md).

На macOS setup также собирает native `models/whisper_cpp/bin/whisper-cli` и загружает небольшой Silero VAD runtime для отсечения тишины. Это не загружает GGML-модель или CoreML encoder: их по-прежнему добавляют отдельно в ASR Library.

Подробный dependency inventory и правила установки: [`docs/DEPENDENCIES.md`](../docs/DEPENDENCIES.md).

## Структура и инструменты разработки

Сервер находится в `backend/`, статический интерфейс — в `frontend/`. Сборка whisper.cpp выполняется внутренним `setup/internal/setup_whisper_cpp_macos.sh`; публичные установщики и стартеры сохраняют свои точки входа. Приложение создаёт `data/`, `.temporary/logs/` и `models/` по мере необходимости; прежние локальные каталоги автоматически не удаляются.

Node.js не нужен для запуска приложения. Для разработки интерфейса используйте Node.js 22.22.2+ (ветка 22), 24.15+ (ветка 24) или 26+ и `npm ci`, затем `npm run check`. Python quality-инструменты устанавливаются через `venv/bin/python -m pip install ".[quality]"`; команды приведены в [тестировании](../docs/TESTING.md).
