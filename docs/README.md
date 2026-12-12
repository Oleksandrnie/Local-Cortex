# Документация localCortex

## Что читать

| Задача | Основной документ |
| --- | --- |
| Найти код, зависимости и проверки для задачи | [Карта проектных знаний](memory/README.md) |
| Установить и запустить localCortex | [Корневой README](../README.md) |
| Проверить dependency inventory и setup/bootstrap contract | [DEPENDENCIES.md](DEPENDENCIES.md) |
| Понять систему целиком | [ARCHITECTURE.md](ARCHITECTURE.md) |
| Запустить или расширить проверки | [TESTING.md](TESTING.md) |
| Посмотреть изменения проекта | [CHANGELOG.md](CHANGELOG.md) |
| Проверить лицензию проекта | [GNU GPL-3.0-or-later](../LICENSE) |

## Подсистемы

- [Backend](subsystems/backend.md) — структура, request lifecycle и границы `backend/apps/`, `core/`, `storage/` и `security/`.
- [Providers](subsystems/providers.md) — Ollama, model routing, ASR и TTS provider contracts.
- [Plugins](subsystems/plugins.md) — Registry v0, manifests, trusted handlers и безопасность.
- [MCP-серверы](subsystems/mcp.md) — локальные HTTP-подключения, административная проверка и разрешения чтения и подтверждаемых изменений почты из чата.
- [RAG](subsystems/rag.md) — ingestion, indexing, retrieval, storage и ASR context.
- [Web UI](subsystems/ui.md) — активный frontend, компоненты, responsive и accessibility.
- [Networking](subsystems/networking.md) — local, direct LAN, host/port/CORS.
- [ТЗ: поиск по HTML-выгрузкам Telegram](subsystems/telegram_export_search_spec.md) — импорт Telegram в существующий RAG, даты сообщений и уточнения в чате.

Архитектура, тесты и subsystem contracts описаны в соответствующих документах выше и в `subsystems/`. Модели и пользовательские данные не входят в исходный snapshot.
