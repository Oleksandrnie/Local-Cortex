import { isWhisperItemReady, renderAsrModelLibrary } from "./asr-models.js";
import { STORAGE_KEYS, WHISPER_MODELS } from "./constants.js";
import { getActiveChatDownload } from "./downloads.js";
import {
  getModelActionLabel,
  getModelId,
  getModelTitle,
  getModelTooltip,
  getRuntimeModelState,
  getRuntimeModelStatusLabel,
  isRuntimeModelInstalled,
} from "./model-runtime.js";
import { getSelectableChatModels, getUtilityModels } from "./llm-models.js";
import { els, state } from "./state.js";
import { writeStored } from "./storage.js";
import { escapeHtml } from "./text-format.js";
import { getFilteredTtsVoiceCatalog, renderTtsVoiceLibrary } from "./tts-library.js";

function setLibraryOpen(kind, isOpen) {
  const normalizedKind = kind === "asr" || kind === "tts" ? kind : "chat";
  state.libraryPanels[normalizedKind] = Boolean(isOpen);
  const storageKey =
    normalizedKind === "chat"
      ? STORAGE_KEYS.chatLibraryOpen
      : normalizedKind === "asr"
        ? STORAGE_KEYS.asrLibraryOpen
        : STORAGE_KEYS.ttsLibraryOpen;
  // eslint-disable-next-line no-extra-boolean-cast -- Preserve existing behavior during module extraction.
  writeStored(storageKey, Boolean(isOpen) ? "1" : "");
  renderLibraryPanels();
  if (normalizedKind === "chat") {
    renderChatModelLibrary();
  } else if (normalizedKind === "asr") {
    renderAsrModelLibrary();
  } else {
    renderTtsVoiceLibrary();
  }
}

function renderLibraryPanels() {
  const installedChatNames = new Set(state.installedModels.map((item) => item.name));
  const chatCatalog = getSelectableChatModels();
  const utilityCatalog = getUtilityModels();
  const chatInstalled = [...utilityCatalog, ...chatCatalog].filter((item) =>
    installedChatNames.has(getModelId(item)),
  ).length;
  const chatTotal = utilityCatalog.length + chatCatalog.length;
  const asrInstalled = state.asrModels.filter((item) => isWhisperItemReady(item)).length;
  const asrTotal = state.asrModels.length || WHISPER_MODELS.length;
  const filteredTts = getFilteredTtsVoiceCatalog();
  const ttsInstalled = state.ttsVoiceCatalog.filter((item) => item.installed).length;
  const ttsTotal = state.ttsVoiceCatalog.length;

  const configs = [
    {
      kind: "chat",
      open: state.libraryPanels.chat,
      toggle: els.chatLibraryToggle,
      panel: els.chatLibraryPanel,
      meta: els.chatLibraryMeta,
      metaText: `${chatInstalled} runtime • ${chatTotal} вариантов`,
    },
    {
      kind: "asr",
      open: state.libraryPanels.asr,
      toggle: els.asrLibraryToggle,
      panel: els.asrLibraryPanel,
      meta: els.asrLibraryMeta,
      metaText: `${asrInstalled} готово • ${asrTotal} моделей`,
    },
    {
      kind: "tts",
      open: state.libraryPanels.tts,
      toggle: els.ttsLibraryToggle,
      panel: els.ttsLibraryPanel,
      meta: els.ttsLibraryMeta,
      metaText: state.ttsVoiceSearch
        ? `${ttsInstalled} локально • найдено ${filteredTts.length} из ${ttsTotal}`
        : `${ttsInstalled} локально • поиск по ${ttsTotal} голосам`,
    },
  ];

  configs.forEach((entry) => {
    if (entry.toggle) {
      entry.toggle.setAttribute("aria-expanded", entry.open ? "true" : "false");
      entry.toggle.classList.toggle("library-toggle--open", entry.open);
    }
    if (entry.panel) {
      entry.panel.hidden = !entry.open;
    }
    if (entry.meta) {
      entry.meta.textContent = entry.open ? entry.metaText : `${entry.metaText} • свернуто`;
    }
  });

  if (els.ttsVoiceSearchInput) {
    els.ttsVoiceSearchInput.value = state.ttsVoiceSearch;
  }
}

function renderChatModelLibrary() {
  if (!els.chatModelLibrary) return;
  if (!state.libraryPanels.chat) {
    els.chatModelLibrary.innerHTML = "";
    return;
  }

  const installedByName = new Map(state.installedModels.map((item) => [item.name, item]));
  const catalogItems = [...getUtilityModels(), ...getSelectableChatModels()];

  if (!catalogItems.length) {
    els.chatModelLibrary.innerHTML = '<p class="subtle">Каталог Ollama-моделей пока пуст.</p>';
    return;
  }

  const categoryLabels = {
    fast_rag: "Быстрый RAG",
    default_chat: "Чат",
    thinking: "Рассуждения",
    pipeline_heavy: "Анализ",
    code: "Код",
    code_alt: "Код · альтернатива",
    experimental: "Экспериментальная",
    utility_router: "Маршрутизатор",
    installed_custom: "Локальная модель",
  };
  const rows = catalogItems.map((item) => {
    const name = getModelId(item);
    const runtimeInfo = installedByName.get(name) || item.runtime || null;
    const runtimeInstalled = isRuntimeModelInstalled(item, installedByName);
    const selected = state.selectedLlmModel === name;
    const runtimeActive = Boolean(item.active || runtimeInfo?.active);
    const task = getActiveChatDownload(name);
    const utility = Boolean(item.utility);
    const runtimeState = task ? "downloading" : getRuntimeModelState(item, installedByName);
    const statusTone =
      {
        active: "active",
        installed: "success",
        downloading: "warning",
        partial: "warning",
        configured: "muted",
        missing: "muted",
      }[runtimeState] || "muted";
    const statusLabel = task
      ? task.state || "running"
      : getRuntimeModelStatusLabel(item, installedByName);
    const size =
      runtimeInfo?.size_label || (runtimeInfo?.size_gb ? `${runtimeInfo.size_gb} GB` : "");
    const meta = [
      categoryLabels[item.category] || (item.custom_installed ? "Локальная модель" : "Модель чата"),
      size,
    ]
      .filter(Boolean)
      .join(" · ");
    const primaryAction = runtimeInstalled
      ? utility
        ? '<span class="model-row__utility">Служебная модель</span>'
        : `<button class="button ${selected ? "button--primary" : "button--ghost"} model-row__primary" type="button" data-chat-model-action="select" data-chat-model="${escapeHtml(name)}"${selected ? " disabled" : ""}>${selected ? "Выбрана" : "Выбрать"}</button>`
      : `<button class="button button--primary model-row__primary" type="button" data-chat-model-action="download" data-chat-model="${escapeHtml(name)}">${escapeHtml(getModelActionLabel(item, installedByName))}</button>`;
    const secondaryActions = [
      runtimeInstalled
        ? `<button class="model-row__menu-action" type="button" data-chat-model-action="update" data-chat-model="${escapeHtml(name)}">Обновить</button>`
        : "",
      runtimeInstalled
        ? `<button class="model-row__menu-action model-row__menu-action--danger" type="button" data-chat-model-action="delete" data-chat-model="${escapeHtml(name)}">Удалить</button>`
        : "",
      `<button class="model-row__menu-action" type="button" aria-label="Сведения о модели ${escapeHtml(getModelTitle(item))}" data-tooltip="${escapeHtml(getModelTooltip(item))}" data-model-help>Сведения</button>`,
    ]
      .filter(Boolean)
      .join("");
    return {
      item,
      runtimeInstalled,
      runtimeState,
      runtimeActive,
      selected,
      statusLabel,
      statusTone,
      meta,
      primaryAction,
      secondaryActions,
    };
  });

  const renderGroup = (title, groupRows, className) => {
    if (!groupRows.length) return "";
    return `
      <section class="model-library__group ${className}">
        <h4 class="model-library__group-title"><span>${title}</span><span class="model-library__count">${groupRows.length}</span></h4>
        <div class="model-library__list">
          ${groupRows
            .map(
              (row) => `
            <article class="model-row${row.runtimeInstalled ? " model-row--installed" : ""}${row.selected ? " model-row--selected" : ""} model-row--${escapeHtml(row.runtimeState)}">
              <div class="model-row__copy">
                <div class="model-row__title-line">
                  <h5 class="model-row__title">${escapeHtml(getModelTitle(row.item))}</h5>
                  <span class="status-badge status-badge--${escapeHtml(row.statusTone)}">${escapeHtml(row.statusLabel)}</span>
                  ${row.runtimeActive ? '<span class="status-badge status-badge--active">В памяти</span>' : ""}
                </div>
                <p class="model-row__meta">${escapeHtml(row.meta)}</p>
              </div>
              <div class="model-row__actions">
                ${row.primaryAction}
                <details class="model-row__menu">
                  <summary aria-label="Действия для ${escapeHtml(getModelTitle(row.item))}"><span>Действия</span><span aria-hidden="true">⌄</span></summary>
                  <div class="model-row__menu-panel">${row.secondaryActions}</div>
                </details>
              </div>
            </article>
          `,
            )
            .join("")}
        </div>
      </section>
    `;
  };

  els.chatModelLibrary.innerHTML = [
    renderGroup(
      "Установлены в Ollama",
      rows.filter((row) => row.runtimeInstalled),
      "model-library__group--installed",
    ),
    renderGroup(
      "Доступны для установки",
      rows.filter((row) => !row.runtimeInstalled),
      "model-library__group--available",
    ),
  ].join("");
}

export { renderChatModelLibrary, renderLibraryPanels, setLibraryOpen };
