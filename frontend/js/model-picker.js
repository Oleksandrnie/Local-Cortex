import { request } from "./api.js";
import { renderChatModelNotice, updateSendButtonState } from "./composer.js";
import {
  AUTO_MODEL_HELP,
  AUTO_MODEL_ID,
  AUTO_MODEL_TITLE,
  LOCAL_CALCULATOR_HELP,
  LOCAL_CALCULATOR_MODEL_ID,
  LOCAL_CALCULATOR_TITLE,
  STORAGE_KEYS,
} from "./constants.js";
import { getActiveChatDownload } from "./downloads.js";
import { renderContextSummary } from "./messages.js";
import { getCatalogModels, getSelectableChatModels, getUtilityModels } from "./llm-models.js";
import {
  getModelId,
  getModelTitle,
  getModelTooltip,
  getRuntimeModelState,
  getRuntimeModelStatusLabel,
  isRuntimeModelInstalled,
  renderModelInfoIcon,
} from "./model-runtime.js";
import { renderChatModelLibrary, renderLibraryPanels } from "./model-library.js";
import {
  refreshModelSettings,
  renderModelSettings,
  renderQuickThinkingControl,
} from "./model-settings.js";
import { setFooter } from "./notifications.js";
import { getActiveProfilePreferences } from "./profile-preferences.js";
import { queueSyncAppSelects } from "./select-controls.js";
import { updateCurrentSessionMeta } from "./sessions.js";
import { els, state } from "./state.js";
import { readStored, writeStored } from "./storage.js";
import { escapeHtml } from "./text-format.js";

function getChatModelItems() {
  const installedByName = new Map(state.installedModels.map((item) => [item.name, item]));
  const source = getSelectableChatModels();
  const autoItem = {
    id: AUTO_MODEL_ID,
    name: AUTO_MODEL_ID,
    title: AUTO_MODEL_TITLE,
    category: "auto_router",
    weight: "utility",
    description: AUTO_MODEL_HELP,
    installed: null,
    recommended: null,
    task: null,
  };
  const calculatorItem = {
    id: LOCAL_CALCULATOR_MODEL_ID,
    name: LOCAL_CALCULATOR_MODEL_ID,
    title: LOCAL_CALCULATOR_TITLE,
    category: "local_calculator",
    weight: "utility",
    description: LOCAL_CALCULATOR_HELP,
    installed: null,
    recommended: null,
    task: null,
  };
  return [
    autoItem,
    calculatorItem,
    ...source.map((model) => {
      const name = getModelId(model);
      return {
        ...model,
        name,
        title: getModelTitle(model),
        installed: installedByName.get(name) || null,
        recommended: model,
        task: getActiveChatDownload(name),
      };
    }),
  ];
}

function describeChatModelItem(item) {
  if (item?.name === AUTO_MODEL_ID || getModelId(item) === AUTO_MODEL_ID) {
    return "router • qwen3:0.6b";
  }
  if (item?.name === LOCAL_CALCULATOR_MODEL_ID || getModelId(item) === LOCAL_CALCULATOR_MODEL_ID) {
    return "локальный расчёт • без LLM";
  }
  if (!item) {
    return "Загрузите модель в настройках";
  }
  if (item.task) {
    return item.task.message || `Загрузка • ${item.task.state || "running"}`;
  }
  if (item.installed) {
    const parts = ["Локальная модель"];
    if (item.installed.size_gb) {
      parts.push(`${item.installed.size_gb} GB`);
    }
    return parts.join(" • ");
  }
  if (item.recommended) {
    return `${item.recommended.category || "catalog"} • ${item.recommended.weight || "weight"} • не загружена`;
  }
  return "Не загружена";
}

function closeQuickModelMenu() {
  [
    { menu: els.quickModelMenu, button: els.quickModelButton },
    { menu: els.quickModelMobileMenu, button: els.quickModelMobileButton },
  ].forEach(({ menu, button }) => {
    if (menu) menu.hidden = true;
    if (button) button.setAttribute("aria-expanded", "false");
  });
  if (els.quickModelMobileMenu) {
    els.quickModelMobileMenu.style.position = "";
    els.quickModelMobileMenu.style.left = "";
    els.quickModelMobileMenu.style.right = "";
    els.quickModelMobileMenu.style.top = "";
    els.quickModelMobileMenu.style.transform = "";
    els.quickModelMobileMenu.style.visibility = "";
    els.quickModelMobileMenu.style.maxHeight = "";
    els.quickModelMobileMenu.style.maxWidth = "";
    els.quickModelMobileMenu.style.width = "";
  }
}

function syncQuickModelMobileMenuBounds() {
  if (!els.quickModelMobileMenu || !els.quickModelMobileButton) return;
  const viewportHeight = window.visualViewport?.height || window.innerHeight || 0;
  const viewportWidth = window.visualViewport?.width || window.innerWidth || 0;
  const viewportOffsetTop = window.visualViewport?.offsetTop || 0;
  const viewportOffsetLeft = window.visualViewport?.offsetLeft || 0;
  const buttonRect = els.quickModelMobileButton.getBoundingClientRect();
  const screenPadding = 12;
  const menuOffset = 8;
  const minMenuHeight = 160;
  const availableHeight = Math.floor(
    viewportOffsetTop + viewportHeight - buttonRect.bottom - menuOffset - screenPadding,
  );
  const boundedHeight = Math.max(minMenuHeight, availableHeight);
  const maxWidth = Math.max(220, Math.floor(viewportWidth - screenPadding * 2));
  const minLeft = viewportOffsetLeft + screenPadding;
  const maxLeft = viewportOffsetLeft + viewportWidth - screenPadding;
  const buttonCenterX = buttonRect.left + buttonRect.width / 2;
  els.quickModelMobileMenu.style.position = "fixed";
  els.quickModelMobileMenu.style.top = `${Math.round(buttonRect.bottom + menuOffset)}px`;
  els.quickModelMobileMenu.style.right = "auto";
  els.quickModelMobileMenu.style.left = `${Math.round(buttonCenterX)}px`;
  els.quickModelMobileMenu.style.transform = "translateX(-50%)";
  els.quickModelMobileMenu.style.width = "max-content";
  els.quickModelMobileMenu.style.maxWidth = `${maxWidth}px`;
  els.quickModelMobileMenu.style.maxHeight = `${boundedHeight}px`;
  els.quickModelMobileMenu.style.visibility = "hidden";
  const menuRect = els.quickModelMobileMenu.getBoundingClientRect();
  const menuWidth = Math.min(menuRect.width || maxWidth, maxWidth);
  let centeredX = buttonCenterX;
  centeredX = Math.min(centeredX, maxLeft - menuWidth / 2);
  centeredX = Math.max(centeredX, minLeft + menuWidth / 2);
  els.quickModelMobileMenu.style.left = `${Math.round(centeredX)}px`;
  els.quickModelMobileMenu.style.visibility = "visible";
}

function toggleQuickModelMenu(forceState, source = "desktop") {
  const target =
    source === "mobile"
      ? { menu: els.quickModelMobileMenu, button: els.quickModelMobileButton }
      : { menu: els.quickModelMenu, button: els.quickModelButton };
  if (!target.menu || !target.button) return;
  if (target.button.disabled) return;
  const nextState = typeof forceState === "boolean" ? forceState : target.menu.hidden;
  closeQuickModelMenu();
  target.menu.hidden = !nextState;
  target.button.setAttribute("aria-expanded", nextState ? "true" : "false");
  if (source === "mobile" && nextState) {
    syncQuickModelMobileMenuBounds();
    requestAnimationFrame(syncQuickModelMobileMenuBounds);
  }
}

function closeQuickThinkingMenu() {
  [
    { menu: els.quickThinkingMenu, button: els.quickThinkingButton },
    { menu: els.quickThinkingMobileMenu, button: els.quickThinkingMobileButton },
  ].forEach(({ menu, button }) => {
    if (menu) menu.hidden = true;
    if (button) button.setAttribute("aria-expanded", "false");
  });
}

function syncThinkingMenuBounds(menu) {
  if (!menu || menu.hidden) return;
  menu.style.transform = "";
  const rect = menu.getBoundingClientRect();
  const left = (window.visualViewport?.offsetLeft || 0) + 12;
  const right = left + (window.visualViewport?.width || window.innerWidth) - 24;
  const shift = rect.left < left ? left - rect.left : rect.right > right ? right - rect.right : 0;
  menu.style.transform = `translateX(${Math.round(shift)}px)`;
}

function toggleQuickThinkingMenu(forceState, source = "desktop") {
  const target =
    source === "mobile"
      ? { menu: els.quickThinkingMobileMenu, button: els.quickThinkingMobileButton }
      : { menu: els.quickThinkingMenu, button: els.quickThinkingButton };
  if (!target.menu || !target.button) return;
  if (target.button.disabled) return;
  const nextState = typeof forceState === "boolean" ? forceState : target.menu.hidden;
  closeQuickThinkingMenu();
  target.menu.hidden = !nextState;
  target.button.setAttribute("aria-expanded", nextState ? "true" : "false");
  if (nextState) {
    target.menu.querySelector("[aria-checked='true']")?.focus();
    syncThinkingMenuBounds(target.menu);
    requestAnimationFrame(() => syncThinkingMenuBounds(target.menu));
  }
}

function renderQuickModelPicker() {
  const items = getChatModelItems();
  const selectedName = state.selectedLlmModel || "";
  const selectedItem = items.find((item) => item.name === selectedName) || items[0] || null;
  const hasDesktopPicker = Boolean(
    els.quickModelButton && els.quickModelValue && els.quickModelMeta && els.quickModelMenu,
  );
  const hasMobilePicker = Boolean(els.quickModelMobileButton && els.quickModelMobileMenu);
  if (!hasDesktopPicker && !hasMobilePicker) return;

  if (els.quickModelButton) {
    els.quickModelButton.disabled = !items.length;
  }
  if (els.quickModelMobileButton) {
    els.quickModelMobileButton.disabled = !items.length;
  }
  if (els.quickModelMobileControl) {
    els.quickModelMobileControl.hidden = false;
  }
  if (!items.length) {
    closeQuickModelMenu();
  }
  if (els.quickModelValue) {
    els.quickModelValue.textContent = selectedItem?.name || "Нет доступных моделей";
  }
  if (els.quickModelMeta) {
    els.quickModelMeta.textContent = selectedItem
      ? describeChatModelItem(selectedItem)
      : "Загрузите модель в настройках";
  }

  const menuHtml = items
    .map((item) => {
      const active = item.name === selectedName;
      return `
      <div class="quick-model-picker__item-shell${active ? " quick-model-picker__item-shell--active" : ""}">
        <button
          class="quick-model-picker__item${active ? " quick-model-picker__item--active" : ""}"
          type="button"
          role="menuitemradio"
          aria-checked="${active ? "true" : "false"}"
          data-quick-model="${escapeHtml(item.name)}"
        >
          <span class="quick-model-picker__item-name">${escapeHtml(item.title || item.name)}</span>
        </button>
      </div>
    `;
    })
    .join("");
  if (els.quickModelMenu) {
    els.quickModelMenu.innerHTML = menuHtml;
  }
  if (els.quickModelMobileMenu) {
    els.quickModelMobileMenu.innerHTML = menuHtml;
  }
}

function renderModelControls() {
  if (!els.llmModelSelect || !els.recommendedModels) return;

  const installedByName = new Map(state.installedModels.map((item) => [item.name, item]));
  const catalogItems = getSelectableChatModels();
  const utilityItems = getUtilityModels();
  const catalogIds = catalogItems.map((item) => getModelId(item)).filter(Boolean);
  const installedCatalogIds = getCatalogModels()
    .filter((item) => isRuntimeModelInstalled(item, installedByName))
    .map((item) => getModelId(item));
  const optionIds = new Set([AUTO_MODEL_ID, LOCAL_CALCULATOR_MODEL_ID, ...catalogIds]);

  const optionsMarkup = catalogItems.length
    ? [
        '<option value="" hidden>Модель не выбрана</option>',
        `<option value="${AUTO_MODEL_ID}" data-label="${escapeHtml(AUTO_MODEL_TITLE)}" data-help="${escapeHtml(AUTO_MODEL_HELP)}">${escapeHtml(AUTO_MODEL_TITLE)}</option>`,
        `<option value="${LOCAL_CALCULATOR_MODEL_ID}" data-label="${escapeHtml(LOCAL_CALCULATOR_TITLE)}" data-help="${escapeHtml(LOCAL_CALCULATOR_HELP)}">${escapeHtml(LOCAL_CALCULATOR_TITLE)}</option>`,
        ...catalogItems.map((item) => {
          const id = getModelId(item);
          const title = getModelTitle(item);
          const help = getModelTooltip(item, { short: true });
          const installed = isRuntimeModelInstalled(item, installedByName);
          const suffix = installed ? "" : " (не загружена)";
          return `<option value="${escapeHtml(id)}" data-label="${escapeHtml(title)}" data-help="${escapeHtml(help)}" data-model-category="${escapeHtml(item.category || "")}" data-model-weight="${escapeHtml(item.weight || "")}">${escapeHtml(title + suffix)}</option>`;
        }),
      ].join("")
    : '<option value="">Нет доступных моделей</option>';

  [els.llmModelSelect, els.quickModelSelect].filter(Boolean).forEach((select) => {
    select.innerHTML = optionsMarkup;
    select.disabled = !catalogItems.length;
  });

  const preferredModel = state.selectedLlmModel || readStored(STORAGE_KEYS.llmModel, "");
  if (preferredModel && optionIds.has(preferredModel)) {
    els.llmModelSelect.value = preferredModel;
    if (els.quickModelSelect) {
      els.quickModelSelect.value = preferredModel;
    }
  } else if (!preferredModel && installedCatalogIds.length) {
    els.llmModelSelect.value = installedCatalogIds[0];
    if (els.quickModelSelect) {
      els.quickModelSelect.value = installedCatalogIds[0];
    }
    state.selectedLlmModel = installedCatalogIds[0];
    writeStored(STORAGE_KEYS.llmModel, installedCatalogIds[0]);
  } else {
    state.selectedLlmModel = "";
    writeStored(STORAGE_KEYS.llmModel, "");
    els.llmModelSelect.value = "";
    if (els.quickModelSelect) {
      els.quickModelSelect.value = "";
    }
  }

  renderQuickModelPicker();

  els.recommendedModels.innerHTML = [...utilityItems, ...catalogItems]
    .map((item) => {
      const id = getModelId(item);
      const installed = isRuntimeModelInstalled(item, installedByName);
      const selected = id === state.selectedLlmModel;
      const utility = Boolean(item.utility);
      const runtimeState = getRuntimeModelState(item, installedByName);
      const stateClass = ` chip-button--${runtimeState}`;
      const meta = [getRuntimeModelStatusLabel(item, installedByName), item.category, item.weight]
        .filter(Boolean)
        .join(" • ");
      return `<button class="chip-button${installed ? " chip-button--installed" : ""}${selected ? " chip-button--active" : ""}${stateClass}" type="button" data-recommended-model="${escapeHtml(id)}" data-utility-model="${utility ? "1" : "0"}" data-installed="${installed ? "1" : "0"}" data-model-state="${escapeHtml(runtimeState)}">
        <span class="chip-button__label">${escapeHtml(getModelTitle(item))}</span>
        <span class="chip-button__meta">${escapeHtml(meta)}</span>
        ${renderModelInfoIcon(item, "chip-button__help")}
      </button>`;
    })
    .join("");

  renderLibraryPanels();
  renderChatModelLibrary();
  renderChatModelNotice();
  renderQuickThinkingControl(state.modelSettingsState?.effective?.ollama_think);
  updateSendButtonState();
  queueSyncAppSelects();
}

async function applySelectedLlmModel(nextModel, { closeMenu = true } = {}) {
  const modelName = String(nextModel || "").trim();
  if (!modelName) return;

  state.selectedLlmModel = modelName;
  writeStored(STORAGE_KEYS.llmModel, state.selectedLlmModel);
  if (closeMenu) {
    closeQuickModelMenu();
  }

  [els.llmModelSelect, els.quickModelSelect].filter(Boolean).forEach((select) => {
    const hasOption = Array.from(select.options || []).some((option) => option.value === modelName);
    if (hasOption) {
      select.value = modelName;
    }
  });

  renderModelControls();
  renderContextSummary();
  renderModelSettings();
  if (state.currentSessionId && state.selectedLlmModel) {
    await updateCurrentSessionMeta({ model_name: state.selectedLlmModel });
  }
  await refreshModelSettings({ silent: true });
  await maybePreloadManualModel(modelName);
}

async function maybePreloadManualModel(modelName) {
  const target = String(modelName || "").trim();
  if (
    !target ||
    target === AUTO_MODEL_ID ||
    target === LOCAL_CALCULATOR_MODEL_ID ||
    !state.activeProfileId
  )
    return;
  const settings = getActiveProfilePreferences()?.settings || {};
  if (!settings.preload_model_on_manual_select) return;
  const installed = state.installedModels.some((item) => item.name === target);
  if (!installed) return;
  try {
    await request("/models/preload", {
      method: "POST",
      body: {
        model: target,
        profile_id: state.activeProfileId,
      },
    });
    setFooter(`Модель ${target} предварительно загружена в Ollama.`, "info");
  } catch (error) {
    setFooter(
      `Не удалось предварительно загрузить ${target}: ${error.message || error}`,
      "warning",
    );
  }
}

export {
  applySelectedLlmModel,
  closeQuickModelMenu,
  closeQuickThinkingMenu,
  describeChatModelItem,
  getChatModelItems,
  maybePreloadManualModel,
  renderModelControls,
  renderQuickModelPicker,
  syncQuickModelMobileMenuBounds,
  syncThinkingMenuBounds,
  toggleQuickModelMenu,
  toggleQuickThinkingMenu,
};
