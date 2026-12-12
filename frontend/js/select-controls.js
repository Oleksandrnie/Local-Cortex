import { els, state } from "./state.js";
import { escapeHtml } from "./text-format.js";
import { hideTooltip } from "./tooltips.js";

function isTypingTarget(target) {
  if (!(target instanceof Element)) return false;
  return Boolean(target.closest("input, textarea, select, [contenteditable='true']"));
}

function toggleComposerMenu(forceState) {
  if (!els.composerMenu || !els.composerMenuButton) return;
  const nextState = typeof forceState === "boolean" ? forceState : els.composerMenu.hidden;
  els.composerMenu.hidden = !nextState;
  els.composerMenuButton.setAttribute("aria-expanded", nextState ? "true" : "false");
}

function appSelectLabel(select) {
  const selected = select?.selectedOptions?.[0];
  return selected?.textContent?.trim() || select?.options?.[0]?.textContent?.trim() || "Не выбрано";
}

function closeAppSelect(select = null) {
  const targets = select ? [select] : Array.from(state.appSelects.keys());
  targets.forEach((item) => {
    const entry = state.appSelects.get(item);
    if (!entry) return;
    entry.wrapper.classList.remove("app-select--open");
    entry.button.setAttribute("aria-expanded", "false");
    entry.menu.hidden = true;
  });
  hideTooltip();
}

function syncAppSelect(select) {
  const entry = state.appSelects.get(select);
  if (!entry) return;
  const disabled = Boolean(select.disabled);
  const selectedValue = String(select.value || "");
  entry.button.disabled = disabled;
  entry.button.setAttribute("aria-disabled", disabled ? "true" : "false");
  entry.value.textContent = appSelectLabel(select);
  entry.menu.innerHTML = Array.from(select.options || [])
    .filter((option) => !option.hidden)
    .map((option) => {
      const active = String(option.value) === selectedValue ? " app-select__option--active" : "";
      const help = option.dataset.help || "";
      const title = option.dataset.label || option.textContent || option.value;
      const helpMarkup = help
        ? `<span class="app-select__help" role="img" aria-label="${escapeHtml(help)}" data-tooltip="${escapeHtml(help)}" data-app-select-help>?</span>`
        : "";
      return `<button class="app-select__option${active}" type="button" role="option" aria-selected="${active ? "true" : "false"}" data-app-select-value="${escapeHtml(option.value)}"><span class="app-select__option-label">${escapeHtml(title)}</span>${helpMarkup}</button>`;
    })
    .join("");
}

function syncAllAppSelects() {
  state.appSelects.forEach((_, select) => syncAppSelect(select));
}

function queueSyncAppSelects() {
  if (state.appSelectSyncFrame) return;
  state.appSelectSyncFrame = window.requestAnimationFrame(() => {
    state.appSelectSyncFrame = null;
    syncAllAppSelects();
  });
}

function enhanceAppSelect(select) {
  if (!select || state.appSelects.has(select) || select.hidden) {
    return;
  }

  select.classList.add("app-select__native");
  select.setAttribute("aria-hidden", "true");
  select.tabIndex = -1;

  const wrapper = document.createElement("div");
  wrapper.className = "app-select";
  wrapper.dataset.appSelectFor = select.id || "";

  const button = document.createElement("button");
  button.className = "app-select__button";
  button.type = "button";
  button.setAttribute("aria-haspopup", "listbox");
  button.setAttribute("aria-expanded", "false");
  const labelText = select.closest(".field")?.querySelector(".field__label")?.textContent?.trim();
  if (labelText) {
    button.setAttribute("aria-label", labelText);
  }

  const value = document.createElement("span");
  value.className = "app-select__value";

  const caret = document.createElement("span");
  caret.className = "app-select__caret";
  caret.setAttribute("aria-hidden", "true");

  const menu = document.createElement("div");
  menu.className = "app-select__menu";
  menu.hidden = true;
  menu.setAttribute("role", "listbox");

  button.append(value, caret);
  wrapper.append(button, menu);
  select.insertAdjacentElement("afterend", wrapper);

  const observer = new MutationObserver(() => syncAppSelect(select));
  observer.observe(select, {
    attributes: true,
    childList: true,
    subtree: true,
    attributeFilter: ["disabled"],
  });

  state.appSelects.set(select, { wrapper, button, value, menu, observer });
  syncAppSelect(select);

  button.addEventListener("click", (event) => {
    event.stopPropagation();
    if (select.disabled) return;
    const willOpen = menu.hidden;
    closeAppSelect();
    wrapper.classList.toggle("app-select--open", willOpen);
    button.setAttribute("aria-expanded", willOpen ? "true" : "false");
    menu.hidden = !willOpen;
  });

  menu.addEventListener("click", (event) => {
    event.stopPropagation();
    if (event.target instanceof Element && event.target.closest("[data-app-select-help]")) {
      return;
    }
    const optionButton =
      event.target instanceof Element ? event.target.closest("[data-app-select-value]") : null;
    if (!optionButton) return;
    select.value = optionButton.dataset.appSelectValue || "";
    select.dispatchEvent(new Event("change", { bubbles: true }));
    closeAppSelect(select);
    syncAppSelect(select);
  });
}

function initAppSelects() {
  document
    .querySelectorAll("select.field__control, select.quick-model-switch__control")
    .forEach((select) => enhanceAppSelect(select));
  queueSyncAppSelects();
}

export {
  appSelectLabel,
  closeAppSelect,
  enhanceAppSelect,
  initAppSelects,
  isTypingTarget,
  queueSyncAppSelects,
  syncAllAppSelects,
  syncAppSelect,
  toggleComposerMenu,
};
