import { STORAGE_KEYS } from "./constants.js";
import { els, state } from "./state.js";
import { readStored, writeStored } from "./storage.js";

function normalizeTheme(value) {
  return value === "light" ? "light" : "dark";
}

function renderThemeToggle() {
  if (!els.themeToggleButton) return;
  const isLight = state.theme === "light";
  els.themeToggleButton.classList.toggle("theme-toggle-button--light", isLight);
  els.themeToggleButton.classList.toggle("theme-toggle-button--dark", !isLight);
  els.themeToggleButton.setAttribute("aria-pressed", isLight ? "true" : "false");
  els.themeToggleButton.setAttribute(
    "aria-label",
    isLight ? "Включить тёмную тему" : "Включить светлую тему",
  );
  els.themeToggleButton.title = isLight ? "Светлая тема включена" : "Тёмная тема включена";
}

function applyTheme(theme, { persist = true } = {}) {
  state.theme = normalizeTheme(theme);
  document.body.classList.toggle("theme-light", state.theme === "light");
  document.body.classList.toggle("theme-dark", state.theme !== "light");
  document.documentElement.style.colorScheme = state.theme === "light" ? "light" : "dark";
  if (persist) {
    writeStored(STORAGE_KEYS.theme, state.theme);
  }
  renderThemeToggle();
}

function initTheme() {
  applyTheme(readStored(STORAGE_KEYS.theme, "dark"), { persist: false });
}

function toggleTheme() {
  applyTheme(state.theme === "light" ? "dark" : "light");
}

export { applyTheme, initTheme, normalizeTheme, renderThemeToggle, toggleTheme };
