// Shared Ollama inventory metadata and status; storage is common to LLM and Vision.
import { escapeHtml } from "./text-format.js";

function getModelId(item) {
  return String(item?.id || item?.name || "").trim();
}

function getModelTitle(item) {
  const id = getModelId(item);
  return String(item?.title || item?.label || id).trim();
}

function getModelDescription(item) {
  return String(item?.description || "").trim();
}

function isRuntimeModelInstalled(item, installedByName = null) {
  const id = getModelId(item);
  return Boolean(
    item?.runtime_installed || item?.installed || (installedByName && installedByName.has(id)),
  );
}

function getRuntimeModelState(item, installedByName = null) {
  // eslint-disable-next-line no-unused-vars -- Preserve existing behavior during module extraction.
  const id = getModelId(item);
  const installed = isRuntimeModelInstalled(item, installedByName);
  if (item?.downloading) return "downloading";
  if (item?.active) return "active";
  if (installed) return "installed";
  if (item?.partial) return "partial";
  if (item?.configured) return "configured";
  return "missing";
}

function getRuntimeModelStatusLabel(item, installedByName = null) {
  const stateName = getRuntimeModelState(item, installedByName);
  return (
    item?.status_label ||
    {
      active: "Активна",
      installed: "Установлена",
      downloading: "Загружается",
      partial: "Недокачана",
      configured: "Не установлена",
      missing: "Отсутствует",
    }[stateName] ||
    stateName
  );
}

function getModelActionLabel(item, installedByName = null) {
  if (isRuntimeModelInstalled(item, installedByName)) return "Выбрать";
  if (item?.partial) return "Продолжить загрузку";
  return "Скачать / докачать";
}

function getModelTooltip(item, { short = false } = {}) {
  const id = getModelId(item);
  const title = getModelTitle(item);
  const description = getModelDescription(item);
  if (short) {
    return description || `${item?.category || "model"} • ${item?.weight || "unknown"}`;
  }
  return [
    title,
    `ID: ${id}`,
    `Категория: ${item?.category || "-"}`,
    `Вес: ${item?.weight || "-"}`,
    `Рекомендована: ${item?.recommended ? "да" : "нет"}`,
    `Экспериментальная: ${item?.experimental ? "да" : "нет"}`,
    description,
  ]
    .filter(Boolean)
    .join("\n");
}

function renderModelInfoIcon(item, className = "model-info-button") {
  const tooltip = getModelTooltip(item);
  return `<span class="${escapeHtml(className)}" role="img" aria-label="${escapeHtml(tooltip)}" data-tooltip="${escapeHtml(tooltip)}" data-model-help>?</span>`;
}

export {
  getModelId,
  getModelTitle,
  getModelDescription,
  isRuntimeModelInstalled,
  getRuntimeModelState,
  getRuntimeModelStatusLabel,
  getModelActionLabel,
  getModelTooltip,
  renderModelInfoIcon,
};
