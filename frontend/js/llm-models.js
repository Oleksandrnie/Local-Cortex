// Text/chat selection excludes the separately managed Vision catalog.
import { buildSelectableChatModels } from "./chat_model_catalog.mjs";
import { AUTO_MODEL_ID } from "./constants.js";
import { thinkingMetadata } from "./model_thinking.mjs";
import { getModelId } from "./model-runtime.js";
import { getActiveProfilePreferences } from "./profile-preferences.js";
import { state } from "./state.js";
import { getVisionModels } from "./vision-models.js";

function getCatalogModels() {
  return (Array.isArray(state.recommendedModels) ? state.recommendedModels : []).filter((item) =>
    getModelId(item),
  );
}

function getUtilityModels() {
  return (Array.isArray(state.utilityModels) ? state.utilityModels : []).filter((item) =>
    getModelId(item),
  );
}

function getSelectableChatModels() {
  return buildSelectableChatModels(
    getCatalogModels(),
    [...getUtilityModels(), ...getVisionModels()],
    state.installedModels,
  );
}

function getCatalogItemById(modelName) {
  const target = String(modelName || "").trim();
  return (
    [...getCatalogModels(), ...getUtilityModels()].find((item) => getModelId(item) === target) ||
    null
  );
}

function getModelThinkingMetadata(modelName) {
  const target = String(modelName || "").trim();
  if (target === AUTO_MODEL_ID) return { values: [true, false], default: null };
  const installed = (state.installedModels || []).find((item) => getModelId(item) === target);
  return thinkingMetadata(installed || getCatalogItemById(target));
}

function modelSupportsThinking(modelName) {
  return Boolean(getModelThinkingMetadata(modelName));
}

function shouldShowThinkingToggleForModel(modelName) {
  const target = String(modelName || "").trim();
  if (!modelSupportsThinking(target)) return false;
  if (target !== AUTO_MODEL_ID) return true;
  const settings = getActiveProfilePreferences()?.settings || {};
  return Boolean(settings.show_router_thinking_toggle);
}

function normalizeOllamaThink(value, fallback = "auto") {
  const normalized = String(value ?? "")
    .trim()
    .toLowerCase();
  if (normalized === "auto") return "auto";
  if (["on", "true", "1", "yes", "think"].includes(normalized)) return "on";
  if (["off", "false", "0", "no", "nothink"].includes(normalized)) return "off";
  return fallback;
}

export {
  getCatalogModels,
  getUtilityModels,
  getSelectableChatModels,
  getCatalogItemById,
  getModelThinkingMetadata,
  modelSupportsThinking,
  shouldShowThinkingToggleForModel,
  normalizeOllamaThink,
};
