import { request } from "./api.js";
import { loadAsrToolHistory } from "./asr-history.js";
import { refreshAsrPipelineSettings } from "./asr-settings.js";
import { clearChatAttachments } from "./chat-attachments.js";
import { CREATE_PROFILE_VALUE, STORAGE_KEYS } from "./constants.js";
import { cancelKnowledgeSearch } from "./knowledge-search.js";
import { refreshModelSettings } from "./model-settings.js";
import { setFooter, setInlineStatus } from "./notifications.js";
import {
  applyActiveProfilePreferences,
  getActiveProfile,
  replaceProfileState,
} from "./profile-preferences.js";
import { loadRagStatus } from "./rag.js";
import { queueSyncAppSelects } from "./select-controls.js";
import { loadSessions } from "./sessions.js";
import { els, runtimeControllers, state } from "./state.js";
import { readStored, writeStored } from "./storage.js";
import { escapeHtml } from "./text-format.js";

function renderProfileOptions() {
  if (!els.profileSelect) return;
  if (!state.profiles.length) {
    els.profileSelect.innerHTML = '<option value="">Нет профилей</option>';
    els.profileSelect.disabled = true;
    if (els.profileField) {
      els.profileField.hidden = false;
    }
    queueSyncAppSelects();
    return;
  }

  els.profileSelect.disabled = false;
  els.profileSelect.innerHTML = state.profiles
    .map((profile) => `<option value="${profile.id}">${escapeHtml(profile.name)}</option>`)
    .join("");

  if (state.activeProfileId) {
    els.profileSelect.value = String(state.activeProfileId);
  }

  if (els.profileField) {
    els.profileField.hidden = false;
  }
  queueSyncAppSelects();
}

function enterProfileCreateMode() {
  state.profileManagementMode = "create";
  if (els.profileNameInput) {
    els.profileNameInput.value = "";
  }
  if (els.profileDescriptionInput) {
    els.profileDescriptionInput.value = "";
  }
  if (els.profileSystemPromptInput) {
    els.profileSystemPromptInput.value = "";
  }
  renderProfileManagement();
}

function renderProfileManagement() {
  const activeProfile = getActiveProfile();
  const isCreateMode = state.profileManagementMode === "create";
  if (els.activeProfileSummary) {
    els.activeProfileSummary.textContent = isCreateMode
      ? "Создание нового профиля"
      : activeProfile?.name || "Не выбран";
  }
  if (els.profileManagementSelect) {
    const options = state.profiles
      .map((profile) => `<option value="${profile.id}">${escapeHtml(profile.name)}</option>`)
      .join("");
    els.profileManagementSelect.innerHTML = `<option value="${CREATE_PROFILE_VALUE}">Создать новый профиль</option>${options}`;
    els.profileManagementSelect.value = isCreateMode
      ? CREATE_PROFILE_VALUE
      : String(state.activeProfileId || "");
  }
  if (els.profileNameField) {
    els.profileNameField.hidden = !isCreateMode;
  }
  if (els.profileDescriptionInput) {
    if (!isCreateMode && document.activeElement !== els.profileDescriptionInput) {
      els.profileDescriptionInput.value = activeProfile?.description || "";
    }
    els.profileDescriptionInput.disabled = !isCreateMode && !activeProfile;
  }
  if (els.profileSystemPromptInput) {
    const prompt = isCreateMode ? "" : activeProfile?.preferences?.chat?.system_prompt || "";
    if (!isCreateMode && document.activeElement !== els.profileSystemPromptInput) {
      els.profileSystemPromptInput.value = prompt;
    }
    els.profileSystemPromptInput.disabled = !isCreateMode && !activeProfile;
  }
  if (els.createProfileButton) {
    els.createProfileButton.hidden = !isCreateMode;
    els.createProfileButton.disabled = !isCreateMode || !(els.profileNameInput?.value || "").trim();
  }
  if (els.saveProfileSystemPromptButton) {
    els.saveProfileSystemPromptButton.hidden = isCreateMode;
    els.saveProfileSystemPromptButton.disabled = isCreateMode || !activeProfile;
  }
  if (els.deleteProfileButton) {
    els.deleteProfileButton.hidden = isCreateMode;
    els.deleteProfileButton.disabled = isCreateMode || !activeProfile || state.profiles.length <= 1;
  }
  queueSyncAppSelects();
}

async function setActiveProfile(profileId, { preferredSessionId = null } = {}) {
  if (state.knowledgeSearchRequest && String(state.activeProfileId) !== String(profileId)) {
    cancelKnowledgeSearch({ silent: true });
  }
  if (
    state.activeProfileId &&
    state.activeProfileId !== (profileId || null) &&
    state.chatAttachments.length
  ) {
    await clearChatAttachments({ deleteRemote: true });
  }
  if (state.activeProfileId !== (profileId || null)) {
    state.autoScrollPinned = true;
    state.messageScrollLastTop = 0;
    state.messageScrollRevision = (state.messageScrollRevision || 0) + 1;
  }
  state.activeProfileId = profileId || null;
  runtimeControllers.mcpSettings?.refreshProfile();
  state.profileManagementMode = "edit";
  writeStored(STORAGE_KEYS.activeProfileId, state.activeProfileId || "");
  state.asrToolSelectedTranscriptId = null;
  state.asrToolSelectedTranscript = null;
  state.asrToolHistory = [];
  state.ragStatus = null;
  applyActiveProfilePreferences();
  renderProfileOptions();
  renderProfileManagement();
  await loadSessions({ preferredSessionId });
  await loadAsrToolHistory({ silent: true });
  await loadRagStatus({ silent: true });
  await refreshModelSettings({ silent: true });
  await refreshAsrPipelineSettings({ silent: true });
}

async function loadProfiles() {
  try {
    const data = await request("/profiles");
    state.profiles = Array.isArray(data?.profiles) ? data.profiles : [];
    renderProfileOptions();
    renderProfileManagement();

    const stored = Number(readStored(STORAGE_KEYS.activeProfileId, ""));
    const preferred =
      state.profiles.find((item) => item.id === stored)?.id || state.profiles[0]?.id || null;
    if (preferred) {
      await setActiveProfile(preferred);
    }
  } catch (error) {
    setFooter(`Не удалось загрузить профили: ${error.message || error}`, "error");
  }
}

async function saveProfileSystemPromptFlow() {
  if (!state.activeProfileId) {
    setInlineStatus(els.profileStatus, "Сначала выберите профиль.", "warning");
    return;
  }
  if (state.profileManagementMode === "create") {
    setInlineStatus(
      els.profileStatus,
      "Сначала создайте профиль или выберите существующий.",
      "warning",
    );
    return;
  }
  const systemPrompt = String(els.profileSystemPromptInput?.value || "").trim();
  const description = String(els.profileDescriptionInput?.value || "").trim();
  try {
    const updatedProfile = await request(`/profiles/${encodeURIComponent(state.activeProfileId)}`, {
      method: "PATCH",
      body: {
        description: description || null,
        system_prompt: systemPrompt,
      },
    });
    replaceProfileState(updatedProfile);
    renderProfileOptions();
    renderProfileManagement();
    applyActiveProfilePreferences();
    setInlineStatus(els.profileStatus, "Профиль сохранён.", "success");
  } catch (error) {
    setInlineStatus(
      els.profileStatus,
      `Не удалось сохранить профиль: ${error.message || error}`,
      "error",
    );
  }
}

async function createProfileFlow() {
  if (state.profileManagementMode !== "create") {
    enterProfileCreateMode();
    return;
  }
  const name = (els.profileNameInput?.value || "").trim();
  const description = (els.profileDescriptionInput?.value || "").trim();
  const systemPrompt = (els.profileSystemPromptInput?.value || "").trim();
  if (!name) {
    setInlineStatus(els.profileStatus, "Введите название профиля.", "warning");
    renderProfileManagement();
    return;
  }

  try {
    const profile = await request("/profiles", {
      method: "POST",
      body: {
        name,
        description: description || null,
        system_prompt: systemPrompt || null,
      },
    });
    state.profiles = [...state.profiles, profile];
    state.profileManagementMode = "edit";
    await setActiveProfile(profile.id);
    setInlineStatus(els.profileStatus, `Профиль «${profile.name}» создан.`, "success");
  } catch (error) {
    setInlineStatus(
      els.profileStatus,
      `Не удалось создать профиль: ${error.message || error}`,
      "error",
    );
  }
}

async function deleteCurrentProfileFlow() {
  const profile = getActiveProfile();
  if (!profile) {
    setInlineStatus(els.profileStatus, "Нет активного профиля.", "warning");
    return;
  }
  if (!window.confirm(`Удалить профиль «${profile.name}» и все его данные?`)) return;

  try {
    await request(`/profiles/${encodeURIComponent(profile.id)}`, { method: "DELETE" });
    setInlineStatus(els.profileStatus, "Профиль удалён.", "warning");
    await loadProfiles();
  } catch (error) {
    setInlineStatus(
      els.profileStatus,
      `Не удалось удалить профиль: ${error.message || error}`,
      "error",
    );
  }
}

export {
  createProfileFlow,
  deleteCurrentProfileFlow,
  enterProfileCreateMode,
  loadProfiles,
  renderProfileManagement,
  renderProfileOptions,
  saveProfileSystemPromptFlow,
  setActiveProfile,
};
