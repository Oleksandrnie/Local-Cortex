import { request } from "../api.js";
import {
  renderChatModelNotice,
  syncKnowledgeSearchControl,
  updateSendButtonState,
} from "../composer.js";
import { knowledgeSearchWaitSeconds } from "../diagnostics.js";
import { cancelKnowledgeSearch } from "../knowledge-search.js";
import { setFooter } from "../notifications.js";
import { loadEmbeddingSetup, loadRagStatus, openRagQuickMenu, runEmbeddingSetup } from "../rag.js";
import { els, state } from "../state.js";
import { writeStored } from "../storage.js";

function bindKnowledgeEvents() {
  const searchWaitInput = document.getElementById("knowledgeSearchWaitSeconds");
  if (searchWaitInput) {
    searchWaitInput.value = String(knowledgeSearchWaitSeconds());
    searchWaitInput.addEventListener("change", () => {
      if (!searchWaitInput.checkValidity() || !searchWaitInput.value) {
        searchWaitInput.reportValidity();
        searchWaitInput.value = String(knowledgeSearchWaitSeconds());
        return;
      }
      writeStored("localcortex.knowledgeSearchWaitSeconds", searchWaitInput.value);
    });
  }
  els.knowledgeSearchToggle?.addEventListener("change", () => {
    if (state.isSending && !state.knowledgeSearchRequest) {
      setFooter("Сначала остановите текущий ответ, затем переключите режим.", "warning");
      syncKnowledgeSearchControl();
      return;
    }
    const nextMode = Boolean(els.knowledgeSearchToggle.checked);
    cancelKnowledgeSearch({ silent: true });
    state.knowledgeSearchMode = nextMode;
    els.knowledgeSearchStatus.textContent = state.knowledgeSearchMode
      ? "План → поиск → цитаты"
      : "";
    if (state.knowledgeSearchMode && state.chatAttachments.length) {
      setFooter(
        "Поиск принимает текст. Уберите изображения из поля ввода или отключите поиск.",
        "warning",
      );
    }
    updateSendButtonState();
    renderChatModelNotice();
  });
  els.knowledgeSearchIndicator?.addEventListener("click", () => {
    openRagQuickMenu();
    window.setTimeout(() => els.knowledgeSearchToggle?.focus(), 0);
  });
  els.embeddingSetupAction?.addEventListener("click", () => void runEmbeddingSetup());
  els.embeddingSetupRefresh?.addEventListener(
    "click",
    () => void loadEmbeddingSetup({ notify: true }),
  );
  els.embeddingSetupCancel?.addEventListener("click", async () => {
    const taskId = state.embeddingSetup?.download?.task_id;
    if (!taskId) return;
    try {
      await request(`/models/pull/${encodeURIComponent(taskId)}/cancel`, {
        method: "POST",
        body: {},
      });
      await loadEmbeddingSetup();
    } catch {
      setFooter("Не удалось отменить загрузку модели.", "error");
    }
  });
  els.embeddingSetupLexical?.addEventListener("click", async () => {
    const profileId = state.activeProfileId;
    if (!profileId) return;
    try {
      await request(`/rag/embedding-setup/lexical?profile_id=${encodeURIComponent(profileId)}`, {
        method: "POST",
        body: {},
      });
      if (Number(state.activeProfileId) === Number(profileId)) await loadRagStatus();
    } catch (error) {
      setFooter(`Не удалось переключить индекс: ${error.message || error}`, "error");
    }
  });
}

export { bindKnowledgeEvents };
