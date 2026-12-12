import { request } from "./api.js";
import { getAsrTranscriptTitle } from "./asr-output.js";
import { clearAsrToolEditor, renderAsrTool, transcriptScopeUrl } from "./asr-tool.js";
import { ASR_TOOL_ORIGIN } from "./constants.js";
import { setFooter, setInlineStatus } from "./notifications.js";
import { els, state } from "./state.js";
import { escapeHtml, formatDateTime, stripRichTextToPlain } from "./text-format.js";

function closeAsrHistoryContextMenu() {
  state.asrHistoryContextMenuTranscriptId = null;
  if (els.asrHistoryContextMenu) {
    els.asrHistoryContextMenu.hidden = true;
  }
}

function openAsrHistoryContextMenu(transcriptId, clientX, clientY) {
  const targetId = Number(transcriptId || 0);
  const transcript = state.asrToolHistory.find((item) => Number(item.id) === targetId);
  if (!transcript || !els.asrHistoryContextMenu) return;
  state.asrHistoryContextMenuTranscriptId = targetId;
  els.asrHistoryContextMenu.hidden = false;

  const rect = els.asrHistoryContextMenu.getBoundingClientRect();
  const margin = 10;
  const left = Math.min(Math.max(margin, clientX), window.innerWidth - rect.width - margin);
  const top = Math.min(Math.max(margin, clientY), window.innerHeight - rect.height - margin);
  els.asrHistoryContextMenu.style.left = `${left}px`;
  els.asrHistoryContextMenu.style.top = `${top}px`;
}

async function loadAsrToolHistory({ silent = false } = {}) {
  if (!state.activeProfileId) {
    state.asrToolHistory = [];
    renderAsrTool();
    return false;
  }

  try {
    const data = await request(
      `/transcripts?profile_id=${encodeURIComponent(state.activeProfileId)}&origin=${encodeURIComponent(ASR_TOOL_ORIGIN)}`,
    );
    state.asrToolHistory = Array.isArray(data?.transcripts) ? data.transcripts : [];
    if (
      state.asrToolSelectedTranscriptId &&
      !state.asrToolHistory.some(
        (item) => Number(item.id) === Number(state.asrToolSelectedTranscriptId),
      )
    ) {
      state.asrToolSelectedTranscriptId = null;
      state.asrToolSelectedTranscript = null;
    }
    renderAsrTool();
    return true;
  } catch (error) {
    state.asrToolHistory = [];
    renderAsrTool();
    if (!silent) {
      setFooter(`Не удалось загрузить историю ASR: ${error.message || error}`, "error");
    }
    return false;
  }
}

function renderAsrToolHistory() {
  if (!els.asrToolHistoryList) return;
  closeAsrHistoryContextMenu();
  if (!state.asrToolHistory.length) {
    els.asrToolHistoryList.innerHTML = '<p class="subtle">История транскрибаций пока пуста.</p>';
    return;
  }

  const selectedId = Number(state.asrToolSelectedTranscriptId || 0);
  const search = String(state.asrToolHistorySearch || "")
    .trim()
    .toLowerCase();
  const visibleHistory = search
    ? state.asrToolHistory.filter((item) => {
        const haystack = [
          item.name,
          item.summary,
          item.content,
          item.language,
          item.labels?.file_name,
        ]
          .filter(Boolean)
          .join("\n")
          .toLowerCase();
        return haystack.includes(search);
      })
    : state.asrToolHistory;
  if (!visibleHistory.length) {
    els.asrToolHistoryList.innerHTML = '<p class="subtle">Ничего не найдено.</p>';
    return;
  }
  const prioritized = selectedId
    ? [
        ...visibleHistory.filter((item) => Number(item.id) === selectedId),
        ...visibleHistory.filter((item) => Number(item.id) !== selectedId),
      ]
    : [...visibleHistory];

  els.asrToolHistoryList.innerHTML = prioritized
    .slice(0, 6)
    .map((item) => {
      const active = Number(item.id) === selectedId ? " tool-history__item--active" : "";
      const meta = [item.language || null, formatDateTime(item.updated_at || item.created_at)]
        .filter(Boolean)
        .join(" • ");
      const title = getAsrTranscriptTitle(item);
      const preview = stripRichTextToPlain(item.summary || item.content || "");
      return `
        <article class="tool-history__item${active}">
          <button class="tool-history__content" type="button" data-asr-history-id="${escapeHtml(item.id)}">
            <span class="tool-history__title">${escapeHtml(title || "Транскрипт")}</span>
            <span class="tool-history__meta">${escapeHtml(meta || "Транскрипт")}</span>
            <span class="tool-history__preview">${escapeHtml(preview || "Нет превью")}</span>
          </button>
          <button class="tool-history__delete" type="button" data-asr-history-delete-id="${escapeHtml(item.id)}" title="Удалить запись" aria-label="Удалить запись">×</button>
        </article>
      `;
    })
    .join("");
}

async function deleteAsrToolTranscript(transcriptId, { clearIfSelected = false } = {}) {
  const targetId = Number(transcriptId || 0);
  if (!Number.isFinite(targetId) || targetId <= 0) return;
  if (!window.confirm("Удалить выбранную запись транскрибации?")) return;

  try {
    await request(transcriptScopeUrl(targetId), { method: "DELETE" });
    if (clearIfSelected || Number(state.asrToolSelectedTranscriptId || 0) === targetId) {
      clearAsrToolEditor();
    }
    await loadAsrToolHistory({ silent: true });
    setFooter("Запись ASR удалена.", "success");
  } catch (error) {
    setInlineStatus(
      els.asrToolStatus,
      `Не удалось удалить запись: ${error.message || error}`,
      "error",
    );
    setFooter(`Не удалось удалить запись ASR: ${error.message || error}`, "error");
  }
}

async function clearAsrToolHistory() {
  if (!state.activeProfileId || !state.asrToolHistory.length) {
    setInlineStatus(els.asrToolStatus, "История ASR Studio уже пуста.", "warning");
    return;
  }
  if (!window.confirm("Удалить все записи из ASR Studio?")) return;

  try {
    const result = await request(
      `/transcripts?profile_id=${encodeURIComponent(state.activeProfileId)}&origin=${encodeURIComponent(ASR_TOOL_ORIGIN)}`,
      { method: "DELETE" },
    );
    clearAsrToolEditor();
    await loadAsrToolHistory({ silent: true });
    setInlineStatus(
      els.asrToolStatus,
      Number(result?.deleted || 0) > 0
        ? `История ASR очищена. Удалено записей: ${result.deleted}.`
        : "История ASR очищена.",
      "success",
    );
    setFooter("История ASR очищена.", "success");
  } catch (error) {
    setInlineStatus(
      els.asrToolStatus,
      `Не удалось очистить историю: ${error.message || error}`,
      "error",
    );
    setFooter(`Не удалось очистить историю ASR: ${error.message || error}`, "error");
  }
}

async function renameAsrToolTranscriptById(transcriptId) {
  const targetId = Number(transcriptId || 0);
  if (!Number.isFinite(targetId) || targetId <= 0) return;
  const transcript =
    state.asrToolHistory.find((item) => Number(item.id) === targetId) ||
    (state.asrToolSelectedTranscript && Number(state.asrToolSelectedTranscript.id) === targetId
      ? state.asrToolSelectedTranscript
      : null);
  if (!transcript) return;

  const currentTitle = getAsrTranscriptTitle(transcript);
  const nextTitle = window.prompt("Новое название транскрибации", currentTitle);
  if (nextTitle === null) return;
  const title = nextTitle.trim();
  if (!title) {
    setFooter("Название транскрибации не может быть пустым.", "warning");
    return;
  }
  if (title === currentTitle) return;

  try {
    const updated = await request(transcriptScopeUrl(targetId, "", transcript), {
      method: "PATCH",
      body: { name: title },
    });
    state.asrToolHistory = state.asrToolHistory.map((item) =>
      Number(item.id) === targetId ? { ...item, ...updated } : item,
    );
    if (Number(state.asrToolSelectedTranscriptId || 0) === targetId) {
      state.asrToolSelectedTranscript = { ...(state.asrToolSelectedTranscript || {}), ...updated };
    }
    renderAsrTool();
    setFooter("Транскрибация переименована.", "success");
  } catch (error) {
    setFooter(`Не удалось переименовать транскрибацию: ${error.message || error}`, "error");
  }
}

export {
  clearAsrToolHistory,
  closeAsrHistoryContextMenu,
  deleteAsrToolTranscript,
  loadAsrToolHistory,
  openAsrHistoryContextMenu,
  renameAsrToolTranscriptById,
  renderAsrToolHistory,
};
