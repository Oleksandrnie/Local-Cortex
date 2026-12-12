import { request } from "./api.js";
import { isAbortError } from "./chat-tasks.js";
import { updateSendButtonState } from "./composer.js";
import { CHAT_IMAGE_EXTENSIONS, CHAT_IMAGE_MIME_TYPES } from "./constants.js";
import { fileExtension } from "./file-drop.js";
import { setFooter, showToast } from "./notifications.js";
import { activeChatImageSettings } from "./profile-preferences.js";
import { els, state } from "./state.js";
import { formatBytes } from "./text-format.js";

function isSupportedChatImage(file) {
  const mimeType = String(file?.type || "")
    .trim()
    .toLowerCase();
  const extension = fileExtension(file?.name || "");
  return CHAT_IMAGE_MIME_TYPES.has(mimeType) || (!mimeType && CHAT_IMAGE_EXTENSIONS.has(extension));
}

function formatChatAttachmentBytes(value) {
  const bytes = Number(value || 0);
  if (!Number.isFinite(bytes) || bytes <= 0) return "";
  if (bytes < 1024 * 1024) {
    return `${Math.max(1, Math.ceil(bytes / 1024))} KB`;
  }
  return formatBytes(bytes);
}

function chatAttachmentStatusText(item) {
  if (item.status === "queued") return "Ожидает загрузки";
  if (item.status === "uploading") return "Загрузка…";
  if (item.status === "ready") {
    const size = formatChatAttachmentBytes(item.server?.size_bytes || item.file?.size);
    return size ? `Готово • ${size}` : "Готово";
  }
  if (item.status === "error") return item.error || "Не удалось загрузить";
  return "Подготовка…";
}

function renderChatAttachments() {
  if (!els.composerAttachments) return;
  els.composerAttachments.replaceChildren();
  els.composerAttachments.hidden = state.chatAttachments.length === 0;

  state.chatAttachments.forEach((item) => {
    const card = document.createElement("article");
    card.className = "composer-attachment";
    card.dataset.status = item.status;
    card.setAttribute("role", "listitem");

    const preview = document.createElement("img");
    preview.className = "composer-attachment__preview";
    preview.src = item.previewUrl || item.server?.thumbnail_url || "";
    preview.alt = "";

    const body = document.createElement("div");
    body.className = "composer-attachment__body";
    const name = document.createElement("span");
    name.className = "composer-attachment__name";
    name.textContent = item.file?.name || item.server?.original_name || "Изображение";
    name.title = name.textContent;
    const status = document.createElement("span");
    status.className = "composer-attachment__status";
    status.textContent = chatAttachmentStatusText(item);
    status.title = status.textContent;
    body.append(name, status);

    const remove = document.createElement("button");
    remove.className = "composer-attachment__remove";
    remove.type = "button";
    remove.dataset.chatAttachmentRemove = item.localId;
    remove.setAttribute("aria-label", `Удалить изображение ${name.textContent}`);
    remove.title = "Удалить изображение";
    remove.textContent = "×";
    remove.disabled = state.isSending;

    card.append(preview, body, remove);
    els.composerAttachments.append(card);
  });
  updateSendButtonState();
}

function releaseChatAttachmentPreview(item) {
  if (!item?.previewIsObjectUrl || !item.previewUrl) return;
  URL.revokeObjectURL(item.previewUrl);
  item.previewIsObjectUrl = false;
}

async function uploadChatAttachment(item) {
  if (!item || !state.chatAttachments.some((candidate) => candidate.localId === item.localId))
    return;
  item.status = "uploading";
  const controller = new AbortController();
  item.controller = controller;
  renderChatAttachments();

  const formData = new FormData();
  formData.append("file", item.file, item.file.name || "clipboard-image");
  formData.append("profile_id", String(item.profileId));
  if (item.sessionId) {
    formData.append("session_id", item.sessionId);
  }

  try {
    const serverAttachment = await request("/chat/attachments", {
      method: "POST",
      body: formData,
      signal: controller.signal,
    });
    const current = state.chatAttachments.find((candidate) => candidate.localId === item.localId);
    if (!current || current.profileId !== state.activeProfileId) {
      await request(serverAttachment.media_url, { method: "DELETE" }).catch(() => {});
      return;
    }
    releaseChatAttachmentPreview(current);
    current.previewUrl = serverAttachment.thumbnail_url;
    current.server = serverAttachment;
    current.status = "ready";
    current.error = "";
  } catch (error) {
    const current = state.chatAttachments.find((candidate) => candidate.localId === item.localId);
    if (!current || isAbortError(error)) return;
    current.status = "error";
    current.error = error?.message || "Не удалось загрузить изображение";
    setFooter(`Изображение не загружено: ${current.error}`, "error");
  } finally {
    const current = state.chatAttachments.find((candidate) => candidate.localId === item.localId);
    if (current) {
      current.controller = null;
      renderChatAttachments();
    }
  }
}

async function addChatImageFiles(fileList) {
  const files = Array.from(fileList || []);
  if (!files.length) return;
  if (!state.activeProfileId) {
    showToast("Сначала выберите профиль.", "warning");
    return;
  }

  const settings = activeChatImageSettings();
  if (!settings.enabled) {
    showToast("Изображения в чате отключены в настройках профиля.", "warning");
    return;
  }

  const accepted = [];
  let totalBytes = state.chatAttachments.reduce(
    (sum, item) => sum + Number(item.file?.size || item.server?.size_bytes || 0),
    0,
  );
  let availableSlots = Math.max(0, settings.maxImages - state.chatAttachments.length);
  for (const file of files) {
    if (!availableSlots) {
      showToast(`Можно прикрепить не больше ${settings.maxImages} изображений.`, "warning");
      break;
    }
    if (!isSupportedChatImage(file)) {
      showToast(`${file.name || "Файл"}: поддерживаются только PNG, JPEG и WebP.`, "warning");
      continue;
    }
    if (Number(file.size || 0) > settings.maxFileBytes) {
      showToast(
        `${file.name || "Файл"} превышает лимит ${formatBytes(settings.maxFileBytes)}.`,
        "warning",
      );
      continue;
    }
    if (totalBytes + Number(file.size || 0) > settings.maxTotalBytes) {
      showToast(
        `Общий размер изображений превышает ${formatBytes(settings.maxTotalBytes)}.`,
        "warning",
      );
      break;
    }

    const item = {
      localId:
        globalThis.crypto?.randomUUID?.() ||
        `chat-image-${Date.now()}-${Math.random().toString(16).slice(2)}`,
      profileId: state.activeProfileId,
      sessionId: state.currentSessionId,
      file,
      previewUrl: URL.createObjectURL(file),
      previewIsObjectUrl: true,
      status: "queued",
      error: "",
      server: null,
      controller: null,
    };
    state.chatAttachments.push(item);
    accepted.push(item);
    totalBytes += Number(file.size || 0);
    availableSlots -= 1;
  }

  renderChatAttachments();
  await Promise.all(accepted.map((item) => uploadChatAttachment(item)));
}

async function removeChatAttachment(localId, { deleteRemote = true } = {}) {
  const index = state.chatAttachments.findIndex((item) => item.localId === localId);
  if (index < 0) return;
  const [item] = state.chatAttachments.splice(index, 1);
  item.controller?.abort();
  releaseChatAttachmentPreview(item);
  renderChatAttachments();
  if (deleteRemote && item.server?.media_url) {
    try {
      await request(item.server.media_url, { method: "DELETE" });
    } catch (error) {
      setFooter(`Не удалось удалить изображение из кэша: ${error.message || error}`, "error");
    }
  }
}

async function clearChatAttachments({ deleteRemote = true } = {}) {
  const items = [...state.chatAttachments];
  state.chatAttachments = [];
  items.forEach((item) => {
    item.controller?.abort();
    releaseChatAttachmentPreview(item);
  });
  renderChatAttachments();
  if (deleteRemote) {
    await Promise.all(
      items.map((item) =>
        item.server?.media_url
          ? request(item.server.media_url, { method: "DELETE" }).catch(() => {})
          : Promise.resolve(),
      ),
    );
  }
}

export {
  addChatImageFiles,
  chatAttachmentStatusText,
  clearChatAttachments,
  formatChatAttachmentBytes,
  isSupportedChatImage,
  releaseChatAttachmentPreview,
  removeChatAttachment,
  renderChatAttachments,
  uploadChatAttachment,
};
