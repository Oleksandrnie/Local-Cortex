import { openAsrTool, runAsrToolTranscription } from "./asr-tool.js";
import { addChatImageFiles } from "./chat-attachments.js";
import { IMAGE_FILE_EXTENSIONS, MEDIA_FILE_EXTENSIONS } from "./constants.js";
import { openConfirmDialog, showToast } from "./notifications.js";
import { els, state } from "./state.js";

function hasDirectoryInDataTransfer(dataTransfer) {
  const items = Array.from(dataTransfer?.items || []);
  return items.some((item) => {
    if (typeof item?.webkitGetAsEntry !== "function") return false;
    try {
      return Boolean(item.webkitGetAsEntry()?.isDirectory);
    } catch {
      return false;
    }
  });
}

function isFileDragEvent(event) {
  const types = Array.from(event?.dataTransfer?.types || []);
  return types.includes("Files");
}

function fileExtension(name = "") {
  const trimmed = String(name || "")
    .trim()
    .toLowerCase();
  const index = trimmed.lastIndexOf(".");
  return index >= 0 ? trimmed.slice(index + 1) : "";
}

function classifyFileKind(file) {
  const mimeType = String(file?.type || "").toLowerCase();
  const ext = fileExtension(file?.name || "");
  if (mimeType.startsWith("image/") || IMAGE_FILE_EXTENSIONS.has(ext)) {
    return "image";
  }
  if (
    mimeType.startsWith("audio/") ||
    mimeType.startsWith("video/") ||
    MEDIA_FILE_EXTENSIONS.has(ext)
  ) {
    return "media";
  }
  return "other";
}

function classifyDraggedPayload(dataTransfer) {
  if (!dataTransfer) return "none";
  if (hasDirectoryInDataTransfer(dataTransfer)) return "directory";

  const files = Array.from(dataTransfer.files || []);
  if (files.length > 1) {
    return files.every((file) => classifyFileKind(file) === "image") ? "images" : "multiple";
  }
  if (files.length === 1) return classifyFileKind(files[0]);

  const fileItems = Array.from(dataTransfer.items || []).filter((item) => item.kind === "file");
  if (fileItems.length > 1) {
    return fileItems.every((item) =>
      String(item?.type || "")
        .toLowerCase()
        .startsWith("image/"),
    )
      ? "images"
      : "multiple";
  }
  if (!fileItems.length) return "none";
  const mimeType = String(fileItems[0]?.type || "").toLowerCase();
  if (mimeType.startsWith("image/")) return "image";
  if (mimeType.startsWith("audio/") || mimeType.startsWith("video/")) return "media";
  return "other";
}

function extractDroppedFile(dataTransfer) {
  if (!dataTransfer) {
    return { error: "unsupported" };
  }
  if (hasDirectoryInDataTransfer(dataTransfer)) {
    return { error: "unsupported" };
  }
  const files = Array.from(dataTransfer.files || []);
  if (files.length > 1) {
    return { error: "multiple" };
  }
  if (!files.length) {
    return { error: "unsupported" };
  }
  return { file: files[0] };
}

function getDropOverlayContent(zone, payloadKind) {
  if (zone === "chat") {
    if (payloadKind === "image" || payloadKind === "images") {
      return {
        tone: "accent",
        title:
          payloadKind === "images" ? "Добавить изображения в чат" : "Добавить изображение в чат",
        meta: "PNG, JPEG и WebP будут загружены локально и появятся над полем ввода.",
      };
    }
    if (payloadKind === "media") {
      return {
        tone: "accent",
        title: "Отпустите аудио или видео",
        meta: "После подтверждения файл откроется в ASR Studio для транскрибации.",
      };
    }
  }

  if (zone === "asr" && payloadKind === "media") {
    return {
      tone: "accent",
      title: "Отпустите файл для ASR Studio",
      meta: "После подтверждения будет запущена отдельная транскрибация.",
    };
  }

  if (payloadKind === "multiple") {
    return {
      tone: "warning",
      title: "Нельзя смешивать типы файлов",
      meta: "Перетащите несколько изображений либо один аудио/видеофайл.",
    };
  }

  return zone === "asr"
    ? {
        tone: "warning",
        title: "ASR Studio принимает только аудио и видео",
        meta: "Изображения и остальные типы файлов здесь пока не поддерживаются.",
      }
    : {
        tone: "warning",
        title: "Этот тип файла пока не поддерживается",
        meta: "Сейчас drag and drop в чате работает только для изображений, аудио и видео.",
      };
}

function renderDropOverlay(zone, payloadKind) {
  const overlay = zone === "asr" ? els.asrToolDropOverlay : els.chatDropOverlay;
  const title = zone === "asr" ? els.asrToolDropOverlayTitle : els.chatDropOverlayTitle;
  const meta = zone === "asr" ? els.asrToolDropOverlayMeta : els.chatDropOverlayMeta;
  if (!overlay || !title || !meta) return;
  const content = getDropOverlayContent(zone, payloadKind);
  overlay.dataset.tone = content.tone || "accent";
  title.textContent = content.title;
  meta.textContent = content.meta;
  overlay.hidden = false;
}

function clearDropOverlay(zone) {
  const overlay = zone === "asr" ? els.asrToolDropOverlay : els.chatDropOverlay;
  if (overlay) {
    overlay.hidden = true;
    delete overlay.dataset.tone;
  }
  if (zone === "asr") {
    state.asrToolDropDepth = 0;
  } else {
    state.chatDropDepth = 0;
  }
}

function clearAllDropOverlays() {
  clearDropOverlay("chat");
  clearDropOverlay("asr");
}

function handleDropZoneDragEnter(event, zone) {
  if (!isFileDragEvent(event)) return;
  event.preventDefault();
  if (zone === "asr") {
    state.asrToolDropDepth += 1;
  } else {
    state.chatDropDepth += 1;
  }
  renderDropOverlay(zone, classifyDraggedPayload(event.dataTransfer));
}

function handleDropZoneDragOver(event, zone) {
  if (!isFileDragEvent(event)) return;
  event.preventDefault();
  if (event.dataTransfer) {
    event.dataTransfer.dropEffect = "copy";
  }
  renderDropOverlay(zone, classifyDraggedPayload(event.dataTransfer));
}

function handleDropZoneDragLeave(event, zone) {
  if (!isFileDragEvent(event)) return;
  event.preventDefault();
  if (zone === "asr") {
    state.asrToolDropDepth = Math.max(0, state.asrToolDropDepth - 1);
    if (!state.asrToolDropDepth) {
      clearDropOverlay("asr");
    }
    return;
  }
  state.chatDropDepth = Math.max(0, state.chatDropDepth - 1);
  if (!state.chatDropDepth) {
    clearDropOverlay("chat");
  }
}

async function handleChatDroppedFile(file) {
  const fileKind = classifyFileKind(file);
  if (fileKind === "image") {
    await addChatImageFiles([file]);
    return;
  }

  if (fileKind === "media") {
    const approved = await openConfirmDialog({
      eyebrow: "Drag & Drop",
      title: "Открыть ASR Studio",
      message: "Для аудио и видео сейчас доступна только транскрибация в ASR Studio.",
      confirmLabel: "Открыть ASR Studio",
      cancelLabel: "Отмена",
      returnFocus: els.promptInput,
    });
    if (!approved) {
      showToast("Действие отменено пользователем.", "warning");
      return;
    }
    await openAsrTool({ focusText: false });
    await runAsrToolTranscription(file);
    return;
  }

  showToast("Этот тип файла пока не поддерживается.", "warning");
}

async function handleAsrToolDroppedFile(file) {
  if (classifyFileKind(file) !== "media") {
    showToast("Этот тип файла пока не поддерживается.", "warning");
    return;
  }

  const approved = await openConfirmDialog({
    eyebrow: "ASR Studio",
    title: "Запустить транскрибацию?",
    message: "Будет запущена транскрибация в ASR Studio.",
    confirmLabel: "Транскрибировать",
    cancelLabel: "Отмена",
    returnFocus: els.asrToolOutput,
  });
  if (!approved) {
    showToast("Действие отменено пользователем.", "warning");
    return;
  }
  await runAsrToolTranscription(file);
}

async function handleDroppedDataTransfer(zone, dataTransfer) {
  if (zone === "chat" && !hasDirectoryInDataTransfer(dataTransfer)) {
    const files = Array.from(dataTransfer?.files || []);
    if (files.length > 1 && files.every((file) => classifyFileKind(file) === "image")) {
      await addChatImageFiles(files);
      return;
    }
  }
  const { file, error } = extractDroppedFile(dataTransfer);
  if (error === "multiple") {
    showToast("Перетащите несколько изображений либо один аудио/видеофайл.", "warning");
    return;
  }
  if (!file) {
    showToast("Этот тип файла пока не поддерживается.", "warning");
    return;
  }

  if (zone === "asr") {
    await handleAsrToolDroppedFile(file);
    return;
  }
  await handleChatDroppedFile(file);
}

export {
  classifyDraggedPayload,
  classifyFileKind,
  clearAllDropOverlays,
  clearDropOverlay,
  extractDroppedFile,
  fileExtension,
  getDropOverlayContent,
  handleAsrToolDroppedFile,
  handleChatDroppedFile,
  handleDropZoneDragEnter,
  handleDropZoneDragLeave,
  handleDropZoneDragOver,
  handleDroppedDataTransfer,
  hasDirectoryInDataTransfer,
  isFileDragEvent,
  renderDropOverlay,
};
