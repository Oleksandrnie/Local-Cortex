import { request } from "./api.js";
import { sendPromptText } from "./chat-send.js";
import { syncMobileScrollLock } from "./layout.js";
import { setFooter, setInlineStatus } from "./notifications.js";
import { els, state } from "./state.js";
import { insertPromptText } from "./voice-recording.js";

function renderOcrEditor() {
  if (!els.ocrBackdrop) return;
  if (els.ocrTextOutput && els.ocrTextOutput.value !== state.ocrText) {
    els.ocrTextOutput.value = state.ocrText || "";
  }
  if (els.ocrMeta) {
    els.ocrMeta.textContent = state.ocrFileName
      ? `Источник: ${state.ocrFileName}. OCR-текст можно отредактировать, затем вставить в чат или сразу отправить.`
      : "OCR-текст можно поправить и затем вставить в чат или сразу отправить.";
  }
  if (els.ocrInsertPromptButton) {
    els.ocrInsertPromptButton.disabled = !String(state.ocrText || "").trim();
  }
  if (els.ocrSendButton) {
    els.ocrSendButton.disabled = !String(state.ocrText || "").trim() || state.isSending;
  }
  if (els.ocrClearButton) {
    els.ocrClearButton.disabled = !String(state.ocrText || "").trim() && !state.ocrFileName;
  }
}

function openOcrEditor() {
  if (!els.ocrBackdrop) return;
  els.ocrBackdrop.hidden = false;
  syncMobileScrollLock();
  renderOcrEditor();
}

function closeOcrEditor() {
  if (!els.ocrBackdrop) return;
  els.ocrBackdrop.hidden = true;
  syncMobileScrollLock();
}

function clearOcrEditor() {
  state.ocrFileName = "";
  state.ocrText = "";
  if (els.ocrTextOutput) {
    els.ocrTextOutput.value = "";
  }
  setInlineStatus(els.ocrStatus, "OCR-редактор очищен.", "warning");
  renderOcrEditor();
}

async function runOcrForImage(file) {
  if (!file) return false;
  if (state.ocrBusy) {
    setInlineStatus(els.ocrStatus, "OCR уже обрабатывает другое изображение.", "warning");
    setFooter("OCR уже обрабатывает другое изображение.", "warning");
    return false;
  }
  state.ocrBusy = true;
  state.ocrFileName = file.name || "";
  state.ocrText = "";
  openOcrEditor();
  setInlineStatus(els.ocrStatus, `Запускаю OCR для изображения ${file.name}…`, "warning");
  setFooter(`OCR: распознаю ${file.name}…`);
  renderOcrEditor();

  try {
    const formData = new FormData();
    formData.append("file", file);
    const data = await request("/ocr/extract", { method: "POST", body: formData });
    state.ocrText = String(data?.text || "").trim();
    state.ocrFileName = String(data?.file_name || file.name || "").trim();
    renderOcrEditor();
    setInlineStatus(
      els.ocrStatus,
      "Текст с изображения извлечён. Можно редактировать, вставлять и отправлять.",
      "success",
    );
    setFooter("OCR: текст извлечён.", "success");
    return true;
  } catch (error) {
    if (error?.code === "ocr_empty_result") {
      setInlineStatus(els.ocrStatus, "OCR не нашёл текст на изображении.", "warning");
      setFooter("OCR не нашёл текст на изображении.", "warning");
      renderOcrEditor();
      return false;
    }
    setInlineStatus(els.ocrStatus, `Ошибка OCR: ${error.message || error}`, "error");
    setFooter(`Ошибка OCR: ${error.message || error}`, "error");
    return false;
  } finally {
    state.ocrBusy = false;
    if (els.ocrImageInput) {
      els.ocrImageInput.value = "";
    }
    renderOcrEditor();
  }
}

function insertOcrIntoPrompt() {
  const text = String(els.ocrTextOutput?.value || "").trim();
  if (!text) {
    setInlineStatus(els.ocrStatus, "Нет текста для вставки в чат.", "warning");
    return;
  }
  state.ocrText = text;
  insertPromptText(text, { append: true });
  setInlineStatus(els.ocrStatus, "Текст из изображения вставлен в поле ввода.", "success");
  setFooter("OCR: текст вставлен в поле ввода.", "success");
}

async function sendOcrTextToChat() {
  const text = String(els.ocrTextOutput?.value || "").trim();
  if (!text) {
    setInlineStatus(els.ocrStatus, "Нет текста для отправки в чат.", "warning");
    return;
  }
  state.ocrText = text;
  await sendPromptText(text, { clearInput: false });
}

export {
  clearOcrEditor,
  closeOcrEditor,
  insertOcrIntoPrompt,
  openOcrEditor,
  renderOcrEditor,
  runOcrForImage,
  sendOcrTextToChat,
};
