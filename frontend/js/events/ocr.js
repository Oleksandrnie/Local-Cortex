import {
  clearOcrEditor,
  closeOcrEditor,
  insertOcrIntoPrompt,
  renderOcrEditor,
  sendOcrTextToChat,
} from "../ocr.js";
import { els, state } from "../state.js";

function bindOcrEvents() {
  els.closeOcrButton?.addEventListener("click", () => closeOcrEditor());
  els.ocrBackdrop?.addEventListener("click", (event) => {
    if (event.target === els.ocrBackdrop) {
      closeOcrEditor();
    }
  });
  els.ocrTextOutput?.addEventListener("input", () => {
    state.ocrText = els.ocrTextOutput.value || "";
    renderOcrEditor();
  });
  els.ocrInsertPromptButton?.addEventListener("click", () => {
    insertOcrIntoPrompt();
  });
  els.ocrSendButton?.addEventListener("click", async () => {
    await sendOcrTextToChat();
  });
  els.ocrClearButton?.addEventListener("click", () => {
    clearOcrEditor();
  });
}

export { bindOcrEvents };
