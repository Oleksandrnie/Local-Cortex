import { isWhisperModelInstalled } from "../asr-models.js";
import { openAsrTool } from "../asr-tool.js";
import { addChatImageFiles, removeChatAttachment } from "../chat-attachments.js";
import { sendCurrentPrompt } from "../chat-send.js";
import { autoResizePrompt, updateSendButtonState } from "../composer.js";
import {
  clearDropOverlay,
  handleDroppedDataTransfer,
  handleDropZoneDragEnter,
  handleDropZoneDragLeave,
  handleDropZoneDragOver,
  isFileDragEvent,
} from "../file-drop.js";
import {
  handleMessageScrollIntent,
  scrollMessagesToBottom,
  syncMessageScrollState,
} from "../layout.js";
import { openChatRagDialog, openReasoningDialog, openVisionRagDialog } from "../message-dialogs.js";
import { retryFailedAssistantMessage } from "../messages.js";
import { closeQuickModelMenu } from "../model-picker.js";
import { copyChatMessage, setFooter } from "../notifications.js";
import { runOcrForImage } from "../ocr.js";
import { saveActiveProfilePreferences } from "../profile-preferences.js";
import { toggleComposerMenu } from "../select-controls.js";
import { els, state } from "../state.js";
import { openTtsTool } from "../tts-tool.js";
import { copyText } from "../utilities.js";
import {
  closeVoiceModelMenu,
  handleTranscription,
  openVoiceModelMenu,
  toggleVoiceRecording,
} from "../voice-recording.js";

function bindComposerEvents() {
  els.composerForm?.addEventListener("submit", async (event) => {
    event.preventDefault();
    await sendCurrentPrompt();
  });
  els.promptInput?.addEventListener("input", () => {
    autoResizePrompt();
    updateSendButtonState();
  });
  els.promptInput?.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      if (!state.isSending && !els.sendButton?.disabled) {
        sendCurrentPrompt();
      }
    }
  });
  els.promptInput?.addEventListener("paste", async (event) => {
    const clipboard = event.clipboardData;
    const imageFiles = Array.from(clipboard?.items || [])
      .filter(
        (item) =>
          item.kind === "file" &&
          String(item.type || "")
            .toLowerCase()
            .startsWith("image/"),
      )
      .map((item) => item.getAsFile())
      .filter(Boolean);
    if (!imageFiles.length) return;
    if (!String(clipboard?.getData("text/plain") || "")) {
      event.preventDefault();
    }
    await addChatImageFiles(imageFiles);
  });
  els.voiceRecordButton?.addEventListener("click", async () => {
    toggleComposerMenu(false);
    closeVoiceModelMenu();
    await toggleVoiceRecording();
  });
  els.voiceRecordButton?.addEventListener("contextmenu", (event) => {
    event.preventDefault();
    openVoiceModelMenu({ clientX: event.clientX, clientY: event.clientY });
  });
  els.voiceModelMenu?.addEventListener("click", async (event) => {
    const button = event.target.closest("[data-voice-model]");
    if (!button) return;
    const modelName = button.dataset.voiceModel || "";
    if (!modelName) return;
    const updated = await saveActiveProfilePreferences({ chat: { dictation_model: modelName } });
    if (!updated) return;
    closeVoiceModelMenu();
    if (state.asrModels.length && !isWhisperModelInstalled(modelName)) {
      setFooter(
        `Для профиля выбрана модель диктовки ${modelName}, но она ещё не готова локально.`,
        "warning",
      );
      return;
    }
    setFooter(`Модель диктовки профиля: ${modelName}`, "success");
  });
  els.messageScroll?.addEventListener(
    "wheel",
    (event) => {
      const unit =
        event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? els.messageScroll.clientHeight : 1;
      handleMessageScrollIntent(event.deltaY * unit);
    },
    { passive: true, capture: true },
  );
  els.messageScroll?.addEventListener(
    "touchstart",
    (event) => {
      state.messageScrollTouchY = event.touches[0]?.clientY ?? null;
    },
    { passive: true },
  );
  els.messageScroll?.addEventListener(
    "touchmove",
    (event) => {
      const nextY = event.touches[0]?.clientY;
      if (nextY != null && state.messageScrollTouchY != null) {
        handleMessageScrollIntent(state.messageScrollTouchY - nextY);
      }
      state.messageScrollTouchY = nextY ?? null;
    },
    { passive: true, capture: true },
  );
  els.messageScroll?.addEventListener(
    "touchend",
    () => {
      state.messageScrollTouchY = null;
    },
    { passive: true },
  );
  window.addEventListener("keydown", (event) => {
    if (event.defaultPrevented || event.ctrlKey || event.metaKey || event.altKey) return;
    if (
      event.target?.closest?.("input, textarea, select, [contenteditable='true'], [role='dialog']")
    )
      return;
    if (event.target !== document.body && !els.messageScroll?.contains(event.target)) return;
    if (
      ["ArrowUp", "PageUp", "Home"].includes(event.key) ||
      (event.key === " " && event.shiftKey)
    ) {
      handleMessageScrollIntent(-1);
    } else if (event.key === "End") {
      event.preventDefault();
      scrollMessagesToBottom({ force: true });
    } else if (["ArrowDown", "PageDown", " "].includes(event.key)) {
      handleMessageScrollIntent(event.key === "ArrowDown" ? 40 : els.messageScroll.clientHeight);
    }
  });
  els.messageScroll?.addEventListener("scroll", () => {
    syncMessageScrollState({ userScroll: true });
  });
  els.chatShell?.addEventListener("dragenter", (event) => {
    handleDropZoneDragEnter(event, "chat");
  });
  els.chatShell?.addEventListener("dragover", (event) => {
    handleDropZoneDragOver(event, "chat");
  });
  els.chatShell?.addEventListener("dragleave", (event) => {
    handleDropZoneDragLeave(event, "chat");
  });
  els.chatShell?.addEventListener("drop", async (event) => {
    if (!isFileDragEvent(event)) return;
    event.preventDefault();
    clearDropOverlay("chat");
    toggleComposerMenu(false);
    closeQuickModelMenu();
    closeVoiceModelMenu();
    await handleDroppedDataTransfer("chat", event.dataTransfer);
  });
  els.scrollTopButton?.addEventListener("click", () => {
    scrollMessagesToBottom({ force: true });
  });
  els.composerMenuButton?.addEventListener("click", () => {
    toggleComposerMenu();
  });
  els.imageMenuItem?.addEventListener("click", () => {
    toggleComposerMenu(false);
    els.chatImageInput?.click();
  });
  els.fileMenuItem?.addEventListener("click", () => {
    toggleComposerMenu(false);
    els.ocrImageInput?.click();
  });
  els.transcribeMenuItem?.addEventListener("click", async () => {
    toggleComposerMenu(false);
    await openAsrTool({ focusText: false });
  });
  els.speakMenuItem?.addEventListener("click", async () => {
    toggleComposerMenu(false);
    await openTtsTool({ focusText: true });
  });
  els.chatImageInput?.addEventListener("change", async () => {
    const files = Array.from(els.chatImageInput.files || []);
    if (files.length) {
      await addChatImageFiles(files);
    }
    els.chatImageInput.value = "";
  });
  els.transcribeInput?.addEventListener("change", async () => {
    const file = els.transcribeInput.files?.[0];
    if (file) {
      await handleTranscription(file);
    }
  });
  els.ocrImageInput?.addEventListener("change", async () => {
    const file = els.ocrImageInput.files?.[0];
    if (file) {
      await runOcrForImage(file);
    }
  });
  els.composerAttachments?.addEventListener("click", async (event) => {
    const button = event.target.closest("[data-chat-attachment-remove]");
    if (!button || button.disabled) return;
    await removeChatAttachment(button.dataset.chatAttachmentRemove || "");
    els.promptInput?.focus();
  });
  els.messageList?.addEventListener("click", async (event) => {
    const codeCopyButton = event.target.closest("[data-code-copy-index]");
    if (codeCopyButton) {
      try {
        const index = Number(codeCopyButton.dataset.codeCopyIndex);
        const code = Number.isFinite(index) ? state.renderedCodeBlocks[index] : "";
        await copyText(code || "");
        setFooter("Код скопирован.", "success");
      } catch {
        setFooter("Не удалось скопировать код.", "error");
      }
      return;
    }

    const retryButton = event.target.closest("[data-retry-message-index]");
    if (retryButton) {
      await retryFailedAssistantMessage(retryButton.dataset.retryMessageIndex);
      return;
    }

    const visionRagButton = event.target.closest("[data-vision-rag-index]");
    if (visionRagButton) {
      openVisionRagDialog(visionRagButton.dataset.visionRagIndex, visionRagButton);
      return;
    }

    const chatRagButton = event.target.closest("[data-chat-rag-index]");
    if (chatRagButton) {
      openChatRagDialog(chatRagButton.dataset.chatRagIndex, chatRagButton);
      return;
    }

    const reasoningButton = event.target.closest("[data-reasoning-message-id]");
    if (reasoningButton) {
      await openReasoningDialog(reasoningButton.dataset.reasoningMessageId, reasoningButton);
      return;
    }

    const copyButton = event.target.closest("[data-copy-index]");
    if (!copyButton) return;
    const index = Number(copyButton.dataset.copyIndex);
    const message = Number.isFinite(index) ? state.messages[index] : null;
    await copyChatMessage(message);
  });
}

export { bindComposerEvents };
