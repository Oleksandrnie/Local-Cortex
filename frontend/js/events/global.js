import { closeAsrHistoryContextMenu } from "../asr-history.js";
import { closeAsrTool } from "../asr-tool.js";
import { setAsrToolWindowBounds, stopAsrToolDrag, stopAsrToolResize } from "../asr-window.js";
import { interruptChatTaskEventStream } from "../chat-tasks.js";
import { autoResizePrompt } from "../composer.js";
import { clearAllDropOverlays } from "../file-drop.js";
import {
  applyAsrHistoryCollapsedState,
  applyTtsHistoryCollapsedState,
  closeSidebar,
  isMobileLayout,
  syncMessageScrollState,
  syncMobileScrollLock,
  toggleSidebarCollapse,
} from "../layout.js";
import { closeReasoningDialog, closeVisionRagDialog } from "../message-dialogs.js";
import { closeQuickModelMenu, closeQuickThinkingMenu } from "../model-picker.js";
import { closeModelExportDialog } from "../model-transfer.js";
import { resolveConfirmDialog } from "../notifications.js";
import { closeOcrEditor } from "../ocr.js";
import { setAsrAnalysisModeMenuOpen } from "../profile-preferences.js";
import { closeRagQuickMenu } from "../rag.js";
import { closeAppSelect, isTypingTarget, toggleComposerMenu } from "../select-controls.js";
import { closeSessionContextMenu } from "../sessions.js";
import { closeSettings } from "../settings.js";
import { els, state } from "../state.js";
import { activeTooltipTarget, hideTooltip, scheduleTooltip } from "../tooltips.js";
import { closeTtsTool } from "../tts-tool.js";
import {
  setTtsToolWindowBounds,
  stopTtsToolDrag,
  stopTtsToolResize,
  syncTtsToolWindowMode,
} from "../tts-window.js";
import { closeVoiceModelMenu } from "../voice-recording.js";

function bindGlobalEvents() {
  document.addEventListener("pointerover", (event) => {
    const target = event.target instanceof Element ? event.target.closest("[data-tooltip]") : null;
    if (!target || target === activeTooltipTarget) return;
    scheduleTooltip(target);
  });
  document.addEventListener("pointerout", (event) => {
    const target = event.target instanceof Element ? event.target.closest("[data-tooltip]") : null;
    if (!target) return;
    if (event.relatedTarget instanceof Node && target.contains(event.relatedTarget)) return;
    hideTooltip();
  });
  document.addEventListener("focusin", (event) => {
    const target = event.target instanceof Element ? event.target.closest("[data-tooltip]") : null;
    if (!target) return;
    scheduleTooltip(target);
  });
  document.addEventListener("focusout", (event) => {
    const target = event.target instanceof Element ? event.target.closest("[data-tooltip]") : null;
    if (target) {
      hideTooltip();
    }
  });
  document.addEventListener("scroll", hideTooltip, true);
  window.addEventListener("keydown", (event) => {
    const target = event.target instanceof Element ? event.target : null;
    if (
      (event.metaKey || event.ctrlKey) &&
      event.key.toLowerCase() === "b" &&
      !event.altKey &&
      !isTypingTarget(target)
    ) {
      event.preventDefault();
      toggleSidebarCollapse();
      return;
    }
    if (event.key === "Escape") {
      hideTooltip();
      if (state.asrToolAnalysisModeMenuOpen) {
        setAsrAnalysisModeMenuOpen(false);
        return;
      }
      const appSelectOpen = Array.from(state.appSelects.values()).some((entry) =>
        entry.wrapper.classList.contains("app-select--open"),
      );
      if (appSelectOpen) {
        closeAppSelect();
        return;
      }
      closeSessionContextMenu();
      closeAsrHistoryContextMenu();
      if (!els.confirmBackdrop?.hidden) {
        resolveConfirmDialog(false);
        return;
      }
      if (!els.modelExportBackdrop?.hidden) {
        closeModelExportDialog();
        return;
      }
      if (!els.visionRagBackdrop?.hidden) {
        closeVisionRagDialog();
        return;
      }
      if (!els.reasoningBackdrop?.hidden) {
        closeReasoningDialog();
        return;
      }
      if (!els.ragQuickMenu?.hidden) {
        closeRagQuickMenu();
        return;
      }
      if (!els.quickThinkingMenu?.hidden || !els.quickThinkingMobileMenu?.hidden) {
        const trigger = !els.quickThinkingMobileMenu?.hidden
          ? els.quickThinkingMobileButton
          : els.quickThinkingButton;
        closeQuickThinkingMenu();
        trigger?.focus();
        return;
      }
      closeSidebar();
      closeOcrEditor();
      closeSettings();
      stopAsrToolDrag();
      stopAsrToolResize();
      closeAsrTool();
      stopTtsToolDrag();
      stopTtsToolResize();
      closeTtsTool();
      toggleComposerMenu(false);
      closeQuickModelMenu();
      closeQuickThinkingMenu();
      closeVoiceModelMenu();
      closeAppSelect();
    }
  });
  window.addEventListener("click", (event) => {
    const target = event.target instanceof Element ? event.target : null;
    const insideComposerMenu =
      target?.closest("#composerMenu") || target?.closest("#composerMenuButton");
    const insideQuickModelMenu =
      target?.closest("#quickModelMenu") ||
      target?.closest("#quickModelButton") ||
      target?.closest("#quickModelMobileMenu") ||
      target?.closest("#quickModelMobileButton");
    const insideQuickThinkingMenu =
      target?.closest("#quickThinkingMenu") ||
      target?.closest("#quickThinkingButton") ||
      target?.closest("#quickThinkingMobileMenu") ||
      target?.closest("#quickThinkingMobileButton");
    const insideVoiceMenu =
      target?.closest("#voiceModelMenu") || target?.closest("#voiceRecordButton");
    const insideRagQuickMenu =
      target?.closest("#ragQuickMenu") || target?.closest("#openRagButton");
    const insideSessionContextMenu = target?.closest("#sessionContextMenu");
    const insideAsrHistoryContextMenu = target?.closest("#asrHistoryContextMenu");
    const insideAppSelect = target?.closest(".app-select");
    const insideAsrAnalysisMode = target?.closest("#asrToolAnalysisModeControl");
    if (!insideSessionContextMenu) {
      closeSessionContextMenu();
    }
    if (!insideAsrHistoryContextMenu) {
      closeAsrHistoryContextMenu();
    }
    if (els.composerMenu && els.composerMenuButton && !insideComposerMenu) {
      toggleComposerMenu(false);
    }
    if (!insideQuickModelMenu) {
      closeQuickModelMenu();
    }
    if (!insideQuickThinkingMenu) {
      closeQuickThinkingMenu();
    }
    if (!insideVoiceMenu) {
      closeVoiceModelMenu();
    }
    if (!insideRagQuickMenu) {
      closeRagQuickMenu();
    }
    if (!insideAppSelect) {
      closeAppSelect();
    }
    if (!insideAsrAnalysisMode && state.asrToolAnalysisModeMenuOpen) {
      setAsrAnalysisModeMenuOpen(false);
    }
  });
  window.addEventListener("contextmenu", (event) => {
    const target = event.target instanceof Element ? event.target : null;
    const insideVoiceMenu =
      target?.closest("#voiceModelMenu") || target?.closest("#voiceRecordButton");
    const insideQuickModelMenu =
      target?.closest("#quickModelMenu") ||
      target?.closest("#quickModelButton") ||
      target?.closest("#quickModelMobileMenu") ||
      target?.closest("#quickModelMobileButton");
    const insideQuickThinkingMenu =
      target?.closest("#quickThinkingMenu") ||
      target?.closest("#quickThinkingButton") ||
      target?.closest("#quickThinkingMobileMenu") ||
      target?.closest("#quickThinkingMobileButton");
    const insideRagQuickMenu =
      target?.closest("#ragQuickMenu") || target?.closest("#openRagButton");
    const insideSessionContextMenu =
      target?.closest("#sessionContextMenu") || target?.closest("[data-session-id]");
    const insideAsrHistoryContextMenu =
      target?.closest("#asrHistoryContextMenu") || target?.closest("[data-asr-history-id]");
    const insideAppSelect = target?.closest(".app-select");
    if (!insideSessionContextMenu) {
      closeSessionContextMenu();
    }
    if (!insideAsrHistoryContextMenu) {
      closeAsrHistoryContextMenu();
    }
    if (!insideQuickModelMenu) {
      closeQuickModelMenu();
    }
    if (!insideQuickThinkingMenu) {
      closeQuickThinkingMenu();
    }
    if (!insideVoiceMenu) {
      closeVoiceModelMenu();
    }
    if (!insideRagQuickMenu) {
      closeRagQuickMenu();
    }
    if (!insideAppSelect) {
      closeAppSelect();
    }
  });
  window.addEventListener("resize", () => {
    if (!isMobileLayout()) {
      closeSidebar();
    }
    stopAsrToolDrag();
    stopAsrToolResize();
    stopTtsToolDrag();
    stopTtsToolResize();
    toggleComposerMenu(false);
    closeQuickModelMenu();
    closeVoiceModelMenu();
    closeRagQuickMenu();
    closeAppSelect();
    closeSessionContextMenu();
    closeAsrHistoryContextMenu();
    applyAsrHistoryCollapsedState();
    applyTtsHistoryCollapsedState();
    if (state.asrToolIsOpen && !els.asrToolWindow?.classList.contains("tool-window--fullscreen")) {
      setAsrToolWindowBounds();
    }
    if (state.ttsToolIsOpen) {
      syncTtsToolWindowMode();
      if (!els.ttsToolWindow?.classList.contains("tool-window--fullscreen")) {
        setTtsToolWindowBounds();
      }
    }
    autoResizePrompt();
    syncMessageScrollState();
    clearAllDropOverlays();
    syncMobileScrollLock();
  });
  window.addEventListener("dragend", () => {
    clearAllDropOverlays();
  });
  window.addEventListener("drop", () => {
    clearAllDropOverlays();
  });
  window.addEventListener("pagehide", () => {
    interruptChatTaskEventStream("SSE-соединение закрыто при скрытии страницы.");
  });
}

export { bindGlobalEvents };
