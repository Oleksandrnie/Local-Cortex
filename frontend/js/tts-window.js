import { TTS_TOOL_MIN_HEIGHT, TTS_TOOL_MIN_WIDTH } from "./constants.js";
import { isMobileLayout } from "./layout.js";
import { els, state } from "./state.js";

function shouldForceTtsToolFullscreen() {
  const edge = 18;
  const viewportWidth = Math.max(window.innerWidth || 0, 360);
  const viewportHeight = Math.max(window.innerHeight || 0, 360);
  return (
    viewportWidth - edge * 2 < TTS_TOOL_MIN_WIDTH || viewportHeight - edge * 2 < TTS_TOOL_MIN_HEIGHT
  );
}

function syncTtsToolWindowMode() {
  const tool = els.ttsToolWindow;
  if (!tool || isMobileLayout()) return;
  if (shouldForceTtsToolFullscreen()) {
    tool.classList.add("tool-window--fullscreen");
    tool.dataset.autoFullscreen = "1";
    return;
  }
  if (tool.dataset.autoFullscreen === "1") {
    tool.classList.remove("tool-window--fullscreen");
    delete tool.dataset.autoFullscreen;
  }
}

function getDefaultTtsToolBounds() {
  const viewportWidth = window.innerWidth || 1440;
  const viewportHeight = window.innerHeight || 900;
  const width = Math.max(TTS_TOOL_MIN_WIDTH, Math.min(1460, viewportWidth - 36));
  const height = Math.max(TTS_TOOL_MIN_HEIGHT, Math.min(900, viewportHeight - 36));
  const left = Math.max(18, Math.round((viewportWidth - width) / 2));
  const top = Math.max(18, Math.round((viewportHeight - height) / 2));
  return { left, top, width, height };
}

function normalizeTtsToolBounds(bounds) {
  const edge = 18;
  const viewportWidth = Math.max(window.innerWidth || 0, 360);
  const viewportHeight = Math.max(window.innerHeight || 0, 360);
  const maxWidth = Math.max(320, viewportWidth - edge * 2);
  const maxHeight = Math.max(320, viewportHeight - edge * 2);
  const minWidth = Math.min(TTS_TOOL_MIN_WIDTH, maxWidth);
  const minHeight = Math.min(TTS_TOOL_MIN_HEIGHT, maxHeight);
  const width = Math.min(Math.max(Math.round(bounds.width || minWidth), minWidth), maxWidth);
  const height = Math.min(Math.max(Math.round(bounds.height || minHeight), minHeight), maxHeight);
  const left = Math.min(
    Math.max(Math.round(bounds.left ?? edge), edge),
    Math.max(edge, viewportWidth - edge - width),
  );
  const top = Math.min(
    Math.max(Math.round(bounds.top ?? edge), edge),
    Math.max(edge, viewportHeight - edge - height),
  );
  return { left, top, width, height };
}

function applyTtsToolBounds(bounds) {
  const tool = els.ttsToolWindow;
  if (!tool || isMobileLayout()) return;
  const normalized = normalizeTtsToolBounds(bounds);
  state.ttsToolBounds = normalized;
  tool.style.left = `${normalized.left}px`;
  tool.style.top = `${normalized.top}px`;
  tool.style.width = `${normalized.width}px`;
  tool.style.height = `${normalized.height}px`;
}

function setTtsToolWindowBounds() {
  const tool = els.ttsToolWindow;
  if (!tool || isMobileLayout()) return;
  syncTtsToolWindowMode();
  if (tool.classList.contains("tool-window--fullscreen")) return;
  applyTtsToolBounds(state.ttsToolBounds || getDefaultTtsToolBounds());
}

function stopTtsToolDrag() {
  const session = state.ttsToolDragSession;
  if (!session) return;
  window.removeEventListener("mousemove", session.onMove);
  window.removeEventListener("mouseup", session.onUp);
  state.ttsToolDragSession = null;
}

function startTtsToolDrag(event) {
  const target = event.target instanceof Element ? event.target : null;
  if (!els.ttsToolWindow || els.ttsToolWindow.hidden || isMobileLayout()) return;
  if (els.ttsToolWindow.classList.contains("tool-window--fullscreen")) return;
  if (target?.closest(".tool-window__actions, button, input, select, textarea, audio")) return;

  event.preventDefault();
  stopTtsToolResize();
  stopTtsToolDrag();

  const rect = els.ttsToolWindow.getBoundingClientRect();
  const session = {
    startX: event.clientX,
    startY: event.clientY,
    startLeft: rect.left,
    startTop: rect.top,
    startWidth: rect.width,
    startHeight: rect.height,
    onMove: null,
    onUp: null,
  };

  session.onMove = (moveEvent) => {
    applyTtsToolBounds({
      left: session.startLeft + (moveEvent.clientX - session.startX),
      top: session.startTop + (moveEvent.clientY - session.startY),
      width: session.startWidth,
      height: session.startHeight,
    });
  };

  session.onUp = () => {
    stopTtsToolDrag();
  };

  state.ttsToolDragSession = session;
  window.addEventListener("mousemove", session.onMove);
  window.addEventListener("mouseup", session.onUp);
}

function stopTtsToolResize() {
  const session = state.ttsToolResizeSession;
  if (!session) return;
  window.removeEventListener("mousemove", session.onMove);
  window.removeEventListener("mouseup", session.onUp);
  state.ttsToolResizeSession = null;
}

function startTtsToolResize(event) {
  if (!els.ttsToolWindow || els.ttsToolWindow.hidden || isMobileLayout()) return;
  if (els.ttsToolWindow.classList.contains("tool-window--fullscreen")) return;

  event.preventDefault();
  event.stopPropagation();
  stopTtsToolDrag();
  stopTtsToolResize();

  const rect = els.ttsToolWindow.getBoundingClientRect();
  const session = {
    startX: event.clientX,
    startY: event.clientY,
    startLeft: rect.left,
    startTop: rect.top,
    startWidth: rect.width,
    startHeight: rect.height,
    onMove: null,
    onUp: null,
  };

  session.onMove = (moveEvent) => {
    applyTtsToolBounds({
      left: session.startLeft,
      top: session.startTop,
      width: session.startWidth + (moveEvent.clientX - session.startX),
      height: session.startHeight + (moveEvent.clientY - session.startY),
    });
  };

  session.onUp = () => {
    stopTtsToolResize();
  };

  state.ttsToolResizeSession = session;
  window.addEventListener("mousemove", session.onMove);
  window.addEventListener("mouseup", session.onUp);
}

export {
  applyTtsToolBounds,
  getDefaultTtsToolBounds,
  normalizeTtsToolBounds,
  setTtsToolWindowBounds,
  shouldForceTtsToolFullscreen,
  startTtsToolDrag,
  startTtsToolResize,
  stopTtsToolDrag,
  stopTtsToolResize,
  syncTtsToolWindowMode,
};
