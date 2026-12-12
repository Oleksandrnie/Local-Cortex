import { isMobileLayout } from "./layout.js";
import { els, state } from "./state.js";

function getDefaultAsrToolBounds() {
  const viewportWidth = window.innerWidth || 1440;
  const viewportHeight = window.innerHeight || 900;
  const width = Math.max(900, Math.min(1400, viewportWidth - 36));
  const height = Math.max(620, Math.min(880, viewportHeight - 36));
  const left = Math.max(18, Math.round((viewportWidth - width) / 2));
  const top = Math.max(18, Math.round((viewportHeight - height) / 2));
  return { left, top, width, height };
}

function normalizeAsrToolBounds(bounds) {
  const edge = 18;
  const viewportWidth = Math.max(window.innerWidth || 0, 360);
  const viewportHeight = Math.max(window.innerHeight || 0, 360);
  const maxWidth = Math.max(320, viewportWidth - edge * 2);
  const maxHeight = Math.max(320, viewportHeight - edge * 2);
  const minWidth = Math.min(760, maxWidth);
  const minHeight = Math.min(520, maxHeight);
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

function applyAsrToolBounds(bounds) {
  const tool = els.asrToolWindow;
  if (!tool || isMobileLayout()) return;
  const normalized = normalizeAsrToolBounds(bounds);
  state.asrToolBounds = normalized;
  tool.style.left = `${normalized.left}px`;
  tool.style.top = `${normalized.top}px`;
  tool.style.width = `${normalized.width}px`;
  tool.style.height = `${normalized.height}px`;
}

function setAsrToolWindowBounds() {
  const tool = els.asrToolWindow;
  if (!tool || isMobileLayout()) return;
  applyAsrToolBounds(state.asrToolBounds || getDefaultAsrToolBounds());
}

function stopAsrToolDrag() {
  const session = state.asrToolDragSession;
  if (!session) return;
  window.removeEventListener("mousemove", session.onMove);
  window.removeEventListener("mouseup", session.onUp);
  state.asrToolDragSession = null;
}

function startAsrToolDrag(event) {
  const target = event.target instanceof Element ? event.target : null;
  if (!els.asrToolWindow || els.asrToolWindow.hidden || isMobileLayout()) return;
  if (els.asrToolWindow.classList.contains("tool-window--fullscreen")) return;
  if (target?.closest(".tool-window__actions, button, input, select, textarea, audio")) return;

  event.preventDefault();
  stopAsrToolResize();
  stopAsrToolDrag();

  const rect = els.asrToolWindow.getBoundingClientRect();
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
    applyAsrToolBounds({
      left: session.startLeft + (moveEvent.clientX - session.startX),
      top: session.startTop + (moveEvent.clientY - session.startY),
      width: session.startWidth,
      height: session.startHeight,
    });
  };

  session.onUp = () => {
    stopAsrToolDrag();
  };

  state.asrToolDragSession = session;
  window.addEventListener("mousemove", session.onMove);
  window.addEventListener("mouseup", session.onUp);
}

function stopAsrToolResize() {
  const session = state.asrToolResizeSession;
  if (!session) return;
  window.removeEventListener("mousemove", session.onMove);
  window.removeEventListener("mouseup", session.onUp);
  state.asrToolResizeSession = null;
}

function startAsrToolResize(event) {
  if (!els.asrToolWindow || els.asrToolWindow.hidden || isMobileLayout()) return;
  if (els.asrToolWindow.classList.contains("tool-window--fullscreen")) return;

  event.preventDefault();
  event.stopPropagation();
  stopAsrToolDrag();
  stopAsrToolResize();

  const rect = els.asrToolWindow.getBoundingClientRect();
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
    applyAsrToolBounds({
      left: session.startLeft,
      top: session.startTop,
      width: session.startWidth + (moveEvent.clientX - session.startX),
      height: session.startHeight + (moveEvent.clientY - session.startY),
    });
  };

  session.onUp = () => {
    stopAsrToolResize();
  };

  state.asrToolResizeSession = session;
  window.addEventListener("mousemove", session.onMove);
  window.addEventListener("mouseup", session.onUp);
}

export {
  applyAsrToolBounds,
  getDefaultAsrToolBounds,
  normalizeAsrToolBounds,
  setAsrToolWindowBounds,
  startAsrToolDrag,
  startAsrToolResize,
  stopAsrToolDrag,
  stopAsrToolResize,
};
