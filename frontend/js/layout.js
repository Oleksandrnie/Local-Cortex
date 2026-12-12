import { MOBILE_LAYOUT_QUERY, STORAGE_KEYS } from "./constants.js";
import { els, state } from "./state.js";
import { writeStored } from "./storage.js";

function isMobileLayout() {
  return window.matchMedia(MOBILE_LAYOUT_QUERY).matches;
}

function isOverlayOpen(node) {
  return Boolean(node && node.hidden === false);
}

function syncMobileScrollLock() {
  const drawerOpen = els.sidebar?.classList.contains("sidebar--open") === true;
  const modalOpen = [
    els.settingsBackdrop,
    els.modelExportBackdrop,
    els.ocrBackdrop,
    els.ragBackdrop,
    els.confirmBackdrop,
    els.visionRagBackdrop,
    els.reasoningBackdrop,
  ].some(isOverlayOpen);
  const toolOpen = [els.asrToolWindow, els.ttsToolWindow].some(isOverlayOpen);
  document.body.classList.toggle(
    "mobile-scroll-locked",
    isMobileLayout() && (drawerOpen || modalOpen || toolOpen),
  );
}

function pauseMessageAutoScroll() {
  state.autoScrollPinned = false;
  state.messageScrollRevision = (state.messageScrollRevision || 0) + 1;
}

function handleMessageScrollIntent(direction) {
  if (direction < 0) {
    // Capture intent before the browser scrolls or another streaming repaint runs.
    pauseMessageAutoScroll();
  } else if (direction > 0 && els.messageScroll) {
    const remaining =
      els.messageScroll.scrollHeight - els.messageScroll.scrollTop - els.messageScroll.clientHeight;
    // Native smooth scrolling may target an older bottom while streaming grows.
    if (remaining <= Math.max(2, direction)) state.autoScrollPinned = true;
  }
}

function syncMessageScrollState({ userScroll = false } = {}) {
  if (!els.messageScroll) return;
  const top = els.messageScroll.scrollTop;
  const remaining = els.messageScroll.scrollHeight - top - els.messageScroll.clientHeight;
  if (userScroll) {
    if (top < state.messageScrollLastTop) pauseMessageAutoScroll();
    else if (top > state.messageScrollLastTop && remaining <= 2) state.autoScrollPinned = true;
  }
  state.messageScrollLastTop = top;
  if (els.scrollTopButton) {
    els.scrollTopButton.hidden = remaining <= 24;
  }
}

function observeMessageScrollEnd() {
  if (!els.messageScroll || !els.messageScrollEnd || !els.scrollTopButton) return;
  state.messageScrollEndObserver?.disconnect();
  state.messageScrollEndObserver = new IntersectionObserver(
    ([entry]) => {
      const hasOverflow = els.messageScroll.scrollHeight > els.messageScroll.clientHeight + 1;
      const remaining =
        els.messageScroll.scrollHeight -
        els.messageScroll.scrollTop -
        els.messageScroll.clientHeight;
      els.scrollTopButton.hidden =
        !hasOverflow || (entry.isIntersecting && remaining <= 24) || remaining <= 24;
    },
    {
      root: els.messageScroll,
      threshold: 0,
    },
  );
  state.messageScrollEndObserver.observe(els.messageScrollEnd);
}

function scrollMessagesToBottom({ force = false } = {}) {
  if (!els.messageScroll) return;
  if (force) state.autoScrollPinned = true;
  if (!state.autoScrollPinned) return;
  const revision = state.messageScrollRevision || 0;
  requestAnimationFrame(() => {
    if (!state.autoScrollPinned || revision !== (state.messageScrollRevision || 0)) return;
    els.messageScroll?.scrollTo({ top: els.messageScroll.scrollHeight, behavior: "instant" });
    syncMessageScrollState();
  });
}

function applySidebarOpenState() {
  const open = state.sidebarOpen !== false;
  document.querySelector(".app-shell")?.classList.toggle("app-shell--sidebar-closed", !open);
  els.toggleSidebarButton?.setAttribute(
    "aria-expanded",
    els.sidebar?.classList.contains("sidebar--open") ? "true" : "false",
  );
  if (els.sidebarCollapseButton) {
    els.sidebarCollapseButton.setAttribute("aria-expanded", open ? "true" : "false");
    els.sidebarCollapseButton.setAttribute(
      "aria-label",
      open ? "Свернуть sidebar" : "Развернуть sidebar",
    );
    const icon = els.sidebarCollapseButton.querySelector("span");
    if (icon) {
      icon.textContent = open ? "‹" : "›";
    }
  }
}

function setSidebarOpen(open) {
  state.sidebarOpen = Boolean(open);
  writeStored(STORAGE_KEYS.sidebarOpen, state.sidebarOpen ? "true" : "false");
  applySidebarOpenState();
}

function toggleSidebarCollapse() {
  setSidebarOpen(!state.sidebarOpen);
}

function applyAsrHistoryCollapsedState() {
  const collapsed = Boolean(state.asrHistoryCollapsed);
  const mobile = isMobileLayout();
  els.asrLayoutGrid?.classList.toggle("asr-layout-grid--history-collapsed", collapsed);
  if (els.asrHistoryReopenButton) {
    els.asrHistoryReopenButton.hidden = mobile || !collapsed;
  }
  if (!els.asrHistoryToggleButton) return;
  if (mobile) {
    els.asrHistoryToggleButton.setAttribute("aria-expanded", collapsed ? "false" : "true");
    els.asrHistoryToggleButton.setAttribute(
      "aria-label",
      collapsed ? "Показать базу транскрибаций" : "Скрыть базу транскрибаций",
    );
    els.asrHistoryToggleButton.title = collapsed
      ? "Показать базу транскрибаций"
      : "Скрыть базу транскрибаций";
    els.asrHistoryToggleButton.textContent = collapsed ? "More" : "Less";
    return;
  }
  els.asrHistoryToggleButton.setAttribute("aria-expanded", collapsed ? "false" : "true");
  els.asrHistoryToggleButton.setAttribute(
    "aria-label",
    collapsed ? "Развернуть базу транскрибаций" : "Свернуть базу транскрибаций",
  );
  els.asrHistoryToggleButton.title = collapsed
    ? "Развернуть базу транскрибаций"
    : "Свернуть базу транскрибаций";
  els.asrHistoryToggleButton.textContent = collapsed ? "▶" : "◀";
}

function setAsrHistoryCollapsed(collapsed) {
  state.asrHistoryCollapsed = Boolean(collapsed);
  writeStored(STORAGE_KEYS.asrHistoryCollapsed, state.asrHistoryCollapsed ? "1" : "");
  applyAsrHistoryCollapsedState();
}

function applyTtsHistoryCollapsedState() {
  const collapsed = Boolean(state.ttsHistoryCollapsed);
  const mobile = isMobileLayout();
  els.ttsToolWindow?.classList.toggle("tts-history-collapsed", mobile && collapsed);
  if (!els.ttsHistoryToggleButton) return;
  els.ttsHistoryToggleButton.setAttribute("aria-expanded", collapsed ? "false" : "true");
  els.ttsHistoryToggleButton.setAttribute(
    "aria-label",
    collapsed ? "Показать историю озвучки" : "Скрыть историю озвучки",
  );
  els.ttsHistoryToggleButton.title = collapsed
    ? "Показать историю озвучки"
    : "Скрыть историю озвучки";
  els.ttsHistoryToggleButton.textContent = collapsed ? "More" : "Less";
}

function setTtsHistoryCollapsed(collapsed) {
  state.ttsHistoryCollapsed = Boolean(collapsed);
  writeStored(STORAGE_KEYS.ttsHistoryCollapsed, state.ttsHistoryCollapsed ? "1" : "");
  applyTtsHistoryCollapsedState();
}

function openSidebar() {
  if (!isMobileLayout() || !els.sidebar || !els.sidebarBackdrop) return;
  els.sidebar.classList.add("sidebar--open");
  els.sidebarBackdrop.hidden = false;
  els.toggleSidebarButton?.setAttribute("aria-expanded", "true");
  syncMobileScrollLock();
}

function closeSidebar() {
  if (!els.sidebar || !els.sidebarBackdrop) return;
  els.sidebar.classList.remove("sidebar--open");
  els.sidebarBackdrop.hidden = true;
  els.toggleSidebarButton?.setAttribute("aria-expanded", "false");
  syncMobileScrollLock();
}

function toggleMobileSidebar() {
  if (!isMobileLayout()) return;
  if (els.sidebar?.classList.contains("sidebar--open")) {
    closeSidebar();
    return;
  }
  openSidebar();
}

export {
  applyAsrHistoryCollapsedState,
  applySidebarOpenState,
  applyTtsHistoryCollapsedState,
  closeSidebar,
  handleMessageScrollIntent,
  isMobileLayout,
  isOverlayOpen,
  observeMessageScrollEnd,
  openSidebar,
  pauseMessageAutoScroll,
  scrollMessagesToBottom,
  setAsrHistoryCollapsed,
  setSidebarOpen,
  setTtsHistoryCollapsed,
  syncMessageScrollState,
  syncMobileScrollLock,
  toggleMobileSidebar,
  toggleSidebarCollapse,
};
