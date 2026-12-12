import { syncMobileScrollLock } from "./layout.js";
import { els, state } from "./state.js";
import { escapeHtml } from "./text-format.js";
import { copyText } from "./utilities.js";

function setFooter(message = "", tone = "info") {
  if (els.footerStatus) {
    els.footerStatus.textContent = "";
    els.footerStatus.className = "footer-status";
  }
  if (!message) return;
  showToast(message, tone, {
    title:
      tone === "success"
        ? "Готово"
        : tone === "error"
          ? "Ошибка"
          : tone === "warning"
            ? "Внимание"
            : "Статус",
    duration: tone === "error" ? 4200 : tone === "warning" ? 3400 : 2800,
  });
}

function setHealthBadge(message, tone = "neutral") {
  if (!els.healthStatus) return;
  els.healthStatus.textContent = message;
  els.healthStatus.className = "status-pill";
  if (tone === "success") {
    els.healthStatus.classList.add("status-pill--success");
  } else if (tone === "error") {
    els.healthStatus.classList.add("status-pill--error");
  }
}

function setInlineStatus(element, message = "", tone = "neutral") {
  if (!element) return;
  element.textContent = message;
  element.className = "inline-status";
  if (tone === "success") {
    element.classList.add("inline-status--success");
  } else if (tone === "warning") {
    element.classList.add("inline-status--warning");
  } else if (tone === "error") {
    element.classList.add("inline-status--error");
  }
}

async function copyChatMessage(message) {
  try {
    await copyText(message?.content || "");
    showToast("Сообщение скопировано", "success", { title: "Скопировано", dedupe: false });
  } catch {
    showToast("Не удалось скопировать сообщение.", "error", { title: "Ошибка" });
  }
}

function closeToast() {
  if (state.toastTimer) {
    window.clearTimeout(state.toastTimer);
    state.toastTimer = null;
  }
  els.toastStack?.querySelectorAll(".toast").forEach((toast) => toast.remove());
}

function showToast(
  message = "",
  tone = "info",
  { title = "Уведомление", duration = 2800, dedupe = true } = {},
) {
  if (!els.toastStack || !message) return;
  const dedupeKey = `${tone}:${title}:${message}`;
  const now = Date.now();
  if (dedupe && state.lastToastKey === dedupeKey && now - state.lastToastAt < 8000) return;
  state.lastToastKey = dedupeKey;
  state.lastToastAt = now;
  const toast = document.createElement("div");
  const normalizedTone = ["success", "warning", "error"].includes(tone) ? tone : "info";
  toast.className = `toast toast--${normalizedTone}`;
  toast.innerHTML = `
    <span class="toast__mark" aria-hidden="true"></span>
    <span class="toast__content">
      <strong class="toast__title">${escapeHtml(title)}</strong>
      <span class="toast__message">${escapeHtml(message)}</span>
    </span>
    <button class="toast__close" type="button" aria-label="Закрыть уведомление">×</button>
  `;
  const close = () => {
    toast.classList.add("toast--closing");
    window.setTimeout(() => toast.remove(), 180);
  };
  toast.querySelector(".toast__close")?.addEventListener("click", close);
  while (els.toastStack.children.length >= 2) {
    els.toastStack.firstElementChild?.remove();
  }
  els.toastStack.append(toast);
  window.setTimeout(close, Math.max(1200, Number(duration) || 2800));
}

function resolveConfirmDialog(approved = false) {
  if (!els.confirmBackdrop) return Boolean(approved);
  els.confirmBackdrop.hidden = true;
  syncMobileScrollLock();
  const resolver = state.confirmResolver;
  const returnFocus = state.confirmReturnFocus;
  state.confirmResolver = null;
  state.confirmReturnFocus = null;
  if (returnFocus && typeof returnFocus.focus === "function") {
    window.setTimeout(() => returnFocus.focus(), 0);
  }
  if (typeof resolver === "function") {
    resolver(approved);
  }
  return Boolean(approved);
}

function openConfirmDialog({
  eyebrow = "Подтверждение",
  title = "Продолжить действие?",
  message = "Подтвердите действие.",
  confirmLabel = "Продолжить",
  cancelLabel = "Отмена",
  secondaryLabel = null,
  secondaryValue = false,
  dismissValue = false,
  returnFocus = null,
} = {}) {
  if (
    !els.confirmBackdrop ||
    !els.confirmTitle ||
    !els.confirmMessage ||
    !els.confirmApproveButton
  ) {
    return Promise.resolve(false);
  }

  if (typeof state.confirmResolver === "function") {
    resolveConfirmDialog(false);
  }

  state.confirmReturnFocus = returnFocus || document.activeElement;
  els.confirmEyebrow.textContent = eyebrow;
  els.confirmTitle.textContent = title;
  els.confirmMessage.textContent = message;
  els.confirmCancelButton.textContent = cancelLabel;
  if (els.confirmDismissButton) {
    els.confirmDismissButton.textContent = cancelLabel;
  }
  if (els.confirmSecondaryButton) {
    els.confirmSecondaryButton.hidden = !secondaryLabel;
    els.confirmSecondaryButton.textContent = secondaryLabel || "Нет";
  }
  els.confirmApproveButton.textContent = confirmLabel;
  els.confirmBackdrop.hidden = false;
  syncMobileScrollLock();

  return new Promise((resolve) => {
    state.confirmResolver = resolve;
    if (els.confirmSecondaryButton) {
      els.confirmSecondaryButton.onclick = () => resolveConfirmDialog(secondaryValue);
    }
    if (els.confirmDismissButton) {
      els.confirmDismissButton.onclick = () => resolveConfirmDialog(dismissValue);
    }
    window.setTimeout(() => els.confirmApproveButton?.focus(), 0);
  });
}

export {
  closeToast,
  copyChatMessage,
  openConfirmDialog,
  resolveConfirmDialog,
  setFooter,
  setHealthBadge,
  setInlineStatus,
  showToast,
};
