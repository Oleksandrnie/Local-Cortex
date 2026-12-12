let tooltipTimer = null;

let activeTooltipTarget = null;

function getTooltipNode() {
  let node = document.getElementById("appTooltip");
  if (!node) {
    node = document.createElement("div");
    node.id = "appTooltip";
    node.className = "app-tooltip";
    node.hidden = true;
    document.body.appendChild(node);
  }
  return node;
}

function clearTooltipTimer() {
  if (tooltipTimer) {
    window.clearTimeout(tooltipTimer);
    tooltipTimer = null;
  }
}

function positionTooltip(node, target) {
  const rect = target.getBoundingClientRect();
  const gap = 10;
  const margin = 10;
  const viewportWidth = window.innerWidth || document.documentElement.clientWidth || 0;
  const viewportHeight = window.innerHeight || document.documentElement.clientHeight || 0;
  const maxWidth = Math.min(340, Math.max(180, viewportWidth - margin * 2));
  node.style.maxWidth = `${maxWidth}px`;

  const tooltipRect = node.getBoundingClientRect();
  let left = rect.right + gap;
  let top = rect.top + rect.height / 2 - tooltipRect.height / 2;

  if (left + tooltipRect.width > viewportWidth - margin) {
    left = rect.left - tooltipRect.width - gap;
  }
  if (left < margin) {
    left = Math.min(viewportWidth - tooltipRect.width - margin, Math.max(margin, rect.left));
  }

  top = Math.max(margin, Math.min(top, viewportHeight - tooltipRect.height - margin));
  node.style.left = `${Math.round(left)}px`;
  node.style.top = `${Math.round(top)}px`;
}

function showTooltip(target) {
  const text = target?.dataset?.tooltip || "";
  if (!text) return;
  const node = getTooltipNode();
  node.textContent = text;
  node.hidden = false;
  node.classList.remove("app-tooltip--visible");
  positionTooltip(node, target);
  window.requestAnimationFrame(() => {
    node.classList.add("app-tooltip--visible");
  });
}

function scheduleTooltip(target) {
  clearTooltipTimer();
  activeTooltipTarget = target;
  tooltipTimer = window.setTimeout(() => {
    if (activeTooltipTarget === target) {
      showTooltip(target);
    }
  }, 250);
}

function hideTooltip() {
  clearTooltipTimer();
  activeTooltipTarget = null;
  const node = document.getElementById("appTooltip");
  if (!node) return;
  node.classList.remove("app-tooltip--visible");
  node.hidden = true;
}

export {
  activeTooltipTarget,
  clearTooltipTimer,
  getTooltipNode,
  hideTooltip,
  positionTooltip,
  scheduleTooltip,
  showTooltip,
  tooltipTimer,
};
