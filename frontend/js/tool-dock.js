import { els, state } from "./state.js";

function renderToolDock() {
  if (!els.toolDock) return;
  const items = [];
  if (state.asrToolIsMinimized) {
    items.push(`
      <button class="tool-dock__item tool-dock__item--minimized" type="button" data-tool-dock="asr" aria-pressed="false">
        <span class="tool-dock__title">Транскрибация</span>
        <span class="tool-dock__meta">Свернуто</span>
      </button>
    `);
  }
  if (state.ttsToolIsMinimized) {
    items.push(`
      <button class="tool-dock__item tool-dock__item--minimized" type="button" data-tool-dock="tts" aria-pressed="false">
        <span class="tool-dock__title">Озвучивание</span>
        <span class="tool-dock__meta">Свернуто</span>
      </button>
    `);
  }

  if (!items.length) {
    els.toolDock.innerHTML = "";
    els.toolDock.hidden = true;
    return;
  }

  els.toolDock.hidden = false;
  els.toolDock.innerHTML = items.join("");
}

export { renderToolDock };
