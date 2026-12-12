import { request } from "./api.js";
import { renderContextSummary } from "./messages.js";
import { setFooter, setHealthBadge } from "./notifications.js";
import { state } from "./state.js";

async function loadHealth({ silent = false } = {}) {
  try {
    const data = await request("/health");
    state.serverHealthy = true;
    state.defaultModel = data?.model || state.defaultModel;
    state.modelsDir = data?.models_dir || state.modelsDir || "";
    setHealthBadge("Онлайн", "success");
    renderContextSummary();
  } catch (error) {
    state.serverHealthy = false;
    setHealthBadge("Нет связи", "error");
    if (!silent) {
      setFooter(`Сервер недоступен: ${error.message || error}`, "error");
    }
  }
}

export { loadHealth };
