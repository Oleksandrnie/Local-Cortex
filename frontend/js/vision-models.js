// Vision catalog has its own selection; installed weights share the Ollama inventory.
import { getModelId } from "./model-runtime.js";
import { state } from "./state.js";

export function getVisionModels() {
  return (Array.isArray(state.visionModels) ? state.visionModels : []).filter((item) =>
    getModelId(item),
  );
}
