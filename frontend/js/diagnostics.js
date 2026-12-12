import { chatDiagnosticsEnabledForProfile } from "./profile-preferences.js";
import { activeProfileRagEnabled } from "./rag.js";
import { emitRuntimeDiagnostic } from "./runtime_diagnostics.mjs";
import { state } from "./state.js";
import { readStored } from "./storage.js";

function knowledgeSearchWaitSeconds() {
  const value = Number(readStored("localcortex.knowledgeSearchWaitSeconds", "30"));
  return Number.isInteger(value) && value >= 1 && value <= 86400 ? value : 30;
}

const runtimeDiagnosticSeen = new Set();

function runtimeDiagnosticContext(overrides = {}) {
  const scope = Object.fromEntries(
    Object.entries(overrides).filter(([, value]) => value !== undefined),
  );
  const profileId = scope.profile_id ?? (Number(state.activeProfileId) || null);
  const sameProfile = Number(profileId) === Number(state.activeProfileId);
  const sameModel = scope.model === undefined || scope.model === state.selectedLlmModel;
  const settings = sameProfile && sameModel ? state.modelSettingsState?.effective || {} : {};
  const context = {
    profile_id: profileId,
    session_id: sameProfile ? state.currentSessionId : null,
    model: sameProfile ? state.selectedLlmModel : null,
    thinking: sameProfile && sameModel ? (settings.ollama_think ?? "auto") : null,
    output_tokens: settings.output_tokens ?? settings.max_tokens,
    thinking_tokens: settings.thinking_tokens,
    rag_context_enabled: sameProfile ? activeProfileRagEnabled() : null,
    ...scope,
  };
  const setup = state.embeddingSetup;
  if (setup && Number(setup.profile_id) === Number(context.profile_id)) {
    context.embedding_status = setup.active
      ? "ready"
      : setup.operation?.status === "running"
        ? "indexing"
        : "not_configured";
    context.embedding_provider = setup.provider?.provider;
    context.embedding_model = setup.model;
  }
  return context;
}

function logRuntimeDiagnostic(event, data = {}, context = null, level = "info", key = null) {
  const isChatDiagnostic =
    String(event || "").startsWith("chat.") ||
    (event === "request.failed" && context?.diagnostic_scope === "chat");
  if (
    isChatDiagnostic &&
    !chatDiagnosticsEnabledForProfile(context?.profile_id ?? state.activeProfileId)
  )
    return;
  if (key) {
    if (runtimeDiagnosticSeen.has(key)) return;
    if (runtimeDiagnosticSeen.size >= 200)
      runtimeDiagnosticSeen.delete(runtimeDiagnosticSeen.values().next().value);
    runtimeDiagnosticSeen.add(key);
  }
  emitRuntimeDiagnostic(event, context || runtimeDiagnosticContext(), data, level);
}

export {
  knowledgeSearchWaitSeconds,
  logRuntimeDiagnostic,
  runtimeDiagnosticContext,
  runtimeDiagnosticSeen,
};
