import { ADMIN_TOKEN_HEADER, ADMIN_TOKEN_SESSION_KEY } from "./constants.js";
import { logRuntimeDiagnostic, runtimeDiagnosticContext } from "./diagnostics.js";
import { state } from "./state.js";

async function request(path, options = {}) {
  const config = {
    method: options.method || "GET",
    headers: options.headers || {},
    signal: options.signal,
  };

  if (options.body instanceof FormData) {
    config.body = options.body;
  } else if (options.body !== undefined) {
    config.headers["Content-Type"] = "application/json";
    config.body = JSON.stringify(options.body);
  }

  const response = await fetch(path, config);
  const raw = await response.text();
  let payload = {};

  if (raw) {
    try {
      payload = JSON.parse(raw);
    } catch {
      payload = { message: raw };
    }
  }

  if (response.ok) {
    return payload;
  }

  const detail = payload?.detail;
  const message =
    typeof detail === "string"
      ? detail
      : detail?.message || payload?.message || response.statusText || `HTTP ${response.status}`;
  const error = new Error(message);
  error.status = response.status;
  error.code = detail?.code || payload?.code || null;
  error.payload = payload;
  if (/^\/(chat|rag|model_settings|models)(?:[/?]|$)/.test(path)) {
    logRuntimeDiagnostic(
      "request.failed",
      { error },
      runtimeDiagnosticContext({
        profile_id:
          Number(
            options.body?.profile_id ||
              new URL(path, window.location.origin).searchParams.get("profile_id"),
          ) ||
          Number(state.activeProfileId) ||
          null,
        session_id: options.body?.session_id || null,
        model: options.body?.model_name || options.body?.model || state.selectedLlmModel,
        diagnostic_scope: path.startsWith("/chat/") ? "chat" : "request",
      }),
      "error",
    );
  }
  throw error;
}

function cachedAdminToken() {
  try {
    return String(window.sessionStorage.getItem(ADMIN_TOKEN_SESSION_KEY) || "").trim();
  } catch {
    return "";
  }
}

function cacheAdminToken(token) {
  try {
    if (token) {
      window.sessionStorage.setItem(ADMIN_TOKEN_SESSION_KEY, token);
    } else {
      window.sessionStorage.removeItem(ADMIN_TOKEN_SESSION_KEY);
    }
  } catch {
    // A private/locked browser session may disable sessionStorage.
  }
}

function requestAdminToken({ interactive = true } = {}) {
  const cached = cachedAdminToken();
  if (cached || !interactive) return cached;
  const entered = window.prompt(
    "Введите ADMIN_TOKEN для привилегированной операции localCortex",
    "",
  );
  const token = String(entered || "").trim();
  if (token) cacheAdminToken(token);
  return token;
}

async function privilegedRequest(path, options = {}, { interactive = true, retry = true } = {}) {
  const token = requestAdminToken({ interactive });
  if (!token) {
    if (!interactive) return null;
    const error = new Error("Для операции требуется ADMIN_TOKEN из .env.");
    error.code = "admin_token_required";
    throw error;
  }
  try {
    return await request(path, {
      ...options,
      headers: { ...(options.headers || {}), [ADMIN_TOKEN_HEADER]: token },
    });
  } catch (error) {
    if (error?.status === 403) {
      cacheAdminToken("");
      if (interactive && retry) {
        return privilegedRequest(path, options, { interactive: true, retry: false });
      }
    }
    throw error;
  }
}

export { cacheAdminToken, cachedAdminToken, privilegedRequest, request, requestAdminToken };
