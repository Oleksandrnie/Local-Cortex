import { request } from "./api.js";
import { setFooter, setInlineStatus } from "./notifications.js";
import { els, state } from "./state.js";
import { escapeHtml } from "./text-format.js";

function pluginStatusLabel(plugin) {
  if (!plugin?.trusted) return "Detected, not trusted";
  if (plugin?.enabled && plugin?.effective_enabled) return "Enabled";
  return "Disabled";
}

function pluginStatusClass(plugin) {
  if (!plugin?.trusted) return "plugin-status--untrusted";
  if (plugin?.enabled && plugin?.effective_enabled) return "plugin-status--enabled";
  return "plugin-status--disabled";
}

function renderPluginPills(items, emptyText = "none", extraClass = "") {
  if (!Array.isArray(items) || !items.length) {
    return `<span class="plugin-pill plugin-pill--muted">${escapeHtml(emptyText)}</span>`;
  }
  return items
    .map((item) => `<span class="plugin-pill ${extraClass}">${escapeHtml(item)}</span>`)
    .join("");
}

function pluginDocUrl(plugin, doc) {
  const pluginId = String(plugin?.id || "").trim();
  const path = String(doc?.path || "").trim();
  if (!pluginId || !path) return "";
  if (doc?.url) return String(doc.url);
  const encodedPath = path
    .split("/")
    .map((part) => encodeURIComponent(part))
    .join("/");
  return `/plugins/${encodeURIComponent(pluginId)}/docs/${encodedPath}`;
}

function renderPluginDocs(plugin) {
  const docs = Array.isArray(plugin?.docs_status) ? plugin.docs_status : [];
  if (!docs.length) {
    return '<span class="plugin-pill plugin-pill--muted">no docs</span>';
  }
  return docs
    .map((doc) => {
      const available = doc?.available === true;
      const className = available ? "plugin-pill" : "plugin-pill plugin-pill--muted";
      const suffix = available ? "" : " (missing)";
      const label = `${doc?.path || "doc"}${suffix}`;
      const url = pluginDocUrl(plugin, doc);
      if (available && url) {
        return `<a class="${className} plugin-doc-link" href="${escapeHtml(url)}" target="_blank" rel="noopener">${escapeHtml(label)}</a>`;
      }
      return `<span class="${className}">${escapeHtml(label)}</span>`;
    })
    .join("");
}

function renderPluginSecurityWarnings(plugin) {
  const warnings = Array.isArray(plugin?.security_warnings)
    ? plugin.security_warnings
    : Array.isArray(plugin?.handler_status?.security_warnings)
      ? plugin.handler_status.security_warnings
      : [];
  if (!warnings.length) return "";
  return `<div class="plugin-warning">Security warnings: ${renderPluginPills(warnings, "none", "plugin-pill--danger")}</div>`;
}

function renderPluginCard(plugin) {
  const id = String(plugin?.id || "");
  const trusted = plugin?.trusted === true;
  const disabled = state.pluginsLoading || !trusted;
  const checked = trusted && plugin?.enabled === true;
  const dangerous = Array.isArray(plugin?.dangerous_permissions)
    ? plugin.dangerous_permissions
    : [];
  const warning = dangerous.length
    ? `<div class="plugin-warning">Dangerous permissions: ${renderPluginPills(dangerous, "none", "plugin-pill--danger")}</div>`
    : "";
  const trustNote = trusted
    ? "Trusted backend handler available."
    : "Detected, but not trusted. Execution unavailable.";
  const securityWarnings = renderPluginSecurityWarnings(plugin);

  return `
    <article class="plugin-card" data-plugin-id="${escapeHtml(id)}">
      <div class="plugin-card__main">
        <div class="plugin-card__title-row">
          <div>
            <strong>${escapeHtml(plugin?.name || id || "Plugin")}</strong>
            <span>${escapeHtml(plugin?.id || "unknown")} • ${escapeHtml(plugin?.type || "unknown")} • v${escapeHtml(plugin?.version || "0")}</span>
          </div>
          <span class="plugin-status ${pluginStatusClass(plugin)}">${escapeHtml(pluginStatusLabel(plugin))}</span>
        </div>
        <p>${escapeHtml(plugin?.description || "")}</p>
        <div class="plugin-meta-row">
          <span class="plugin-meta-row__label">Permissions</span>
          <span>${renderPluginPills(plugin?.permissions, "none")}</span>
        </div>
        ${warning}
        ${securityWarnings}
        <div class="plugin-meta-row">
          <span class="plugin-meta-row__label">Docs</span>
          <span>${renderPluginDocs(plugin)}</span>
        </div>
        <p class="plugin-note">${escapeHtml(plugin?.security_note || trustNote)}</p>
      </div>
      <label class="field field--checkbox plugin-toggle">
        <input type="checkbox" data-plugin-toggle="${escapeHtml(id)}" ${checked ? "checked" : ""} ${disabled ? "disabled" : ""} />
        <span>${checked ? "Enabled" : "Disabled"}</span>
      </label>
    </article>
  `;
}

function renderInvalidPluginCard(plugin) {
  const errors = Array.isArray(plugin?.errors) ? plugin.errors : ["Invalid plugin manifest"];
  return `
    <article class="plugin-card plugin-card--invalid">
      <div class="plugin-card__main">
        <div class="plugin-card__title-row">
          <div>
            <strong>${escapeHtml(plugin?.plugin_dir || "Invalid plugin")}</strong>
            <span>${escapeHtml(plugin?.manifest_path || "plugin.json")}</span>
          </div>
          <span class="plugin-status plugin-status--invalid">Invalid</span>
        </div>
        <div class="plugin-warning">${renderPluginPills(errors, "invalid", "plugin-pill--danger")}</div>
      </div>
    </article>
  `;
}

function renderPlugins() {
  const plugins = Array.isArray(state.pluginsState?.plugins) ? state.pluginsState.plugins : [];
  const invalidPlugins = Array.isArray(state.pluginsState?.invalid_plugins)
    ? state.pluginsState.invalid_plugins
    : [];
  const trustedIds = Array.isArray(state.pluginsState?.trusted_plugin_ids)
    ? state.pluginsState.trusted_plugin_ids
    : [];
  const enabledCount = plugins.filter((plugin) => plugin?.effective_enabled).length;

  if (els.refreshPluginsButton) {
    els.refreshPluginsButton.disabled = state.pluginsLoading;
    els.refreshPluginsButton.textContent = state.pluginsLoading ? "Обновление…" : "Обновить";
  }

  if (els.pluginsSummary) {
    els.pluginsSummary.innerHTML = `
      <span>Installed: <strong>${plugins.length}</strong></span>
      <span>Enabled: <strong>${enabledCount}</strong></span>
      <span>Trusted ids: <strong>${escapeHtml(trustedIds.join(", ") || "none")}</strong></span>
    `;
  }

  if (!els.pluginsList) return;
  if (state.pluginsLoading && !plugins.length && !invalidPlugins.length) {
    els.pluginsList.innerHTML = '<p class="subtle">Загружаю plugins registry…</p>';
    return;
  }

  if (!plugins.length && !invalidPlugins.length) {
    els.pluginsList.innerHTML = `
      <div class="plugins-empty">
        <strong>No plugins installed.</strong>
        <span>${escapeHtml(state.pluginsState?.message || "Add a plugin folder to plugins/ to make it appear here.")}</span>
      </div>
    `;
    return;
  }

  els.pluginsList.innerHTML = [
    ...plugins.map(renderPluginCard),
    ...invalidPlugins.map(renderInvalidPluginCard),
  ].join("");
}

async function loadPlugins({ silent = false } = {}) {
  state.pluginsLoading = true;
  renderPlugins();
  try {
    const data = await request("/plugins");
    state.pluginsState = {
      plugins: Array.isArray(data?.plugins) ? data.plugins : [],
      invalid_plugins: Array.isArray(data?.invalid_plugins) ? data.invalid_plugins : [],
      trusted_plugin_ids: Array.isArray(data?.trusted_plugin_ids) ? data.trusted_plugin_ids : [],
      message: data?.message || "",
    };
    if (!silent) {
      const count = state.pluginsState.plugins.length + state.pluginsState.invalid_plugins.length;
      setInlineStatus(
        els.pluginsStatus,
        count ? "Plugins registry обновлён." : "Plugins не установлены.",
        "success",
      );
    }
  } catch (error) {
    if (!silent) {
      setInlineStatus(
        els.pluginsStatus,
        `Не удалось загрузить plugins: ${error.message || error}`,
        "error",
      );
    }
  } finally {
    state.pluginsLoading = false;
    renderPlugins();
  }
}

async function setPluginEnabled(pluginId, enabled) {
  const id = String(pluginId || "").trim();
  if (!id || state.pluginsLoading) return;

  state.pluginsLoading = true;
  renderPlugins();
  setInlineStatus(els.pluginsStatus, enabled ? "Включаю plugin…" : "Отключаю plugin…", "warning");

  try {
    const data = await request(`/plugins/${encodeURIComponent(id)}/enabled`, {
      method: "POST",
      body: { enabled: Boolean(enabled) },
    });
    state.pluginsState = {
      plugins: Array.isArray(data?.plugins) ? data.plugins : [],
      invalid_plugins: Array.isArray(data?.invalid_plugins) ? data.invalid_plugins : [],
      trusted_plugin_ids: Array.isArray(data?.trusted_plugin_ids) ? data.trusted_plugin_ids : [],
      message: data?.message || "",
    };
    setInlineStatus(els.pluginsStatus, enabled ? "Plugin включён." : "Plugin отключён.", "success");
    setFooter(enabled ? "Plugin включён." : "Plugin отключён.", "success");
  } catch (error) {
    setInlineStatus(
      els.pluginsStatus,
      `Не удалось изменить plugin: ${error.message || error}`,
      "error",
    );
    setFooter(`Plugin: ${error.message || error}`, "error");
    await loadPlugins({ silent: true });
  } finally {
    state.pluginsLoading = false;
    renderPlugins();
  }
}

export {
  loadPlugins,
  pluginDocUrl,
  pluginStatusClass,
  pluginStatusLabel,
  renderInvalidPluginCard,
  renderPluginCard,
  renderPluginDocs,
  renderPluginPills,
  renderPluginSecurityWarnings,
  renderPlugins,
  setPluginEnabled,
};
