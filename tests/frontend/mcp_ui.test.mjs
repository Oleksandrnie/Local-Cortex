import test from "node:test";
import assert from "node:assert/strict";
import { createMcpSettings } from "../../frontend/js/mcp_settings.mjs";

class Element {
  constructor(tag = "div") { this.tagName = tag; this.children = []; this.handlers = {}; this.attributes = {}; this.value = ""; this.hidden = false; this.disabled = false; this.textContent = ""; this.focusCount = 0; }
  append(...nodes) { this.children.push(...nodes); }
  prepend(...nodes) { this.children.unshift(...nodes); }
  replaceChildren(...nodes) { this.children = [...nodes]; }
  addEventListener(name, fn) { this.handlers[name] = fn; }
  reset() { for (const id of ["mcpNameInput", "mcpUrlInput"]) this.doc.getElementById(id).value = ""; }
  focus() { this.focusCount++; }
  setAttribute(name, value) { this.attributes[name] = value; }
  showModal() { this.open = true; }
  close() { this.open = false; this.handlers.close?.(); }
}
function fixture(request, options = {}) {
  const ids = ["mcpLoadButton", "mcpServerForm", "mcpNameInput", "mcpUrlInput", "mcpSaveButton", "mcpCancelButton", "mcpServersList", "mcpStatus", "mcpActionsList", "mcpActionDialog", "mcpActionDialogContent", "mcpActionConfirm", "mcpActionCancel", "mcpActionClose", "mcpActionStatus"];
  const elements = Object.fromEntries(ids.map((id) => [id, new Element()]));
  const doc = { getElementById: (id) => elements[id], createElement: (tag) => new Element(tag) };
  Object.values(elements).forEach((el) => { el.doc = doc; });
  return { ui: createMcpSettings({ request, doc, ...options }), elements };
}

test("renders untrusted server and tool metadata as inert text", async () => {
  const payload = { servers: [{ id: "1", name: "<img src=x onerror=alert(1)>", url: "javascript:alert(2)", status: "connected", tools: [{ name: "<script>run()</script>", description: "<b>bad</b>", input_schema: { title: "<svg onload=x>", type: "object" } }] }] };
  const { ui, elements } = fixture(async () => payload);
  assert.match(elements.mcpServersList.children[0].textContent, /Повторно добавлять серверы не нужно/);
  await ui.load();
  const flatten = (node) => [node.textContent, ...node.children.flatMap(flatten)].join(" ");
  const content = flatten(elements.mcpServersList);
  assert.match(content, /<img src=x onerror=alert\(1\)>/);
  assert.match(content, /<script>run\(\)<\/script>/);
  assert.match(content, /<svg onload=x>/);
  assert.equal(elements.mcpServersList.children[0].children[0].tagName, "h5");
  const card = elements.mcpServersList.children[0];
  const technical = card.children.find((node) => node.tagName === "dialog");
  assert.ok(technical);
  assert.ok(!technical.open, "technical metadata must be collapsed initially");
  assert.equal(technical.attributes["aria-labelledby"], technical.children[0].children[0].id);
  assert.match(flatten(technical), /<b>bad<\/b>/);
  assert.match(flatten(technical), /<script>run\(\)<\/script>/);
  const opener = card.children.find((node) => node.tagName === "button" && node.textContent.startsWith("Техническая информация"));
  opener.handlers.click();
  assert.equal(technical.open, true);
  technical.children[0].children.find((node) => node.tagName === "button" && node.textContent === "Закрыть").handlers.click();
  assert.equal(technical.open, false);
  assert.equal(opener.focusCount, 1, "closing the dialog returns focus to its opener");
});

test("server errors stay concise in the card while full details remain in the dialog", async () => {
  const longMessage = "Connection failed with a very long diagnostic detail. ".repeat(8);
  const { ui, elements } = fixture(async () => ({ servers: [{ id: "bad", name: "Unavailable", url: "http://127.0.0.1:1/mcp", status: "error", error: { code: "connection_failed", message: longMessage }, tools: [] }] }));
  await ui.load();
  const card = elements.mcpServersList.children[0];
  const summary = card.children.find((node) => node.className === "mcp-server-card__error");
  assert.ok(summary.textContent.length < 160);
  assert.equal(summary.title, longMessage);
  const dialog = card.children.find((node) => node.tagName === "dialog");
  const flatten = (node) => [node.textContent, ...node.children.flatMap(flatten)].join(" ");
  assert.match(flatten(dialog), new RegExp(longMessage.slice(0, 40)));
  assert.match(flatten(dialog), /connection_failed/);
});

test("CRUD and probe requests happen only after explicit UI actions", async () => {
  const calls = [];
  let record = { id: "s-1", name: "Demo", url: "https://example.test/mcp", status: "unchecked", tools: [] };
  const request = async (path, options = {}) => { calls.push([path, options]); if (path === "/mcp/servers") return { servers: [record] }; if (options.method === "DELETE") return { deleted: true }; if (path.endsWith("/check")) return { ...record, status: "connected" }; record = { ...record, ...options.body }; return record; };
  const { ui, elements } = fixture(request);
  assert.deepEqual(calls, []);
  await ui.load();
  ui.beginEdit(record); elements.mcpNameInput.value = "Updated";
  await ui.save({ preventDefault() {} });
  await ui.check("s-1");
  await ui.remove("s-1");
  assert.deepEqual(calls.map(([path, opts]) => [path, opts.method || "GET"]), [["/mcp/servers", "GET"], ["/mcp/servers/s-1", "PATCH"], ["/mcp/servers/s-1/check", "POST"], ["/mcp/servers/s-1", "DELETE"]]);
  assert.deepEqual(calls[1][1].body, { name: "Updated", url: "https://example.test/mcp" });
});

test("mail permission is a profile scoped explicit admin action", async () => {
  const calls = [];
  let activeProfile = 4;
  let record = { id: "s-1", name: "Demo", url: "http://127.0.0.1/mcp", status: "connected", tools: [], enabled_profile_ids: [] };
  const request = async (path, options = {}) => {
    calls.push([path, options]);
    if (path === "/mcp/servers") return { servers: [record] };
    record = { ...record, enabled_profile_ids: options.body.enabled ? [Number(path.split("/").at(-1))] : [] };
    return record;
  };
  const { ui, elements } = fixture(request, { getActiveProfileId: () => activeProfile });
  await ui.load();
  const card = elements.mcpServersList.children[0];
  const checkbox = card.children.find((child) => child.tagName === "label").children[0];
  assert.equal(checkbox.checked, false);
  assert.equal(calls.length, 1);
  checkbox.checked = true;
  await checkbox.handlers.change();
  assert.deepEqual(calls[1], ["/mcp/servers/s-1/profiles/4", { method: "POST", body: { enabled: true } }]);
  const content = (node) => [node.textContent, ...node.children.flatMap(content)].join(" ");
  assert.match(content(elements.mcpServersList), /Поиск и чтение почты разрешены/);
  const dialog = card.children.find((child) => child.tagName === "dialog");
  assert.match(content(dialog), /Каждое изменение почты возможно только после явного подтверждения/);
});

test("grant response for a previous profile cannot display access in the newly active profile", async () => {
  let activeProfile = 4;
  let resolveGrant;
  const record = { id: "s-1", name: "Demo", url: "http://127.0.0.1/mcp", status: "connected", tools: [], enabled_profile_ids: [] };
  const request = async (path, options = {}) => {
    if (path === "/mcp/servers") return { servers: [record] };
    return new Promise((resolve) => { resolveGrant = () => resolve({ ...record, enabled_profile_ids: options.body.enabled ? [4] : [] }); });
  };
  const { ui, elements } = fixture(request, { getActiveProfileId: () => activeProfile });
  await ui.load();
  const checkbox = elements.mcpServersList.children[0].children.find((child) => child.tagName === "label").children[0];
  checkbox.checked = true;
  const pending = checkbox.handlers.change();
  activeProfile = 9;
  ui.refreshProfile();
  resolveGrant();
  await pending;
  const refreshed = elements.mcpServersList.children[0].children.find((child) => child.tagName === "label").children[0];
  assert.equal(refreshed.checked, false);
  const content = (node) => [node.textContent, ...node.children.flatMap(content)].join(" ");
  assert.match(content(elements.mcpServersList), /доступ к почте выключен/i);
});

test("create sends local HTTP URL and preserves the returned record", async () => {
  const calls = [];
  const request = async (path, options = {}) => {
    calls.push([path, options]);
    return { id: "created", ...options.body, status: "unchecked", tools: [] };
  };
  const { ui, elements } = fixture(request);
  elements.mcpNameInput.value = "Local server";
  elements.mcpUrlInput.value = "http://127.0.0.1:3000/mcp";
  await ui.save({ preventDefault() {} });
  assert.equal(calls[0][0], "/mcp/servers");
  assert.equal(calls[0][1].method, "POST");
  assert.deepEqual(calls[0][1].body, { name: "Local server", url: "http://127.0.0.1:3000/mcp" });
  assert.equal(ui.servers[0].id, "created");
  assert.equal(ui.servers[0].status, "unchecked");
});

test("failed save is recoverable and busy state blocks cancel or a second mutation", async () => {
  let release;
  let shouldFail = true;
  const calls = [];
  const request = (path, options = {}) => {
    calls.push([path, options]);
    if (shouldFail) return Promise.reject(new Error("denied"));
    return new Promise((resolve) => { release = resolve; });
  };
  const { ui, elements } = fixture(request);
  elements.mcpNameInput.value = "Name";
  elements.mcpUrlInput.value = "http://127.0.0.1:3000/mcp";
  await ui.save({ preventDefault() {} });
  assert.match(elements.mcpStatus.textContent, /Не удалось сохранить сервер: denied/);
  shouldFail = false;
  const pending = ui.save({ preventDefault() {} });
  assert.equal(elements.mcpSaveButton.disabled, true);
  elements.mcpNameInput.value = "Changed while busy";
  ui.cancelEdit();
  await ui.save({ preventDefault() {} });
  assert.equal(calls.length, 2);
  assert.equal(elements.mcpNameInput.value, "Changed while busy");
  release({ id: "ok", name: "Name", url: "http://127.0.0.1:3000/mcp", tools: [], status: "unchecked" });
  await pending;
  assert.equal(elements.mcpNameInput.value, "");
});

test("stale load result cannot replace a newer lifecycle state", async () => {
  let resolveFirst;
  let count = 0;
  const request = () => ++count === 1 ? new Promise((resolve) => { resolveFirst = resolve; }) : Promise.resolve({ servers: [{ id: "new", name: "new", url: "https://new", tools: [] }] });
  const { ui } = fixture(request);
  const first = ui.load();
  await ui.load();
  resolveFirst({ servers: [{ id: "old", name: "old", url: "https://old", tools: [] }] });
  await first;
  assert.equal(ui.servers[0].id, "new");
});

test("recreated UI restores saved connections using cached authorization without probing", async () => {
  const saved = [{ id: 'persisted', name: 'Synthetic saved MCP', url: 'http://127.0.0.1:3000/mcp', tools: [], status: 'unchecked' }];
  const calls = [];
  const request = async (path, options, auth) => {
    calls.push({ path, options, auth });
    return { servers: saved };
  };
  for (let reload = 0; reload < 2; reload++) {
    const { ui, elements } = fixture(request, { canAutoLoad: () => true });
    await ui.ready;
    assert.equal(ui.servers[0].id, 'persisted');
    assert.equal(elements.mcpServersList.children[0].children[0].textContent, saved[0].name);
  }
  assert.equal(calls.length, 2);
  assert.ok(calls.every(({ path, options, auth }) => path === '/mcp/servers' && !options.method && auth.interactive === false));
});

test("missing cached authorization preserves a clear saved-list hint without auto requests", async () => {
  let requests = 0;
  const { ui, elements } = fixture(async () => { requests++; return { servers: [] }; });
  await ui.ready;
  assert.equal(requests, 0);
  assert.match(elements.mcpServersList.children[0].textContent, /после авторизации/);
  await ui.load();
  assert.equal(requests, 1);
});

test("expired cached auth does not prompt or pretend saved servers were deleted", async () => {
  const calls = [];
  const { ui, elements } = fixture(async (path, options, auth) => {
    calls.push(auth);
    throw Object.assign(new Error('forbidden'), { status: 403 });
  }, { canAutoLoad: () => true });
  await ui.ready;
  assert.deepEqual(calls, [{ interactive: false }]);
  assert.match(elements.mcpStatus.textContent, /повторите авторизацию/);
  assert.match(elements.mcpServersList.children[0].textContent, /Повторно добавлять серверы не нужно/);
  assert.equal(elements.mcpLoadButton.disabled, false);
});
