import test from "node:test";
import assert from "node:assert/strict";
import { createMcpSettings } from "../../frontend/js/mcp_settings.mjs";

class Element {
  constructor(tag = "div") {
    this.tagName = tag; this.children = []; this.handlers = {}; this.attributes = {};
    this.value = ""; this.hidden = false; this.disabled = false; this.textContent = "";
    this.focusCount = 0; this.isConnected = true; this.className = "";
  }
  markConnected(node, value) { if (!node || typeof node !== "object") return; node.isConnected = value; node.children?.forEach((child) => this.markConnected(child, value)); }
  append(...nodes) { nodes.forEach((node) => this.markConnected(node, true)); this.children.push(...nodes); }
  prepend(...nodes) { this.children.unshift(...nodes); }
  replaceChildren(...nodes) { this.children.forEach((node) => this.markConnected(node, false)); this.children = [...nodes]; this.append(...nodes); }
  addEventListener(name, fn) { this.handlers[name] = fn; }
  setAttribute(name, value) { this.attributes[name] = value; }
  focus() { this.focusCount++; }
  showModal() { this.open = true; }
  close() { this.open = false; this.handlers.close?.(); }
}

function fixture(request, { profileId = 3, sessionId = "session-a" } = {}) {
  const ids = ["mcpLoadButton", "mcpServerForm", "mcpNameInput", "mcpUrlInput", "mcpSaveButton", "mcpCancelButton", "mcpServersList", "mcpStatus", "mcpActionsList", "mcpActionDialog", "mcpActionDialogContent", "mcpActionConfirm", "mcpActionCancel", "mcpActionClose", "mcpActionStatus"];
  const elements = Object.fromEntries(ids.map((id) => [id, new Element()]));
  const doc = { getElementById: (id) => elements[id], createElement: (tag) => new Element(tag) };
  const context = { profileId, sessionId };
  const ui = createMcpSettings({ request, doc, getActiveProfileId: () => context.profileId, getActiveSessionId: () => context.sessionId });
  return { ui, elements, context };
}

const action = (overrides = {}) => ({
  id: "action-1", profile_id: 3, session_id: "session-a", operation: "send_email",
  preview: "To: <img src=x onerror=alert(1)>\nSubject: <script>x</script>\n\nBody <svg onload=x>",
  status: "pending", created_at: "2026-12-10T10:00:00Z", expires_at: "2099-12-10T10:00:00Z", ...overrides,
});

test("write permission stays disabled until read access is granted and uses the write profile API", async () => {
  const calls = [];
  let server = { id: "server-1", name: "Synthetic", url: "http://127.0.0.1/mcp", status: "connected", tools: [], enabled_profile_ids: [], write_enabled_profile_ids: [] };
  const request = async (path, options = {}) => {
    calls.push({ path, options });
    if (path === "/mcp/servers") return { servers: [server] };
    if (path.includes("/write-profiles/")) server = { ...server, write_enabled_profile_ids: options.body.enabled ? [3] : [] };
    else server = { ...server, enabled_profile_ids: options.body.enabled ? [3] : [], write_enabled_profile_ids: [] };
    return server;
  };
  const { ui, elements } = fixture(request);
  await ui.load();
  let card = elements.mcpServersList.children[0];
  let labels = card.children.filter((node) => node.tagName === "label");
  const writeToggle = labels[1].children[0];
  assert.equal(writeToggle.disabled, true);
  assert.equal(calls.length, 2, "loading only lists servers and checks the current session's pending actions");
  labels[0].children[0].checked = true;
  await labels[0].children[0].handlers.change();
  card = elements.mcpServersList.children[0];
  labels = card.children.filter((node) => node.tagName === "label");
  const enabledWriteToggle = labels[1].children[0];
  assert.equal(enabledWriteToggle.disabled, false);
  enabledWriteToggle.checked = true;
  await enabledWriteToggle.handlers.change();
  assert.deepEqual(calls[3], { path: "/mcp/servers/server-1/write-profiles/3", options: { method: "POST", body: { enabled: true } } });
  assert.match(elements.mcpStatus.textContent, /Каждое действие требует подтверждения/);
});

test("pending action preview is inert and no final request runs before explicit confirm", async () => {
  const calls = [];
  const pendingAction = action();
  const request = async (path, options = {}, auth) => {
    calls.push({ path, options, auth });
    if (path === "/mcp/servers") return { servers: [] };
    if (path.startsWith("/mcp/actions?")) return { actions: [pendingAction] };
    return { ...pendingAction, status: "completed", result: { message: "Сервер подтвердил отправку." } };
  };
  const { ui, elements } = fixture(request);
  await ui.load();
  const listText = elements.mcpActionsList.children.flatMap((node) => [node.textContent, ...node.children.map((child) => child.textContent)]).join(" ");
  assert.match(listText, /Отправить письмо/);
  assert.doesNotMatch(listText, /send_email/, "cards show a readable action title instead of an internal command name");
  const card = elements.mcpActionsList.children[0];
  const opener = card.children.at(-1);
  opener.handlers.click();
  assert.equal(elements.mcpActionDialog.open, true);
  const preview = elements.mcpActionDialogContent.children.find((node) => node.tagName === "pre");
  assert.match(preview.textContent, /<img src=x onerror=alert\(1\)>/);
  assert.equal(preview.children.length, 0, "untrusted preview stays plain text");
  assert.match(elements.mcpActionDialogContent.children[1].textContent, /Отправить письмо/);
  const operationDetails = elements.mcpActionDialogContent.children.find((node) => node.tagName === "details");
  assert.match(operationDetails.children[1].textContent, /^send_email$/);
  assert.equal(calls.filter((call) => call.path.includes("/confirm")).length, 0);
  const confirming = elements.mcpActionConfirm.handlers.click();
  assert.equal(elements.mcpActionConfirm.disabled, true);
  elements.mcpActionConfirm.handlers.click();
  await confirming;
  const finalCalls = calls.filter((call) => call.path.endsWith("/confirm"));
  assert.equal(finalCalls.length, 1);
  assert.deepEqual(finalCalls[0].options, { method: "POST", body: { profile_id: 3, session_id: "session-a" } });
  assert.equal(typeof finalCalls[0].options.body.profile_id, "number");
  assert.deepEqual(finalCalls[0].auth, { retry: false });
  assert.match(elements.mcpActionStatus.textContent, /Выполнено.*Сервер подтвердил отправку/);
  assert.doesNotMatch(elements.mcpActionStatus.textContent, /\[object Object\]/);
  assert.equal(elements.mcpActionConfirm.hidden, true, "terminal result cannot be resent");
  assert.equal(opener.focusCount, 0, "dialog remains open to show the result");
  elements.mcpActionClose.handlers.click();
  assert.equal(elements.mcpActionsList.focusCount, 1, "closing a terminal result returns focus to the action list after its opener disappears");
});

test("Escape closes the review dialog without confirming or cancelling the action", async () => {
  const calls = [];
  const request = async (path) => { calls.push(path); return path === "/mcp/servers" ? { servers: [] } : { actions: [action()] }; };
  const { ui, elements } = fixture(request);
  await ui.load();
  const opener = elements.mcpActionsList.children[0].children.at(-1);
  opener.handlers.click();
  elements.mcpActionDialog.close();
  assert.equal(elements.mcpActionDialog.open, false);
  assert.equal(opener.focusCount, 1);
  assert.ok(calls.every((path) => !path.endsWith("/confirm") && !path.endsWith("/cancel")));
});

test("the explicit cancel button cancels once and never calls confirm", async () => {
  const calls = [];
  const request = async (path, options = {}, auth) => {
    calls.push({ path, options, auth });
    if (path === "/mcp/servers") return { servers: [] };
    if (path.startsWith("/mcp/actions?")) return { actions: [action()] };
    return { ...action(), status: "cancelled" };
  };
  const { ui, elements } = fixture(request);
  await ui.load();
  elements.mcpActionsList.children[0].children.at(-1).handlers.click();
  await elements.mcpActionCancel.handlers.click();
  assert.equal(calls.filter((call) => call.path.endsWith("/cancel")).length, 1);
  assert.equal(calls.filter((call) => call.path.endsWith("/confirm")).length, 0);
  const cancellation = calls.find((call) => call.path.endsWith("/cancel"));
  assert.deepEqual(cancellation.auth, { retry: false });
  assert.deepEqual(cancellation.options.body, { profile_id: 3, session_id: "session-a" });
  assert.equal(typeof cancellation.options.body.profile_id, "number");
  assert.match(elements.mcpActionStatus.textContent, /Отменено/);
  assert.equal(elements.mcpActionCancel.hidden, true);
});

test("pending actions are not fetched or displayed without an active session", async () => {
  const calls = [];
  const request = async (path) => { calls.push(path); return { servers: [] }; };
  const { ui, elements } = fixture(request, { sessionId: null });
  await ui.load();
  assert.deepEqual(calls, ["/mcp/servers"]);
  assert.match(elements.mcpActionsList.children[0].textContent, /выбранной переписки/);
});

test("expired actions are locked and never reach confirm or cancel endpoints", async () => {
  const calls = [];
  const request = async (path) => { calls.push(path); return path === "/mcp/servers" ? { servers: [] } : { actions: [action({ expires_at: "2000-01-01T00:00:00Z" })] }; };
  const { ui, elements } = fixture(request);
  await ui.load();
  const cardButton = elements.mcpActionsList.children[0].children.at(-1);
  assert.equal(cardButton.disabled, true);
  cardButton.handlers.click();
  assert.equal(elements.mcpActionConfirm.disabled, true);
  assert.match(elements.mcpActionStatus.textContent, /истёк/);
  assert.ok(calls.every((path) => !path.endsWith("/confirm") && !path.endsWith("/cancel")));
});

test("a context switch during confirmation ignores the old result and prevents another send", async () => {
  let resolveFinal;
  const calls = [];
  const request = async (path) => {
    calls.push(path);
    if (path === "/mcp/servers") return { servers: [] };
    if (path.startsWith("/mcp/actions?")) return { actions: [action()] };
    return new Promise((resolve) => { resolveFinal = resolve; });
  };
  const { ui, elements, context } = fixture(request);
  await ui.load();
  elements.mcpActionsList.children[0].children.at(-1).handlers.click();
  const pending = elements.mcpActionConfirm.handlers.click();
  context.sessionId = "session-b";
  ui.refreshProfile();
  resolveFinal({ ...action(), status: "completed", result: { message: "sent" } });
  await pending;
  assert.equal(calls.filter((path) => path.endsWith("/confirm")).length, 1);
  assert.equal(elements.mcpActionDialog.open, false);
  assert.doesNotMatch(elements.mcpActionStatus.textContent, /sent/);
});

test("ambiguous confirmation failure is shown as unknown and never auto-retried", async () => {
  const calls = [];
  const request = async (path) => {
    calls.push(path);
    if (path === "/mcp/servers") return { servers: [] };
    if (path.startsWith("/mcp/actions?")) return { actions: [action()] };
    throw new Error("connection lost");
  };
  const { ui, elements } = fixture(request);
  await ui.load();
  elements.mcpActionsList.children[0].children.at(-1).handlers.click();
  await elements.mcpActionConfirm.handlers.click();
  assert.equal(calls.filter((path) => path.endsWith("/confirm")).length, 1);
  assert.match(elements.mcpActionStatus.textContent, /неизвестен.*Не отправляйте действие повторно/);
  assert.equal(elements.mcpActionConfirm.hidden, true);
});
