import { readFrontendSource } from "../helpers/frontend_source.mjs";
import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import vm from "node:vm";

const source = readFrontendSource();
const start = source.indexOf("async function sendPromptText(");
const end = source.indexOf("\n}", start) + 2;
assert.ok(start >= 0 && end > start);

function harness() {
  const calls = [];
  const state = { knowledgeSearchMode: true, isSending: false };
  const controller = { load: async () => calls.push("registry") };
  const context = vm.createContext({
    state,
    runtimeControllers: { mcpSettings: controller },
    setSettingsTab: (tab) => calls.push(["tab", tab]),
    openSettings: (options) => calls.push(["open", options]),
    sendKnowledgeSearch: async (query) => calls.push(["search", query]),
    request: async (path) => calls.push(["request", path]),
  });
  vm.runInContext(source.slice(start, end), context);
  return { calls, context };
}

test("exact /mcp opens plugin settings and loads only the existing registry", async () => {
  const h = harness();
  await h.context.sendPromptText(" /mcp ");
  assert.equal(JSON.stringify(h.calls), JSON.stringify([["tab", "plugins"], ["open", { mcpOnly: true }], "registry"]));
});

test("quoted /mcp and /mcp with arguments remain ordinary user text", async () => {
  const h = harness();
  await h.context.sendPromptText("'/mcp'");
  await h.context.sendPromptText("/mcp extra");
  assert.deepEqual(h.calls, [["search", "'/mcp'"], ["search", "/mcp extra"]]);
});
