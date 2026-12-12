import { test } from "node:test";
import assert from "node:assert/strict";

test("chat usage updates, resets for another chat, and ignores stale responses", async () => {
  const popover = { textContent: "", innerHTML: "" };
  const chart = { style: { setProperty: (_key, value) => (chart.progress = value) } };
  globalThis.document = {
    getElementById: () => popover,
    querySelector: () => chart,
  };
  const { state } = await import("../../frontend/js/state.js");
  const { refreshChatUsage } = await import("../../frontend/js/analytics.js");
  state.activeProfileId = 1;
  state.currentSessionId = "first";
  let resolveFirst;
  globalThis.fetch = () => new Promise((resolve) => (resolveFirst = resolve));
  const old = refreshChatUsage();
  state.currentSessionId = "second";
  globalThis.fetch = async () => ({
    ok: true,
    text: async () =>
      JSON.stringify({
        totals: { requests: 1, input_tokens: 20, output_tokens: 5 },
        context: { used_tokens: 20, limit_tokens: 100 },
      }),
  });
  await refreshChatUsage();
  assert.equal(chart.progress, "20%");
  assert.match(popover.innerHTML, /Контекст: 20 \/ 100/);
  assert.match(popover.innerHTML, /Токены исходящие: 5/);
  resolveFirst({
    ok: true,
    text: async () => JSON.stringify({ context: { used_tokens: 90, limit_tokens: 100 } }),
  });
  await old;
  assert.equal(chart.progress, "20%");
  state.currentSessionId = null;
  await refreshChatUsage();
  assert.equal(chart.progress, "0%");
  assert.match(popover.innerHTML, /Контекст: 0/);
});
