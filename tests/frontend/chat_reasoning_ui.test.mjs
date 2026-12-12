import { readFrontendCss, readFrontendHtml } from "../helpers/frontend_source.mjs";
import { readFrontendSource } from "../helpers/frontend_source.mjs";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import { runInNewContext } from "node:vm";

const html = readFrontendHtml();
const javascript = readFrontendSource();
const css = readFrontendCss();

test("LLM settings expose separate output and thinking budgets", () => {
  assert.match(html, /id="maxTokensInput"[\s\S]*id="thinkingTokensInput"/);
  assert.match(javascript, /output_tokens:\s*parseOptionalNumber\(els\.maxTokensInput/);
  assert.match(javascript, /thinking_tokens:\s*parseOptionalNumber\(els\.thinkingTokensInput/);
  assert.match(html, /id="thinkingTokensInput"[^>]*min="2048"[^>]*placeholder="4096"/);
});

test("Chat/LLM library groups models and keeps secondary actions in an accessible disclosure", () => {
  const renderLibrary = javascript.match(/function renderChatModelLibrary\(\) \{[\s\S]*?\n\}/)?.[0];
  assert.ok(renderLibrary, "model library function must be present");

  assert.match(renderLibrary, /renderGroup\(\s*"Установлены в Ollama"/);
  assert.match(renderLibrary, /renderGroup\(\s*"Доступны для установки"/);
  assert.match(renderLibrary, /model-row__primary/);
  assert.match(renderLibrary, /<details class="model-row__menu">/);
  assert.match(renderLibrary, /data-chat-model-action="update"/);
  assert.match(renderLibrary, /data-chat-model-action="delete"/);
  assert.match(renderLibrary, /data-model-help>Сведения/);
  assert.match(css, /\.model-library__list\s*\{\s*display:\s*grid;\s*gap:/);
  assert.match(css, /\.model-row__menu summary:focus-visible/);
  assert.match(css, /body\.theme-light \.model-row__menu-panel/);
});

test("quick Thinking control is visible for declared thinking-capable models", () => {
  assert.match(javascript, /quickThinkingControl\.hidden = !shouldShowThinkingToggleForModel\(modelName\)/);
  assert.match(javascript, /quickThinkingMobileControl\.hidden = !shouldShowThinkingToggleForModel\(modelName\)/);
  assert.match(javascript, /MODEL_SETTINGS_OVERRIDE_KEYS = \[[\s\S]*"output_tokens",[\s\S]*"thinking_tokens",/);
  assert.match(javascript, /buildModelSettingsPayload\(\{ ollama_think: nextMode \}\)/);
  assert.match(javascript, /quickThinkingMenu\?\.addEventListener\("click", handleQuickThinkingMenuClick\)/);
  assert.match(javascript, /quickThinkingMobileMenu\?\.addEventListener\("click", handleQuickThinkingMenuClick\)/);
  assert.match(javascript, /quickThinkingMobileControl\.dataset\.thinkingMode = nextMode/);
});

test("mobile chat and session actions meet the 44px tap target", () => {
  assert.match(css, /@media \(max-width: 768px\)[\s\S]*\.session-mini-button \{[\s\S]*min-height: var\(--mobile-touch-target\)/);
  assert.match(css, /@media \(max-width: 768px\)[\s\S]*\.message-copy-button \{[\s\S]*min-height: var\(--mobile-touch-target\)/);
});

test("reasoning is lazy-loaded into an accessible read-only dialog", () => {
  assert.match(html, /id="reasoningBackdrop"[\s\S]*role="dialog"[\s\S]*aria-modal="true"/);
  assert.match(html, /<pre[^>]+id="reasoningContent"[^>]+tabindex="0"/);
  assert.match(javascript, /\/chat\/messages\/\$\{encodeURIComponent\(id\)\}\/reasoning\?profile_id=/);
  assert.match(javascript, /data-reasoning-message-id=/);
  assert.match(javascript, /aria-label="Открыть reasoning ответа localCortex"/);
  assert.match(javascript, /if \(!els\.reasoningBackdrop\?\.hidden\)/);
});

test("reasoning SSE reveals the icon and updates an open modal live", () => {
  assert.match(javascript, /source\.addEventListener\("reasoning"/);
  assert.match(javascript, /consumeChatTaskReasoning\(task, data\.text, data\.sequence\)/);
  assert.match(javascript, /reasoning_delta: chunk/);
  assert.match(javascript, /has_reasoning: Boolean\(current\.has_reasoning \|\| nextReasoning \|\| updates\.has_reasoning\)/);
  assert.match(javascript, /state\.reasoningMessageId[\s\S]*els\.reasoningContent\.textContent = nextReasoning/);
  assert.match(javascript, /const shouldRenderMessages = !updates\.reasoning_delta \|\| !current\.has_reasoning/);
  assert.match(javascript, /if \(isAssistantMessageActive\(message\)\) \{[\s\S]*return;[\s\S]*const result = await request/);
  assert.match(javascript, /mergeReasoningSnapshot\(\s*currentMessage\?\.live_reasoning,\s*result\.reasoning,?\s*\)/);
  assert.match(javascript, /lastReasoningSequence/);
});

test("reasoning controls cover focus, themes, and mobile sizing", () => {
  assert.match(javascript, /state\.reasoningReturnFocus = trigger/);
  assert.match(javascript, /returnFocus\?\.focus\?\.\(\)/);
  assert.match(css, /\.message-reasoning-button:focus-visible/);
  assert.match(css, /body\.theme-light \.reasoning-dialog__content/);
  assert.match(css, /@media[\s\S]*\.reasoning-dialog__content/);
});

test("user and completed assistant messages share an editable Chat to RAG dialog", () => {
  assert.match(javascript, /const canExportChat =\s*!message.pending &&\s*hasContent &&\s*\(role === "user" \|\| \(role === "assistant" && status === "completed"\)\)/);
  assert.match(javascript, /data-chat-rag-index=/);
  assert.match(javascript, /openChatRagDialog\(chatRagButton\.dataset\.chatRagIndex, chatRagButton\)/);
  assert.match(javascript, /isChatExport \? "\/rag\/chat-contexts" : "\/rag\/vision-contexts"/);
  assert.match(javascript, /visionRagTextInput\.value = content/);
  assert.match(javascript, /state\.visionRagReturnFocus = trigger/);
});

test("user and assistant Copy share the raw message clipboard path", () => {
  assert.match(javascript, /const canCopy = !message.pending && hasContent && \(role === "user" \|\| role === "assistant"\)/);
  assert.match(javascript, /data-copy-index="\$\{index\}"/);
  assert.match(javascript, /const message = Number\.isFinite\(index\) \? state\.messages\[index\] : null;/);
  assert.match(javascript, /await copyChatMessage\(message\)/);
  assert.match(javascript, /function showToast\([\s\S]*dedupe = true/);
  assert.match(javascript, /data-chat-rag-index=/);
});

test("message copy repeats its success toast and reports clipboard failure", async () => {
  const source = javascript.match(/async function copyChatMessage\(message\) \{[\s\S]*?\n\}/)?.[0];
  assert.ok(source, "copyChatMessage helper should exist");

  const copied = [];
  const toasts = [];
  let failClipboard = false;
  const copyChatMessage = runInNewContext(`(${source})`, {
    copyText: async (value) => {
      if (failClipboard) throw new Error("clipboard unavailable");
      copied.push(value);
    },
    showToast: (...args) => toasts.push(args),
  });

  await copyChatMessage({ content: "synthetic user text" });
  await copyChatMessage({ content: "synthetic assistant text" });
  assert.deepEqual(copied, ["synthetic user text", "synthetic assistant text"]);
  assert.equal(toasts.length, 2);
  assert.deepEqual(toasts.map(([, , options]) => ({ title: options.title, dedupe: options.dedupe })), [
    { title: "Скопировано", dedupe: false },
    { title: "Скопировано", dedupe: false },
  ]);

  failClipboard = true;
  await copyChatMessage({ content: "synthetic failed copy" });
  assert.equal(toasts.length, 3);
  assert.deepEqual([toasts[2][0], toasts[2][1], toasts[2][2].title], ["Не удалось скопировать сообщение.", "error", "Ошибка"]);
});
