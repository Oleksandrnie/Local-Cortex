import { readFrontendSource } from "../helpers/frontend_source.mjs";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import vm from "node:vm";

const source = readFrontendSource();

function transcriptionHarness(preset) {
  const requests = [];
  const notices = [];
  const inserted = [];
  const context = vm.createContext({
    ASR_STUDIO_DEFAULT_PROMPT_PRESET: "ru",
    ASR_PROMPT_PRESETS: ["auto", "ru", "en"],
    ASR_STUDIO_DEFAULT_MODEL: "large-v3-turbo",
    ASR_DEFAULT_BEAM_SIZE: 5,
    ASR_DEFAULT_THREADS: 4,
    ASR_TOOL_ORIGIN: "asr_tool",
    VOICE_TRANSCRIPTION_TIMEOUT_MS: 60000,
    AbortController,
    FormData: class {
      fields = new Map();
      append(key, value) { this.fields.set(key, value); }
    },
    state: {
      activeProfileId: 7,
      currentSessionId: "synthetic-session",
      selectedPromptPreset: preset,
      selectedWhisperModel: "large-v3-turbo",
      selectedAsrBeamSize: 5,
      selectedAsrThreads: 4,
    },
    els: { asrToolOutput: {}, composerMenuButton: {}, transcribeInput: { value: "file" } },
    request: async (path, options) => {
      requests.push({ path, fields: options.body.fields });
      return { id: "synthetic-task" };
    },
    waitForVoiceTranscriptionTask: async () => ({ text: "Synthetic transcript" }),
    transcriptionTimeoutForFile: () => 60000,
    getSelectedChatWhisperModel: () => "small",
    audioExtensionForMimeType: () => "webm",
    insertVoiceTranscript: (text) => inserted.push(text),
    renderVoiceRecordButton() {},
    renderAsrTool() {},
    setFooter: (...args) => notices.push(args),
    setInlineStatus: (...args) => notices.push(args),
    loadAsrToolHistory: async () => {},
    loadSessions: async () => {},
    isAbortError: () => false,
    isEmptyVoiceTranscriptionError: () => false,
  });
  for (const name of ["normalizePromptPreset", "languageForPromptPreset", "normalizeAsrBeamSize", "normalizeAsrThreads",
    "transcribeVoiceBlob", "runAsrToolTranscription", "handleTranscription"]) {
    const start = source.search(new RegExp(`(?:async )?function ${name}\\(`));
    assert.ok(start >= 0, `Function ${name} exists`);
    vm.runInContext(source.slice(start, source.indexOf("\n}\n", start) + 2), context);
  }
  return { context, requests, notices, inserted };
}

for (const [preset, language] of [["auto", "auto"], ["ru", "ru"], [" EN ", "en"]]) {
  test(`dictation, Studio and chat attachments share the ${language} ASR language`, async () => {
    const h = transcriptionHarness(preset);
    const file = { name: "synthetic.webm", type: "audio/webm", size: 1024 };
    await h.context.transcribeVoiceBlob(file, file.type);
    assert.equal(await h.context.runAsrToolTranscription(file), true);
    await h.context.handleTranscription(file);

    assert.equal(h.requests.length, 3);
    for (const request of h.requests) {
      assert.equal(request.path, "/transcribe/tasks");
      assert.equal(request.fields.get("language"), language);
      assert.equal(request.fields.get("prompt_preset"), language);
      assert.equal(request.fields.has("role_keywords"), false);
    }
    assert.deepEqual(h.inserted, ["Synthetic transcript"]);
    assert.equal(h.context.els.asrToolOutput.value, "Synthetic transcript");
    assert.equal(h.context.state.isVoiceTranscribing, false);
    assert.equal(h.context.state.asrToolIsTranscribing, false);
    assert.equal(h.context.state.isTranscribing, false);
    assert.equal(h.notices.some((notice) => notice.at(-1) === "error"), false);
    assert.equal(h.requests[0].fields.get("store_result"), "false");
    assert.equal(h.requests[1].fields.get("store_result"), "true");
    assert.equal(h.requests[1].fields.get("profile_id"), "7");
    assert.equal(h.requests[2].fields.get("session_id"), "synthetic-session");
  });
}
