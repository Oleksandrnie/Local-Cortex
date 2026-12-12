import { readFrontendHtml } from "../helpers/frontend_source.mjs";
import { readFrontendSource } from "../helpers/frontend_source.mjs";
import assert from "node:assert/strict";
import fs from "node:fs";

const html = readFrontendHtml();
const script = readFrontendSource();

assert.match(html, /id="memTurnsInput"[^>]*min="0"[^>]*max="100"/);
assert.match(html, /Одна пара — сообщение пользователя и завершённый ответ ассистента/);
assert.match(script, /messages\?profile_id=/);
assert.match(script, /reasoning\?profile_id=.*session_id=/);
assert.match(script, /rag\/status.*session_id=/s);
assert.match(script, /Число последних завершённых пар user \+ assistant только из текущего чата/);

console.log("✔ profile/session UI requests and history-turn semantics are explicit");
