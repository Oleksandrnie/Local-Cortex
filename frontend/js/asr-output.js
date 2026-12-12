import { getAsrPipelineStageSettings } from "./asr-settings.js";
import { renderAsrTool } from "./asr-tool.js";
import { ASR_ANALYSIS_MODES, ASR_PIPELINE_STAGES, STORAGE_KEYS } from "./constants.js";
import { setInlineStatus } from "./notifications.js";
import {
  asrFullAnalysisEnabled,
  getAsrAnalysisModeConfig,
  normalizeAsrAnalysisMode,
} from "./profile-preferences.js";
import { els, state } from "./state.js";
import { writeStored } from "./storage.js";
import {
  escapeHtml,
  formatDateTime,
  formatRichMessage,
  stripRichTextToPlain,
} from "./text-format.js";

function getAsrActionLabel(action) {
  return (
    {
      clean: "очистка",
      summary: "быстрое саммари",
      smart_summary: "умное саммари",
      tasks: "задачи",
      full: "полный анализ",
    }[action] || "обработка"
  );
}

function getAsrActionStageKeys(action) {
  return (
    {
      clean: ["cleaner"],
      summary: ["summary"],
      smart_summary: ["structurer", "summary"],
      tasks: ["segmenter", "structurer"],
      full: ["segmenter", "speaker_resolver", "structurer", "summary"],
    }[action] || ASR_PIPELINE_STAGES.map((stage) => stage.key)
  );
}

function asrRunStageEnabled(run, stageKey) {
  const pipelineSettings = run?.used_settings?.pipeline;
  if (!pipelineSettings || typeof pipelineSettings !== "object") return true;
  const stageSettings = pipelineSettings[stageKey];
  return !stageSettings || stageSettings.enabled !== false;
}

function getAsrPipelineStagesForDisplay(run, activeAction) {
  const action = activeAction || run?.action || "";
  const routeStageKeys = new Set(getAsrActionStageKeys(action));
  const timings =
    run?.stage_timings && typeof run.stage_timings === "object" ? run.stage_timings : {};
  const warningText = Array.isArray(run?.warnings) ? run.warnings.join("\n") : "";
  return ASR_PIPELINE_STAGES.filter((stage) => {
    const belongsToRoute = routeStageKeys.has(stage.key);
    const hasResult = Boolean(timings[stage.key]) || warningText.includes(`${stage.key}_failed`);
    if (!belongsToRoute && !hasResult) return false;
    if (run && belongsToRoute && !asrRunStageEnabled(run, stage.key) && !hasResult) return false;
    if (
      !run &&
      activeAction &&
      belongsToRoute &&
      getAsrPipelineStageSettings(stage.key).enabled === false
    )
      return false;
    return true;
  });
}

function renderAsrAnalysisModeControl() {
  const selectedId = normalizeAsrAnalysisMode(state.asrToolAnalysisMode);
  if (selectedId !== state.asrToolAnalysisMode) {
    state.asrToolAnalysisMode = selectedId;
    writeStored(STORAGE_KEYS.asrAnalysisMode, selectedId);
  }
  const selectedMode = getAsrAnalysisModeConfig(selectedId);
  const menuOpen = Boolean(state.asrToolAnalysisModeMenuOpen);

  const modeDescription = selectedMode?.description || "Выберите режим анализа транскрипции.";
  if (els.asrToolAnalysisModeLabel) {
    els.asrToolAnalysisModeLabel.textContent = selectedMode?.label || "Умное саммари";
  }
  if (els.asrToolAnalysisModeDescription) {
    els.asrToolAnalysisModeDescription.textContent = modeDescription;
  }
  if (els.asrToolAnalysisHelpButton) {
    els.asrToolAnalysisHelpButton.setAttribute("data-tooltip", modeDescription);
    els.asrToolAnalysisHelpButton.setAttribute("aria-label", modeDescription);
  }
  if (els.asrToolAnalysisModeButton) {
    const disabled =
      state.asrToolIsTranscribing ||
      state.asrToolPipelineBusy ||
      state.asrToolStopping ||
      !state.activeProfileId;
    els.asrToolAnalysisModeButton.disabled = disabled;
    els.asrToolAnalysisModeButton.setAttribute("aria-expanded", menuOpen ? "true" : "false");
  }
  if (els.asrToolAnalysisModeMenu) {
    els.asrToolAnalysisModeMenu.hidden = !menuOpen;
    els.asrToolAnalysisModeMenu.innerHTML = ASR_ANALYSIS_MODES.map((mode) => {
      const active = mode.id === selectedId;
      const disabled = Boolean(mode.requiresFullAnalysis && !asrFullAnalysisEnabled());
      const description = disabled
        ? "Отключён в настройках ASR; включается только после предупреждения о нагрузке."
        : mode.description;
      return `
        <button class="asr-analysis-mode__option" type="button" role="menuitemradio"
          data-asr-analysis-mode="${escapeHtml(mode.id)}" aria-checked="${active ? "true" : "false"}"
          aria-disabled="${disabled ? "true" : "false"}"${disabled ? ' tabindex="-1"' : ""}>
          <span class="asr-analysis-mode__check" aria-hidden="true">${active ? "✓" : ""}</span>
          <span class="asr-analysis-mode__option-copy">
            <strong>${escapeHtml(mode.label)}</strong>
            <small>${escapeHtml(description)}</small>
          </span>
        </button>
      `;
    }).join("");
  }
  if (els.asrToolRunAnalysisButton) {
    const content = String(els.asrToolOutput?.value || "").trim();
    els.asrToolRunAnalysisButton.disabled =
      !content ||
      !state.activeProfileId ||
      state.asrToolIsTranscribing ||
      state.asrToolPipelineBusy ||
      state.asrToolStopping;
    const small = els.asrToolRunAnalysisButton.querySelector("small");
    if (small) {
      small.textContent = selectedMode ? selectedMode.label : "Использовать выбранный режим";
    }
  }
}

function getAsrStageStatus(stageKey, run) {
  const timings =
    run?.stage_timings && typeof run.stage_timings === "object" ? run.stage_timings : {};
  if (timings[stageKey]) return "completed";
  const warningText = Array.isArray(run?.warnings) ? run.warnings.join("\n") : "";
  if (warningText.includes(`${stageKey}_failed`)) return "error";
  return "pending";
}

function renderAsrPipelineSteps(run) {
  if (!els.asrToolPipelineSteps) return;
  const activeAction = state.asrToolPipelineBusy ? state.asrToolPipelineAction : "";
  const activePreset = state.asrToolPipelineBusy ? state.asrToolPipelinePreset : "";
  let hasActiveStage = false;
  const stages = getAsrPipelineStagesForDisplay(run, activeAction);
  const html = stages
    .map((stage) => {
      let status = getAsrStageStatus(stage.key, run);
      if (status === "pending" && activeAction && !hasActiveStage) {
        status = "active";
        hasActiveStage = true;
      }
      const icon = status === "completed" ? "✓" : status === "error" ? "!" : "•";
      return `
      <span class="pipeline-step pipeline-step--${escapeHtml(status)}">
        <span class="pipeline-step__icon" aria-hidden="true">${escapeHtml(icon)}</span>
        <span>${escapeHtml(stage.label)}</span>
      </span>
    `;
    })
    .join("");
  els.asrToolPipelineSteps.innerHTML = html;
  els.asrToolPipelineSteps.hidden = (!run && !activeAction && !activePreset) || !stages.length;
}

function getAsrTranscriptTitle(transcript) {
  if (!transcript) return "Файл не выбран";
  const labels =
    transcript.labels && typeof transcript.labels === "object" ? transcript.labels : {};
  return stripRichTextToPlain(
    labels.file_name || transcript.name || transcript.summary || "Транскрипт",
  );
}

function getAsrTranscriptMeta(transcript) {
  if (!transcript) return "Загрузите аудио или видео для транскрибации";
  return [
    transcript.language || "Язык auto",
    formatDateTime(transcript.updated_at || transcript.created_at),
    state.asrToolPipelineRun ? "анализ готов" : "текст готов",
  ]
    .filter(Boolean)
    .join(" • ");
}

function getAsrWorkflowStatus(stepKey) {
  const hasOutput = Boolean((els.asrToolOutput?.value || "").trim());
  const hasRun = Boolean(state.asrToolPipelineRun);
  if (stepKey === "upload") {
    if (hasOutput || state.asrToolSelectedTranscript) return "completed";
    return state.asrToolIsTranscribing ? "completed" : "active";
  }
  if (stepKey === "transcribe") {
    if (state.asrToolIsTranscribing) return "active";
    return hasOutput ? "completed" : "pending";
  }
  if (stepKey === "analysis") {
    if (state.asrToolPipelineBusy) return "active";
    return hasRun ? "completed" : hasOutput ? "active" : "pending";
  }
  if (stepKey === "export") {
    return hasRun ? "active" : "pending";
  }
  return "pending";
}

function renderAsrWorkflow() {
  document.querySelectorAll("[data-asr-workflow-step]").forEach((step) => {
    const status = getAsrWorkflowStatus(step.dataset.asrWorkflowStep || "");
    step.dataset.status = status;
    const index = step.querySelector(".asr-workflow__index");
    if (index) {
      index.textContent =
        status === "completed"
          ? "✓"
          : step.dataset.asrWorkflowStep === "upload"
            ? "1"
            : step.dataset.asrWorkflowStep === "transcribe"
              ? "2"
              : step.dataset.asrWorkflowStep === "analysis"
                ? "3"
                : "4";
    }
    const sub = step.querySelector("small");
    if (sub) {
      const labels = {
        upload: status === "completed" ? "Файл загружен" : "Выберите файл",
        transcribe: state.asrToolIsTranscribing
          ? "В работе"
          : status === "completed"
            ? "Готово"
            : "Ожидает файл",
        analysis: state.asrToolPipelineBusy
          ? "В работе"
          : status === "completed"
            ? "Готово"
            : "Выберите действие",
        export: status === "active" ? "Можно сохранить" : "Сохраните результат",
      };
      sub.textContent = labels[step.dataset.asrWorkflowStep] || "";
    }
  });
}

function setAsrToolTab(tabName) {
  const allowed = new Set(["text", "summary", "tasks", "roles"]);
  state.asrToolActiveTab = allowed.has(tabName) ? tabName : "text";
  renderAsrTool();
}

function renderAsrTabs() {
  document.querySelectorAll("[data-asr-tab]").forEach((button) => {
    const active = button.dataset.asrTab === state.asrToolActiveTab;
    button.classList.toggle("asr-tab--active", active);
    button.setAttribute("aria-selected", active ? "true" : "false");
  });
  document.querySelectorAll("[data-asr-tab-panel]").forEach((panel) => {
    panel.classList.toggle(
      "asr-tab-panel--active",
      panel.dataset.asrTabPanel === state.asrToolActiveTab,
    );
  });
}

function formatAsrTasksOutput(run) {
  const structured = run?.structured_json;
  if (!structured || typeof structured !== "object" || Array.isArray(structured)) {
    return "Задачи появятся после анализа транскрипта.";
  }
  const parts = [];
  [
    ["Задачи", structured.tasks, "tasks"],
    ["Предложения / варианты", structured.proposals || structured.solutions],
    ["Подтверждённые решения", structured.decisions],
    ["Риски", structured.risks],
    ["Открытые вопросы", structured.open_questions],
    ["Следующие действия", structured.next_steps],
  ].forEach(([title, value, kind]) => {
    const block = formatStructuredSection(title, value, kind);
    if (block) parts.push(block);
  });
  return parts.join("\n\n").trim() || "В анализе нет выделенных задач.";
}

function formatAsrRolesOutput(run) {
  const mapping = Array.isArray(run?.speaker_mapping) ? run.speaker_mapping : [];
  if (!mapping.length) return "";
  return mapping
    .map((item) => {
      const speaker = item.speaker || "Unknown speaker";
      const confidence =
        typeof item.confidence === "number"
          ? `, уверенность ${Math.round(item.confidence * 100)}%`
          : "";
      return `#${item.segment_id}: ${speaker}${confidence}\n${stripRichTextToPlain(item.text || "")}`;
    })
    .join("\n\n");
}

function getAsrToolSelectedContent() {
  const run = state.asrToolPipelineRun;
  if (state.asrToolActiveTab === "text") {
    return String(els.asrToolOutput?.value || "").trim();
  }
  if (state.asrToolActiveTab === "tasks") {
    const text = formatAsrTasksOutput(run);
    return text.startsWith("Задачи появятся") ? "" : text;
  }
  if (state.asrToolActiveTab === "roles") {
    return formatAsrRolesOutput(run);
  }
  return formatAsrPipelineRun(run);
}

function renderAsrFileCard() {
  if (els.asrToolFileTitle) {
    els.asrToolFileTitle.textContent = getAsrTranscriptTitle(state.asrToolSelectedTranscript);
  }
  if (els.asrToolFileMeta) {
    els.asrToolFileMeta.textContent = getAsrTranscriptMeta(state.asrToolSelectedTranscript);
  }
}

function applyAsrTextSearch() {
  const query = String(els.asrToolSearchInput?.value || "").trim();
  if (!query) return;
  if (state.asrToolActiveTab === "text") {
    const textarea = els.asrToolOutput;
    if (!textarea) return;
    const haystack = textarea.value.toLowerCase();
    const index = haystack.indexOf(query.toLowerCase());
    if (index >= 0) {
      textarea.focus();
      textarea.setSelectionRange(index, index + query.length);
    }
    return;
  }
  const content = getAsrToolSelectedContent().toLowerCase();
  const found = content.includes(query.toLowerCase());
  setInlineStatus(
    els.asrToolStatus,
    found ? "Совпадение найдено в текущем результате." : "В текущем результате совпадений нет.",
    found ? "success" : "warning",
  );
  if (found) {
    els.asrToolPipelineOutput?.scrollIntoView({ block: "nearest" });
  }
}

function normalizeStructuredItems(value) {
  if (Array.isArray(value)) return value;
  if (typeof value === "string") {
    const normalized = value.trim();
    if (
      normalized &&
      !["не указано", "не зафиксировано", "requires clarification"].includes(
        normalized.toLowerCase(),
      )
    ) {
      return [normalized];
    }
  }
  return [];
}

function formatStructuredItem(item) {
  if (typeof item === "string") {
    return isEmptyStructuredValue(item) ? "" : item;
  }
  if (!item || typeof item !== "object") {
    return "";
  }
  const title = item.task || item.title || item.name || item.text || item.value || "";
  const details = [
    item.responsible && item.responsible !== "не указано"
      ? `ответственный: ${item.responsible}`
      : "",
    item.status && item.status !== "не указано" ? `статус: ${item.status}` : "",
    item.deadline && item.deadline !== "не указано" ? `срок: ${item.deadline}` : "",
  ].filter(Boolean);
  return [title, details.length ? `(${details.join(", ")})` : ""].filter(Boolean).join(" ");
}

function isEmptyStructuredValue(value) {
  const text = String(value || "")
    .trim()
    .toLowerCase();
  return (
    !text ||
    [
      "no specific agreement found",
      "not specified",
      "none",
      "n/a",
      "не указано",
      "не зафиксировано",
    ].includes(text)
  );
}

function formatTaskItem(item) {
  if (typeof item === "string") {
    return isEmptyStructuredValue(item) ? "" : `- ${item}`;
  }
  if (!item || typeof item !== "object") {
    return "";
  }
  const task = item.task || item.title || item.name || item.text || "";
  if (isEmptyStructuredValue(task)) return "";
  const lines = [`- ${task}`];
  const context = item.context || item.details || item.description || item.evidence || "";
  if (!isEmptyStructuredValue(context)) {
    lines.push(`  Контекст: ${context}`);
  }
  const responsible = item.responsible || item.owner || "";
  if (!isEmptyStructuredValue(responsible)) {
    lines.push(`  Ответственный: ${responsible}`);
  }
  const status = item.status || "";
  if (!isEmptyStructuredValue(status)) {
    lines.push(`  Статус: ${status}`);
  }
  const deadline = item.deadline || "";
  if (!isEmptyStructuredValue(deadline)) {
    lines.push(`  Срок: ${deadline}`);
  }
  return lines.join("\n");
}

function formatStructuredSection(title, value, kind = "") {
  const items = normalizeStructuredItems(value).map(formatStructuredItem).filter(Boolean);
  if (!items.length) return "";
  if (kind === "tasks") {
    const taskItems = normalizeStructuredItems(value).map(formatTaskItem).filter(Boolean);
    if (!taskItems.length) return "";
    return [`## ${title}`, ...taskItems].join("\n");
  }
  return [`## ${title}`, ...items.map((item) => `- ${item}`)].join("\n");
}

function formatStructuredData(structured) {
  if (!structured || typeof structured !== "object" || Array.isArray(structured)) {
    return "";
  }
  const parts = [];
  const topic = structured.topic || structured.theme;
  if (topic) {
    parts.push(`## Тема\n${topic}`);
  }
  if (structured.summary) {
    parts.push(`## Суть\n${structured.summary}`);
  }
  [
    ["Подтверждённые решения", structured.decisions],
    ["Предложения / варианты", structured.proposals || structured.solutions],
    ["Договорённости", structured.agreements],
    ["Задачи", structured.tasks, "tasks"],
    ["Риски", structured.risks],
    ["Открытые вопросы", structured.open_questions],
    ["Следующие действия", structured.next_steps],
    ["Ответственные", structured.owners || structured.responsible],
    ["Сроки", structured.deadlines || structured.schedules],
  ].forEach(([title, value, kind]) => {
    const block = formatStructuredSection(title, value, kind);
    if (block) parts.push(block);
  });
  return parts.join("\n\n").trim();
}

function formatAsrPipelineRun(run) {
  if (!run) return "";
  const parts = [];
  if (run.summary) {
    return normalizeAsrDisplayMarkdown(run.summary);
  } else if (run.structured_json) {
    const formatted = formatStructuredData(run.structured_json);
    parts.push(
      formatted || `Структурированные данные:\n${JSON.stringify(run.structured_json, null, 2)}`,
    );
  }
  if (!parts.length && run.cleaned_transcript) {
    parts.push(run.cleaned_transcript);
  }
  return normalizeAsrDisplayMarkdown(parts.join("\n\n"));
}

function normalizeAsrDisplayMarkdown(value) {
  return String(value || "")
    .replace(/\r\n?/g, "\n")
    .split("\n")
    .filter((line) => !/^\s*-{3,}\s*$/.test(line))
    .join("\n")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
}

function renderAsrMarkdownOutput(value, emptyText = "") {
  const text = normalizeAsrDisplayMarkdown(value);
  if (!text) {
    return emptyText ? `<p class="subtle">${escapeHtml(emptyText)}</p>` : "";
  }
  return formatRichMessage(text);
}

export {
  applyAsrTextSearch,
  asrRunStageEnabled,
  formatAsrPipelineRun,
  formatAsrRolesOutput,
  formatAsrTasksOutput,
  formatStructuredData,
  formatStructuredItem,
  formatStructuredSection,
  formatTaskItem,
  getAsrActionLabel,
  getAsrActionStageKeys,
  getAsrPipelineStagesForDisplay,
  getAsrStageStatus,
  getAsrToolSelectedContent,
  getAsrTranscriptMeta,
  getAsrTranscriptTitle,
  getAsrWorkflowStatus,
  isEmptyStructuredValue,
  normalizeAsrDisplayMarkdown,
  normalizeStructuredItems,
  renderAsrAnalysisModeControl,
  renderAsrFileCard,
  renderAsrMarkdownOutput,
  renderAsrPipelineSteps,
  renderAsrTabs,
  renderAsrWorkflow,
  setAsrToolTab,
};
