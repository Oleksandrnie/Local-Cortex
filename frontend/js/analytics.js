import { request } from "./api.js";
import { state } from "./state.js";
import { escapeHtml } from "./text-format.js";

const metrics = [
  ["total_tokens", "Всего"],
  ["input_tokens", "Вход"],
  ["output_tokens", "Выход"],
  ["cached_tokens", "Кэш"],
  ["thinking_tokens", "Thinking"],
];
const numberFormat = new Intl.NumberFormat("ru-RU");
let analyticsRequest = 0;
let chatRequest = 0;
let initialized = false;

function formatTokens(value) {
  return value == null || !Number.isFinite(Number(value))
    ? "Нет данных"
    : numberFormat.format(Number(value));
}

function renderAnalyticsProfiles() {
  const select = document.getElementById("analyticsProfileSelect");
  if (!select) return;
  const selected = select.value;
  select.innerHTML =
    '<option value="">Всё приложение</option>' +
    (state.profiles || [])
      .map(
        (profile) =>
          `<option value="${escapeHtml(String(profile.id))}">${escapeHtml(profile.name || `Профиль ${profile.id}`)}</option>`,
      )
      .join("");
  select.value = [...select.options].some((option) => option.value === selected) ? selected : "";
}

function breakdownMarkup(title, rows, label) {
  if (!rows?.length)
    return `<section><h4>${title}</h4><p class="subtle">За выбранный период данных нет.</p></section>`;
  return `<section><h4>${title}</h4><div class="analytics-table-wrap"><table class="analytics-table"><thead><tr><th scope="col">${title}</th>${metrics.map(([, caption]) => `<th scope="col">${caption}</th>`).join("")}<th scope="col">Вызовы</th></tr></thead><tbody>${rows.map((row) => `<tr><th scope="row">${escapeHtml(String(label(row)))}</th>${metrics.map(([key]) => `<td>${formatTokens(row[key])}</td>`).join("")}<td>${formatTokens(row.requests)}</td></tr>`).join("")}</tbody></table></div></section>`;
}

async function loadAnalytics() {
  const status = document.getElementById("analyticsStatus");
  if (!status) return;
  renderAnalyticsProfiles();
  const query = new URLSearchParams();
  const profile = document.getElementById("analyticsProfileSelect")?.value;
  const from = document.getElementById("analyticsDateFrom")?.value;
  const to = document.getElementById("analyticsDateTo")?.value;
  if (from && to && from > to) {
    status.textContent = "Начальная дата должна быть не позже конечной.";
    return;
  }
  if (profile) query.set("profile_id", profile);
  if (from) query.set("date_from", from);
  if (to) query.set("date_to", to);
  const id = ++analyticsRequest;
  status.textContent = "Загрузка аналитики…";
  try {
    const data = await request(`/analytics/usage?${query}`);
    if (id !== analyticsRequest) return;
    const totals = data.totals || {};
    document.getElementById("analyticsTotals").innerHTML = metrics
      .map(
        ([key, title]) =>
          `<div class="analytics-metric"><span>${title}</span><strong>${formatTokens(totals[key])}</strong></div>`,
      )
      .join("");
    document.getElementById("analyticsBreakdowns").innerHTML = [
      breakdownMarkup("Модели", data.by_model, (row) => row.model || "Не указана"),
      breakdownMarkup("Инструменты", data.by_tool, (row) => row.tool || "Не указан"),
      breakdownMarkup("Даты (UTC)", data.by_date, (row) => row.date),
      breakdownMarkup(
        "Профили",
        data.by_profile,
        (row) => row.profile_name || (row.profile_id ? `Профиль ${row.profile_id}` : "Без профиля"),
      ),
    ].join("");
    status.textContent = `Вызовов: ${formatTokens(totals.requests)}. С данными: ${formatTokens(totals.reported_requests)}; без счётчика: ${formatTokens(totals.unreported_requests)}.${data.tracked_since ? ` Учёт с ${new Date(data.tracked_since).toLocaleString("ru-RU")}.` : ""}`;
  } catch (error) {
    if (id !== analyticsRequest) return;
    document.getElementById("analyticsTotals").textContent = "";
    document.getElementById("analyticsBreakdowns").textContent = "";
    status.textContent = `Не удалось загрузить аналитику: ${error.message || error}`;
  }
}

function closeChatUsage() {
  const popover = document.getElementById("chatUsagePopover");
  if (popover) popover.hidden = true;
  document.getElementById("chatUsageButton")?.setAttribute("aria-expanded", "false");
}

async function showChatUsage() {
  const popover = document.getElementById("chatUsagePopover");
  if (!popover) return;
  const sessionId = state.currentSessionId;
  const profileId = state.activeProfileId;
  popover.hidden = false;
  document.getElementById("chatUsageButton")?.setAttribute("aria-expanded", "true");
  if (!sessionId || !profileId) {
    popover.textContent = "Статистика появится после начала чата. Контекст: нет данных.";
    return;
  }
  const id = ++chatRequest;
  popover.textContent = "Загрузка статистики…";
  try {
    const query = new URLSearchParams({ profile_id: profileId, session_id: sessionId });
    const data = await request(`/analytics/usage?${query}`);
    if (
      id !== chatRequest ||
      sessionId !== state.currentSessionId ||
      profileId !== state.activeProfileId
    )
      return;
    const totals = data.totals || {};
    const context = data.context || {};
    popover.innerHTML = `<strong>Токены этого чата</strong><p>${metrics.map(([key, label]) => `${label}: ${formatTokens(totals[key])}`).join("<br>")}</p><strong>Контекст последнего запроса</strong><p>Занято: ${formatTokens(context.used_tokens)}<br>Лимит: ${formatTokens(context.limit_tokens)}</p><span class="subtle">${context.source === "estimated" ? "Оценка размера контекста." : "Контекст и расход за весь чат — разные показатели."} Недоступные счётчики не оцениваются.</span>`;
  } catch {
    if (id === chatRequest) popover.textContent = "Статистика временно недоступна.";
  }
}

function initAnalytics() {
  if (initialized) return;
  initialized = true;
  document.getElementById("refreshAnalyticsButton")?.addEventListener("click", loadAnalytics);
  for (const id of ["analyticsProfileSelect", "analyticsDateFrom", "analyticsDateTo"]) {
    document.getElementById(id)?.addEventListener("change", loadAnalytics);
  }
  const button = document.getElementById("chatUsageButton");
  button?.addEventListener("pointerenter", showChatUsage);
  button?.addEventListener("focus", showChatUsage);
  button?.addEventListener("click", showChatUsage);
  button?.closest(".chat-usage")?.addEventListener("pointerleave", () => {
    if (document.activeElement !== button) closeChatUsage();
  });
  button?.addEventListener("blur", closeChatUsage);
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") closeChatUsage();
  });
  document.addEventListener("pointerdown", (event) => {
    if (!(event.target instanceof Element) || !event.target.closest(".chat-usage"))
      closeChatUsage();
  });
}

export { initAnalytics, loadAnalytics, renderAnalyticsProfiles };
