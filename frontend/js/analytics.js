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
let pendingScope = null;
let displayedScope = null;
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
    return `<section class="analytics-breakdown"><h4>${title}</h4><p class="analytics-breakdown__empty">За выбранный период данных нет.</p></section>`;
  return `<section class="analytics-breakdown"><h4>${title}</h4><div class="analytics-table-wrap"><table class="analytics-table"><thead><tr><th scope="col">${title}</th>${metrics.map(([, caption]) => `<th scope="col">${caption}</th>`).join("")}<th scope="col">Вызовы</th></tr></thead><tbody>${rows.map((row) => `<tr><th scope="row">${escapeHtml(String(label(row)))}</th>${metrics.map(([key]) => `<td>${formatTokens(row[key])}</td>`).join("")}<td>${formatTokens(row.requests)}</td></tr>`).join("")}</tbody></table></div></section>`;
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

async function refreshChatUsage() {
  const popover = document.getElementById("chatUsagePopover");
  const chart = document.querySelector(".chat-usage__chart");
  if (!popover || !chart) return;
  const sessionId = state.currentSessionId;
  const profileId = state.activeProfileId;
  const scope = `${profileId || ""}:${sessionId || ""}`;
  if (scope !== displayedScope) {
    displayedScope = scope;
    pendingScope = null;
    chart.style.setProperty("--context-progress", "0%");
    popover.textContent = "Загрузка статистики…";
  }
  if (pendingScope === scope) return;
  const id = ++chatRequest;
  let totals = {};
  let context = {};
  if (sessionId && profileId) {
    pendingScope = scope;
    try {
      const query = new URLSearchParams({ profile_id: profileId, session_id: sessionId });
      const data = await request(`/analytics/usage?${query}`);
      if (
        id !== chatRequest ||
        sessionId !== state.currentSessionId ||
        profileId !== state.activeProfileId
      )
        return;
      totals = data.totals || {};
      context = data.context || {};
    } catch {
      if (id === chatRequest) popover.textContent = "Статистика временно недоступна.";
      return;
    } finally {
      if (id === chatRequest) pendingScope = null;
    }
  }
  const used = context.used_tokens ?? (totals.requests ? null : 0);
  const limit = context.limit_tokens;
  const progress = limit > 0 && used != null ? Math.min(100, Math.max(0, (used / limit) * 100)) : 0;
  chart.style.setProperty("--context-progress", `${progress}%`);
  const count = (value) => formatTokens(value ?? (totals.requests ? null : 0));
  popover.innerHTML = `Контекст: ${formatTokens(used)} / ${formatTokens(limit)}<br>Токены входящие: ${count(totals.input_tokens)} / Нет данных<br>Токены исходящие: ${count(totals.output_tokens)} / Нет данных`;
}

function showChatUsage() {
  const popover = document.getElementById("chatUsagePopover");
  if (!popover) return;
  popover.hidden = false;
  document.getElementById("chatUsageButton")?.setAttribute("aria-expanded", "true");
  void refreshChatUsage();
}

function initDatePickers() {
  const fields = [...document.querySelectorAll(".analytics-date-field")];
  const dateLabel = new Intl.DateTimeFormat("ru-RU", {
    day: "2-digit",
    month: "2-digit",
    year: "numeric",
  });
  const monthLabel = new Intl.DateTimeFormat("ru-RU", { month: "long", year: "numeric" });
  const iso = (date) =>
    `${date.getFullYear()}-${String(date.getMonth() + 1).padStart(2, "0")}-${String(date.getDate()).padStart(2, "0")}`;
  const parse = (value) => {
    const [year, month, day] = value.split("-").map(Number);
    return year && month && day ? new Date(year, month - 1, day) : new Date();
  };
  const close = () =>
    fields.forEach((field) => {
      field.querySelector(".analytics-calendar").hidden = true;
      field.querySelector("button[data-date-picker]").setAttribute("aria-expanded", "false");
    });
  fields.forEach((field) => {
    const input = field.querySelector("input");
    const trigger = field.querySelector("button[data-date-picker]");
    const calendar = field.querySelector(".analytics-calendar");
    if (!input.value) input.value = iso(new Date());
    let month = parse(input.value);
    const updateLabel = () => {
      trigger.textContent = input.value ? dateLabel.format(parse(input.value)) : "ДД.ММ.ГГГГ";
    };
    const render = () => {
      const year = month.getFullYear();
      const index = month.getMonth();
      const offset = (new Date(year, index, 1).getDay() + 6) % 7;
      const days = new Date(year, index + 1, 0).getDate();
      calendar.innerHTML = `<div class="analytics-calendar__header"><button type="button" data-month="-1" aria-label="Предыдущий месяц">‹</button><strong>${monthLabel.format(month)}</strong><button type="button" data-month="1" aria-label="Следующий месяц">›</button></div><div class="analytics-calendar__grid">${["Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Вс"].map((day) => `<span>${day}</span>`).join("")}${"<span></span>".repeat(offset)}${Array.from(
        { length: days },
        (_, i) => {
          const date = iso(new Date(year, index, i + 1));
          return `<button type="button" data-date="${date}"${date === input.value ? ' class="is-selected" aria-current="date"' : ""}>${i + 1}</button>`;
        },
      ).join(
        "",
      )}</div><button class="analytics-calendar__clear" type="button" data-clear>Очистить дату</button>`;
    };
    updateLabel();
    trigger.addEventListener("click", () => {
      const opening = calendar.hidden;
      close();
      if (opening) {
        month = parse(input.value);
        render();
        calendar.hidden = false;
        trigger.setAttribute("aria-expanded", "true");
      }
    });
    calendar.addEventListener("click", (event) => {
      const button = event.target.closest("button");
      if (!button) return;
      if (button.dataset.month) {
        month = new Date(month.getFullYear(), month.getMonth() + Number(button.dataset.month), 1);
        render();
        return;
      }
      if (button.dataset.date || button.hasAttribute("data-clear")) {
        input.value = button.dataset.date || "";
        updateLabel();
        close();
        trigger.focus();
        input.dispatchEvent(new Event("change", { bubbles: true }));
      }
    });
  });
  document.addEventListener("pointerdown", (event) => {
    if (!event.target.closest(".analytics-date-field")) close();
  });
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") close();
  });
}

function initAnalytics() {
  if (initialized) return;
  initialized = true;
  initDatePickers();
  document.getElementById("refreshAnalyticsButton")?.addEventListener("click", loadAnalytics);
  for (const id of ["analyticsProfileSelect", "analyticsDateFrom", "analyticsDateTo"]) {
    document.getElementById(id)?.addEventListener("change", loadAnalytics);
  }
  void refreshChatUsage();
  setInterval(refreshChatUsage, 5000);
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

export { initAnalytics, loadAnalytics, refreshChatUsage, renderAnalyticsProfiles };
