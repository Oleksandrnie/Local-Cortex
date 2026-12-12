export function createMcpSettings({
  request,
  doc = document,
  canAutoLoad = () => false,
  getActiveProfileId = () => null,
  getActiveSessionId = () => null,
}) {
  const refs = Object.fromEntries(
    [
      "mcpLoadButton",
      "mcpServerForm",
      "mcpNameInput",
      "mcpUrlInput",
      "mcpSaveButton",
      "mcpCancelButton",
      "mcpServersList",
      "mcpStatus",
      "mcpActionsList",
      "mcpActionDialog",
      "mcpActionDialogContent",
      "mcpActionConfirm",
      "mcpActionCancel",
      "mcpActionClose",
      "mcpActionStatus",
    ].map((id) => [id, doc.getElementById(id)]),
  );
  let servers = [];
  let loaded = false;
  let editingId = null;
  let generation = 0;
  let busy = false;
  let grantGeneration = 0;
  let technicalDialogId = 0;
  let actions = [];
  let actionGeneration = 0;
  let selectedAction = null;
  let actionBusy = false;
  let actionOpener = null;

  const status = (message) => {
    refs.mcpStatus.textContent = message;
  };
  const statusLabel = (value) =>
    ({
      unchecked: "Не проверен",
      connected: "Подключён",
      error: "Ошибка",
    })[value] ||
    value ||
    "Неизвестен";
  const actionTitles = {
    create_draft: "Создать черновик письма",
    send_email: "Отправить письмо",
    reply_email: "Ответить на письмо",
    move_email: "Переместить письмо",
    delete_email: "Переместить письмо в корзину",
    empty_trash: "Очистить корзину",
    mark_email: "Изменить отметку о прочтении",
  };
  const actionTitle = (operation) => actionTitles[operation] || "Действие с почтой";
  const actionStatusLabels = {
    pending: "Ожидает подтверждения",
    running: "Выполняется",
    completed: "Выполнено",
    cancelled: "Отменено",
    expired: "Срок истёк",
    failed: "Не выполнено",
    unknown: "Результат неизвестен",
  };

  function makeText(tag, value) {
    const element = doc.createElement(tag);
    element.textContent = value;
    return element;
  }

  function renderTool(tool) {
    const item = doc.createElement("li");
    item.append(makeText("strong", tool.name || "Без имени"));
    item.append(makeText("p", tool.description || "Описание отсутствует."));
    const details = doc.createElement("details");
    details.append(makeText("summary", "Схема параметров (JSON)"));
    details.append(makeText("pre", JSON.stringify(tool.input_schema ?? {}, null, 2)));
    item.append(details);
    return item;
  }

  function conciseError(error) {
    const message = String(error?.message || "Не удалось проверить подключение.")
      .replace(/\s+/g, " ")
      .trim();
    return message.length > 140 ? `${message.slice(0, 137)}…` : message;
  }

  function renderServer(server) {
    const card = doc.createElement("article");
    card.className = "plugin-card mcp-server-card";
    card.append(makeText("h5", server.name || "Без названия"));
    card.append(makeText("p", `Статус: ${statusLabel(server.status)}`));
    if (server.error) {
      const errorSummary = makeText("p", `Ошибка: ${conciseError(server.error)}`);
      errorSummary.className = "mcp-server-card__error";
      errorSummary.title = String(server.error.message || "");
      card.append(errorSummary);
    }
    const toolList = Array.isArray(server.tools) ? server.tools : [];
    const technical = doc.createElement("dialog");
    technical.className = "mcp-technical-dialog";
    technical.ariaLabel = "Техническая информация MCP-сервера";
    const technicalTitleId = `mcp-technical-title-${++technicalDialogId}`;
    technical.setAttribute("aria-labelledby", technicalTitleId);
    const header = doc.createElement("div");
    header.className = "mcp-technical-dialog__header";
    const title = makeText("h3", "Техническая информация");
    title.id = technicalTitleId;
    header.append(title);
    const closeTechnical = makeText("button", "Закрыть");
    closeTechnical.type = "button";
    closeTechnical.className = "button button--ghost";
    closeTechnical.setAttribute("aria-label", "Закрыть техническую информацию");
    closeTechnical.addEventListener("click", () => technical.close());
    header.append(closeTechnical);
    technical.append(header);
    const openTechnical = makeText(
      "button",
      `Техническая информация · инструментов: ${toolList.length}`,
    );
    openTechnical.type = "button";
    openTechnical.className = "button button--ghost";
    openTechnical.setAttribute("aria-haspopup", "dialog");
    openTechnical.addEventListener("click", () => {
      technical.returnFocusTarget = openTechnical;
      technical.showModal();
    });
    technical.addEventListener("close", () => technical.returnFocusTarget?.focus());
    technical.append(makeText("p", server.url || ""));
    if (server.checked_at)
      technical.append(makeText("p", `Последняя проверка: ${server.checked_at}`));
    technical.append(
      makeText(
        "p",
        "Проверка соединения не запрашивает почту и не выполняет операции. Модель должна поддерживать инструменты.",
      ),
    );
    technical.append(
      makeText(
        "p",
        "Разрешения профиля на чтение и изменения управляются отдельно. Каждое изменение почты возможно только после явного подтверждения в этом окне.",
      ),
    );
    if (server.error?.message)
      technical.append(makeText("p", `Подробности ошибки: ${server.error.message}`));
    if (server.error?.code) technical.append(makeText("p", `Код ошибки: ${server.error.code}`));
    if (server.server_info) {
      technical.append(
        makeText(
          "p",
          `Информация: ${server.server_info.name || ""} ${server.server_info.version || ""} · protocol ${server.protocol_version || "—"}`,
        ),
      );
    }

    const tools = doc.createElement("ul");
    if (toolList.length) {
      toolList.forEach((tool) => tools.append(renderTool(tool)));
    } else {
      tools.append(makeText("li", "Список инструментов пуст. Выполнение отключено."));
    }
    technical.append(tools);
    card.append(openTechnical);
    card.append(technical);

    const profileId = getActiveProfileId();
    const profileGranted =
      profileId != null &&
      (server.enabled_profile_ids || []).some((id) => String(id) === String(profileId));
    const writeGranted =
      profileId != null &&
      (server.write_enabled_profile_ids || []).some((id) => String(id) === String(profileId));
    const permissionLabel = makeText("label", "Разрешить поиск и чтение почты в этом профиле");
    permissionLabel.className = "mcp-profile-permission";
    const permission = doc.createElement("input");
    permission.type = "checkbox";
    permission.checked = profileGranted;
    permission.disabled = busy || profileId == null || server.status !== "connected";
    permission.addEventListener("change", () =>
      setProfilePermission(server.id, profileId, permission.checked),
    );
    permissionLabel.prepend(permission);
    card.append(permissionLabel);
    const permissionStatus =
      profileId == null
        ? "Выберите профиль, чтобы настроить доступ."
        : profileGranted
          ? "Поиск и чтение почты разрешены."
          : "Доступ к почте выключен.";
    const permissionSummary = makeText("p", permissionStatus);
    permissionSummary.className = "mcp-server-card__permission-status";
    card.append(permissionSummary);

    const writeLabel = makeText("label", "Разрешить изменения почты в этом профиле");
    writeLabel.className = "mcp-profile-permission";
    const writePermission = doc.createElement("input");
    writePermission.type = "checkbox";
    writePermission.checked = writeGranted;
    writePermission.disabled =
      busy || profileId == null || !profileGranted || server.status !== "connected";
    writePermission.addEventListener("change", () =>
      setWritePermission(server.id, profileId, writePermission.checked),
    );
    writeLabel.prepend(writePermission);
    card.append(writeLabel);
    const writeSummary = makeText(
      "p",
      !profileGranted
        ? "Сначала разрешите поиск и чтение почты для этого профиля."
        : writeGranted
          ? "Изменения разрешены, но каждое действие всё равно требует подтверждения."
          : "Изменения почты выключены для этого профиля.",
    );
    writeSummary.className = "mcp-server-card__permission-status";
    card.append(writeSummary);

    const actions = doc.createElement("div");
    actions.className = "mcp-server-card__actions";
    const addAction = (label, action) => {
      const button = doc.createElement("button");
      button.type = "button";
      button.className = "button button--ghost";
      button.textContent = label;
      button.disabled = busy;
      button.addEventListener("click", action);
      actions.append(button);
    };
    addAction("Проверить подключение", () => check(server.id));
    addAction("Изменить", () => beginEdit(server));
    addAction("Удалить", () => remove(server.id));
    card.append(actions);
    return card;
  }

  async function setProfilePermission(serverId, profileId, enabled) {
    if (busy || profileId == null) return;
    const op = ++grantGeneration;
    const capturedProfile = String(profileId);
    busy = true;
    render();
    status(enabled ? "Включаю доступ к поиску и чтению почты…" : "Отключаю доступ к почте…");
    try {
      const result = await request(
        `/mcp/servers/${encodeURIComponent(serverId)}/profiles/${encodeURIComponent(profileId)}`,
        {
          method: "POST",
          body: { enabled },
        },
      );
      if (op !== grantGeneration) return;
      servers = servers.map((server) => (server.id === serverId ? result : server));
      status(
        String(getActiveProfileId()) === capturedProfile
          ? enabled
            ? "Поиск и чтение почты разрешены для этого профиля."
            : "Доступ к почте отключён для этого профиля."
          : "Настройка доступа сохранена для ранее выбранного профиля.",
      );
    } catch (error) {
      if (op === grantGeneration)
        status(`Не удалось изменить доступ к почте: ${error.message || error}`);
    } finally {
      if (op === grantGeneration) {
        busy = false;
        render();
      }
    }
  }

  async function setWritePermission(serverId, profileId, enabled) {
    if (busy || profileId == null) return;
    const server = servers.find((item) => String(item.id) === String(serverId));
    const hasReadGrant = (server?.enabled_profile_ids || []).some(
      (id) => String(id) === String(profileId),
    );
    if (!hasReadGrant) {
      render();
      return;
    }
    const op = ++grantGeneration;
    const capturedProfile = String(profileId);
    busy = true;
    render();
    status(
      enabled
        ? "Включаю разрешение на изменения почты…"
        : "Отключаю разрешение на изменения почты…",
    );
    try {
      const result = await request(
        `/mcp/servers/${encodeURIComponent(serverId)}/write-profiles/${encodeURIComponent(profileId)}`,
        {
          method: "POST",
          body: { enabled },
        },
      );
      if (op !== grantGeneration) return;
      servers = servers.map((item) => (String(item.id) === String(serverId) ? result : item));
      status(
        String(getActiveProfileId()) === capturedProfile
          ? enabled
            ? "Разрешение на изменения почты включено. Каждое действие требует подтверждения."
            : "Разрешение на изменения почты отключено."
          : "Настройка сохранена для ранее выбранного профиля.",
      );
    } catch (error) {
      if (op === grantGeneration)
        status(`Не удалось изменить разрешение на изменения почты: ${error.message || error}`);
    } finally {
      if (op === grantGeneration) {
        busy = false;
        render();
      }
    }
  }

  function actionContext() {
    const profileId = getActiveProfileId();
    const sessionId = getActiveSessionId();
    return profileId != null && sessionId != null && String(sessionId).trim()
      ? { profileId: String(profileId), sessionId: String(sessionId) }
      : null;
  }

  function closeActionDialog() {
    if (refs.mcpActionDialog.open) refs.mcpActionDialog.close();
    selectedAction = null;
    renderActions();
  }

  function renderActions() {
    refs.mcpActionsList.replaceChildren();
    const context = actionContext();
    const matching = actions.filter(
      (action) =>
        context &&
        String(action.profile_id) === context.profileId &&
        String(action.session_id) === context.sessionId,
    );
    if (!context) {
      refs.mcpActionsList.append(
        makeText("p", "Ожидающие подтверждения действий появятся для выбранной переписки."),
      );
      return;
    }
    const pending = matching.filter((action) => action.status === "pending");
    if (!pending.length)
      refs.mcpActionsList.append(
        makeText("p", "Нет ожидающих подтверждения действий для этой переписки."),
      );
    for (const action of pending) {
      const card = doc.createElement("article");
      card.className = "mcp-action-card";
      card.append(makeText("strong", actionTitle(action.operation)));
      card.append(makeText("p", `Истекает: ${action.expires_at || "неизвестно"}`));
      if (isExpired(action))
        card.append(makeText("p", "Срок истёк. Подтверждение и отмена заблокированы."));
      const open = makeText("button", "Просмотреть и решить");
      open.type = "button";
      open.className = "button button--ghost";
      open.disabled = actionBusy || isExpired(action);
      open.addEventListener("click", () => openAction(action, open));
      card.append(open);
      refs.mcpActionsList.append(card);
    }
  }

  function isExpired(action) {
    const expiry = Date.parse(action?.expires_at || "");
    return Number.isFinite(expiry) && expiry <= Date.now();
  }

  async function loadActions() {
    const context = actionContext();
    const op = ++actionGeneration;
    actions = [];
    if (selectedAction) closeActionDialog();
    renderActions();
    if (!context || !loaded) return;
    const key = `${context.profileId}:${context.sessionId}`;
    try {
      const query = `?profile_id=${encodeURIComponent(context.profileId)}&session_id=${encodeURIComponent(context.sessionId)}`;
      const result = await request(`/mcp/actions${query}`);
      if (op !== actionGeneration || key !== contextKey()) return;
      actions = Array.isArray(result?.actions) ? result.actions : [];
    } catch (error) {
      if (op === actionGeneration && key === contextKey())
        refs.mcpActionsList.append(
          makeText("p", `Не удалось загрузить ожидающие действия: ${error.message || error}`),
        );
      return;
    }
    renderActions();
  }

  function contextKey() {
    const context = actionContext();
    return context ? `${context.profileId}:${context.sessionId}` : "";
  }

  function openAction(action, opener) {
    const context = actionContext();
    if (
      actionBusy ||
      !context ||
      String(action.profile_id) !== context.profileId ||
      String(action.session_id) !== context.sessionId
    )
      return;
    selectedAction = action;
    actionOpener = opener;
    refs.mcpActionDialogContent.replaceChildren();
    const heading = makeText("h3", "Подтвердите изменение почты");
    heading.id = "mcpActionDialogTitle";
    refs.mcpActionDialogContent.append(heading);
    refs.mcpActionDialogContent.append(makeText("p", `Действие: ${actionTitle(action.operation)}`));
    const operationDetails = doc.createElement("details");
    operationDetails.append(makeText("summary", "Технические данные операции"));
    operationDetails.append(makeText("code", String(action.operation || "unknown")));
    refs.mcpActionDialogContent.append(operationDetails);
    refs.mcpActionDialogContent.append(
      makeText("pre", String(action.preview || "Предпросмотр недоступен.")),
    );
    refs.mcpActionStatus.textContent = isExpired(action)
      ? "Срок действия истёк. Действие заблокировано."
      : "Проверьте точный предпросмотр перед подтверждением.";
    refs.mcpActionConfirm.disabled = actionBusy || isExpired(action);
    refs.mcpActionCancel.disabled = actionBusy || isExpired(action);
    refs.mcpActionClose.disabled = actionBusy;
    refs.mcpActionConfirm.hidden = action.status !== "pending";
    refs.mcpActionCancel.hidden = action.status !== "pending";
    refs.mcpActionDialog.showModal();
    if (isExpired(action)) expireAction(action);
  }

  function expireAction(action) {
    actions = actions.map((item) =>
      item.id === action.id ? { ...item, status: "expired" } : item,
    );
    refs.mcpActionConfirm.disabled = true;
    refs.mcpActionCancel.disabled = true;
    refs.mcpActionStatus.textContent = "Срок действия истёк. Действие заблокировано.";
  }

  async function decideAction(decision) {
    const action = selectedAction;
    const context = actionContext();
    if (actionBusy) return;
    if (
      !action ||
      !context ||
      String(action.profile_id) !== context.profileId ||
      String(action.session_id) !== context.sessionId ||
      action.status !== "pending"
    ) {
      closeActionDialog();
      return;
    }
    const profileId = Number(context.profileId);
    if (!Number.isSafeInteger(profileId) || profileId <= 0) {
      refs.mcpActionStatus.textContent = "Неверный профиль. Действие заблокировано.";
      return;
    }
    if (isExpired(action)) {
      expireAction(action);
      return;
    }
    actionBusy = true;
    refs.mcpActionConfirm.disabled = true;
    refs.mcpActionCancel.disabled = true;
    refs.mcpActionClose.disabled = true;
    refs.mcpActionStatus.textContent =
      decision === "confirm" ? "Отправляю явное подтверждение…" : "Отправляю отмену…";
    try {
      const result = await request(
        `/mcp/actions/${encodeURIComponent(action.id)}/${decision}`,
        {
          method: "POST",
          body: { profile_id: profileId, session_id: context.sessionId },
        },
        { retry: false },
      );
      if (
        !actionContext() ||
        contextKey() !== `${context.profileId}:${context.sessionId}` ||
        String(action.profile_id) !== context.profileId ||
        String(action.session_id) !== context.sessionId
      )
        return;
      const updated = result?.action || result;
      const next = {
        ...action,
        ...(updated && typeof updated === "object" ? updated : {}),
        status: updated?.status || (decision === "cancel" ? "cancelled" : "unknown"),
      };
      actions = actions.map((item) => (item.id === action.id ? next : item));
      selectedAction = next;
      renderActionResult(next);
    } catch (error) {
      // A transport failure after confirmation is ambiguous; never offer a second send.
      if (contextKey() === `${context.profileId}:${context.sessionId}`) {
        const unknown = { ...action, status: "unknown" };
        actions = actions.map((item) => (item.id === action.id ? unknown : item));
        selectedAction = unknown;
        renderActionResult(
          unknown,
          `Результат неизвестен: ${error.message || error}. Не отправляйте действие повторно.`,
        );
      }
    } finally {
      actionBusy = false;
      refs.mcpActionClose.disabled = false;
      if (refs.mcpActionDialog.open) {
        refs.mcpActionConfirm.disabled = true;
        refs.mcpActionCancel.disabled = true;
      }
      renderActions();
    }
  }

  function renderActionResult(action, errorText = "") {
    refs.mcpActionConfirm.hidden = true;
    refs.mcpActionCancel.hidden = true;
    const statusLabel = actionStatusLabels[action.status] || "Неизвестный статус";
    const result =
      typeof action.result === "string"
        ? action.result
        : typeof action.result?.message === "string"
          ? action.result.message
          : "";
    refs.mcpActionStatus.textContent = errorText || `${statusLabel}${result ? `. ${result}` : ""}`;
  }

  function render() {
    refs.mcpSaveButton.disabled = busy;
    refs.mcpLoadButton.disabled = busy;
    refs.mcpNameInput.disabled = busy;
    refs.mcpUrlInput.disabled = busy;
    refs.mcpCancelButton.disabled = busy;
    refs.mcpSaveButton.textContent = editingId ? "Сохранить сервер" : "Добавить MCP";
    refs.mcpCancelButton.hidden = !editingId;
    refs.mcpServersList.replaceChildren();
    if (!loaded) {
      refs.mcpServersList.append(
        makeText(
          "p",
          "Сохранённые подключения доступны после авторизации. Повторно добавлять серверы не нужно.",
        ),
      );
      return;
    }
    if (!servers.length) {
      refs.mcpServersList.append(makeText("p", "Серверы MCP не добавлены."));
      return;
    }
    servers.forEach((server) => refs.mcpServersList.append(renderServer(server)));
  }

  async function load({ interactive = true } = {}) {
    const op = ++generation;
    busy = true;
    render();
    status("Загружаю список серверов…");
    try {
      const data = await request("/mcp/servers", {}, { interactive });
      if (op !== generation) return;
      if (data == null) {
        status(
          "Для просмотра сохранённых подключений нажмите «Загрузить MCP-серверы» и введите ADMIN_TOKEN.",
        );
        return;
      }
      servers = Array.isArray(data?.servers) ? data.servers : [];
      loaded = true;
      status("Список MCP-серверов загружен.");
      await loadActions();
    } catch (error) {
      if (op === generation) {
        status(
          error?.status === 403 || error?.code === "admin_token_required"
            ? "Серверы сохранены. Для просмотра нажмите «Загрузить MCP-серверы» и повторите авторизацию."
            : `Не удалось загрузить сохранённые подключения: ${error.message || error}. Повторно добавлять серверы не нужно.`,
        );
      }
    } finally {
      if (op === generation) {
        busy = false;
        render();
      }
    }
  }

  function beginEdit(server) {
    if (busy) return;
    editingId = server.id;
    refs.mcpNameInput.value = server.name || "";
    refs.mcpUrlInput.value = server.url || "";
    refs.mcpNameInput.focus();
    render();
  }

  function cancelEdit() {
    if (busy) return;
    editingId = null;
    refs.mcpServerForm.reset();
    render();
  }

  async function save(event) {
    event?.preventDefault();
    if (busy) return;
    const name = refs.mcpNameInput.value.trim();
    const url = refs.mcpUrlInput.value.trim();
    if (!name || !url) return;
    const id = editingId;
    const op = ++generation;
    busy = true;
    render();
    status(id ? "Сохраняю сервер…" : "Добавляю сервер…");
    try {
      const server = await request(id ? `/mcp/servers/${encodeURIComponent(id)}` : "/mcp/servers", {
        method: id ? "PATCH" : "POST",
        body: { name, url },
      });
      if (op !== generation) return;
      servers = id ? servers.map((item) => (item.id === id ? server : item)) : [...servers, server];
      loaded = true;
      editingId = null;
      refs.mcpServerForm.reset();
      status("Сервер сохранён. Проверка не запускалась.");
    } catch (error) {
      if (op === generation) status(`Не удалось сохранить сервер: ${error.message || error}`);
    } finally {
      if (op === generation) {
        busy = false;
        render();
      }
    }
  }

  async function check(id) {
    return mutate(
      `/mcp/servers/${encodeURIComponent(id)}/check`,
      { method: "POST" },
      id,
      "Проверяю подключение…",
    );
  }

  async function remove(id) {
    return mutate(
      `/mcp/servers/${encodeURIComponent(id)}`,
      { method: "DELETE" },
      id,
      "Удаляю сервер…",
      true,
    );
  }

  async function mutate(path, options, id, message, deleting = false) {
    if (busy) return;
    const op = ++generation;
    busy = true;
    render();
    status(message);
    try {
      const result = await request(path, options);
      if (op !== generation) return;
      servers = deleting
        ? servers.filter((item) => item.id !== id)
        : servers.map((item) => (item.id === id ? result : item));
      status(deleting ? "Сервер удалён." : "Проверка завершена.");
    } catch (error) {
      if (op === generation) status(`Операция не выполнена: ${error.message || error}`);
    } finally {
      if (op === generation) {
        busy = false;
        render();
      }
    }
  }

  refs.mcpLoadButton.addEventListener("click", load);
  refs.mcpServerForm.addEventListener("submit", save);
  refs.mcpCancelButton.addEventListener("click", cancelEdit);
  refs.mcpActionConfirm.addEventListener("click", () => decideAction("confirm"));
  refs.mcpActionCancel.addEventListener("click", () => decideAction("cancel"));
  refs.mcpActionClose.addEventListener("click", closeActionDialog);
  refs.mcpActionDialog.addEventListener("close", () => {
    selectedAction = null;
    if (actionOpener?.isConnected) actionOpener.focus();
    else refs.mcpActionsList.focus();
    actionOpener = null;
  });
  render();
  const ready = canAutoLoad() ? load({ interactive: false }) : Promise.resolve();
  return {
    ready,
    load,
    loadActions,
    save,
    check,
    remove,
    beginEdit,
    cancelEdit,
    refreshProfile() {
      ++actionGeneration;
      actions = [];
      closeActionDialog();
      render();
      renderActions();
    },
    get servers() {
      return servers;
    },
  };
}
