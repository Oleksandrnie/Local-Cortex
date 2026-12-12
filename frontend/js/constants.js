const WHISPER_MODELS = ["tiny", "base", "small", "medium", "large-v3", "large-v3-turbo"];

const ASR_STUDIO_DEFAULT_MODEL = "large-v3-turbo";

const ASR_STUDIO_DEFAULT_PROMPT_PRESET = "ru";

const ASR_ANALYSIS_LANGUAGE_DEFAULT = "auto";

const ASR_DEFAULT_BEAM_SIZE = 5;

const ASR_DEFAULT_THREADS = 4;

const ASR_PROMPT_PRESETS = ["auto", "ru", "en"];

const ASR_ANALYSIS_LANGUAGES = ["auto", "ru", "en"];

const ASR_FULL_ANALYSIS_WARNING =
  "Полный анализ запускает все стадии ASR pipeline и может заметно нагружать CPU/GPU, повышать температуру Mac и держать Ollama занятой несколько минут. Включайте и запускайте его только осознанно.";

const ASR_PIPELINE_DISABLED_VALUE = "__disabled__";

const CREATE_PROFILE_VALUE = "__create_profile__";

const AUTO_MODEL_ID = "__auto_router__";

const AUTO_MODEL_TITLE = "Auto / Smart Router";

const AUTO_MODEL_HELP =
  "Автоматически классифицирует chat-запрос через qwen3:0.6b и выбирает подходящую LLM из локального каталога. Local Calculator запускается только при ручном выборе.";

const LOCAL_CALCULATOR_MODEL_ID = "__local_calculator__";

const LOCAL_CALCULATOR_TITLE = "Local Calculator";

const LOCAL_CALCULATOR_HELP =
  "Детерминированный локальный калькулятор для явной арифметики: суммы, вычитание, проценты, часы/минуты и ставка × часы. Не использует LLM и не отвечает на обычные вопросы.";

const ASR_PIPELINE_SETTINGS_MODEL_ID = "__asr_pipeline__";

const STREAM_TYPEWRITER_INTERVAL_MS = 28;

const STREAM_TYPEWRITER_MIN_CHARS = 1;

const STREAM_TYPEWRITER_MAX_CHARS = 8;

const STREAM_TYPEWRITER_BACKLOG_STEP = 60;

const STREAM_TYPEWRITER_FINAL_FLUSH_CHARS = 24;

const ACTIVE_DOWNLOAD_STATES = new Set(["pending", "queued", "running", "paused"]);

const STORAGE_KEYS = {
  activeProfileId: "localcortex_simple_profile_id",
  activeSessionId: "localcortex_simple_session_id",
  llmModel: "localcortex_simple_llm_model",
  theme: "localcortex_simple_theme",
  sidebarOpen: "sidebar_open",
  chatLibraryOpen: "localcortex_simple_chat_library_open",
  asrLibraryOpen: "localcortex_simple_asr_library_open",
  asrPipelineSettingsOpen: "localcortex_simple_asr_pipeline_settings_open",
  asrAnalysisMode: "localcortex_simple_asr_analysis_mode",
  asrHistoryCollapsed: "localcortex_simple_asr_history_collapsed",
  ttsHistoryCollapsed: "localcortex_simple_tts_history_collapsed",
  ttsLibraryOpen: "localcortex_simple_tts_library_open",
  settingsTab: "localcortex_simple_settings_tab",
};

const ADMIN_TOKEN_SESSION_KEY = "localcortex_admin_token";

const ADMIN_TOKEN_HEADER = "X-LocalCortex-Admin-Token";

const MESSAGE_STATUSES = new Set(["generating", "streaming", "completed", "failed", "cancelled"]);

const MESSAGE_FINAL_STATUSES = new Set(["completed", "failed", "cancelled"]);

const DEFAULT_TTS_SPEED_OPTIONS = [1, 1.25, 1.5, 1.75, 1.9, 2];

const ASR_TOOL_ORIGIN = "asr_tool";

const ASR_PIPELINE_STAGES = [
  { key: "cleaner", label: "Очистка" },
  { key: "segmenter", label: "Сегменты" },
  { key: "speaker_resolver", label: "Роли" },
  { key: "structurer", label: "Структура" },
  { key: "summary", label: "Саммари" },
];

const ASR_PIPELINE_MODEL_CATALOG = [
  {
    id: "qwen2.5:7b-instruct",
    title: "Qwen 2.5 7B Instruct",
    note: "базовое качество для cleaner, segmenter и ролей",
  },
  {
    id: "qwen2.5:3b-instruct",
    title: "Qwen 2.5 3B Instruct",
    note: "быстрый fallback, когда важнее скорость",
  },
  { id: "qwen3:8b", title: "Qwen 3 8B", note: "reasoning для структуры, решений, задач и рисков" },
  {
    id: "mistral-nemo:12b",
    title: "Mistral Nemo 12B",
    note: "heavy summary для длинных транскриптов",
  },
  { id: "qwen3:4b", title: "Qwen 3 4B", note: "experimental fallback для быстрых проверок" },
  {
    id: "qwen2.5-coder:7b",
    title: "Qwen 2.5 Coder 7B",
    note: "только для технических транскриптов с кодом",
  },
  {
    id: "deepseek-coder:6.7b",
    title: "DeepSeek Coder 6.7B",
    note: "code-alt для технических транскриптов",
  },
];

const ASR_PIPELINE_MODEL_IDS = ASR_PIPELINE_MODEL_CATALOG.map((item) => item.id);

const ASR_PIPELINE_LEGACY_MODEL_IDS = new Set(["qwen2.5:3b", "mistral:7b", "mistral"]);

const ASR_PIPELINE_RECOMMENDATIONS = {
  cleaner: {
    primary: "qwen2.5:7b-instruct",
    alternatives: ["qwen2.5:3b-instruct"],
    text: "базовый качественный вариант для очистки длинных встреч; 3B используй только как быстрый fallback.",
  },
  segmenter: {
    primary: "qwen2.5:7b-instruct",
    alternatives: ["qwen2.5:3b-instruct"],
    text: "базовый качественный вариант для разбиения transcript на смысловые сегменты; 3B оставь только для скорости.",
  },
  speaker_resolver: {
    primary: "qwen2.5:7b-instruct",
    alternatives: ["qwen2.5:3b-instruct"],
    text: "стабильнее сопоставляет роли и говорящих; 3B оставь для скорости.",
  },
  structurer: {
    primary: "qwen3:8b",
    alternatives: ["mistral-nemo:12b", "qwen2.5:7b-instruct"],
    text: "лучше подходит для решений, задач, рисков и open questions.",
  },
  summary: {
    primary: "qwen3:8b",
    alternatives: ["mistral-nemo:12b", "qwen2.5:7b-instruct"],
    text: "основной вариант для summary.",
  },
};

const ASR_PIPELINE_DEFAULTS = {
  cleaner: { enabled: false, model: "qwen2.5:7b-instruct", temperature: 0, max_tokens: 6000 },
  segmenter: { enabled: false, model: "qwen2.5:7b-instruct", temperature: 0.05, max_tokens: 6000 },
  speaker_resolver: {
    enabled: false,
    model: "qwen2.5:7b-instruct",
    temperature: 0,
    max_tokens: 3000,
  },
  structurer: { enabled: true, model: "qwen3:8b", temperature: 0.05, max_tokens: 6000 },
  summary: { enabled: true, model: "qwen3:8b", temperature: 0.05, max_tokens: 7000 },
};

const ASR_ANALYSIS_MODE_DEFAULT = "smart_summary";

const ASR_ANALYSIS_MODES = [
  {
    id: "summary",
    label: "Быстрое саммари",
    action: "summary",
    preset: "fast",
    tab: "summary",
    description: "Минимальная нагрузка: raw transcript -> summary.",
  },
  {
    id: "smart_summary",
    label: "Умное саммари",
    action: "smart_summary",
    preset: "balanced",
    tab: "summary",
    description:
      "Рекомендуемый режим: raw transcript/chunks -> structurer -> summary, без cleaner и ролей.",
  },
  {
    id: "full",
    label: "Полный анализ",
    action: "full",
    preset: "balanced",
    tab: "summary",
    requiresFullAnalysis: true,
    description:
      "Тяжёлый режим: segmenter -> speaker resolver -> structurer -> summary; доступен только после явного разрешения.",
  },
];

const MODEL_SETTINGS_OVERRIDE_KEYS = [
  "temperature",
  "max_tokens",
  "output_tokens",
  "thinking_tokens",
  "num_ctx",
  "ollama_keep_alive",
  "ollama_think",
  "pipeline_enabled",
  "summary_memory_enabled",
  "rag_enabled",
  "default_pipeline_preset",
  "max_transcript_chars",
  "max_context_chars",
  "summary_memory_limit",
  "rag_top_k",
  "rag_max_context_chars",
  "pipeline",
];

const RESIDENCY_DEFAULTS = {
  max_resident_target_models: 1,
  allow_light_with_heavy: false,
  single_large_target_model: true,
  preload_model_on_manual_select: false,
  auto_target_keep_alive: "4m",
  manual_keep_alive: "5m",
  code_model_keep_alive: "2m",
  heavy_model_keep_alive: "60s",
  router_keep_alive: "2m",
};

const TTS_TOOL_MIN_WIDTH = 960;

const TTS_TOOL_MIN_HEIGHT = 720;

const MOBILE_LAYOUT_QUERY = "(max-width: 768px), (max-width: 960px) and (max-height: 480px)";

const IMAGE_FILE_EXTENSIONS = new Set([
  "png",
  "jpg",
  "jpeg",
  "gif",
  "bmp",
  "webp",
  "tif",
  "tiff",
  "heic",
  "heif",
]);

const CHAT_IMAGE_MIME_TYPES = new Set(["image/png", "image/jpeg", "image/jpg", "image/webp"]);

const CHAT_IMAGE_EXTENSIONS = new Set(["png", "jpg", "jpeg", "webp"]);

const MEDIA_FILE_EXTENSIONS = new Set([
  "mp3",
  "wav",
  "m4a",
  "aac",
  "ogg",
  "oga",
  "flac",
  "opus",
  "aiff",
  "aif",
  "wma",
  "mp4",
  "mov",
  "m4v",
  "avi",
  "mkv",
  "webm",
  "mpeg",
  "mpg",
  "ts",
  "mts",
  "m2ts",
]);

export {
  ACTIVE_DOWNLOAD_STATES,
  ADMIN_TOKEN_HEADER,
  ADMIN_TOKEN_SESSION_KEY,
  ASR_ANALYSIS_LANGUAGES,
  ASR_ANALYSIS_LANGUAGE_DEFAULT,
  ASR_ANALYSIS_MODES,
  ASR_ANALYSIS_MODE_DEFAULT,
  ASR_DEFAULT_BEAM_SIZE,
  ASR_DEFAULT_THREADS,
  ASR_FULL_ANALYSIS_WARNING,
  ASR_PIPELINE_DEFAULTS,
  ASR_PIPELINE_DISABLED_VALUE,
  ASR_PIPELINE_LEGACY_MODEL_IDS,
  ASR_PIPELINE_MODEL_CATALOG,
  ASR_PIPELINE_MODEL_IDS,
  ASR_PIPELINE_RECOMMENDATIONS,
  ASR_PIPELINE_SETTINGS_MODEL_ID,
  ASR_PIPELINE_STAGES,
  ASR_PROMPT_PRESETS,
  ASR_STUDIO_DEFAULT_MODEL,
  ASR_STUDIO_DEFAULT_PROMPT_PRESET,
  ASR_TOOL_ORIGIN,
  AUTO_MODEL_HELP,
  AUTO_MODEL_ID,
  AUTO_MODEL_TITLE,
  CHAT_IMAGE_EXTENSIONS,
  CHAT_IMAGE_MIME_TYPES,
  CREATE_PROFILE_VALUE,
  DEFAULT_TTS_SPEED_OPTIONS,
  IMAGE_FILE_EXTENSIONS,
  LOCAL_CALCULATOR_HELP,
  LOCAL_CALCULATOR_MODEL_ID,
  LOCAL_CALCULATOR_TITLE,
  MEDIA_FILE_EXTENSIONS,
  MESSAGE_FINAL_STATUSES,
  MESSAGE_STATUSES,
  MOBILE_LAYOUT_QUERY,
  MODEL_SETTINGS_OVERRIDE_KEYS,
  RESIDENCY_DEFAULTS,
  STORAGE_KEYS,
  STREAM_TYPEWRITER_BACKLOG_STEP,
  STREAM_TYPEWRITER_FINAL_FLUSH_CHARS,
  STREAM_TYPEWRITER_INTERVAL_MS,
  STREAM_TYPEWRITER_MAX_CHARS,
  STREAM_TYPEWRITER_MIN_CHARS,
  TTS_TOOL_MIN_HEIGHT,
  TTS_TOOL_MIN_WIDTH,
  WHISPER_MODELS,
};
