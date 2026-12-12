"""Default runtime preferences, independent of subsystem model catalogs."""

DEFAULT_CORS_ALLOW_ORIGIN_REGEX = (
    r"^https?://("
    r"localhost|127\.0\.0\.1|\[::1\]|"
    r"192\.168\.\d{1,3}\.\d{1,3}|"
    r"10\.\d{1,3}\.\d{1,3}\.\d{1,3}|"
    r"172\.(1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}|"
    r"[a-z0-9.-]+\.local"
    r")(:[0-9]+)?$"
)


APPLE_SILICON_PIPELINE_NUM_GPU = 999


DEFAULT_PIPELINE = {
    "cleaner": {
        "enabled": False,
        "model": "qwen2.5:7b-instruct",
        "temperature": 0,
        "max_tokens": 6000,
    },
    "segmenter": {
        "enabled": False,
        "model": "qwen2.5:7b-instruct",
        "temperature": 0.05,
        "max_tokens": 6000,
    },
    "speaker_resolver": {
        "enabled": False,
        "model": "qwen2.5:7b-instruct",
        "temperature": 0,
        "max_tokens": 3000,
    },
    "structurer": {
        "enabled": True,
        "model": "qwen3:8b",
        "temperature": 0.05,
        "max_tokens": 6000,
    },
    "summary": {
        "enabled": True,
        "model": "qwen3:8b",
        "temperature": 0.05,
        "max_tokens": 7000,
    },
}


THINKING_TOKEN_BUDGET_MIN = 2048


THINKING_TOKEN_BUDGET_DEFAULT = 4096


DEFAULT_RUNTIME_SETTINGS = {
    "streaming_enabled": True,
    "chat_console_diagnostics_enabled": False,
    "pipeline_enabled": True,
    "asr_full_analysis_enabled": False,
    "summary_memory_enabled": True,
    "rag_enabled": False,
    "default_pipeline_preset": "balanced",
    "max_transcript_chars": 24000,
    "max_context_chars": 16000,
    "summary_memory_limit": 5,
    "rag_top_k": 5,
    "rag_max_context_chars": 6000,
    "chat_images_enabled": True,
    "max_images_per_message": 1,
    "chat_image_max_file_bytes": 20 * 1024 * 1024,
    "chat_image_max_total_bytes": 40 * 1024 * 1024,
    "chat_image_max_pixels": 16_000_000,
    "chat_image_max_side": 4096,
    "vision_model": "auto",
    "vision_num_ctx": 8192,
    "vision_output_tokens": 1024,
    "vision_fallback": "vision_context",
    "ocr_assist": "auto",
    "ocr_language": "",
    "ollama_think": "auto",
    "thinking_tokens": THINKING_TOKEN_BUDGET_DEFAULT,
    "show_router_thinking_toggle": False,
    "pipeline": DEFAULT_PIPELINE,
}
