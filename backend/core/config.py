from __future__ import annotations

import logging
import os
import platform
import shlex
import shutil
from pathlib import Path

from backend.apps.asr.catalog import (
    ALLOWED_WHISPER_MODELS as ALLOWED_WHISPER_MODELS,
    ASR_STUDIO_DEFAULT_MODEL as ASR_STUDIO_DEFAULT_MODEL,
)
from backend.apps.models.catalogs.llm import (
    MODEL_CATALOG as MODEL_CATALOG,
    MODEL_RECOMMENDATIONS as MODEL_RECOMMENDATIONS,
    UTILITY_MODEL_CATALOG as UTILITY_MODEL_CATALOG,
)
from backend.apps.models.catalogs.vision_llm import VISION_MODEL_CATALOG as VISION_MODEL_CATALOG
from backend.apps.tts.defaults import DEFAULT_TTS_SPEED_OPTIONS as DEFAULT_TTS_SPEED_OPTIONS

from .paths import (
    DATA_DIR as DATA_DIR,
    LOG_DIR as LOG_DIR,
    MCP_RUNTIME_ID as MCP_RUNTIME_ID,
    PROJECT_ROOT as PROJECT_ROOT,
    PROMPTS_DIR as PROMPTS_DIR,
    RAG_SOURCE_DIR as RAG_SOURCE_DIR,
    UI_DIR as UI_DIR,
    resolve_path as _resolve_path,
)
from .types import (
    ModelPaths as ModelPaths,
    Settings as Settings,
)
from .defaults import (
    APPLE_SILICON_PIPELINE_NUM_GPU as APPLE_SILICON_PIPELINE_NUM_GPU,
    DEFAULT_CORS_ALLOW_ORIGIN_REGEX as DEFAULT_CORS_ALLOW_ORIGIN_REGEX,
    DEFAULT_PIPELINE as DEFAULT_PIPELINE,
    DEFAULT_RUNTIME_SETTINGS as DEFAULT_RUNTIME_SETTINGS,
    THINKING_TOKEN_BUDGET_DEFAULT as THINKING_TOKEN_BUDGET_DEFAULT,
    THINKING_TOKEN_BUDGET_MIN as THINKING_TOKEN_BUDGET_MIN,
)

LOG_DIR.mkdir(parents=True, exist_ok=True)
CHAT_LOG_FILE = LOG_DIR / "chat.log"
PIPELINE_LOG_FILE = LOG_DIR / "pipeline.log"
TRANSCRIBE_LOG_FILE = LOG_DIR / "transcribe.log"
ASR_DIAGNOSTICS_DIR = LOG_DIR / "asr_diagnostics"
CHAT_ATTACHMENTS_DIR = DATA_DIR / "chat_attachments"


def _parse_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off", ""}


def _parse_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _parse_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _parse_optional_int(name: str) -> int | None:
    raw = os.getenv(name)
    if raw is None:
        return None
    value = raw.strip().lower()
    if not value or value in {"auto", "default", "none", "null"}:
        return None
    try:
        return int(value)
    except ValueError:
        return None


def _default_pipeline_num_gpu() -> int | None:
    if os.getenv("OLLAMA_PIPELINE_NUM_GPU") is not None:
        return _parse_optional_int("OLLAMA_PIPELINE_NUM_GPU")
    if platform.system() == "Darwin" and platform.machine().lower() in {"arm64", "aarch64"}:
        return APPLE_SILICON_PIPELINE_NUM_GPU
    return None


def _parse_args(name: str) -> tuple[str, ...]:
    raw = os.getenv(name, "").strip()
    if not raw:
        return ()
    try:
        return tuple(shlex.split(raw))
    except ValueError:
        return ()


def _parse_csv(name: str) -> tuple[str, ...]:
    raw = os.getenv(name, "").strip()
    if not raw:
        return ()
    return tuple(item.strip() for item in raw.split(",") if item.strip())


def _parse_keep_alive(name: str, default: str) -> str:
    raw = os.getenv(name)
    if raw is None:
        return default
    value = raw.strip()
    return value if value else default


def _ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def _parse_speed_options(raw: str | None) -> tuple[float, ...]:
    if not raw:
        return DEFAULT_TTS_SPEED_OPTIONS

    values: list[float] = []
    seen: set[float] = set()
    for chunk in raw.split(","):
        item = chunk.strip()
        if not item:
            continue
        try:
            value = round(float(item), 2)
        except ValueError:
            continue
        if value < 1.0 or value > 2.0 or value in seen:
            continue
        values.append(value)
        seen.add(value)

    return tuple(values) if values else DEFAULT_TTS_SPEED_OPTIONS


def build_model_paths(base_dir: Path | str | None = None) -> ModelPaths:
    use_env_overrides = base_dir is None
    base = (
        _resolve_path(str(base_dir), PROJECT_ROOT / "models")
        if base_dir
        else _resolve_path(os.getenv("MODELS_DIR"), PROJECT_ROOT / "models")
    )
    ollama_env = (
        (os.getenv("OLLAMA_MODELS_DIR") or os.getenv("OLLAMA_MODELS"))
        if use_env_overrides
        else None
    )
    whisper_env = os.getenv("WHISPER_MODELS_DIR") if use_env_overrides else None
    whisper_cpp_env = os.getenv("WHISPER_CPP_MODELS_DIR") if use_env_overrides else None
    hf_env = (
        (os.getenv("HF_CACHE_DIR") or os.getenv("HUGGINGFACE_HUB_CACHE") or os.getenv("HF_HOME"))
        if use_env_overrides
        else None
    )
    ct2_env = (
        (os.getenv("CTRANSLATE2_CACHE_DIR") or os.getenv("CT2_TRANSLATORS_CACHE"))
        if use_env_overrides
        else None
    )
    tts_env = os.getenv("TTS_MODELS_DIR") if use_env_overrides else None
    piper_env = os.getenv("PIPER_MODELS_DIR") if use_env_overrides else None

    paths = ModelPaths(
        base=base,
        ollama=_resolve_path(ollama_env, base / "ollama"),
        whisper=_resolve_path(whisper_env, base / "whisper"),
        whisper_cpp=_resolve_path(whisper_cpp_env, base / "whisper_cpp"),
        hf_cache=_resolve_path(hf_env, base / "hf_cache"),
        ctranslate2_cache=_resolve_path(ct2_env, base / "ctranslate2_cache"),
        tts=_resolve_path(tts_env, base / "tts"),
        piper=_resolve_path(piper_env, _resolve_path(tts_env, base / "tts") / "piper"),
    )
    return paths.ensure()


def apply_model_env(paths: ModelPaths) -> None:
    os.environ["MODELS_DIR"] = str(paths.base)
    os.environ["OLLAMA_MODELS"] = str(paths.ollama)
    os.environ["OLLAMA_MODELS_DIR"] = str(paths.ollama)
    os.environ["WHISPER_MODELS_DIR"] = str(paths.whisper)
    os.environ["WHISPER_CPP_MODELS_DIR"] = str(paths.whisper_cpp)
    os.environ["HF_HOME"] = str(paths.hf_cache)
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(paths.hf_cache)
    os.environ["HF_CACHE_DIR"] = str(paths.hf_cache)
    os.environ["CTRANSLATE2_CACHE_DIR"] = str(paths.ctranslate2_cache)
    os.environ["CT2_TRANSLATORS_CACHE"] = str(paths.ctranslate2_cache)
    os.environ["TTS_MODELS_DIR"] = str(paths.tts)
    os.environ["PIPER_MODELS_DIR"] = str(paths.piper)


def _load_settings() -> Settings:
    audio_format = (os.getenv("TTS_AUDIO_FORMAT", "wav") or "wav").strip().lower()
    if audio_format != "wav":
        audio_format = "wav"
    raw_whisper_model = (
        os.getenv("WHISPER_MODEL_SIZE", ASR_STUDIO_DEFAULT_MODEL) or ASR_STUDIO_DEFAULT_MODEL
    ).strip()
    whisper_default_model = (
        raw_whisper_model
        if raw_whisper_model in ALLOWED_WHISPER_MODELS
        else ASR_STUDIO_DEFAULT_MODEL
    )
    whisper_backend = (os.getenv("WHISPER_BACKEND", "whisper_cpp") or "whisper_cpp").strip().lower()
    whisper_backend = whisper_backend.replace("-", "_")
    if whisper_backend not in {"auto", "faster_whisper", "whisper_cpp"}:
        whisper_backend = "faster_whisper"

    return Settings(
        env=os.getenv("ENV", "local"),
        base_url=os.getenv("LOCAL_BASE_URL", "http://localhost:11434/v1"),
        model=(os.getenv("LOCAL_MODEL") or "").strip(),
        temperature=_parse_float("TEMP", 0.25),
        max_tokens=_parse_int("MAX_TOKENS", 512),
        num_ctx=_parse_int("NUM_CTX", 32768),
        mem_turns=_parse_int("MEM_TURNS", 6),
        ollama_chat_keep_alive=_parse_keep_alive("OLLAMA_CHAT_KEEP_ALIVE", "4m"),
        ollama_auto_target_keep_alive=_parse_keep_alive(
            "OLLAMA_AUTO_TARGET_KEEP_ALIVE",
            _parse_keep_alive("OLLAMA_CHAT_KEEP_ALIVE", "4m"),
        ),
        ollama_manual_keep_alive=_parse_keep_alive(
            "OLLAMA_MANUAL_KEEP_ALIVE",
            "5m",
        ),
        ollama_code_keep_alive=_parse_keep_alive("OLLAMA_CODE_KEEP_ALIVE", "2m"),
        ollama_router_keep_alive=_parse_keep_alive("OLLAMA_ROUTER_KEEP_ALIVE", "2m"),
        ollama_heavy_keep_alive=_parse_keep_alive("OLLAMA_HEAVY_KEEP_ALIVE", "60s"),
        ollama_pipeline_keep_alive=_parse_keep_alive("OLLAMA_PIPELINE_KEEP_ALIVE", "0"),
        ollama_pipeline_num_gpu=_default_pipeline_num_gpu(),
        max_resident_target_models=_parse_int("MAX_RESIDENT_TARGET_MODELS", 1),
        allow_light_with_heavy=_parse_bool("ALLOW_LIGHT_WITH_HEAVY", False),
        single_large_target_model=_parse_bool("SINGLE_LARGE_TARGET_MODEL", True),
        preload_model_on_manual_select=_parse_bool("PRELOAD_MODEL_ON_MANUAL_SELECT", False),
        admin_token=os.getenv("ADMIN_TOKEN", ""),
        rag_embedding_provider=(
            os.getenv("RAG_EMBEDDING_PROVIDER", "local_hash") or "local_hash"
        ).strip(),
        rag_embedding_model=(
            os.getenv("RAG_EMBEDDING_MODEL", "embeddinggemma:latest") or "embeddinggemma:latest"
        ).strip(),
        rag_embedding_version=(
            os.getenv("RAG_EMBEDDING_VERSION", "embeddinggemma-300m-v1") or "embeddinggemma-300m-v1"
        ).strip(),
        rag_embedding_dimensions=max(1, _parse_int("RAG_EMBEDDING_DIMENSIONS", 256)),
        rag_embedding_timeout_seconds=max(1.0, _parse_float("RAG_EMBEDDING_TIMEOUT_SECONDS", 60.0)),
        rag_embedding_batch_size=max(1, min(128, _parse_int("RAG_EMBEDDING_BATCH_SIZE", 32))),
        rag_embedding_keep_alive=_parse_keep_alive("RAG_EMBEDDING_KEEP_ALIVE", "2m"),
        tts_enabled=_parse_bool("TTS_ENABLED", True),
        tts_default_provider=(os.getenv("TTS_DEFAULT_PROVIDER", "piper") or "piper")
        .strip()
        .lower(),
        tts_audio_format=audio_format,
        tts_max_text_chars=max(1, _parse_int("TTS_MAX_TEXT_CHARS", 15000)),
        tts_speed_options=_parse_speed_options(os.getenv("TTS_SPEED_OPTIONS")),
        whisper_default_model=whisper_default_model,
        whisper_backend=whisper_backend,
        whisper_compute_type=(os.getenv("WHISPER_COMPUTE_TYPE", "int8") or "int8").strip(),
        whisper_device=(os.getenv("WHISPER_DEVICE", "cpu") or "cpu").strip(),
        whisper_beam_size=max(1, _parse_int("WHISPER_BEAM_SIZE", 5)),
        whisper_fallback_language=(os.getenv("WHISPER_FALLBACK_LANGUAGE", "ru") or "ru")
        .strip()
        .lower(),
        whisper_cpp_binary=(
            os.getenv("WHISPER_CPP_BINARY", str(MODEL_PATHS.whisper_cpp / "bin" / "whisper-cli"))
            or str(MODEL_PATHS.whisper_cpp / "bin" / "whisper-cli")
        ).strip(),
        whisper_cpp_models_dir=MODEL_PATHS.whisper_cpp,
        whisper_cpp_model_path=(os.getenv("WHISPER_CPP_MODEL_PATH", "") or "").strip(),
        whisper_cpp_threads=max(0, _parse_int("WHISPER_CPP_THREADS", 4)),
        whisper_cpp_extra_args=_parse_args("WHISPER_CPP_EXTRA_ARGS"),
        whisper_cpp_convert_audio=_parse_bool("WHISPER_CPP_CONVERT_AUDIO", True),
        whisper_cpp_ffmpeg_binary=(
            os.getenv("WHISPER_CPP_FFMPEG_BINARY", "ffmpeg") or "ffmpeg"
        ).strip(),
        whisper_cpp_download_coreml=_parse_bool("WHISPER_CPP_DOWNLOAD_COREML", True),
        cors_allow_origins=_parse_csv("LOCALCORTEX_CORS_ALLOW_ORIGINS"),
        cors_allow_origin_regex=(
            os.getenv("LOCALCORTEX_CORS_ALLOW_ORIGIN_REGEX", DEFAULT_CORS_ALLOW_ORIGIN_REGEX) or ""
        ).strip(),
    )


def _move_tree(source: Path, target: Path) -> None:
    if source.resolve() == target.resolve():
        return
    if not source.exists():
        _ensure_dir(target)
        return
    _ensure_dir(target.parent)
    try:
        shutil.move(str(source), str(target))
    except shutil.Error:
        shutil.copytree(source, target, dirs_exist_ok=True)


MODEL_PATHS = build_model_paths()
apply_model_env(MODEL_PATHS)
SETTINGS = _load_settings()
DEFAULT_RUNTIME_SETTINGS.update(
    {
        "mem_turns": SETTINGS.mem_turns,
        "max_resident_target_models": max(1, min(5, SETTINGS.max_resident_target_models)),
        "allow_light_with_heavy": SETTINGS.allow_light_with_heavy,
        "single_large_target_model": SETTINGS.single_large_target_model,
        "preload_model_on_manual_select": SETTINGS.preload_model_on_manual_select,
        "auto_target_keep_alive": SETTINGS.ollama_auto_target_keep_alive,
        "manual_keep_alive": SETTINGS.ollama_manual_keep_alive,
        "code_model_keep_alive": SETTINGS.ollama_code_keep_alive,
        "heavy_model_keep_alive": SETTINGS.ollama_heavy_keep_alive,
        "router_keep_alive": SETTINGS.ollama_router_keep_alive,
        "pipeline_keep_alive": SETTINGS.ollama_pipeline_keep_alive,
        "pipeline_num_gpu": SETTINGS.ollama_pipeline_num_gpu,
    }
)
DEFAULT_SETTINGS = {
    "temperature": SETTINGS.temperature,
    "max_tokens": SETTINGS.max_tokens,
    "output_tokens": SETTINGS.max_tokens,
    "num_ctx": SETTINGS.num_ctx,
    "mem_turns": SETTINGS.mem_turns,
    **DEFAULT_RUNTIME_SETTINGS,
}
OLLAMA_ENV = {**os.environ, "OLLAMA_MODELS": str(MODEL_PATHS.ollama)}

TTS_DATA_DIR = _resolve_path(os.getenv("TTS_DATA_DIR"), DATA_DIR / "tts")
TTS_OUTPUT_DIR = _resolve_path(os.getenv("TTS_OUTPUT_DIR"), TTS_DATA_DIR / "output")
TTS_HISTORY_DIR = _resolve_path(os.getenv("TTS_HISTORY_DIR"), TTS_DATA_DIR / "history")
TTS_TEMP_DIR = _resolve_path(os.getenv("TTS_TEMP_DIR"), TTS_DATA_DIR / "temp")

for path in (
    DATA_DIR,
    CHAT_ATTACHMENTS_DIR,
    RAG_SOURCE_DIR,
    TTS_DATA_DIR,
    TTS_OUTPUT_DIR,
    TTS_HISTORY_DIR,
    TTS_TEMP_DIR,
):
    path.mkdir(parents=True, exist_ok=True)
SETTINGS.whisper_cpp_models_dir.mkdir(parents=True, exist_ok=True)

os.environ["TTS_DATA_DIR"] = str(TTS_DATA_DIR)
os.environ["TTS_OUTPUT_DIR"] = str(TTS_OUTPUT_DIR)
os.environ["TTS_HISTORY_DIR"] = str(TTS_HISTORY_DIR)
os.environ["TTS_TEMP_DIR"] = str(TTS_TEMP_DIR)

MODELS_DIR = MODEL_PATHS.base
WHISPER_MODELS_DIR = MODEL_PATHS.whisper
WHISPER_CPP_MODELS_DIR = MODEL_PATHS.whisper_cpp
HF_CACHE_DIR = MODEL_PATHS.hf_cache
CTRANSLATE2_CACHE_DIR = MODEL_PATHS.ctranslate2_cache
TTS_MODELS_DIR = MODEL_PATHS.tts
PIPER_MODELS_DIR = MODEL_PATHS.piper


def update_model_paths(new_base: Path | str, *, move_existing: bool = False) -> ModelPaths:
    global \
        MODEL_PATHS, \
        OLLAMA_ENV, \
        MODELS_DIR, \
        WHISPER_MODELS_DIR, \
        WHISPER_CPP_MODELS_DIR, \
        HF_CACHE_DIR, \
        CTRANSLATE2_CACHE_DIR, \
        TTS_MODELS_DIR, \
        PIPER_MODELS_DIR
    old_paths = MODEL_PATHS
    target_paths = build_model_paths(new_base)
    if move_existing:
        for src, dst in zip(
            (
                old_paths.ollama,
                old_paths.whisper,
                old_paths.whisper_cpp,
                old_paths.hf_cache,
                old_paths.ctranslate2_cache,
                old_paths.tts,
            ),
            (
                target_paths.ollama,
                target_paths.whisper,
                target_paths.whisper_cpp,
                target_paths.hf_cache,
                target_paths.ctranslate2_cache,
                target_paths.tts,
            ),
        ):
            _move_tree(src, dst)
    MODEL_PATHS = target_paths.ensure()
    apply_model_env(MODEL_PATHS)
    OLLAMA_ENV = {**os.environ, "OLLAMA_MODELS": str(MODEL_PATHS.ollama)}
    MODELS_DIR = MODEL_PATHS.base
    WHISPER_MODELS_DIR = MODEL_PATHS.whisper
    WHISPER_CPP_MODELS_DIR = MODEL_PATHS.whisper_cpp
    HF_CACHE_DIR = MODEL_PATHS.hf_cache
    CTRANSLATE2_CACHE_DIR = MODEL_PATHS.ctranslate2_cache
    TTS_MODELS_DIR = MODEL_PATHS.tts
    PIPER_MODELS_DIR = MODEL_PATHS.piper
    return MODEL_PATHS


def log_startup(logger: logging.Logger) -> None:
    logger.info(
        "Models dir: %s (chat=%s, asr=%s, whisper_cpp=%s, tts=%s, piper=%s, hf_cache=%s, ctranslate2_cache=%s)",
        MODEL_PATHS.base,
        MODEL_PATHS.ollama,
        MODEL_PATHS.whisper,
        MODEL_PATHS.whisper_cpp,
        MODEL_PATHS.tts,
        MODEL_PATHS.piper,
        MODEL_PATHS.hf_cache,
        MODEL_PATHS.ctranslate2_cache,
    )
    logger.info(
        "Active model: %s • ctx=%s • max_tokens=%s • temp=%s • mem_turns=%s • tts_provider=%s",
        SETTINGS.model or "not loaded",
        SETTINGS.num_ctx,
        SETTINGS.max_tokens,
        SETTINGS.temperature,
        SETTINGS.mem_turns,
        SETTINGS.tts_default_provider,
    )
    logger.info(
        "CORS: origins=%s regex=%s",
        ",".join(SETTINGS.cors_allow_origins) or "none",
        SETTINGS.cors_allow_origin_regex or "none",
    )
