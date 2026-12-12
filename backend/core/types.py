"""Typed application settings and model directory layout."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class ModelPaths:
    base: Path
    ollama: Path
    whisper: Path
    whisper_cpp: Path
    hf_cache: Path
    ctranslate2_cache: Path
    tts: Path
    piper: Path

    def ensure(self) -> "ModelPaths":
        for path in (
            self.base,
            self.ollama,
            self.whisper,
            self.whisper_cpp,
            self.hf_cache,
            self.ctranslate2_cache,
            self.tts,
            self.piper,
        ):
            path.mkdir(parents=True, exist_ok=True)
        return self

    def as_response(self) -> dict[str, str]:
        return {
            "base": str(self.base),
            "chat": str(self.ollama),
            "asr": str(self.whisper),
            "tts": str(self.tts),
            "ollama": str(self.ollama),
            "whisper": str(self.whisper),
            "whisper_cpp": str(self.whisper_cpp),
            "piper": str(self.piper),
            "hf_cache": str(self.hf_cache),
            "ctranslate2_cache": str(self.ctranslate2_cache),
        }


@dataclass
class Settings:
    env: str
    base_url: str
    model: str
    temperature: float
    max_tokens: int
    num_ctx: int
    mem_turns: int
    ollama_chat_keep_alive: str
    ollama_auto_target_keep_alive: str
    ollama_manual_keep_alive: str
    ollama_code_keep_alive: str
    ollama_router_keep_alive: str
    ollama_heavy_keep_alive: str
    ollama_pipeline_keep_alive: str
    ollama_pipeline_num_gpu: int | None
    max_resident_target_models: int
    allow_light_with_heavy: bool
    single_large_target_model: bool
    preload_model_on_manual_select: bool
    admin_token: str
    rag_embedding_provider: str
    rag_embedding_model: str
    rag_embedding_version: str
    rag_embedding_dimensions: int
    rag_embedding_timeout_seconds: float
    rag_embedding_batch_size: int
    rag_embedding_keep_alive: str
    tts_enabled: bool
    tts_default_provider: str
    tts_audio_format: str
    tts_max_text_chars: int
    tts_speed_options: tuple[float, ...]
    whisper_default_model: str
    whisper_backend: str
    whisper_compute_type: str
    whisper_device: str
    whisper_beam_size: int
    whisper_fallback_language: str
    whisper_cpp_binary: str
    whisper_cpp_models_dir: Path
    whisper_cpp_model_path: str
    whisper_cpp_threads: int
    whisper_cpp_extra_args: tuple[str, ...]
    whisper_cpp_convert_audio: bool
    whisper_cpp_ffmpeg_binary: str
    whisper_cpp_download_coreml: bool
    cors_allow_origins: tuple[str, ...]
    cors_allow_origin_regex: str
