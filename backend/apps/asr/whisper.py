from __future__ import annotations

import shutil
import threading
from pathlib import Path
from typing import Any

from backend.core import config

from backend.apps.asr.catalog import MODEL_REPOSITORIES as MODEL_REPOSITORIES

_MODEL_CACHE: dict[tuple[str, str, str], Any] = {}
_MODEL_LOCK = threading.Lock()


def _normalize_model(model_name: str) -> str:
    model = (model_name or "").strip()
    if model not in config.ALLOWED_WHISPER_MODELS:
        raise ValueError("invalid_model")
    return model


def clear_model_cache(model_name: str | None = None) -> None:
    with _MODEL_LOCK:
        if model_name is None:
            _MODEL_CACHE.clear()
            return

        try:
            normalized = _normalize_model(model_name)
        except ValueError:
            return

        model_dir = str(local_model_dir(normalized))
        keys_to_drop = [key for key in _MODEL_CACHE if key[0] in {normalized, model_dir}]
        for key in keys_to_drop:
            _MODEL_CACHE.pop(key, None)


def repository_for_model(model_name: str) -> str:
    model = _normalize_model(model_name)
    return MODEL_REPOSITORIES[model]


def local_model_dir(model_name: str) -> Path:
    model = _normalize_model(model_name)
    return config.WHISPER_MODELS_DIR / model


def _copy_tree(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        target = dst / item.name
        if item.is_dir():
            shutil.copytree(item, target, dirs_exist_ok=True)
        else:
            shutil.copy2(item, target)


def _model_is_ready(path: Path) -> bool:
    return path.exists() and (path / "model.bin").exists()


def _snapshot_dirs(repo_id: str) -> list[Path]:
    org, repo_name = repo_id.split("/", 1)
    relative = Path(f"models--{org}--{repo_name}") / "snapshots"

    result: list[Path] = []
    snapshots_root = config.HF_CACHE_DIR / relative
    if not snapshots_root.exists():
        return result

    for snapshot in snapshots_root.iterdir():
        if snapshot.is_dir():
            result.append(snapshot)

    result.sort(key=lambda path: path.stat().st_mtime if path.exists() else 0.0, reverse=True)
    return result


def _legacy_model_dirs(model_name: str) -> list[Path]:
    model = _normalize_model(model_name)
    repo_suffix = repository_for_model(model).split("/", 1)[1]

    candidates = [
        config.MODELS_DIR / "whisper" / repo_suffix,
        config.MODELS_DIR / "whisper" / model,
        config.WHISPER_MODELS_DIR / repo_suffix,
    ]

    unique: list[Path] = []
    seen: set[str] = set()
    for candidate in candidates:
        try:
            key = str(candidate.resolve())
        except OSError:
            key = str(candidate)
        if key in seen:
            continue
        seen.add(key)
        unique.append(candidate)
    return unique


def _hydrate_model_from_cache(model_name: str) -> bool:
    target = local_model_dir(model_name)
    if _model_is_ready(target):
        return True

    for legacy in _legacy_model_dirs(model_name):
        if not _model_is_ready(legacy):
            continue
        _copy_tree(legacy, target)
        if _model_is_ready(target):
            return True

    repo_id = repository_for_model(model_name)
    for snapshot in _snapshot_dirs(repo_id):
        if not _model_is_ready(snapshot):
            continue
        _copy_tree(snapshot, target)
        if _model_is_ready(target):
            return True

    return _model_is_ready(target)


def is_local_model_ready(model_name: str) -> bool:
    model_dir = local_model_dir(model_name)
    if _model_is_ready(model_dir):
        return True
    return _hydrate_model_from_cache(model_name)


def _normalize_language(value: str | None) -> str | None:
    if not value:
        return None
    normalized = value.strip().lower()
    if not normalized or normalized in {"auto", "auto-detect", "detect"}:
        return None
    return normalized


def _preset_language(value: str | None) -> str | None:
    preset = (value or "auto").strip().lower() or "auto"
    if preset not in {"auto", "ru", "en"}:
        raise ValueError("invalid_prompt_preset")
    return None if preset == "auto" else preset


def _load_model(model_name: str, *, compute_type: str | None = None, device: str | None = None):
    model = _normalize_model(model_name)
    model_path = local_model_dir(model)
    if not is_local_model_ready(model):
        raise RuntimeError(f"WHISPER_MODEL_NOT_FOUND::{model}")

    from faster_whisper import WhisperModel

    model_source = str(model_path)
    resolved_device = (device or config.SETTINGS.whisper_device).strip()
    resolved_compute_type = (compute_type or config.SETTINGS.whisper_compute_type).strip()

    model_key = (
        model_source,
        resolved_device,
        resolved_compute_type,
    )

    with _MODEL_LOCK:
        cached = _MODEL_CACHE.get(model_key)
        if cached is not None:
            return cached

        whisper_model = WhisperModel(
            model_source,
            device=resolved_device,
            compute_type=resolved_compute_type,
            download_root=str(config.WHISPER_MODELS_DIR),
            local_files_only=True,
        )
        _MODEL_CACHE[model_key] = whisper_model
        return whisper_model


def ensure_model_available(model_name: str) -> None:
    if config.SETTINGS.whisper_backend in {"auto", "whisper_cpp"}:
        from backend.apps.asr.whisper_cpp import (
            is_whisper_cpp_model_ready,
            is_whisper_cpp_runtime_ready,
            whisper_cpp_model_path,
        )

        model = _normalize_model(model_name)
        if config.SETTINGS.whisper_backend == "auto" and not is_whisper_cpp_runtime_ready(model):
            return _load_model(model_name)
        if not is_whisper_cpp_model_ready(model):
            raise RuntimeError(f"WHISPER_CPP_MODEL_NOT_FOUND::{whisper_cpp_model_path(model)}")
        return

    _load_model(model_name)


def _decode_faster_whisper(
    whisper_model: Any,
    *,
    path: Path,
    language: str | None,
    use_vad: bool,
    beam_size: int,
) -> dict[str, Any]:
    from faster_whisper.audio import decode_audio

    audio = decode_audio(str(path), sampling_rate=16000)
    # Digital silence cannot contain quiet speech. Do not retry its empty VAD
    # result without VAD: Whisper can otherwise invent a short utterance.
    if not audio.any():
        return {
            "text": "",
            "segments": [],
            "language": language,
            "runtime": {"no_speech": True, "no_speech_reason": "silent_pcm"},
        }
    segments, info = whisper_model.transcribe(
        audio,
        language=language,
        vad_filter=use_vad,
        beam_size=beam_size,
        initial_prompt=None,
    )
    collected: list[dict[str, Any]] = []
    text_parts: list[str] = []
    for segment in segments:
        text = (segment.text or "").strip()
        if text:
            text_parts.append(segment.text)
            collected.append(
                {"start": float(segment.start), "end": float(segment.end), "text": text}
            )
    return {
        "text": "".join(text_parts).strip(),
        "segments": collected,
        "language": getattr(info, "language", None),
    }


def _should_use_whisper_cpp(model: str) -> bool:
    if config.SETTINGS.whisper_backend == "whisper_cpp":
        return True
    if config.SETTINGS.whisper_backend != "auto":
        return False

    from backend.apps.asr.whisper_cpp import is_whisper_cpp_runtime_ready

    return is_whisper_cpp_runtime_ready(model)


def transcribe_with_fallback(
    audio_path: str,
    model_name: str,
    prompt_preset: str | None = None,
    preferred_language: str | None = None,
    compute_type: str | None = None,
    device: str | None = None,
    beam_size: int | None = None,
    threads: int | None = None,
) -> dict[str, Any]:
    """Decode speech with either local engine and retry empty VAD output once.

    Presets select a decoder language. An explicit language is retained on
    retry; automatic detection may fall back to the configured language.
    Both engines retry without VAD so quiet speech excluded by segmentation
    can still be recovered.
    """
    path = Path(audio_path)
    if not path.is_file():
        raise RuntimeError("audio_file_missing")

    model = _normalize_model(model_name)
    resolved_beam_size = max(1, int(beam_size or config.SETTINGS.whisper_beam_size))
    preset_language = _preset_language(prompt_preset)
    requested_language = _normalize_language(preferred_language)
    effective_language = requested_language or preset_language
    fallback_language = effective_language or _normalize_language(
        config.SETTINGS.whisper_fallback_language
    )
    use_cpp = _should_use_whisper_cpp(model)
    runtime: dict[str, Any] = {
        "backend": "whisper_cpp" if use_cpp else "faster_whisper",
        "model": model,
        "prompt_preset": preset_language or "auto",
        "requested_language": requested_language or "auto",
        "effective_language": effective_language or "auto",
        "fallback_language": fallback_language or "auto",
        "beam_size": resolved_beam_size,
    }

    if use_cpp:
        from backend.apps.asr.whisper_cpp import transcribe_with_whisper_cpp

        def decode(language: str | None, use_vad: bool) -> dict[str, Any]:
            try:
                return transcribe_with_whisper_cpp(
                    audio_path=path,
                    model_name=model,
                    prompt=None,
                    language=language,
                    beam_size=resolved_beam_size,
                    threads=threads,
                    use_vad=use_vad,
                )
            except RuntimeError as exc:
                if str(exc).startswith("WHISPER_CPP_MODEL_NOT_FOUND::"):
                    raise RuntimeError(f"WHISPER_MODEL_NOT_FOUND::{model}") from exc
                raise

        runtime["threads"] = threads if threads is not None else config.SETTINGS.whisper_cpp_threads
    else:
        # Preserve library/compute failures rather than misreporting every
        # runtime setup error as an absent model download.
        whisper_model = _load_model(model, compute_type=compute_type, device=device)

        def decode(language: str | None, use_vad: bool) -> dict[str, Any]:
            return _decode_faster_whisper(
                whisper_model,
                path=path,
                language=language,
                use_vad=use_vad,
                beam_size=resolved_beam_size,
            )

        runtime.update(
            {
                "model_path": str(local_model_dir(model)),
                "compute_type": compute_type or config.SETTINGS.whisper_compute_type,
                "device": device or config.SETTINGS.whisper_device,
            }
        )

    attempts: list[dict[str, Any]] = []
    for language, use_vad in ((effective_language, True), (fallback_language, False)):
        result = decode(language, use_vad)
        text = str(result.get("text") or "").strip()
        engine_runtime = dict(result.get("runtime") or {})
        attempts.append(
            {
                "language": language or "auto",
                "vad_enabled": use_vad,
                "text_chars": len(text),
                "no_speech": bool(engine_runtime.get("no_speech")),
            }
        )
        # The cpp runner explicitly detects silent PCM and known subtitle
        # hallucinations. A retry must not override its no-speech decision.
        if text or engine_runtime.get("no_speech"):
            break

    return {
        "text": text,
        "segments": list(result.get("segments") or []),
        "language": result.get("language"),
        "runtime": {
            **engine_runtime,
            **runtime,
            "decode_attempts": attempts,
            "fallback_used": len(attempts) > 1,
            "vad_enabled": attempts[-1]["vad_enabled"],
        },
    }
