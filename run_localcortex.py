#!/usr/bin/env python3
"""Cross-platform launcher for localCortex (macOS / Linux / Windows)."""

from __future__ import annotations

import argparse
import hashlib
import tempfile
import os
import shutil
import sys
import time
import socket
import subprocess
import threading
import webbrowser
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable
from urllib.parse import urlsplit

from backend.core.networking import detect_private_lan_ipv4, is_loopback_bind_host


ROOT = Path(__file__).resolve().parent
VENV_DIR = ROOT / "venv"
REQUIREMENTS = ROOT / "pyproject.toml"
DEPS_MARKER = VENV_DIR / ".deps_installed"
OLLAMA_DEFAULT_BASE_URL = "http://127.0.0.1:11434"
OLLAMA_HEALTH_URL = f"{OLLAMA_DEFAULT_BASE_URL}/v1/models"
OLLAMA_LOG_FILE = ROOT / ".temporary" / "logs" / "ollama.log"
ENV_FILE = ROOT / ".env"
MODELS_BASE = ROOT / "models"
MIN_PYTHON = (3, 12)


def reexec_with_supported_python() -> None:
    """Replace an old bootstrap interpreter with the runtime venv Python."""
    if sys.version_info >= MIN_PYTHON:
        return

    venv_python = (
        VENV_DIR / "Scripts" / "python.exe" if os.name == "nt" else VENV_DIR / "bin" / "python"
    )
    candidates = [venv_python]
    for name in ("python3.14", "python3.13", "python3.12"):
        path = shutil.which(name)
        if path:
            candidates.append(Path(path))

    for candidate in candidates:
        if not candidate.is_file():
            continue
        probe = subprocess.run(
            [str(candidate), "-c", "import sys; raise SystemExit(sys.version_info < (3, 12))"],
            capture_output=True,
            check=False,
        )
        if probe.returncode == 0:
            print(
                f"[i] Python {sys.version_info.major}.{sys.version_info.minor} is only the "
                f"bootstrap interpreter; continuing with {candidate}.",
                flush=True,
            )
            os.execv(
                str(candidate),
                [str(candidate), str(Path(__file__).resolve()), *sys.argv[1:]],
            )

    required = f"{MIN_PYTHON[0]}.{MIN_PYTHON[1]}+"
    raise SystemExit(
        f"Python {required} is required. Run the platform setup entry point in setup/."
    )


reexec_with_supported_python()


def run(cmd, **kwargs):
    """Run a command with logging."""
    printable = " ".join(str(c) for c in cmd)
    print(">>", printable)
    return subprocess.run(cmd, check=True, **kwargs)


def append_ollama_log(message: str, *, leading_newline: bool = False) -> None:
    """Append a timestamped message to the Ollama diagnostics log."""
    prefix = "\n" if leading_newline else ""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    OLLAMA_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(OLLAMA_LOG_FILE, "a", encoding="utf-8") as log_file:
        log_file.write(f"{prefix}[{timestamp}] {message}\n")


def read_env(path: Path) -> Dict[str, str]:
    """Parse a minimal .env file and return key-value pairs."""

    if not path.exists():
        return {}

    env: Dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        env[key.strip()] = value.strip()
    return env


ENV_VARS = read_env(ENV_FILE)
for key, value in ENV_VARS.items():
    os.environ.setdefault(key, value)

_log_root = Path(os.getenv("LOCALCORTEX_LOG_DIR") or ".temporary/logs").expanduser()
if not _log_root.is_absolute():
    _log_root = ROOT / _log_root
OLLAMA_LOG_FILE = _log_root.resolve() / "ollama.log"


def env_int(name: str, default: int) -> int:
    raw = os.getenv(name, "")
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def configured_host() -> str:
    return (os.getenv("LOCALCORTEX_HOST", "127.0.0.1") or "127.0.0.1").strip() or "127.0.0.1"


def configured_port() -> int:
    return env_int("LOCALCORTEX_PORT", env_int("LOCALCORTEX_BACKEND_PORT", 8000))


def normalize_ollama_base_url(raw: str | None) -> str:
    value = (raw or "").strip()
    if not value:
        return OLLAMA_DEFAULT_BASE_URL
    if not value.startswith(("http://", "https://")):
        value = f"http://{value}"
    value = value.rstrip("/")
    if value.endswith("/v1"):
        value = value[:-3].rstrip("/")
    return value or OLLAMA_DEFAULT_BASE_URL


def configured_ollama_base_url() -> str:
    base_url = os.getenv("LOCAL_BASE_URL") or ENV_VARS.get("LOCAL_BASE_URL")
    if base_url:
        return normalize_ollama_base_url(base_url)
    host = os.getenv("OLLAMA_HOST") or ENV_VARS.get("OLLAMA_HOST")
    return normalize_ollama_base_url(host)


OLLAMA_BASE_URL = configured_ollama_base_url()
OLLAMA_HEALTH_URL = f"{OLLAMA_BASE_URL}/v1/models"


def resolve_env_path(raw: str | Path | None, fallback: Path) -> Path:
    if not raw:
        return fallback.expanduser().resolve()
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = ROOT / path
    return path.resolve()


MODELS_DIR = resolve_env_path(ENV_VARS.get("MODELS_DIR"), MODELS_BASE)
OLLAMA_MODELS_DIR = resolve_env_path(ENV_VARS.get("OLLAMA_MODELS_DIR"), MODELS_DIR / "ollama")
WHISPER_DIR = resolve_env_path(ENV_VARS.get("WHISPER_MODELS_DIR"), MODELS_DIR / "whisper")
WHISPER_CPP_DIR = resolve_env_path(
    ENV_VARS.get("WHISPER_CPP_MODELS_DIR"), MODELS_DIR / "whisper_cpp"
)
HF_CACHE_DIR = resolve_env_path(ENV_VARS.get("HF_CACHE_DIR"), MODELS_DIR / "hf_cache")
CT2_CACHE_DIR = resolve_env_path(
    ENV_VARS.get("CTRANSLATE2_CACHE_DIR"), MODELS_DIR / "ctranslate2_cache"
)

for path in (
    MODELS_DIR,
    OLLAMA_MODELS_DIR,
    WHISPER_DIR,
    WHISPER_CPP_DIR,
    HF_CACHE_DIR,
    CT2_CACHE_DIR,
):
    path.mkdir(parents=True, exist_ok=True)

os.environ.update(
    {
        "MODELS_DIR": str(MODELS_DIR),
        "OLLAMA_MODELS": str(OLLAMA_MODELS_DIR),
        "OLLAMA_MODELS_DIR": str(OLLAMA_MODELS_DIR),
        "WHISPER_MODELS_DIR": str(WHISPER_DIR),
        "WHISPER_CPP_MODELS_DIR": str(WHISPER_CPP_DIR),
        "HF_HOME": str(HF_CACHE_DIR),
        "HUGGINGFACE_HUB_CACHE": str(HF_CACHE_DIR),
        "HF_CACHE_DIR": str(HF_CACHE_DIR),
        "CTRANSLATE2_CACHE_DIR": str(CT2_CACHE_DIR),
        "CT2_TRANSLATORS_CACHE": str(CT2_CACHE_DIR),
    }
)
OLLAMA_ENV = {**os.environ, "OLLAMA_MODELS": str(OLLAMA_MODELS_DIR), "OLLAMA_HOST": OLLAMA_BASE_URL}


def ollama_list() -> Iterable[str]:
    """Return available model names from `ollama list`."""

    try:
        result = subprocess.run(
            ["ollama", "list"],
            capture_output=True,
            text=True,
            check=True,
            env=OLLAMA_ENV,
        )
    except Exception as exc:
        append_ollama_log(f"'ollama list' failed: {exc}")
        return []

    models = []
    for idx, line in enumerate(result.stdout.splitlines()):
        parts = line.strip().split()
        if not parts:
            continue
        if idx == 0 and parts[0].lower() in {"name", "model"}:
            continue  # skip header line
        models.append(parts[0])

    with open(OLLAMA_LOG_FILE, "a", encoding="utf-8") as log_file:
        if result.stdout:
            log_file.write(result.stdout)
            if not result.stdout.endswith("\n"):
                log_file.write("\n")
        if result.stderr:
            log_file.write(result.stderr)
            if not result.stderr.endswith("\n"):
                log_file.write("\n")

    return models


def can_bind_port(host: str, port: int) -> bool:
    """Return True when uvicorn can bind to the requested host/port."""
    if port <= 0:
        return False
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind((host, port))
        except OSError:
            return False
    return True


def find_available_port(host: str, preferred_port: int, *, attempts: int = 100) -> int:
    """Return preferred_port if possible, otherwise the next free TCP port."""
    start = preferred_port if preferred_port > 0 else 8000
    for port in range(start, start + attempts):
        if can_bind_port(host, port):
            return port
    raise RuntimeError(f"No free port found on {host} in range {start}-{start + attempts - 1}.")


def ensure_venv() -> str:
    """Create venv if needed and return path to its python executable."""
    existing_python = VENV_DIR / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if VENV_DIR.exists():
        probe = (
            subprocess.run(
                [
                    str(existing_python),
                    "-c",
                    "import sys; raise SystemExit(sys.version_info < (3, 12))",
                ],
                capture_output=True,
                check=False,
            )
            if existing_python.exists()
            else None
        )
        if probe is None or probe.returncode:
            backup = Path(tempfile.mkdtemp(prefix="venv-backup-", dir=ROOT))
            backup.rmdir()
            VENV_DIR.rename(backup)
            print(
                f"[i] Preserved incompatible environment at {backup}; creating Python 3.12+ venv."
            )
    if not VENV_DIR.exists():
        print("[*] Creating virtual environment in ./venv ...")
        run([sys.executable, "-m", "venv", str(VENV_DIR)])

    if os.name == "nt":
        python = VENV_DIR / "Scripts" / "python.exe"
    else:
        python = VENV_DIR / "bin" / "python"

    if not python.exists():
        raise RuntimeError(f"Python in venv not found at {python}")

    run([str(python), "-c", "import sys; raise SystemExit(sys.version_info < (3, 12))"])
    print(f"[i] Using venv Python: {python}")
    return str(python)


def install_requirements(python: str) -> bool:
    """Install backend dependencies from pyproject.toml.

    Returns True if installation was performed, False if skipped.
    """
    if not REQUIREMENTS.exists():
        raise RuntimeError(f"Dependency manifest missing: {REQUIREMENTS}")

    current_hash = hashlib.sha256(REQUIREMENTS.read_bytes()).hexdigest()
    if DEPS_MARKER.exists():
        previous_hash = DEPS_MARKER.read_text().strip()
        if previous_hash == current_hash:
            print("[i] Requirements unchanged, skipping pip install.")
            return False

    print("[*] Installing dependencies from pyproject.toml ...")
    run([python, "-m", "pip", "install", str(ROOT)])
    run([python, "-m", "pip", "check"])
    DEPS_MARKER.write_text(current_hash)
    return True


def verify_python_multipart(python: str) -> None:
    """Check that python-multipart is importable and warn if missing."""

    result = subprocess.run(
        [python, "-c", "import multipart"],
        capture_output=True,
        text=True,
    )
    if result.returncode == 0:
        print("[i] Verified python-multipart is available.")
        return

    print("[!] python-multipart is not available in the virtual environment.")
    if result.stderr:
        print(result.stderr.strip())
    print(
        "[i] Try rerunning this script or install it manually with "
        f"'{python} -m pip install python-multipart'."
    )


def ensure_ollama_running() -> None:
    """Ensure Ollama server is up on the configured localCortex Ollama URL."""
    import urllib.request

    def ping() -> bool:
        try:
            # Endpoint is owner-configured; no request-controlled URL reaches this health check.
            with urllib.request.urlopen(  # nosec B310
                OLLAMA_HEALTH_URL, timeout=1
            ):
                return True
        except Exception:
            return False

    print("[*] Checking if Ollama is running ...")
    print(f"[i] Ollama health-check URL: {OLLAMA_HEALTH_URL}")
    append_ollama_log(f"Health-check URL: {OLLAMA_HEALTH_URL}", leading_newline=True)
    if ping():
        print("[i] Ollama already running.")
        append_ollama_log("Ollama already running.")
        return

    endpoint = urlsplit(OLLAMA_BASE_URL)
    if endpoint.scheme != "http" or not is_loopback_bind_host(endpoint.hostname or ""):
        print("[!] Configured Ollama endpoint is unavailable. Start that service and retry.")
        append_ollama_log(
            "Configured external or HTTPS Ollama endpoint is unavailable; not starting a local service."
        )
        raise SystemExit(1)

    print("[*] Starting Ollama (ollama serve) ...")
    append_ollama_log("Starting 'ollama serve' ...")
    # Detached process; works on macOS / Linux / Windows (if ollama in PATH)
    serve_log = open(OLLAMA_LOG_FILE, "ab")
    subprocess.Popen(
        ["ollama", "serve"],
        stdout=serve_log,
        stderr=subprocess.STDOUT,
        cwd=str(ROOT),
        env=OLLAMA_ENV,
    )
    serve_log.close()

    for _ in range(30):
        if ping():
            print("[i] Ollama is up.")
            append_ollama_log("Ollama responded to health-check.")
            return
        time.sleep(0.5)

    print("[!] Could not verify Ollama is running after waiting 15 seconds.")
    print("[i] Check ollama.log for details or run 'ollama serve' manually.")
    append_ollama_log("Health-check timed out after starting 'ollama serve'. Aborting.")
    sys.exit(1)


def report_chat_models() -> None:
    """Report local Ollama models without pulling, creating, or selecting one."""

    env_values = read_env(ENV_FILE)
    configured_model = env_values.get("LOCAL_MODEL", "").strip()

    print("[*] Checking local Ollama models ...")
    append_ollama_log(
        "Checking local Ollama models only; startup will not pull or select a fallback model.",
        leading_newline=True,
    )
    available_models = list(ollama_list())

    if available_models:
        print("[i] Available models:", ", ".join(available_models))
    else:
        print("[i] No available Ollama models found. The app will start without an LLM model.")

    if configured_model:
        if configured_model in available_models:
            print(f"[i] Configured LOCAL_MODEL is available: {configured_model}")
        else:
            print(
                f"[i] Configured LOCAL_MODEL '{configured_model}' is not available. "
                "Open the UI settings to download it or choose another local model."
            )
        return

    print(
        "[i] LOCAL_MODEL is not set. Choose or download a model in the UI when you need chat generation."
    )


def build_ui_url(host: str, port: int) -> str:
    browser_host = "127.0.0.1" if host in {"0.0.0.0", "::"} else host
    if browser_host == "::1":
        browser_host = "[::1]"
    return f"http://{browser_host}:{port}/ui/gui_html.html"


def report_access_mode(host: str, port: int) -> None:
    print(f"[i] Bind address: {host}:{port}")
    if is_loopback_bind_host(host):
        print("[i] Local-only bind: only clients on this computer can connect by default.")
        return

    print(
        "[!] localCortex is listening on a network interface without application-wide authentication or TLS."
    )
    print("[!] Any device that can reach this port can read and change localCortex data.")
    print(
        "[!] Use only on a trusted private network. Do not expose this port to the public internet."
    )
    lan_ip = (
        host
        if host not in {"0.0.0.0", "::"} and not is_loopback_bind_host(host)
        else detect_private_lan_ipv4()
    )
    if lan_ip:
        print(f"[i] LAN UI URL: http://{lan_ip}:{port}/ui/gui_html.html")
    else:
        print(
            "[i] Private LAN IPv4 was not detected; use this computer's private IPv4 address on your other device."
        )


def open_browser_delayed(ui_url: str, delay_seconds: float = 1.0) -> None:
    """Try to open the UI URL in a browser after a short delay."""

    def _open() -> None:
        time.sleep(delay_seconds)
        print(f"[*] Opening UI in browser: {ui_url}")
        try:
            webbrowser.open(ui_url)
        except Exception as exc:
            print(f"[!] Could not open browser automatically: {exc}")
            print(f"[i] Please open {ui_url} manually.")

    thread = threading.Thread(target=_open, daemon=True)
    thread.start()


def build_backend_cmd(python: str, host: str, port: int, reload_enabled: bool) -> list[str]:
    cmd = [
        python,
        "-m",
        "uvicorn",
        "backend.server:app",
        "--host",
        host,
        "--port",
        str(port),
        "--log-level",
        "info",
    ]
    if reload_enabled:
        cmd.append("--reload")
    return cmd


def start_backend(
    python: str, *, host: str, port: int, reload_enabled: bool, exec_mode: bool = False
) -> None:
    """Start uvicorn backend."""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)
    env["LOCALCORTEX_HOST"] = host
    env["LOCALCORTEX_PORT"] = str(port)
    env["LOCALCORTEX_LAN_MODE"] = "0" if is_loopback_bind_host(host) else "1"
    cmd = build_backend_cmd(python, host, port, reload_enabled)

    print("[*] Starting FastAPI backend (uvicorn backend.server:app) ...")
    if exec_mode:
        printable = " ".join(cmd)
        print(f">> {printable}")
        os.chdir(ROOT)
        os.execvpe(cmd[0], cmd, env)

    run(cmd, cwd=str(ROOT), env=env)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch localCortex")
    bind = parser.add_mutually_exclusive_group()
    bind.add_argument("--host", default=configured_host())
    bind.add_argument(
        "--lan",
        dest="host",
        action="store_const",
        const="0.0.0.0",
        help="Listen on all IPv4 interfaces (equivalent to --host 0.0.0.0)",
    )
    parser.add_argument("--port", type=int, default=configured_port())
    parser.add_argument(
        "--port-file",
        default="",
        help="Write the actual selected backend port to this file",
    )
    parser.add_argument(
        "--strict-port",
        action="store_true",
        help="Fail if --port is busy instead of selecting the next free port",
    )
    parser.add_argument("--no-browser", action="store_true", help="Do not open the UI in a browser")
    parser.add_argument("--no-reload", action="store_true", help="Run uvicorn without --reload")
    parser.add_argument(
        "--exec-backend",
        action="store_true",
        help="Replace the current process with uvicorn after bootstrap",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(f"[*] Project root: {ROOT}")
    print(f"[i] Models dir: {MODELS_DIR}")
    print(f"[i] Ollama models dir: {OLLAMA_MODELS_DIR}")
    print(f"[i] Whisper models dir: {WHISPER_DIR}")
    print(f"[i] whisper.cpp models dir: {WHISPER_CPP_DIR}")
    os.chdir(ROOT)

    py = ensure_venv()
    install_requirements(py)
    verify_python_multipart(py)
    ensure_ollama_running()
    report_chat_models()
    requested_port = args.port if args.port > 0 else 8000
    if args.strict_port and not can_bind_port(args.host, requested_port):
        print(f"[!] Port {requested_port} on {args.host} is already in use. Not starting backend.")
        print(
            "[i] Stop the process using that port or rerun without --strict-port to auto-select another port."
        )
        return

    actual_port = find_available_port(args.host, requested_port)
    if actual_port != requested_port:
        print(f"[i] Port {requested_port} on {args.host} is busy; using {actual_port} instead.")
    if args.port_file:
        port_file = Path(args.port_file).expanduser()
        if not port_file.is_absolute():
            port_file = ROOT / port_file
        port_file.parent.mkdir(parents=True, exist_ok=True)
        port_file.write_text(str(actual_port), encoding="utf-8")
    ui_url = build_ui_url(args.host, actual_port)
    report_access_mode(args.host, actual_port)
    print(f"[i] UI URL: {ui_url}")
    if not args.no_browser:
        open_browser_delayed(ui_url)
    start_backend(
        py,
        host=args.host,
        port=actual_port,
        reload_enabled=not args.no_reload,
        exec_mode=args.exec_backend,
    )


if __name__ == "__main__":
    main()
