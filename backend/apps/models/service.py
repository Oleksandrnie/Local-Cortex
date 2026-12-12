"""Stable application API for model inventory, downloads and runtime management.

Provider discovery, shared storage inspection and pull tasks have separate owners.
LLM and vision catalogs describe logical roles; Ollama weights stay in one store.
"""

from .downloads import (
    cancel_model_pull as cancel_model_pull,
    pause_model_pull as pause_model_pull,
    pull_status as pull_status,
    pull_statuses as pull_statuses,
    resume_model_pull as resume_model_pull,
    start_model_pull as start_model_pull,
    validate_pull_model_ref as validate_pull_model_ref,
)
from .inventory import list_models as list_models
from .ollama_runtime import (
    delete_model as delete_model,
    is_model_installed as is_model_installed,
)
