"""HTTP endpoints for Ollama download lifecycle management."""

from fastapi import APIRouter
from backend.apps.models import downloads
from backend.schemas import ModelPullRequest

router = APIRouter()


@router.post("/models/pull")
def pull_model(req: ModelPullRequest):
    model = downloads.validate_pull_model_ref(req.model)
    return downloads.start_model_pull(model)


@router.get("/models/pull/{task_id}")
def pull_status(task_id: str):
    return downloads.pull_status(task_id)


@router.get("/models/downloads")
def pull_statuses():
    return downloads.pull_statuses()


@router.post("/models/pull/{task_id}/cancel")
def cancel_pull(task_id: str):
    return downloads.cancel_model_pull(task_id)


@router.post("/models/pull/{task_id}/pause")
def pause_pull(task_id: str):
    return downloads.pause_model_pull(task_id)


@router.post("/models/pull/{task_id}/resume")
def resume_pull(task_id: str):
    return downloads.resume_model_pull(task_id)
