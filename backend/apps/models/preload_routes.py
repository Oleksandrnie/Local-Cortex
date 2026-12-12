"""Explicit model residency requests, separate from installation/downloads."""

from fastapi import APIRouter, HTTPException
from backend.apps.chat.services import model_residency
from backend.apps.models import service as model_service
from backend.core import config
from backend.schemas import ModelPreloadRequest
from backend.storage import db

router = APIRouter()


@router.post("/models/preload")
def preload_model(req: ModelPreloadRequest):
    model = (req.model or "").strip()
    if not model:
        raise HTTPException(
            status_code=422, detail={"code": "model_required", "message": "Укажите модель"}
        )
    if not model_service.is_model_installed(model):
        raise HTTPException(
            status_code=424,
            detail={
                "code": "chat_model_missing",
                "model": model,
                "message": "Модель не установлена локально.",
            },
        )
    settings = {}
    if req.profile_id is not None:
        profile = db.get_profile(req.profile_id)
        if profile:
            settings = (
                db.effective_settings(req.profile_id, model, config.DEFAULT_SETTINGS).get(
                    "effective"
                )
                or {}
            )
    debug = model_residency.preload_target_model(model, settings, mode="manual")
    return {"ok": True, "model": model, **debug}
