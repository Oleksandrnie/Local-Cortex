"""Model inventory endpoints and composed download/residency routers."""

from fastapi import APIRouter
from backend.apps.models import service as model_service
from .download_routes import router as download_router
from .preload_routes import router as preload_router

router = APIRouter()
router.include_router(download_router)
router.include_router(preload_router)


@router.get("/models")
def list_models():
    return model_service.list_models()


@router.delete("/models/{model_name}")
def delete_model(model_name: str):
    return model_service.delete_model(model_name)
