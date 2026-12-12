from __future__ import annotations

from fastapi import APIRouter, HTTPException

from backend.storage import db
from backend.schemas import TranscriptCreate, TranscriptUpdate
from backend.apps.rag import service as rag_service

router = APIRouter()


def _get_profile_or_404(profile_id: int) -> dict:
    profile = db.get_profile(profile_id)
    if not profile or not profile.get("is_active", 1):
        raise HTTPException(status_code=404, detail="profile_not_found")
    return profile


def _get_owned_transcript_or_404(
    transcript_id: int,
    *,
    profile_id: int,
    session_id: str | None,
) -> dict:
    transcript = db.get_transcript(transcript_id)
    owned_session = str((transcript or {}).get("session_id") or "")
    if (
        not transcript
        or int(transcript.get("profile_id") or 0) != int(profile_id)
        or (owned_session and owned_session != str(session_id or ""))
    ):
        raise HTTPException(status_code=404, detail="transcript_not_found")
    return transcript


def _is_asr_context(transcript: dict) -> bool:
    labels = transcript.get("labels") if isinstance(transcript.get("labels"), dict) else {}
    return str((labels or {}).get("origin") or "").strip() == "asr_context"


@router.get("/transcripts")
def list_transcripts(profile_id: int, session_id: str | None = None, origin: str | None = None):
    _get_profile_or_404(profile_id)
    transcripts = db.list_transcripts(profile_id, session_id=session_id, origin=origin)
    return {"transcripts": transcripts}


@router.post("/transcripts")
def create_transcript(req: TranscriptCreate):
    _get_profile_or_404(req.profile_id)
    if req.session_id:
        session = db.get_session(req.session_id)
        if not session:
            raise HTTPException(status_code=404, detail="session_not_found")
        if session["profile_id"] != req.profile_id:
            raise HTTPException(status_code=400, detail="session_profile_mismatch")
    try:
        transcript = db.create_transcript(
            profile_id=req.profile_id,
            session_id=req.session_id,
            name=req.name,
            content=req.content,
            source_path=req.source_path,
            language=req.language,
            timeline=req.timeline,
            labels=req.labels,
            summary=req.summary,
            structured_json=req.structured_json,
            latest_pipeline_run_id=req.latest_pipeline_run_id,
        )
        if _is_asr_context(transcript):
            transcript["rag_index"] = rag_service.index_asr_context_transcript(transcript)
        return transcript
    except ValueError as exc:
        raise HTTPException(
            status_code=422, detail={"code": str(exc), "message": "Контент транскрипта обязателен"}
        ) from exc


@router.get("/transcripts/{transcript_id}")
def get_transcript(transcript_id: int, profile_id: int, session_id: str | None = None):
    return _get_owned_transcript_or_404(transcript_id, profile_id=profile_id, session_id=session_id)


@router.patch("/transcripts/{transcript_id}")
def update_transcript(
    transcript_id: int,
    req: TranscriptUpdate,
    profile_id: int,
    session_id: str | None = None,
):
    _get_owned_transcript_or_404(transcript_id, profile_id=profile_id, session_id=session_id)
    updated = db.update_transcript(
        transcript_id,
        name=req.name,
        content=req.content,
        language=req.language,
        timeline=req.timeline,
        labels=req.labels,
        summary=req.summary,
        structured_json=req.structured_json,
        latest_pipeline_run_id=req.latest_pipeline_run_id,
    )
    if not updated:
        raise HTTPException(status_code=404, detail="transcript_not_found")
    return updated


@router.delete("/transcripts/{transcript_id}")
def delete_transcript(transcript_id: int, profile_id: int, session_id: str | None = None):
    transcript = _get_owned_transcript_or_404(
        transcript_id, profile_id=profile_id, session_id=session_id
    )
    if _is_asr_context(transcript):
        rag_service.delete_asr_context_for_transcript(int(transcript["profile_id"]), transcript_id)
    db.delete_transcript(transcript_id)
    return {"deleted": transcript_id}


@router.delete("/transcripts")
def delete_transcripts(profile_id: int, session_id: str | None = None, origin: str | None = None):
    _get_profile_or_404(profile_id)
    transcripts = db.list_transcripts(profile_id, session_id=session_id, origin=origin)
    for transcript in transcripts:
        if _is_asr_context(transcript):
            rag_service.delete_asr_context_for_transcript(profile_id, int(transcript["id"]))
    deleted = db.delete_transcripts(profile_id, session_id=session_id, origin=origin)
    return {"deleted": deleted}
