import os
from typing import List, Optional

from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from google.cloud import firestore
from pydantic import BaseModel

from face_utils import build_public_video_url, load_config, normalize_name, seconds_to_label

cfg = load_config()
db = firestore.Client(project=cfg["project_id"])

app = FastAPI(
    title="AQN High-Accuracy Visual Public Figure Search API",
    version="3.0.0-option-c-face-embedding",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class VisualPersonMoment(BaseModel):
    person_name: str
    video_name: str
    video_blob_name: str
    video_gcs_uri: str
    start_time: float
    end_time: float
    start_time_label: str
    end_time_label: str
    confidence: float
    max_confidence: Optional[float] = None
    frame_hits: Optional[int] = None
    evidence_frames: List[float] = []
    match_type: str
    detection_method: str
    verification_status: str
    timestamp_url: str


class VisualPersonResponse(BaseModel):
    query: str
    search_type: str
    total_results: int
    results: List[VisualPersonMoment]


@app.get("/")
async def root():
    return {
        "status": "running",
        "service": "AQN High-Accuracy Visual Public Figure Search API",
        "main_endpoint": "/visual-person-search?person=Donald Trump",
        "docs": "/docs",
        "detection_method": "face_embedding_reference_matching",
    }


@app.get("/health")
async def health():
    return {"status": "ok"}


def _doc_to_moment(data: dict) -> VisualPersonMoment:
    bucket = cfg["video_bucket_name"]
    blob_name = data.get("video_blob_name", "")
    start = float(data.get("start_time", 0))
    end = float(data.get("end_time", 0))
    return VisualPersonMoment(
        person_name=data.get("person_name", ""),
        video_name=data.get("video_name", os.path.basename(blob_name)),
        video_blob_name=blob_name,
        video_gcs_uri=data.get("video_gcs_uri", f"gs://{bucket}/{blob_name}" if blob_name else ""),
        start_time=start,
        end_time=end,
        start_time_label=data.get("start_time_label", seconds_to_label(start)),
        end_time_label=data.get("end_time_label", seconds_to_label(end)),
        confidence=float(data.get("confidence", 0.0)),
        max_confidence=data.get("max_confidence"),
        frame_hits=data.get("frame_hits"),
        evidence_frames=[float(x) for x in data.get("evidence_frames", [])],
        match_type=data.get("match_type", "visual_public_figure"),
        detection_method=data.get("detection_method", "face_embedding_reference_matching"),
        verification_status=data.get("verification_status", "verified"),
        timestamp_url=data.get("timestamp_url") or build_public_video_url(bucket, blob_name, start),
    )


@app.get("/visual-person-search", response_model=VisualPersonResponse)
async def visual_person_search(
    person: str = Query(..., description="Public or approved person name, e.g. Donald Trump"),
    top_k: int = Query(20, ge=1, le=100),
    min_confidence: float = Query(0.80, ge=0.0, le=1.0),
    include_review: bool = Query(False, description="Include uncertain review-queue matches"),
):
    normalized = normalize_name(person)
    collection = db.collection(cfg["visual_person_collection"])

    # Firestore supports equality + range with proper indexes. If needed, create a composite index for:
    # normalized_person_name ASC, confidence DESC.
    query = (
        collection
        .where("normalized_person_name", "==", normalized)
        .where("confidence", ">=", min_confidence)
        .order_by("confidence", direction=firestore.Query.DESCENDING)
        .limit(top_k)
    )

    results = [_doc_to_moment(doc.to_dict() or {}) for doc in query.stream()]

    if include_review and len(results) < top_k:
        review_query = (
            db.collection(cfg["review_collection"])
            .where("normalized_person_name", "==", normalized)
            .where("confidence", ">=", max(0.0, min_confidence - 0.15))
            .order_by("confidence", direction=firestore.Query.DESCENDING)
            .limit(top_k - len(results))
        )
        results.extend([_doc_to_moment(doc.to_dict() or {}) for doc in review_query.stream()])

    return VisualPersonResponse(
        query=person,
        search_type="visual_public_figure_face_embedding_verified",
        total_results=len(results),
        results=results,
    )


@app.get("/visual-search", response_model=VisualPersonResponse)
async def visual_search(
    q: str = Query(..., description="For Option C this searches approved/public figures only"),
    top_k: int = Query(20, ge=1, le=100),
    min_confidence: float = Query(0.80, ge=0.0, le=1.0),
):
    # In this Option C package, /visual-search routes person queries to verified face matching results.
    return await visual_person_search(person=q, top_k=top_k, min_confidence=min_confidence, include_review=False)


@app.get("/reference-people")
async def reference_people():
    people = []
    for doc in db.collection(cfg["reference_collection"]).stream():
        data = doc.to_dict() or {}
        people.append({
            "person_id": data.get("person_id"),
            "person_name": data.get("person_name"),
            "aliases": data.get("aliases", []),
            "embedding_count": data.get("embedding_count", 0),
            "allowed_use": data.get("allowed_use"),
        })
    return {"total_people": len(people), "people": people}


@app.get("/review-queue", response_model=VisualPersonResponse)
async def review_queue(
    person: str = Query(...),
    top_k: int = Query(20, ge=1, le=100),
    min_confidence: float = Query(0.62, ge=0.0, le=1.0),
):
    normalized = normalize_name(person)
    query = (
        db.collection(cfg["review_collection"])
        .where("normalized_person_name", "==", normalized)
        .where("confidence", ">=", min_confidence)
        .order_by("confidence", direction=firestore.Query.DESCENDING)
        .limit(top_k)
    )
    results = [_doc_to_moment(doc.to_dict() or {}) for doc in query.stream()]
    return VisualPersonResponse(
        query=person,
        search_type="visual_public_figure_needs_review",
        total_results=len(results),
        results=results,
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("03_search_api:app", host="0.0.0.0", port=int(os.environ.get("PORT", 8080)), reload=False)
