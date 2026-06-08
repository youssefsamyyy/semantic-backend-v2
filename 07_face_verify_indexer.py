"""
High-accuracy Option C visual public-figure indexer.

It uses reference-image face embeddings and frame-by-frame matching.
It does NOT use transcript/audio words.

Outputs:
  visual_person_moments_verified
  visual_review_queue for uncertain detections
  video_face_indexing_status
"""
import os
import tempfile
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from google.cloud import firestore

from face_utils import (
    SUPPORTED_VIDEO_EXTENSIONS,
    build_public_video_url,
    cosine_similarity,
    download_gcs_blob,
    extract_face_embeddings_from_frame,
    group_hits_into_moments,
    iter_video_frames,
    list_gcs_blobs,
    load_config,
    normalize_name,
    seconds_to_label,
    slugify,
)


def load_reference_people(db: firestore.Client, cfg: Dict[str, Any], target_person: Optional[str] = None) -> List[Dict[str, Any]]:
    refs = []
    collection = db.collection(cfg["reference_collection"])
    target_norm = normalize_name(target_person or "")

    for doc in collection.stream():
        data = doc.to_dict() or {}
        names = [data.get("normalized_person_name", "")] + data.get("normalized_aliases", [])
        if target_norm and target_norm not in names and target_norm != normalize_name(data.get("person_name", "")):
            continue
        if not data.get("embeddings"):
            continue
        refs.append(data)
    return refs


def match_faces_against_references(
    face_embeddings: List[Dict[str, Any]],
    references: List[Dict[str, Any]],
    match_threshold: float,
    review_threshold: float,
) -> List[Dict[str, Any]]:
    matches = []
    for face in face_embeddings:
        for ref in references:
            best_score = 0.0
            best_source = None
            for ref_emb in ref.get("embeddings", []):
                score = cosine_similarity(face["embedding"], ref_emb["embedding"])
                if score > best_score:
                    best_score = score
                    best_source = ref_emb.get("source_image")
            if best_score >= review_threshold:
                matches.append({
                    "person_id": ref["person_id"],
                    "person_name": ref["person_name"],
                    "normalized_person_name": ref.get("normalized_person_name", normalize_name(ref["person_name"])),
                    "score": round(float(best_score), 4),
                    "status": "verified" if best_score >= match_threshold else "needs_review",
                    "reference_image": best_source,
                    "facial_area": face.get("facial_area", {}),
                    "face_confidence": face.get("face_confidence", 0.0),
                })
    return matches


def write_moment(
    db: firestore.Client,
    cfg: Dict[str, Any],
    bucket_name: str,
    video_blob_name: str,
    person: Dict[str, Any],
    moment: Dict[str, Any],
    status: str,
) -> None:
    collection_name = cfg["visual_person_collection"] if status == "verified" else cfg["review_collection"]
    person_slug = slugify(person["person_name"])
    video_slug = slugify(video_blob_name.replace("/", "_"))
    doc_id = f"{video_slug}_{int(moment['start_time']):06d}_{int(moment['end_time']):06d}_{person_slug}"

    doc = {
        "person_id": person.get("person_id"),
        "person_name": person["person_name"],
        "normalized_person_name": normalize_name(person["person_name"]),
        "video_name": os.path.basename(video_blob_name),
        "video_blob_name": video_blob_name,
        "video_gcs_uri": f"gs://{bucket_name}/{video_blob_name}",
        "start_time": float(moment["start_time"]),
        "end_time": float(moment["end_time"]),
        "start_time_label": seconds_to_label(moment["start_time"]),
        "end_time_label": seconds_to_label(moment["end_time"]),
        "timestamp_url": build_public_video_url(bucket_name, video_blob_name, moment["start_time"]),
        "confidence": float(moment["confidence"]),
        "max_confidence": float(moment.get("max_confidence", moment["confidence"])),
        "frame_hits": int(moment.get("frame_hits", 0)),
        "evidence_frames": moment.get("evidence_frames", []),
        "match_type": "visual_public_figure",
        "detection_method": "face_embedding_reference_matching",
        "verification_status": status,
        "created_at": datetime.now(timezone.utc),
    }
    db.collection(collection_name).document(doc_id).set(doc)


def process_video(video_blob_name: str, target_person: Optional[str] = None) -> Dict[str, Any]:
    cfg = load_config()
    db = firestore.Client(project=cfg["project_id"])
    bucket_name = cfg["video_bucket_name"]

    references = load_reference_people(db, cfg, target_person=target_person)
    if not references:
        raise RuntimeError("No reference embeddings found. Run 06_build_reference_people.py first.")

    with tempfile.NamedTemporaryFile(suffix=os.path.splitext(video_blob_name)[1] or ".mp4", delete=False) as tmp:
        local_video = tmp.name
    try:
        print(f"Downloading gs://{bucket_name}/{video_blob_name}")
        download_gcs_blob(bucket_name, video_blob_name, local_video)

        hits_by_person: Dict[str, List[Dict[str, Any]]] = {}
        review_hits_by_person: Dict[str, List[Dict[str, Any]]] = {}
        frame_count = 0

        for ts, frame in iter_video_frames(local_video, every_seconds=cfg["frame_sample_seconds"]):
            frame_count += 1
            faces = extract_face_embeddings_from_frame(
                frame,
                model_name=cfg["face_model_name"],
                detector_backend=cfg["face_detector_backend"],
            )
            if not faces:
                continue

            matches = match_faces_against_references(
                faces,
                references,
                match_threshold=cfg["match_threshold"],
                review_threshold=cfg["review_threshold"],
            )
            for match in matches:
                hit = {
                    "time": float(ts),
                    "score": float(match["score"]),
                    "person_id": match["person_id"],
                    "person_name": match["person_name"],
                    "reference_image": match.get("reference_image"),
                    "facial_area": match.get("facial_area", {}),
                }
                if match["status"] == "verified":
                    hits_by_person.setdefault(match["person_id"], []).append(hit)
                else:
                    review_hits_by_person.setdefault(match["person_id"], []).append(hit)

        verified_moments = 0
        review_moments = 0
        ref_by_id = {r["person_id"]: r for r in references}

        for person_id, hits in hits_by_person.items():
            moments = group_hits_into_moments(
                hits,
                gap_seconds=cfg["moment_gap_seconds"],
                min_consecutive_hits=cfg["min_consecutive_hits"],
            )
            for moment in moments:
                if moment["confidence"] >= cfg["high_confidence_threshold"]:
                    write_moment(db, cfg, bucket_name, video_blob_name, ref_by_id[person_id], moment, "verified")
                    verified_moments += 1
                else:
                    write_moment(db, cfg, bucket_name, video_blob_name, ref_by_id[person_id], moment, "needs_review")
                    review_moments += 1

        for person_id, hits in review_hits_by_person.items():
            # Only store review moments that were not already verified enough.
            if person_id in hits_by_person:
                continue
            moments = group_hits_into_moments(
                hits,
                gap_seconds=cfg["moment_gap_seconds"],
                min_consecutive_hits=cfg["min_consecutive_hits"],
            )
            for moment in moments:
                write_moment(db, cfg, bucket_name, video_blob_name, ref_by_id[person_id], moment, "needs_review")
                review_moments += 1

        status_doc = {
            "video_blob_name": video_blob_name,
            "target_person": target_person,
            "status": "completed",
            "frame_count_sampled": frame_count,
            "verified_moments": verified_moments,
            "review_moments": review_moments,
            "processed_at": datetime.now(timezone.utc),
            "detection_method": "face_embedding_reference_matching",
        }
        db.collection(cfg["indexing_status_collection"]).document(slugify(video_blob_name)).set(status_doc)
        print(status_doc)
        return status_doc
    finally:
        try:
            os.remove(local_video)
        except OSError:
            pass


def main() -> None:
    cfg = load_config()
    bucket_name = cfg["video_bucket_name"]
    target_person = os.environ.get("PERSON")
    single_video = os.environ.get("VIDEO_NAME")

    if single_video:
        videos = [single_video]
    else:
        videos = list_gcs_blobs(bucket_name, cfg["video_prefix"], SUPPORTED_VIDEO_EXTENSIONS)

    max_videos = int(os.environ.get("MAX_VIDEOS", "0") or 0)
    if max_videos > 0:
        videos = videos[:max_videos]

    print(f"Processing {len(videos)} video(s). Target person: {target_person or 'all reference people'}")
    for video in videos:
        try:
            process_video(video, target_person=target_person)
        except Exception as exc:
            print(f"ERROR processing {video}: {exc}")


if __name__ == "__main__":
    main()
