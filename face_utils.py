import json
import math
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np
from deepface import DeepFace
from google.cloud import storage


SUPPORTED_VIDEO_EXTENSIONS = (".mp4", ".mov", ".mkv", ".avi", ".webm")
SUPPORTED_IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")


def load_config(config_file: str = "index_config.json") -> Dict[str, Any]:
    with open(config_file, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    cfg["project_id"] = os.environ.get("PROJECT_ID", cfg.get("project_id", "al-qahera-news"))
    cfg["region"] = os.environ.get("REGION", cfg.get("region", "us-central1"))
    cfg["video_bucket_name"] = os.environ.get("VIDEO_BUCKET_NAME", cfg.get("video_bucket_name", "aqn_archive"))
    cfg["video_prefix"] = os.environ.get("VIDEO_PREFIX", cfg.get("video_prefix", "videos/"))
    cfg["reference_prefix"] = os.environ.get("REFERENCE_PREFIX", cfg.get("reference_prefix", "reference_people/"))
    cfg["face_model_name"] = os.environ.get("FACE_MODEL_NAME", cfg.get("face_model_name", "ArcFace"))
    cfg["face_detector_backend"] = os.environ.get("FACE_DETECTOR_BACKEND", cfg.get("face_detector_backend", "retinaface"))
    cfg["frame_sample_seconds"] = float(os.environ.get("FRAME_SAMPLE_SECONDS", cfg.get("frame_sample_seconds", 1.0)))
    cfg["match_threshold"] = float(os.environ.get("MATCH_THRESHOLD", cfg.get("match_threshold", 0.68)))
    cfg["high_confidence_threshold"] = float(os.environ.get("HIGH_CONFIDENCE_THRESHOLD", cfg.get("high_confidence_threshold", 0.80)))
    cfg["review_threshold"] = float(os.environ.get("REVIEW_THRESHOLD", cfg.get("review_threshold", 0.62)))
    cfg["min_consecutive_hits"] = int(os.environ.get("MIN_CONSECUTIVE_HITS", cfg.get("min_consecutive_hits", 2)))
    cfg["moment_gap_seconds"] = float(os.environ.get("MOMENT_GAP_SECONDS", cfg.get("moment_gap_seconds", 2.0)))
    return cfg


def normalize_name(value: str) -> str:
    value = (value or "").strip().lower()
    value = re.sub(r"[^\w\u0600-\u06FF]+", " ", value)
    value = re.sub(r"\s+", " ", value).strip()
    return value


def slugify(value: str) -> str:
    value = normalize_name(value)
    value = re.sub(r"\s+", "_", value)
    return value or "unknown"


def cosine_similarity(a: Iterable[float], b: Iterable[float]) -> float:
    av = np.asarray(list(a), dtype=np.float32)
    bv = np.asarray(list(b), dtype=np.float32)
    denom = float(np.linalg.norm(av) * np.linalg.norm(bv))
    if denom == 0:
        return 0.0
    return float(np.dot(av, bv) / denom)


def seconds_to_label(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    if h:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def build_public_video_url(bucket: str, blob_name: str, start_time: Optional[float] = None) -> str:
    from urllib.parse import quote
    url = f"https://storage.googleapis.com/{bucket}/{quote(blob_name)}"
    if start_time is not None:
        url += f"#t={int(start_time)}"
    return url


def list_gcs_blobs(bucket_name: str, prefix: str, extensions: Tuple[str, ...]) -> List[str]:
    client = storage.Client()
    bucket = client.bucket(bucket_name)
    return [
        blob.name
        for blob in client.list_blobs(bucket, prefix=prefix)
        if blob.name.lower().endswith(extensions)
    ]


def download_gcs_blob(bucket_name: str, blob_name: str, local_path: str) -> str:
    client = storage.Client()
    bucket = client.bucket(bucket_name)
    bucket.blob(blob_name).download_to_filename(local_path)
    return local_path


def extract_embedding_from_image_path(
    image_path: str,
    model_name: str = "ArcFace",
    detector_backend: str = "retinaface",
) -> Optional[List[float]]:
    try:
        reps = DeepFace.represent(
            img_path=image_path,
            model_name=model_name,
            detector_backend=detector_backend,
            enforce_detection=True,
            align=True,
        )
    except Exception:
        return None

    if not reps:
        return None

    # For reference images, pick the largest/confident face if multiple appear.
    best = reps[0]
    if len(reps) > 1:
        best = max(reps, key=lambda r: r.get("facial_area", {}).get("w", 0) * r.get("facial_area", {}).get("h", 0))
    emb = best.get("embedding")
    if not emb:
        return None
    return [float(x) for x in emb]


def extract_face_embeddings_from_frame(
    frame_bgr: np.ndarray,
    model_name: str = "ArcFace",
    detector_backend: str = "retinaface",
) -> List[Dict[str, Any]]:
    # DeepFace works reliably with temporary image files across detector backends.
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
        tmp_path = tmp.name
    try:
        cv2.imwrite(tmp_path, frame_bgr)
        try:
            reps = DeepFace.represent(
                img_path=tmp_path,
                model_name=model_name,
                detector_backend=detector_backend,
                enforce_detection=False,
                align=True,
            )
        except Exception:
            return []
        output = []
        for rep in reps or []:
            emb = rep.get("embedding")
            if not emb:
                continue
            area = rep.get("facial_area", {}) or {}
            confidence = float(rep.get("face_confidence", 0.0) or 0.0)
            output.append({
                "embedding": [float(x) for x in emb],
                "facial_area": area,
                "face_confidence": confidence,
            })
        return output
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass


def iter_video_frames(video_path: str, every_seconds: float = 1.0):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = total_frames / fps if fps else 0
    step = max(1, int(round(fps * every_seconds)))
    frame_index = 0
    try:
        while True:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, frame = cap.read()
            if not ok:
                break
            ts = frame_index / fps
            yield ts, frame
            frame_index += step
            if duration and ts > duration:
                break
    finally:
        cap.release()


def group_hits_into_moments(
    hits: List[Dict[str, Any]],
    gap_seconds: float = 2.0,
    min_consecutive_hits: int = 2,
) -> List[Dict[str, Any]]:
    if not hits:
        return []
    hits = sorted(hits, key=lambda x: x["time"])
    groups: List[List[Dict[str, Any]]] = []
    current: List[Dict[str, Any]] = [hits[0]]

    for hit in hits[1:]:
        if hit["time"] - current[-1]["time"] <= gap_seconds:
            current.append(hit)
        else:
            groups.append(current)
            current = [hit]
    groups.append(current)

    moments = []
    for group in groups:
        if len(group) < min_consecutive_hits:
            continue
        scores = [float(h["score"]) for h in group]
        start = max(0.0, float(group[0]["time"]) - 0.5)
        end = float(group[-1]["time"]) + 1.5
        moments.append({
            "start_time": round(start, 2),
            "end_time": round(end, 2),
            "confidence": round(float(np.mean(scores)), 4),
            "max_confidence": round(float(np.max(scores)), 4),
            "frame_hits": len(group),
            "evidence_frames": [round(float(h["time"]), 2) for h in group[:20]],
        })
    return moments
