"""
Build face embeddings for approved/public reference people.

Expected GCS layout:
  gs://aqn_archive/reference_people/donald_trump/01.jpg
  gs://aqn_archive/reference_people/donald_trump/02.jpg

Output Firestore collection:
  visual_reference_people/{person_id}
"""
import json
import os
import tempfile
from datetime import datetime, timezone
from typing import Any, Dict, List

from google.cloud import firestore

from face_utils import (
    SUPPORTED_IMAGE_EXTENSIONS,
    download_gcs_blob,
    extract_embedding_from_image_path,
    list_gcs_blobs,
    load_config,
    normalize_name,
)


def load_people(path: str = "public_figures.json") -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_reference_embeddings() -> None:
    cfg = load_config()
    db = firestore.Client(project=cfg["project_id"])
    bucket_name = cfg["video_bucket_name"]
    model_name = cfg["face_model_name"]
    detector_backend = cfg["face_detector_backend"]
    people_file = os.environ.get("PUBLIC_FIGURES_FILE", "public_figures.json")
    people = load_people(people_file)

    for person in people:
        person_id = person["person_id"]
        person_name = person["person_name"]
        prefix = person.get("reference_gcs_prefix") or f"{cfg['reference_prefix']}{person_id}/"
        image_blobs = list_gcs_blobs(bucket_name, prefix, SUPPORTED_IMAGE_EXTENSIONS)

        embeddings = []
        failed_images = []
        for blob_name in image_blobs:
            suffix = os.path.splitext(blob_name)[1] or ".jpg"
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                local_path = tmp.name
            try:
                download_gcs_blob(bucket_name, blob_name, local_path)
                emb = extract_embedding_from_image_path(
                    local_path,
                    model_name=model_name,
                    detector_backend=detector_backend,
                )
                if emb:
                    embeddings.append({
                        "source_image": f"gs://{bucket_name}/{blob_name}",
                        "embedding": emb,
                    })
                else:
                    failed_images.append(f"gs://{bucket_name}/{blob_name}")
            finally:
                try:
                    os.remove(local_path)
                except OSError:
                    pass

        if not embeddings:
            print(f"WARNING: No valid reference embeddings for {person_name}. Prefix: {prefix}")
            continue

        doc = {
            "person_id": person_id,
            "person_name": person_name,
            "normalized_person_name": normalize_name(person_name),
            "aliases": person.get("aliases", []),
            "normalized_aliases": [normalize_name(a) for a in person.get("aliases", [])],
            "allowed_use": person.get("allowed_use", "public_or_approved"),
            "reference_gcs_prefix": prefix,
            "embedding_count": len(embeddings),
            "embeddings": embeddings,
            "failed_images": failed_images,
            "model_name": model_name,
            "detector_backend": detector_backend,
            "updated_at": datetime.now(timezone.utc),
        }
        db.collection(cfg["reference_collection"]).document(person_id).set(doc)
        print(f"Saved {len(embeddings)} embeddings for {person_name}")


if __name__ == "__main__":
    build_reference_embeddings()
