# AQN Option C — High-Accuracy Visual Public Figure Search

This folder implements **Option C: Face embedding / reference-image matching**.

It is designed for this requirement:

> Search for a public or approved person, for example `Donald Trump`, and return the exact video moments where that person visually appears on screen, without depending on transcript/audio words.

## Important usage rule

Use this for **public figures or approved/consented people only**. Do not use it to identify arbitrary private people without a lawful basis and consent. Keep an audit trail of who is added to `public_figures.json` and why.

---

## Folder contents

```text
aqn_option_c_face_visual_search/
├── 03_search_api.py                  # FastAPI search API
├── 06_build_reference_people.py      # Builds reference face embeddings
├── 07_face_verify_indexer.py         # Extracts video frames and matches faces
├── face_utils.py                     # Shared utilities
├── index_config.json                 # Main configuration
├── public_figures.json               # Public/approved people list
├── requirements.txt
├── Dockerfile
├── deploy_api.sh
└── run_local.sh
```

---

## GCS folder structure

Recommended bucket layout:

```text
gs://aqn_archive/videos/news_001.mp4
gs://aqn_archive/videos/news_002.mp4

gs://aqn_archive/reference_people/donald_trump/01.jpg
gs://aqn_archive/reference_people/donald_trump/02.jpg
gs://aqn_archive/reference_people/donald_trump/03.jpg

gs://aqn_archive/reference_people/abdel_fattah_el_sisi/01.jpg
gs://aqn_archive/reference_people/abdel_fattah_el_sisi/02.jpg
```

Use **5–10 clean reference images per public figure**:

- front face
- side angle
- different lighting
- different years if appearance changed
- avoid images with multiple faces when possible

---

## Step 1 — Enable required GCP APIs

```bash
gcloud services enable storage.googleapis.com
gcloud services enable firestore.googleapis.com
gcloud services enable run.googleapis.com
gcloud services enable cloudbuild.googleapis.com
```

---

## Step 2 — Install locally

```bash
cd aqn_option_c_face_visual_search
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows PowerShell:

```powershell
cd aqn_option_c_face_visual_search
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

---

## Step 3 — Set environment variables

```bash
export PROJECT_ID="al-qahera-news"
export REGION="us-central1"
export VIDEO_BUCKET_NAME="aqn_archive"
export VIDEO_PREFIX="videos/"
```

Windows PowerShell:

```powershell
$env:PROJECT_ID="al-qahera-news"
$env:REGION="us-central1"
$env:VIDEO_BUCKET_NAME="aqn_archive"
$env:VIDEO_PREFIX="videos/"
```

---

## Step 4 — Edit public_figures.json

Example:

```json
[
  {
    "person_id": "donald_trump",
    "person_name": "Donald Trump",
    "aliases": ["Donald Trump", "Trump", "دونالد ترامب", "ترامب"],
    "reference_gcs_prefix": "reference_people/donald_trump/",
    "allowed_use": "public_figure_news_archive"
  }
]
```

Make sure the reference images exist under the same prefix in Cloud Storage.

---

## Step 5 — Build reference embeddings

Run this once after adding/updating reference images:

```bash
python 06_build_reference_people.py
```

This creates Firestore documents in:

```text
visual_reference_people
```

Check that each person has `embedding_count > 0`.

---

## Step 6 — Test with ONE known video first

Choose one video where you know Trump or your target person appears visually.

```bash
export VIDEO_NAME="videos/test_trump_video.mp4"
export PERSON="Donald Trump"
python 07_face_verify_indexer.py
```

Windows PowerShell:

```powershell
$env:VIDEO_NAME="videos/test_trump_video.mp4"
$env:PERSON="Donald Trump"
python 07_face_verify_indexer.py
```

This creates verified moments in:

```text
visual_person_moments_verified
```

Uncertain moments go to:

```text
visual_review_queue
```

---

## Step 7 — Validate Firestore manually

Open Firestore and check:

```text
visual_person_moments_verified
```

A correct result should look like:

```json
{
  "person_name": "Donald Trump",
  "video_name": "test_trump_video.mp4",
  "start_time": 120.5,
  "end_time": 126.5,
  "confidence": 0.91,
  "verification_status": "verified",
  "detection_method": "face_embedding_reference_matching"
}
```

If timestamps are wrong, tune:

```json
{
  "frame_sample_seconds": 1.0,
  "match_threshold": 0.68,
  "high_confidence_threshold": 0.80,
  "min_consecutive_hits": 2,
  "moment_gap_seconds": 2.0
}
```

For higher precision, increase:

```text
match_threshold: 0.72–0.78
high_confidence_threshold: 0.85–0.90
```

For better recall, decrease slightly:

```text
match_threshold: 0.62–0.68
```

---

## Step 8 — Run the API locally

```bash
python 03_search_api.py
```

Open:

```text
http://localhost:8080/docs
```

Test:

```text
/visual-person-search?person=Donald Trump&min_confidence=0.80
```

Or:

```text
/visual-search?q=Donald Trump&min_confidence=0.80
```

---

## Step 9 — Deploy API to Cloud Run

```bash
chmod +x deploy_api.sh
./deploy_api.sh
```

The API is a search API only. It reads Firestore verified moments. It does **not** analyze videos live.

---

## Step 10 — Process more videos

After the one-video validation is correct:

```bash
unset VIDEO_NAME
export PERSON="Donald Trump"
export MAX_VIDEOS=20
python 07_face_verify_indexer.py
```

Then scale up:

```bash
export MAX_VIDEOS=100
python 07_face_verify_indexer.py
```

To process all reference people against all videos:

```bash
unset PERSON
unset VIDEO_NAME
python 07_face_verify_indexer.py
```

---

## API endpoints

### Search verified visual public figure moments

```text
GET /visual-person-search?person=Donald Trump&min_confidence=0.80
```

### Smart visual search alias

```text
GET /visual-search?q=Donald Trump&min_confidence=0.80
```

### List reference people

```text
GET /reference-people
```

### Check uncertain detections

```text
GET /review-queue?person=Donald Trump&min_confidence=0.62
```

---

## Accuracy recommendations

For highest accuracy:

1. Use clean reference images.
2. Use 5–10 images per person.
3. Sample frames every 1 second or 0.5 seconds for critical videos.
4. Require at least 2 consecutive frame hits.
5. Use high confidence threshold >= 0.85 for final results.
6. Put uncertain detections in review queue.
7. Do not search the old transcript endpoints for visual appearance.

---

## Important difference from the old semantic API

Old semantic endpoint:

```text
/search?q=Trump
```

This searches transcript/audio meaning.

New high-accuracy visual endpoint:

```text
/visual-person-search?person=Donald Trump
```

This searches verified face-embedding visual detections.
