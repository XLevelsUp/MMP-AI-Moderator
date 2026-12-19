# Moderation API: what the app backend sends

The backend calls the API **once per uploaded file, after the file is in Supabase storage**. The
API answers at once with `202` and no body. A GPU worker checks the file later and writes the
result **directly into the database**, so the backend never waits for or reads an API answer.

## Request

`POST /api/v1/moderate` · `Content-Type: application/json` · header `X-API-Key: <key>`

```json
{
  "media_url": "https://<project-ref>.supabase.co/storage/v1/object/public/pet-images/abc/dog.jpg",
  "content_type": "image",
  "account_id": "8d1c...-uuid",
  "media_type": "pet_media",
  "media_id": "4f2a...-uuid",
  "pet_id": "b71e...-uuid",
  "context": "post",
  "declared_breed_id": null,
  "declared_is_cross_breed": null
}
```

| Field | Required | Values |
| --- | --- | --- |
| `media_url` | yes | HTTPS link to the file in the app's Supabase storage (`/storage/v1/object/...`). The worker downloads it later, so a signed link must stay valid for **at least a day** |
| `content_type` | yes | `image` or `video` |
| `account_id` | yes | `identity.accounts.id` of the uploader |
| `media_type` | yes | Which table holds the file: `pet_media`, `post_media` or `pet_profile_photo` |
| `media_id` | yes | The row whose status gets updated: `pets.pet_media.id`, `social.post_media.id`, or `pets.pets.id` for a profile photo |
| `pet_id` | no | `pets.pets.id`, when known |
| `context` | no | `post` (default) or `profile` |
| `declared_breed_id` | no | `pets.breeds.id` the user claimed; the AI checks the photo against it |
| `declared_is_cross_breed` | no | `true` for a cross breed (no single breed to match) |

Files: images up to 50 MB, videos up to 200 MB and 60 seconds (limits in `config/settings.yaml`).

## Answers

| Status | Meaning | What the backend does |
| --- | --- | --- |
| `202` | Queued. No body | Nothing more. The result appears in the database |
| `401` | Missing or wrong `X-API-Key` | Fix the key |
| `422` | Bad request body, or `media_url` is not an HTTPS link to the app's storage | Fix the request; don't retry as is |
| `503` | Queue full or unavailable | **Retry later**, after the `Retry-After` seconds when given |

Sending the same file for the same row again is safe: it is not checked twice.

## Where the result appears

The worker updates the media row and adds one row to `moderation.decisions`.

| `media_type` | Status columns updated |
| --- | --- |
| `pet_media` | `pets.pet_media.moderation_status`, `moderation_rejection_code` |
| `post_media` | `social.post_media.moderation_status`, `moderation_rejection_code`, and the post's `social.posts.moderation_status` |
| `pet_profile_photo` | `pets.pets.profile_photo_moderation_status`, `profile_photo_moderation_rejection_code` |

| AI decision | `moderation_status` | `moderation.decisions.review_status` |
| --- | --- | --- |
| `APPROVED` | `approved` | `done` |
| `REJECTED` or `HUMAN_REVIEW` | `in_review` | `pending`: a moderator decides in the admin panel |

Rejection codes: `MOD_001` no pet · `MOD_002` animal welfare · `MOD_003` animal fighting ·
`MOD_004` nudity · `MOD_005` violence · `MOD_006` prohibited items · `MOD_007` low quality ·
`MOD_008` bad or unreadable file · `MOD_009` animal trafficking.

Main columns of `moderation.decisions`: `decision`, `rejection_code`, `reason_codes`, `flags`,
`pet_score`, `composite_score`, `dimension_scores` (D1-D6), `ai_generated`, `ai_score`,
`species_detected`, the breed check (`breed_match_score`, `detected_breed_id`, ...),
`processing_ms`, `model_version`, and the moderator's review fields (`review_status`,
`final_decision`, `missing_reason_codes`, `reviewed_by`, `reviewed_at`). The AI's own columns are
read-only; only the review columns can be changed. Schema: `db/migrations/`.

## Pet certificates: AI check

The app calls this once per certificate, after a successful submit, **only when its own metadata
check found no AI tag** (spec "Pet certificate check", section 6). It answers `202` at once with no
body. The worker writes the answer into the certificate row later; the app never waits for it.

`POST /api/v1/ai-check` · `Content-Type: application/json` · header `X-API-Key: <key>`

```json
{"media_id": "<pets.pet_certificates.id>", "media_url": "https://<project-ref>.supabase.co/storage/v1/object/public/<bucket>/..."}
```

| Field | Values |
| --- | --- |
| `media_id` | The certificate row the answer is written to |
| `media_url` | The **original** uploaded file: an image (JPEG, PNG, WebP, HEIC, GIF) or a PDF (page 1 is checked). Up to 20 MB |

Answers: `202` queued · `401` wrong key · `422` bad body, or the link is not in the app's
certificate storage · `503` too many waiting, retry after `Retry-After` seconds. Sending the same
request again (the app's retries) queues it only once; a new file on the same row is checked again.

What the worker writes to `pets.pet_certificates`:

| Column | Value |
| --- | --- |
| `ai_generated` | `'true'` (an AI tag in the file's metadata, or Smaug's score at or above `certificate_ai.threshold`, 0.30) · `'false'` · `'failed'` (the file can't be read, or every attempt failed: a moderator looks at it) |
| `ai_score` | Smaug's probability, 0–1; `1` for a metadata tag; null when the file can't be read |

The worker runs part-time, so the answer can take up to a day; until then the row stays
`'pending'`. Needs migration `20261126100000_certificate_ai_check` (after the backend's
`pet_certificate_checks.sql`). Settings: `certificate_ai` in `config/settings.yaml`.

## Health

| | |
| --- | --- |
| `GET /health/live` | The API process is up |
| `GET /health/ready` | Redis reachable; shows `waiting` (photos, videos and certificates in the queue) and `workers_running` |
