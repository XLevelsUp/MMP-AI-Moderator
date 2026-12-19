# Edge Functions for the DGX test (staging only)

| Function | Started by | Sends | To |
|---|---|---|---|
| `media-batch` | you, by hand | `pets.pet_media` rows at `pending`, 5 at a time | `POST /api/v1/moderate` |
| `media-webhook` | Database Webhook on `pets.pet_media` INSERT + UPDATE | the new or replaced file | `POST /api/v1/moderate` |
| `certificates-batch` | you, by hand | `pets.pet_certificates` ids at `pending`, 5 at a time | `POST /api/v1/ai-check` |
| `certificates-webhook` | Database Webhook on `pets.pet_certificates` INSERT | the new certificate, if still `pending` | `POST /api/v1/ai-check` |

Shared code: `_shared/engine.ts` (settings, secret check, send with retry, 5 at a time, report)
and `_shared/media.ts` (read pet_media rows, build the media request).

The functions only send. The engine answers `202`, and its GPU worker writes the results later.
The two certificate functions need the engine version that fetches encrypted certificate files
itself. Until then every request gets `422` (reported as skipped).

## Secrets (Dashboard → Edge Functions → Secrets, shared by all four)

| Secret | Value |
|---|---|
| `ENGINE_URL` | The engine's HTTPS address (the tunnel), without a trailing `/` |
| `ENGINE_API_KEY` | One of the keys in the engine's `API_KEYS` |
| `FUNCTION_SECRET` | `openssl rand -hex 32`; callers send it in the `x-function-secret` header |
| optional | `ENGINE_CONCURRENCY` (5), `ENGINE_MAX_ATTEMPTS` (3), `ENGINE_RETRY_AFTER_SECONDS` (30), `ENGINE_TIMEOUT_MS` (15000), `MEDIA_IMAGE_BUCKET` (pet-images), `MEDIA_VIDEO_BUCKET` (pet-videos) |

`SUPABASE_URL` and `SUPABASE_DB_URL` are built in.

## Deploy

```
supabase functions deploy media-batch          --project-ref lavupsdacofpawqfwbfo --no-verify-jwt
supabase functions deploy media-webhook        --project-ref lavupsdacofpawqfwbfo --no-verify-jwt
supabase functions deploy certificates-batch   --project-ref lavupsdacofpawqfwbfo --no-verify-jwt
supabase functions deploy certificates-webhook --project-ref lavupsdacofpawqfwbfo --no-verify-jwt
```

`--no-verify-jwt` is used because the anon key is public: the functions check `FUNCTION_SECRET` instead.

## Call a batch function

```
curl -X POST https://lavupsdacofpawqfwbfo.supabase.co/functions/v1/media-batch \
  -H "Content-Type: application/json" -H "x-function-secret: $FUNCTION_SECRET" \
  -d '{"ids": ["<one pet_media id>"]}'     # smoke test: one row
  -d '{}'                                  # every row at 'pending'
```

The answer is a report: `started_at` (the send time for timings), `sent`, `skipped` (400/422,
with the engine's reason in `problems`), `failed` (still failing after retries), `not_tried`,
`stopped` (the engine rejected the key).

## Webhooks (trigger test)

Dashboard → Database → Webhooks → create, type "Supabase Edge Functions", HTTP header
`x-function-secret: <FUNCTION_SECRET>`:

| Webhook | Table | Events | Function |
|---|---|---|---|
| media | `pets.pet_media` | INSERT, UPDATE | `media-webhook` |
| certificates | `pets.pet_certificates` | INSERT | `certificates-webhook` |

Updates that don't replace the file are ignored, so the worker's own status update does not loop.

**Delete the webhooks after the test**, or every staging upload keeps calling an engine that is gone.
