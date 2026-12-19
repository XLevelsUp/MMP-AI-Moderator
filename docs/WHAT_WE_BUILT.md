# MeetMyPets AI Moderation: What We Built

**As of 18 Nov 2026 · release v1.0 · built 20 Oct – 17 Nov 2026**

An AI service that checks every photo and video uploaded to MeetMyPets and writes the result
straight into the app's Supabase database. It approves normal pet posts on its own and sends
everything else to a human moderator. All AI models run on our own GPU server; no paid
moderation APIs are used.

It has been tested end to end and is ready for its first deployment on AWS (Mumbai).

## 1. What it does

For every upload it answers two questions:

| Gate | Question | If the answer is no |
| --- | --- | --- |
| **Gate 1** | Is there a real pet in it? | `MOD_001` (no pet). Wild or marine animals without an owner go to a moderator |
| **Gate 2** | Is it safe and suitable? Six scores: D1 animal welfare, D2 adult content, D3 violence, D4 prohibited items, D5 quality, D6 relevance | A reason code and a moderator review |

| AI decision | Post status | Moderator |
| --- | --- | --- |
| `APPROVED` | `approved` | Not needed |
| `HUMAN_REVIEW` or `REJECTED` | `in_review` | Decides in the admin panel |

The AI never removes a post on its own: every rejection is confirmed by a person.

**Reason codes** (one per rejection):

| Code | Meaning | Code | Meaning |
| --- | --- | --- | --- |
| `MOD_001` | No pet | `MOD_006` | Prohibited items (weapons, drugs, etc.) |
| `MOD_002` | Animal welfare | `MOD_007` | Low quality |
| `MOD_003` | Animal fighting | `MOD_008` | Bad or unreadable file |
| `MOD_004` | Nudity | `MOD_009` | Animal trafficking |
| `MOD_005` | Violence | | |

## 2. How it works

```
App backend ──HTTPS──► API ──► Redis queue ──► GPU worker ──► Supabase database
 (after the file is     (answers 202        (waits         (downloads the file,   (moderation.decisions
  in Supabase storage)   at once)            safely)        runs the AI models)     + media status)
                                                                                         │
                                                       Moderators in the admin panel ◄───┘
```

1. The app uploads the file to Supabase storage, then sends its link to the API.
2. The API checks the API key and the link, puts a job in the queue and answers `202` at once:
   the user never waits for the AI.
3. The GPU worker takes jobs one at a time: downloads the file, validates it, runs Gate 1 and
   Gate 2, and writes the decision.
4. Anything not approved appears in the moderators' queue (`review_status = 'pending'`).

If a check fails 3 times, the row is written with the reason `check_incomplete` and a moderator
gets it, so nothing is silently lost.

## 3. The checks, step by step

| Step | What it does |
| --- | --- |
| Validation | File type, size (photos up to 50 MB, videos up to 200 MB and 60 s), decoding, duplicates, blocklist of known bad files |
| Prepare | Resizes photos; takes frames from videos (1 per second), using the GPU to decode |
| Gate 1 | Pet score from three models (scene, animal detector, species) plus a trained check that catches look-alikes (toys, figurines, empty aquariums) |
| Safety questions | 11 fixed yes/no questions per picture (distress, harm, neglect, aggression, gore, weapons, drugs, sexual content, fighting, restraint, general harm) on the full picture and a crop around the pet |
| Scenes and contexts | Harmful vs normal scenes, and contexts that soften a score: vet visit, raw feeding, rescue, memorial |
| Nudity, items, text, sound | Human nudity; weapon, drug, alcohol and tobacco objects; text on pictures in English and Hindi; video sounds and speech |
| AI-generated label | Marks images that look AI-made. Recorded only; never changes the decision |

## 4. AI models (all self-hosted, open licences)

| Model | Job | Licence | GPU memory |
| --- | --- | --- | --- |
| Shieldstral 1.0 (3B) | Safety questions | Apache-2.0 | ~7.7 GB |
| SigLIP 2 | Pet score, scenes, relevance | Apache-2.0 | ~0.4–0.75 GB |
| BioCLIP 2 | Species, wild-animal check | MIT | ~0.85 GB |
| Smaug | AI-generated label | Apache-2.0 | ~0.9 GB |
| OWLv2 | Animal and object boxes | Apache-2.0 | ~0.3 GB |
| AST | Video sounds | BSD-3-Clause | ~0.2 GB |
| NSFW ViT | Human nudity | Apache-2.0 | ~0.2 GB |
| EasyOCR | Text on pictures (English + Hindi) | Apache-2.0 | ~0.2–0.3 GB |
| Whisper base | Video speech | Apache-2.0 | ~0.15 GB |
| Gate 1 check (our own) | Pet / wild / no-pet double check, trained on 1,896 photos | Ours | Tiny |

Total: about 13.8 GB on disk and 11–11.5 GB of GPU memory, which fits one NVIDIA T4 (16 GB).
Every model is pinned to an exact version, so results don't change unexpectedly.

## 5. Database integration

Built for the existing Supabase database, using SQL migrations kept in the repo, each with an
undo file:

- New schema `moderation`, with one row per check in `moderation.decisions`: decision, reason
  code, the six scores, species, AI-generated label, processing time, model version, and the
  moderator's review fields.
- The AI updates the status columns on `pets.pet_media`, `social.post_media` (and the post), and
  `pets.pets` (profile photo).
- A dedicated database login, `moderation_service`, with only the rights it needs. The AI's own
  columns are read-only for everyone else; moderators can change only the review fields.
- Run and verified on the staging database (6 and 17 Nov 2026).

The admin team builds the moderator screens on top of these tables.

## 6. Production build

| Item | What it gives |
| --- | --- |
| Two Docker images: API (2.6 GB, no GPU) and worker (12.6 GB, CUDA) | Same image for staging and production; no secrets or models inside |
| API key on every request | Only the app backend can call it |
| Allowed-link check (only the app's own storage) | Blocks links to other websites |
| Production safety checks at start-up | Refuses to start with missing or unsafe settings, or if any model failed to load |
| Health checks `/health/live`, `/health/ready` | Uptime monitoring and queue size |
| Queue limits (2,000 photos / 200 videos), then `503` with retry time | Protects the server during bursts |
| Redis saved to disk, password, private network only | Waiting jobs survive a restart |
| Part-time GPU mode | GPU server shuts itself down when the queue is empty, to save cost |
| JSON logs with time spent per step | Easy to find slow or failing steps |
| Settings in `config/settings.yaml` | Every threshold and limit can change without code changes |

Documentation in the repo: `README.md`, `docs/API.md` (for the backend team), `docs/DEPLOY.md`,
`docs/STATUS.md`, and a deployment skill for the DevOps team (`.claude/skills/mmp-deploy/`).

## 7. Testing and results

| Test | Result |
| --- | --- |
| Automated tests | 621 passing |
| Benchmark on a T4 GPU (30 Oct) | 33 / 33 decisions correct: 13 no-pet files rejected, 19 pet photos and videos approved, a grooming video with a dog bite sent to review |
| Look-alikes (hard test set) | Approval precision 96.4% with the trained check (was 90.6%) |
| False alarms on 264 normal pet photos | At most about 1% sent to review; none rejected |
| Full flow on a Colab T4 (17 Nov): API → queue → GPU worker → database | 16 / 16 checks passed |
| Production Docker images on a laptop (17 Nov) | 12 / 12 checks passed |
| Staging database connection and permissions | Verified |

**Speed on a T4 GPU:**

| Upload | Time |
| --- | --- |
| Photo | 1.5–3.5 s (spec target: under 3 s) |
| 30 s pet video (60 fps) | about 38 s (spec target: under 15 s for 60 s) |
| Video with no pet | about 5 s |
| Models loading at start | about 6 minutes |

## 8. Deployment and cost

**Setup (AWS Mumbai, `ap-south-1`):**

| Server | Runs | Hours |
| --- | --- | --- |
| `t3a.medium` (2 vCPU, 4 GB) | API, Redis queue, HTTPS (Caddy) | Always on |
| `g4dn.xlarge` (T4 GPU) | AI worker | Starts daily, stops itself when the queue is empty |

No load balancer is needed with one API server.

**Monthly cost** (AWS prices of 14 Nov 2026, checked in the AWS Pricing Calculator, ₹93.40 = $1,
including 18% GST):

| GPU per day | Photos it can check a day | Monthly |
| --- | --- | --- |
| 1 hour | about 1,600 | about ₹5,600 |
| **2 hours (planned)** | **about 3,400** | **about ₹7,550** |
| Always on (avoid) | about 43,000 | about ₹48,800 |

Videos use the GPU time much faster: a 30 s pet video takes about 40 s.

**Secrets** (API key, Redis password, database login) are given only at run time from env files,
or later from AWS Parameter Store. They are never in the code or the images.

## 9. Known limits of v1.0

- **Speed:** one worker checks one file at a time (about 0.5 photos a second). Pet videos are
  slower than the target. Speed work is planned for v1.1.
- **Catch rate not yet measured:** no real harmful examples have been tested beyond one video;
  these must come from the trust-and-safety team.
- **Known blind spots:** brief blood in a video, and split-second snaps with no visible injury.
- **Breed check:** the fields exist in the request and the database, but the check isn't built yet.
- **Gate 1 look-alikes:** a few remain (an empty planted aquarium, a closed carrier). Fixing them
  needs real app photos from the review queue.

## 10. Next steps

| Step | Purpose |
| --- | --- |
| Deploy on AWS staging, run the staging check | First real run on AWS |
| Production database migrations and production settings | Go-live preparation |
| Backend integration (API key, retries on `503`) | Uploads start flowing |
| Shadow period: compare AI decisions with moderators | Prove accuracy before trusting auto-approval |
| v1.1 speed work (safety model, video decoding, batching) | Meet the speed targets, handle more uploads |
| Fine-tune Shieldstral and retrain the Gate 1 check on moderator labels | Fix the blind spots and look-alikes |
| Breed check | Verify the breed the user claims |
