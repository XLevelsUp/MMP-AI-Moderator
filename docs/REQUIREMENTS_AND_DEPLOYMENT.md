# MeetMyPets AI Moderation: Requirements, Deployment and Strategy

**As of 20 Nov 2026 · release v1.0**

This document has three parts:

1. **Project requirements**: what the service must do.
2. **Deployment requirements**: what it needs to run.
3. **Deployment strategy**: how we chose to run it, and why.

---

## Part 1. Project requirements

### 1.1 Purpose

MeetMyPets users upload photos and videos of their pets. Every upload must be checked before it
goes live. The AI moderation service:

- approves normal pet posts automatically;
- sends everything else to a human moderator with a reason;
- never removes a post on its own.

All AI runs on our own servers, with open-source models. No paid moderation APIs are used, so
there is no fee per image.

### 1.2 Functional requirements

| ID | Requirement | v1.0 status |
| --- | --- | --- |
| FR-1 | Accept a moderation request from the app backend for every uploaded photo or video | Done: `POST /api/v1/moderate` |
| FR-2 | Answer the backend at once; the user never waits for the AI | Done: `202` at once, the check runs in the background |
| FR-3 | Check that a real pet is in the upload (Gate 1) | Done |
| FR-4 | Check that the upload is safe and suitable (Gate 2, six scores) | Done |
| FR-5 | Give one decision per upload: `APPROVED`, `HUMAN_REVIEW` or `REJECTED`, with a reason code | Done |
| FR-6 | Write the result straight into the app's database | Done: `moderation.decisions` + status columns |
| FR-7 | Put every non-approved upload in the moderators' queue | Done: `review_status = 'pending'` |
| FR-8 | Let moderators record their final decision | Done: review columns; the admin team builds the screens |
| FR-9 | Handle videos (frames, sound, speech) | Done |
| FR-10 | Read text on pictures in English and Hindi | Done |
| FR-11 | Label AI-generated images (recorded only, never changes the decision) | Done |
| FR-12 | Never lose a check: failures go to a moderator | Done: after 3 failures the row gets `check_incomplete` |
| FR-13 | Same file sent twice is checked once | Done |
| FR-14 | Verify the breed the user claims | Request and database fields ready; check planned |

### 1.3 Content policy

**Gate 1: is there a real pet?**
No pet → `MOD_001`. Wild or marine animals with no owner → moderator review. Toys, figurines,
drawings and empty tanks are not pets.

**Gate 2: is it safe and suitable?** Six scores:

| Score | Covers |
| --- | --- |
| D1 Animal welfare | Distress, harm, neglect, restraint |
| D2 Adult content | Human nudity, sexual content |
| D3 Violence | Gore, fighting, aggression |
| D4 Prohibited items | Weapons, drugs, alcohol, tobacco |
| D5 Quality | Blurry, dark, unreadable |
| D6 Relevance | Not about pets |

Context can lower a score: vet visits, raw feeding, rescue, memorial posts. D5 and D6 alone never
hold a post.

**Decisions:**

| AI decision | Post status | Moderator |
| --- | --- | --- |
| `APPROVED` | `approved` (goes live) | Not needed |
| `HUMAN_REVIEW` | `in_review` | Decides |
| `REJECTED` | `in_review` | Confirms or overturns |

**Reason codes:**

| Code | Meaning | Code | Meaning |
| --- | --- | --- | --- |
| `MOD_001` | No pet | `MOD_006` | Prohibited items |
| `MOD_002` | Animal welfare | `MOD_007` | Low quality |
| `MOD_003` | Animal fighting | `MOD_008` | Bad or unreadable file |
| `MOD_004` | Nudity | `MOD_009` | Animal trafficking |
| `MOD_005` | Violence | | |

### 1.4 Inputs and outputs

**Input** (from the app backend, after the file is in Supabase storage): the file link, `image`
or `video`, the uploader's account id, which table holds the file (`pet_media`, `post_media`,
`pet_profile_photo`) and that row's id. Optional: pet id, context, claimed breed. Full contract:
`docs/API.md`.

**File limits:** photos up to 50 MB; videos up to 200 MB and 60 seconds.

**Output** (written to the database by the worker):

- one row in `moderation.decisions`: decision, reason codes, the six scores, species, pet score,
  AI-generated label, processing time, model version, moderator review fields;
- the status columns of the media row (and the post, for post media).

**API answers:** `202` queued · `401` wrong key · `422` bad request or link not on the app's
storage · `503` queue full, retry later.

### 1.5 Non-functional requirements

| Area | Requirement | v1.0 status |
| --- | --- | --- |
| Speed: photo | Under 3 s (p95) | 1.5–3.5 s on a T4: borderline |
| Speed: video | 60 s video under 15 s (p95) | About 40 s for a 30 s pet video: not met; v1.1 work |
| Throughput | 50 photos a second at peak | About 0.5 a second per worker: not met; v1.1 work |
| Availability | 99.9% for accepting requests | API always on; jobs wait safely in the queue when the GPU is off |
| Accuracy | Few wrong approvals | Approval precision 96.4% on the hard look-alike set; at most ~1% of normal photos sent to review |
| Traceability | Every decision records the model version | Done: `model_version` on each row |
| Audit | Keep decisions for 90 days | Rows are kept; automatic deletion after 90 days is not built |
| Security | Only the backend can call the API; only the app's own storage links accepted | Done: API key + allowed-host check |
| Database access | Least privilege | Done: `moderation_service` login; AI columns read-only for others |
| Secrets | Never in code or images | Done: given at run time only |
| Self-hosted | No commercial moderation APIs | Done: all models open source, on our GPU |
| Configurable | Thresholds and limits change without code changes | Done: `config/settings.yaml` |
| Observability | Logs show time spent per step | Done: JSON logs with per-step timings |

---

## Part 2. Deployment requirements

### 2.1 What runs

| Component | What it does | Needs a GPU |
| --- | --- | --- |
| API (FastAPI) | Checks requests, queues jobs, answers `202` | No |
| Redis | Job queue, saved to disk | No |
| HTTPS proxy (Caddy) | Public HTTPS, free certificate | No |
| AI worker | Downloads files, runs all models, writes results | **Yes** |

Two Docker images, the same for staging and production:

| Image | Size |
| --- | --- |
| `mmp-moderation-api` | 2.65 GB |
| `mmp-moderation-worker` (CUDA 12.6) | 12.6 GB |

### 2.2 Hardware

The models need **11–11.5 GB of GPU memory** (the safety model Shieldstral alone 7.7 GB), so the
worker needs an NVIDIA GPU with at least 16 GB.

**API server**

| Part | Requirement |
| --- | --- |
| CPU | 2 cores |
| RAM | 4 GB |
| GPU | None |
| Disk | 30 GB SSD |
| OS | Ubuntu 24.04 + Docker |
| Uptime | Always on |

**GPU server (AI worker)**

| Part | Requirement |
| --- | --- |
| GPU | NVIDIA, 16 GB or more, CUDA 12.6 (tested: Tesla T4 16 GB) |
| CPU | 4 cores |
| RAM | 16 GB |
| Disk | 100 GB SSD: models 13.8 GB, worker image 12.6 GB, room for an update |
| OS | Ubuntu 22.04 + NVIDIA driver + NVIDIA Container Toolkit + Docker |
| Uptime | Only while uploads are waiting |

### 2.3 Network

| Item | Requirement |
| --- | --- |
| Private network | Both servers in one network; the worker reaches Redis on the API server's private IP, port 6379 |
| Public access | Only HTTPS (443, and 80 for the certificate) on the API server |
| Never public | 6379 (Redis), 8000 (API) |
| SSH | Port 22 from the office IP only |
| Domain | One DNS name for the API, e.g. `moderation.<domain>` |
| Outbound | Supabase database (port 5432) and storage (HTTPS); Hugging Face once for the model download |
| Load balancer | Not needed with one API server |

### 2.4 Database and other services

| Item | Requirement | Owner |
| --- | --- | --- |
| Supabase database | Migrations `20261104100000` and `20261112100000` run; `moderation_service` login with its own password; connect through the session pooler, port 5432 | Senior developer |
| Go-live migration | `20261104100100` makes new uploads start as `pending`; run only on go-live day | Senior developer, with owner's go |
| Supabase storage | Files uploaded there before the API call; signed links valid at least a day | Already in place |
| App backend | Calls the API after each upload with the API key; retries on `503` | Backend team |
| Admin panel | Moderator screens on top of `moderation.decisions` | Admin team |

### 2.5 Settings and secrets

| Setting | Server |
| --- | --- |
| `API_KEYS` | API |
| `REDIS_PASSWORD`, `REDIS_BIND_IP` | API |
| `REDIS_URL` | Worker |
| `DATABASE_URL` | Worker |
| `MEDIA_ALLOWED_HOSTS` | Both |
| `WORKER_EXIT_WHEN_EMPTY` | Worker |

Given at run time only: env files (`api.env`, `worker.env`, `chmod 600`) at first, AWS SSM
Parameter Store later. Staging and production use different keys and passwords. Never in the
code, the images, GitHub or chat.

### 2.6 Monitoring

| Check | How |
| --- | --- |
| API up | Uptime check on `/health/live` |
| Queue size | `/health/ready` shows waiting photos and videos |
| GPU server left on | Alarm if on more than 3 hours |
| Failed checks | Rows flagged `check_incomplete`; worker logs say why |

---

## Part 3. Deployment strategy we chose

### 3.1 The choice

**AWS Mumbai (`ap-south-1`), two servers, no load balancer:**

- a small **`t3a.medium`** always on for the API, queue and HTTPS;
- a **`g4dn.xlarge`** GPU server (Tesla T4 16 GB) that starts once a day, checks everything
  waiting, and **shuts itself down** when the queue is empty.

Mumbai is where the production database is, so data stays close and in India.

### 3.2 Options we compared

Monthly cost with 18% GST, AWS prices of 14 Nov 2026, ₹93.40 = $1.

| Option | Monthly | Result time | Verdict |
| --- | --- | --- | --- |
| **Part-time GPU, 2 h a day + small API server** | **≈ ₹7,550** | Up to a day | **Chosen**: lowest cost that runs the full model set |
| Part-time GPU, 1 h a day | ≈ ₹5,600 | Up to a day | Fallback if uploads stay under ~1,600 a day |
| GPU always on + API server | ≈ ₹50,700 | Seconds | Too expensive for today's volume; the step up when results must be instant |
| CPU-only server | ≈ ₹9,800–12,500 | Up to a day | Rejected: costs more, 14–28 s a photo, cannot run the safety model |
| Part-time GPU without the safety model | ≈ ₹7,050 | Up to a day | Rejected: saves ~₹500 but loses most safety checks |
| One server for everything (GPU always on) | ≈ ₹48,000 | Seconds | Same cost problem as always on |
| Spot GPU ($0.19/h instead of $0.58/h) | Lower | Up to a day | Not now: can be stopped by AWS mid-run; option for later |

Why the chosen option works: the API never needs a GPU, so it can be small and always on. Users
see `202` at once, and jobs wait safely in Redis until the GPU runs. The GPU is the expensive
part, so it runs only as long as there is work.

### 3.3 Architecture

```
App backend ──HTTPS──► Caddy :443 ──► API :8000 ──► Redis queue (saved to disk)
                     [API server: t3a.medium, always on]       ▲ private IP :6379
                                                                │
                     [GPU server: g4dn.xlarge, part-time]  AI worker
                       downloads file from Supabase storage → runs the models →
                       writes moderation.decisions + media status in Supabase →
                       queue empty for 60 s → server shuts itself down
                                                                │
                                  Moderators in the admin panel ◄┘
```

### 3.4 How a day runs

1. All day: the backend sends each upload to the API; the API queues it and answers `202`.
   After go-live, new uploads wait as `pending` until checked.
2. Once a day at a quiet hour (e.g. 02:00 IST), an AWS schedule starts the GPU server.
3. The worker loads the models (~6 min), then checks every waiting upload.
4. When the queue has been empty for 60 s, the worker stops and the server shuts down. Billing
   stops; only the disk is charged.
5. Moderators work through the `pending` rows in the admin panel.

Safety nets: up to 2,000 photos / 200 videos can wait; beyond that the API answers `503` and the
backend retries. An alarm fires if the GPU server stays on more than 3 hours.

### 3.5 Rollout plan

| Phase | What happens | Done when |
| --- | --- | --- |
| 1. Staging | Both servers on AWS against the staging database | Staging check passes: health, `401`/`422`, real file → decision row, reboot keeps the queue |
| 2. Production setup | Production migrations, production settings, same images | Health check green on the production address |
| 3. Backend integration | Backend calls the API after each upload, retries on `503` | Real uploads reach `moderation.decisions` |
| 4. Shadow period | AI decides, moderators still check everything; compare | AI accuracy confirmed on real uploads |
| 5. Go-live | Go-live migration; approved posts go live without a moderator | Owner's go |

### 3.6 Cost of the chosen strategy

| Item | Rate | Monthly (USD) |
| --- | --- | --- |
| `t3a.medium`, always on, with 30 GB disk | $0.0246 / h | $20.70 |
| `g4dn.xlarge`, 2 h × 30 days | $0.579 / h | $34.74 |
| 100 GB gp3 disk for the GPU server | $0.0912 / GB-month | $9.12 |
| Public IPv4 addresses | $0.005 / h | $3.95 |
| **Total before GST** | | **$68.51** |
| **Total with 18% GST** | | **≈ ₹7,550** |

Container registry, CloudWatch and data transfer add about $2–3 a month. Each extra GPU hour a day
adds about ₹1,930 a month.

### 3.7 Capacity and when to change

| GPU hours a day | Photos a day (about) |
| --- | --- |
| 1 h | 1,600 |
| 2 h (planned) | 3,400 |
| 24 h | 43,000 |

| Signal | Change |
| --- | --- |
| Queue often near 2,000, or the 3-hour alarm fires | More GPU hours, or a second daily start |
| Results needed within minutes | GPU always on (≈ ₹50,700 a month) |
| More than ~40,000 photos a day | v1.1 speed work, then a second GPU server |
| Two or more API servers needed | Add a load balancer |
