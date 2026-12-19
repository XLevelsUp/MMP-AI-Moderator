# MeetMyPets AI Moderation: Hardware Requirements

**As of 19 Nov 2026 · release v1.0**

## The project

MeetMyPets AI Moderation is an AI service that checks every photo and video uploaded to the
MeetMyPets app. It approves normal pet posts on its own and sends everything else to a human
moderator. All AI models run on our own hardware; no paid moderation APIs are used.

For every upload it answers two questions:

| Check | Question |
| --- | --- |
| Gate 1 | Is there a real pet in it? (catches no-pet uploads and look-alikes such as toys and figurines) |
| Gate 2 | Is it safe and suitable? Six scores: animal welfare, adult content, violence, prohibited items, quality, relevance |

The result is `APPROVED` (post goes live) or a moderator review with a reason code. The AI never
removes a post by itself.

**How it works:**

1. The app uploads the file to its storage, then sends the file link to our **API**.
2. The API checks the request, puts a job in a **queue** (Redis) and answers at once, so the user
   never waits.
3. The **AI worker** takes jobs one at a time: downloads the file, runs the AI models and writes
   the decision into the app's database.
4. Anything not approved appears in the moderators' admin panel.

**AI models used** (all open source, run locally):

| Model | Job | GPU memory |
| --- | --- | --- |
| Shieldstral 1.0 (3B) | Safety questions (harm, weapons, drugs, nudity, fighting…) | ~7.7 GB |
| SigLIP 2 | Pet score, scenes, relevance | ~0.4–0.75 GB |
| BioCLIP 2 | Species, wild-animal check | ~0.85 GB |
| Smaug | AI-generated image label | ~0.9 GB |
| OWLv2 | Finds animals and objects | ~0.3 GB |
| AST | Video sounds | ~0.2 GB |
| NSFW ViT | Human nudity | ~0.2 GB |
| EasyOCR | Text on pictures (English, Hindi) | ~0.2–0.3 GB |
| Whisper base | Video speech | ~0.15 GB |

Together: about 13.8 GB on disk and 11–11.5 GB of GPU memory.

## Hardware requirements

The AI worker needs an NVIDIA GPU with at least **16 GB of GPU memory**, because the models need
11–11.5 GB. The API and queue need no GPU.

### Option A: two machines (worker runs part-time)

**Machine 1: API and queue**

| Part | Requirement |
| --- | --- |
| CPU | 2 cores (x86-64) |
| RAM | 4 GB |
| GPU | Not needed (the API loads no AI models) |
| Disk | 30 GB SSD |
| OS | Linux (Ubuntu 24.04) with Docker |
| Runs | API, Redis queue, HTTPS proxy |
| Uptime | Always on |

**Machine 2: AI worker**

| Part | Requirement |
| --- | --- |
| GPU | NVIDIA, 16 GB GPU memory or more, CUDA 12.6 support (tested on a Tesla T4 16 GB) |
| GPU driver | NVIDIA driver supporting CUDA 12.6, plus NVIDIA Container Toolkit for Docker |
| CPU | 4 cores (x86-64) |
| RAM | 16 GB |
| Disk | 100 GB SSD: AI models 13.8 GB, worker image 12.6 GB, room for one update |
| OS | Linux (Ubuntu 22.04) with Docker |
| Runs | AI worker with all models |
| Uptime | Only while uploads are waiting (`WORKER_EXIT_WHEN_EMPTY=true`: it stops itself when the queue is empty) |

The two machines must reach each other on a private network (the worker reads the queue on port
6379). Only HTTPS (port 443) is open to the public.

### Option B: one server running 24 hours

API, queue and AI worker on the same machine, always on.

| Part | Requirement |
| --- | --- |
| GPU | NVIDIA, **16 GB GPU memory or more**, CUDA 12.6 support. Tested: Tesla T4 16 GB. Should also work (not tested): RTX 4060 Ti 16 GB, RTX 4080 / 4090, RTX A4000, L4 |
| CPU | 6–8 cores (x86-64) |
| RAM | 32 GB (24 GB minimum): worker ~16 GB, API + Redis ~4 GB, rest headroom |
| Disk | 150 GB SSD: models 13.8 GB, images ~15 GB, logs, Redis data, room for updates |
| OS | Ubuntu 22.04 or 24.04, Docker, NVIDIA driver + NVIDIA Container Toolkit |
| Network | Static public IP or domain; only port 443 open |
| Power | About 200–300 W under load (a T4 alone is 70 W), about 5–7 kWh a day; use a UPS |
| Cooling | A T4 has no fan of its own and needs server airflow; desktop RTX cards cool themselves |

Settings for 24-hour running:

- `WORKER_EXIT_WHEN_EMPTY=false`: the worker keeps running.
- Models load once (about 6 min); after that every upload gets its result in seconds.
- Auto-restart after a power cut: Docker `restart: unless-stopped` and `deploy/mmp-worker.service`.

## Speed and capacity (Tesla T4)

| Upload | Time |
| --- | --- |
| Photo | 1.5–3.5 s |
| 30 s pet video | About 40 s |
| Video with no pet | About 5 s |
| Model loading at start | About 6 min |

One worker checks about 0.5 photos a second: about 1,800 photos per GPU hour, or about 43,000
photos a day when running 24 hours. A faster GPU (RTX 4090, L4) should do more, but this is not
measured yet.

**Why a GPU is required:** the safety model (Shieldstral) needs a GPU to run at a usable speed.
Without a GPU, even with the safety model switched off, a photo took 14–28 s in our test. A GPU
with less than 16 GB of memory cannot hold all the models at once.
