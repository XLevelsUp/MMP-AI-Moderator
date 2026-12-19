---
name: mmp-deploy
description: Deploy, check or fix the MeetMyPets AI moderation service on AWS EC2 (API + Redis on a t3a.medium, GPU worker on a part-time g4dn.xlarge, Mumbai ap-south-1). Use when
 setting up the servers, building or updating the Docker images, filling the env files, wiring HTTPS, running the staging check, or troubleshooting the API, queue or worker.
---

# Deploy the MeetMyPets AI moderation service

You are helping the DevOps team run this repo on AWS. The full reference is `docs/DEPLOY.md`;
the backend contract is `docs/API.md`. This skill is the order of work and the rules. When this
file and `docs/DEPLOY.md` disagree on server sizes, this file wins (it is newer: the API runs on a
`t3a.medium`).

## Rules (never break these)

- **Never print, echo, log, commit or paste secrets**: `API_KEYS`, `REDIS_PASSWORD`, `DATABASE_URL`,
  database passwords, Hugging Face tokens. To check a value is set, test it without showing it
  (`grep -c '^API_KEYS=.\{32,\}' /opt/mmp/api.env`). Env files are `chmod 600`.
- **Never bake secrets into images**: no `ARG`/`ENV` for them, no `COPY` of env files. Settings are
  given only at run time (`--env-file` / `env_file`).
- **Never open ports 6379 (Redis) or 8000 (API) to the internet.** Public: 443 and 80 (Caddy) only.
  SSH (22) from the office IP only.
- **Staging first.** Production only after the staging check below passes and the owner says go.
- **Never run `db/migrations/20261104100100_moderation_go_live.sql`** unless the owner says it is
  go-live day. It makes every new upload start as `pending`.
- Database changes are made by the senior developer in the Supabase SQL Editor, not by you.
- Ask before anything that costs money or can't be undone: launching instances, deleting volumes,
  removing images in ECR, changing security groups, running migrations.

## How it works

```
App backend ──HTTPS──► Caddy :443 ──► API container :8000 ──► Redis container (queue)
                      [API server: t3a.medium, always on]           ▲ private IP :6379
                                                                    │
                      [GPU server: g4dn.xlarge, starts daily] Worker container
                        downloads file from Supabase storage → AI checks →
                        writes moderation.decisions + media status in Supabase →
                        queue empty for 60 s → server shuts itself down
```

- The API answers `202` at once and only queues. It loads no AI models, so it needs no GPU.
- The worker needs a GPU with 16 GB (models use 11–11.5 GB). It **cannot** run on the `t3a.medium`
  (4 GB RAM, no GPU): it would run out of memory while loading.
- If the GPU server is off, jobs wait in Redis (saved to disk). Up to 2,000 photos / 200 videos;
  beyond that the API answers `503` and the backend retries.

| | API server | GPU server |
| --- | --- | --- |
| Instance | `t3a.medium` (2 vCPU, 4 GB) | `g4dn.xlarge` (T4 16 GB, 4 vCPU, 16 GB) |
| AMI | Ubuntu 24.04 LTS | "Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 22.04)" |
| Disk | 30 GB gp3 | 100 GB gp3 (models 13.8 GB + image 12.6 GB) |
| Runs | `deploy/docker-compose.api.yml` (Redis + API) | `deploy/run-worker.sh` via `deploy/mmp-worker.service` |
| Settings | `/opt/mmp/api.env` | `/opt/mmp/worker.env` |
| Hours | Always on | About 2 h a day (AWS schedule starts it; it stops itself) |

Region: `ap-south-1` (Mumbai), same as the production database. Staging database is in Seoul; that
works from Mumbai.

## Order of work

### 0. Before anything

1. GPU quota: Service Quotas → EC2 → "Running On-Demand G and VT instances" ≥ 4 in `ap-south-1`.
   Request it first; approval can take days.
2. From the owner, privately: `api.env` and `worker.env` (staging first). You fill in only the
   private IPs.
3. A DNS name for the API (for example `moderation.<domain>`), or confirm the backend is in the same
   VPC (then the API stays private: no Caddy, no public ports, backend calls the private IP:8000).

### 1. Images

Build from the latest release tag (`git tag --sort=-creatordate | head -1`):

```bash
docker build -f deploy/Dockerfile --target api    -t mmp-moderation-api:<version> .
docker build -f deploy/Dockerfile --target worker -t mmp-moderation-worker:<version> .
```

Push to ECR repos `mmp-moderation-api` and `mmp-moderation-worker` (commands in `docs/DEPLOY.md`
section 3). Images hold no secrets and no models; the same image serves staging and production.

**GitHub Actions note:** the worker image is 12.6 GB and a standard runner has about 14 GB free.
Free disk space first (remove preinstalled toolchains), or use a larger runner, or build the worker
on the GPU server / CodeBuild. The API image (2.65 GB) builds on a standard runner. Use an OIDC role
for AWS, not stored access keys.

### 2. API server (`t3a.medium`)

1. Launch with an **Elastic IP**; security group: 443 + 80 from anywhere (or the backend's IPs),
   22 from the office IP. Nothing else.
2. Install Docker: `curl -fsSL https://get.docker.com | sh && sudo usermod -aG docker ubuntu`, log in again.
3. Copy the repo's `deploy/` folder to `/opt/mmp/deploy/`.
4. Put `api.env` at `/opt/mmp/api.env`, `chmod 600`. Set `REDIS_BIND_IP` to the private IP
   (`hostname -I | awk '{print $1}'`).
5. Start (the compose default tag is `latest`, so always pass the image):
   ```bash
   cd /opt/mmp/deploy
   API_IMAGE=<ecr>/mmp-moderation-api:<version> docker compose -f docker-compose.api.yml --env-file /opt/mmp/api.env up -d
   curl -s localhost:8000/health/ready     # "status":"ok"
   ```
   In production mode the API refuses to start if a required setting is missing; the first log line
   (`docker compose logs api`) names it.
6. HTTPS with Caddy (gets and renews the certificate by itself):
   ```bash
   sudo apt install -y caddy
   echo 'moderation.<domain> { reverse_proxy 127.0.0.1:8000 }' | sudo tee /etc/caddy/Caddyfile
   sudo systemctl reload caddy
   ```
   No load balancer is needed with one API server.

### 3. GPU server (`g4dn.xlarge`)

1. Launch in the same VPC, security group with 22 from the office IP only. Allow it to reach the API
   server's private IP on 6379 (add an inbound rule on the API server's group **from this group only**).
2. `nvidia-smi` shows a Tesla T4.
3. Copy `deploy/` to `/opt/mmp/deploy/`, `chmod +x /opt/mmp/deploy/run-worker.sh`.
4. Put `worker.env` at `/opt/mmp/worker.env`, `chmod 600`. In `REDIS_URL`, the host is the **API
   server's private IP**. `WORKER_EXIT_WHEN_EMPTY=true` (part-time).
5. Download the models once (about 13.8 GB, 10–20 min):
   ```bash
   sudo mkdir -p /models && sudo chown 10001:10001 /models
   docker run --rm -v /models:/models <worker image> python -m scripts.download_models --models siglip2_base owlv2 bioclip2 nsfw_vit ai_smaug ast_audioset whisper_base shieldstral
   docker run --rm -v /models:/models <worker image> python -m scripts.download_models --ocr
   ```
6. Test by hand, keeping the server on:
   ```bash
   touch /opt/mmp/STAY_ON
   WORKER_IMAGE=<worker image> /opt/mmp/deploy/run-worker.sh
   ```
   Expect models loading (about 6 min on a T4), "worker ... ready", jobs, then "queue empty, stopping".
   The worker refuses to start if any model fails to load; the log says which.
7. Start at boot and allow it to shut the server down:
   ```bash
   sudo cp /opt/mmp/deploy/mmp-worker.service /etc/systemd/system/
   echo 'WORKER_IMAGE=<worker image>' | sudo tee /etc/default/mmp-worker
   echo 'ubuntu ALL=(root) NOPASSWD: /sbin/shutdown' | sudo tee /etc/sudoers.d/mmp-shutdown
   sudo systemctl daemon-reload && sudo systemctl enable mmp-worker
   rm /opt/mmp/STAY_ON
   ```
8. Schedule: EventBridge Scheduler → daily "EC2 StartInstances" at a quiet hour (e.g. 02:00 IST).
   Alarm if the GPU server stays on more than 3 hours. Uptime check on `https://<domain>/health/live`.

### 4. Staging check (all must pass)

1. `curl https://<domain>/health/ready` → `"status":"ok"`.
2. Without `X-API-Key` → `401`. With a link not on the app's storage → `422`.
3. A real staging file link + a real `pet_media` id (from the senior developer) → `202`
   (example request in `docs/DEPLOY.md` section 8). `waiting.image` goes up by one.
4. Start the GPU server; after it stops, the senior developer checks
   `select decision, review_status, reason_codes, created_at from moderation.decisions order by created_at desc limit 5;`
   A real pet photo → `APPROVED`. (The staging "mock" images are text placeholders and correctly get `MOD_001`.)
5. Reboot the API server: Redis and the API come back by themselves, waiting jobs are still there.

Report the result to the owner, and give them the API address. The owner gives the API key to the
backend team; you don't.

### 5. Production

Same steps with the production `api.env` / `worker.env` (different API key and Redis password, the
production Supabase host and `DATABASE_URL`). Only after the senior developer has run migrations
`20261104100000` and `20261112100000` on production and set the `moderation_service` password.

## Secrets: recommended handling

Keep secrets in **AWS SSM Parameter Store** (SecureString), e.g. `/mmp/staging/API_KEYS`,
`/mmp/prod/DATABASE_URL`, or in Secrets Manager if that is the team's standard. Give each server an
IAM role that reads only its own path. At boot, a script writes `/opt/mmp/*.env` (`chmod 600`) from
the parameters, then the containers start. Never write secret values into scripts, workflow files,
Terraform state you share, or tickets.

## Updating

- Code: build and push new image tags; API server `docker compose ... pull && up -d` with the new
  `API_IMAGE`; GPU server update `/etc/default/mmp-worker` (picked up at its next start).
- Settings: edit the env file (or the parameter) and restart that service.
- Model change: rerun the model download on the GPU server.

## Troubleshooting

| Symptom | Look at |
| --- | --- |
| API won't start | `docker compose logs api`: first line names the missing setting |
| `401` | The caller's `X-API-Key` |
| `422` "media_url must be an HTTPS link to the app's storage" | `MEDIA_ALLOWED_HOSTS`; link must contain `/storage/v1/object/` |
| `503` | Redis down, or queue full (2,000 photos / 200 videos waiting) |
| Worker can't reach Redis | Security group rule 6379 from the GPU group; `REDIS_BIND_IP` = API server's private IP; same password in both files |
| Worker can't reach the database | `DATABASE_URL`: pooler **session** mode, port 5432, user `moderation_service.<project-ref>`, symbols in the password URL-encoded |
| Worker out of memory / CUDA error | Is it really a T4 with 16 GB? `nvidia-smi`; nothing else on the GPU |
| GPU server stays on | `journalctl -t mmp-worker`; a job in progress counts as not empty; is `/opt/mmp/STAY_ON` there? |
| Rows flagged `check_incomplete` | The worker failed that file 3 times; its log says why |
| "dropped: the link is not this row's file" | Backend sent one file's link with another row's id; fix the request |
| Worker warns about the hash check at start | Expected: the illegal-content hash provider is a placeholder in v1.0 |
