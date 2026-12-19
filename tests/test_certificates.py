"""Pet certificates: POST /api/v1/ai-check, reading images and PDFs, the worker's job (MMP-149)."""
import io
from time import time
from types import SimpleNamespace
from uuid import uuid4

import fakeredis
import httpx
import pytest
from PIL import Image, PngImagePlugin

from app.cache.idempotency import IdempotencyStore
from app.certificates import ai_check
from app.certificates.ai_check import CertificateResult, ModelUnavailable, check_certificate
from app.certificates.store import link_allowed
from app.core.config import settings
from app.jobs.queue import Delivery, Job, JobQueue
from app.worker import Worker


HOST = "media.example.com"
URL = f"https://{HOST}/storage/v1/object/public/pet-certificates/a/cert.jpg"
STREAM = settings.queue.certificate_stream


def run(coro):
    import asyncio
    return asyncio.run(coro)


def jpeg_bytes(size=(800, 1100)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, "white").save(buffer, "JPEG")
    return buffer.getvalue()


def png_with_text(key: str, value: str) -> bytes:
    info = PngImagePlugin.PngInfo()
    info.add_text(key, value)
    buffer = io.BytesIO()
    Image.new("RGB", (600, 800), "white").save(buffer, "PNG", pnginfo=info)
    return buffer.getvalue()


def pdf_bytes(creator: str | None = None, width=595, height=842) -> bytes:
    info = f"4 0 obj<</Creator({creator})>>endobj\n" if creator else ""
    trailer = "/Info 4 0 R" if creator else ""
    return (f"%PDF-1.4\n1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n"
            f"2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj\n"
            f"3 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 {width} {height}]>>endobj\n{info}"
            f"trailer<</Root 1 0 R{trailer}>>\n%%EOF\n").encode()


class FakeModel:
    def __init__(self, probability=0.1):
        self.probability_value = probability
        self.seen = []

    def probability(self, images, crops=None):
        self.seen.append((images, crops))
        return [self.probability_value for _ in images]


@pytest.fixture
def model(monkeypatch):
    fake = FakeModel()
    monkeypatch.setattr(ai_check, "get_ai_model", lambda: fake)
    return fake


@pytest.fixture
def queue_on(monkeypatch):
    monkeypatch.setattr(settings.queue, "enabled", True)
    monkeypatch.setattr(settings.media, "allowed_hosts", [HOST])
    monkeypatch.setattr(settings.certificate_ai, "buckets", [])


@pytest.fixture
def queue(redis_server):
    return JobQueue(fakeredis.FakeAsyncRedis(server=redis_server))


def waiting(queue) -> int:
    return run(queue.redis.xlen(STREAM))


def write(tmp_path, content: bytes, name="cert"):
    path = tmp_path / name
    path.write_bytes(content)
    return path


# ---------- API ----------

def test_request_is_queued_with_202_and_no_body(client, queue_on, queue):
    r = client.post("/api/v1/ai-check", json={"media_id": str(uuid4()), "media_url": URL})
    assert r.status_code == 202 and r.content == b""
    assert waiting(queue) == 1


def test_the_apps_retries_queue_one_check(client, queue_on, queue):
    request = {"media_id": str(uuid4()), "media_url": URL}
    for _ in range(4):  # 1 call + 3 retries (spec section 6)
        assert client.post("/api/v1/ai-check", json=request).status_code == 202
    assert waiting(queue) == 1


def test_a_new_file_on_the_same_row_is_checked_again(client, queue_on, queue):
    media_id = str(uuid4())
    client.post("/api/v1/ai-check", json={"media_id": media_id, "media_url": URL})
    client.post("/api/v1/ai-check", json={"media_id": media_id, "media_url": URL.replace("cert.jpg", "new.pdf")})
    assert waiting(queue) == 2


@pytest.mark.parametrize("url", [
    "https://evil.example.com/storage/v1/object/public/pet-certificates/a.jpg",
    f"http://{HOST}/storage/v1/object/public/pet-certificates/a.jpg",
    f"https://{HOST}/a.jpg", "not a link",
])
def test_only_links_to_the_apps_storage(client, queue_on, queue, url):
    assert client.post("/api/v1/ai-check", json={"media_id": str(uuid4()), "media_url": url}).status_code == 422
    assert waiting(queue) == 0


def test_only_the_certificate_bucket_once_it_is_set(client, queue_on, queue, monkeypatch):
    monkeypatch.setattr(settings.certificate_ai, "buckets", ["pet-certificates"])
    other = URL.replace("pet-certificates", "pet-images")
    assert client.post("/api/v1/ai-check", json={"media_id": str(uuid4()), "media_url": other}).status_code == 422
    assert client.post("/api/v1/ai-check", json={"media_id": str(uuid4()), "media_url": URL}).status_code == 202


@pytest.mark.parametrize("body", [
    {"media_url": URL}, {"media_id": str(uuid4())}, {"media_id": "nope", "media_url": URL},
])
def test_bad_body_is_422(client, queue_on, body):
    assert client.post("/api/v1/ai-check", json=body).status_code == 422


def test_needs_the_api_key(client, queue_on, monkeypatch):
    monkeypatch.setattr(settings.api, "keys", ["k" * 40])
    request = {"media_id": str(uuid4()), "media_url": URL}
    assert client.post("/api/v1/ai-check", json=request).status_code == 401
    headers = {settings.api.key_header: "k" * 40}
    assert client.post("/api/v1/ai-check", json=request, headers=headers).status_code == 202


def test_full_queue_is_503_and_the_retry_gets_through(client, queue_on, queue, monkeypatch):
    monkeypatch.setattr(settings.queue, "certificate_max_waiting", 1)
    client.post("/api/v1/ai-check", json={"media_id": str(uuid4()), "media_url": URL})
    request = {"media_id": str(uuid4()), "media_url": URL}
    r = client.post("/api/v1/ai-check", json=request)
    assert r.status_code == 503 and r.headers["retry-after"] == str(settings.queue.retry_after_seconds)
    run(queue.redis.delete(STREAM))  # room again: the same request must not be taken for a repeat
    assert client.post("/api/v1/ai-check", json=request).status_code == 202
    assert waiting(queue) == 1


def test_switched_off_is_404(client, queue_on, monkeypatch):
    monkeypatch.setattr(settings.certificate_ai, "enabled", False)
    assert client.post("/api/v1/ai-check", json={"media_id": str(uuid4()), "media_url": URL}).status_code == 404


def test_link_allowed_reads_the_bucket(monkeypatch):
    monkeypatch.setattr(settings.certificate_ai, "buckets", ["pet-certificates"])
    assert link_allowed(URL)
    assert link_allowed(URL.replace("/public/", "/sign/") + "?token=abc")
    assert not link_allowed(URL.replace("pet-certificates", "pet-images"))


# ---------- reading and judging the file ----------

def test_threshold_decides(tmp_path, model, monkeypatch):
    monkeypatch.setattr(settings.certificate_ai, "threshold", 0.30)
    path = write(tmp_path, jpeg_bytes())
    model.probability_value = 0.31
    assert check_certificate(path) == CertificateResult("true", 0.31, "model")
    model.probability_value = 0.29
    assert check_certificate(path).value == "false"


def test_certificates_use_their_own_crops(tmp_path, model, monkeypatch):
    monkeypatch.setattr(settings.certificate_ai, "crops", 3)
    monkeypatch.setattr(settings.ai_label, "crops", 1)
    check_certificate(write(tmp_path, jpeg_bytes()))
    assert model.seen[0][1] == 3


def test_ai_tag_in_png_text_needs_no_model(tmp_path, model):
    result = check_certificate(write(tmp_path, png_with_text("parameters", "a dog certificate, 4k")))
    assert (result.value, result.score, result.source) == ("true", 1.0, "metadata")
    assert model.seen == []


def test_pdf_page_one_is_judged_at_most_render_max_side(tmp_path, model, monkeypatch):
    monkeypatch.setattr(settings.certificate_ai, "render_max_side", 1000)
    result = check_certificate(write(tmp_path, pdf_bytes()))
    assert result.source == "model"
    image = model.seen[0][0][0]
    assert max(image.size) == 1000 and image.mode == "RGB"


def test_ai_tool_in_pdf_creator(tmp_path, model):
    result = check_certificate(write(tmp_path, pdf_bytes(creator="Midjourney")))
    assert result.value == "true" and result.source == "metadata"
    assert "generator:midjourney" in result.hints


def test_ordinary_pdf_creator_is_not_a_tag(tmp_path, model):
    assert check_certificate(write(tmp_path, pdf_bytes(creator="Microsoft Word"))).source == "model"


@pytest.mark.parametrize("content", [
    b"%PDF-1.4 this is not really a pdf", b"not an image at all", jpeg_bytes()[:200], b"GIF89a broken",
])
def test_unreadable_file_is_failed_not_a_crash(tmp_path, model, content):
    result = check_certificate(write(tmp_path, content))
    assert result.value == settings.certificate_ai.failed_value and result.source == "unreadable"
    assert result.score is None and result.reason


def test_no_model_means_retry_later(tmp_path, monkeypatch):
    monkeypatch.setattr(ai_check, "get_ai_model", lambda: None)
    with pytest.raises(ModelUnavailable):
        check_certificate(write(tmp_path, jpeg_bytes()))


# ---------- worker ----------

class FakeCertificates:
    def __init__(self, fail=False):
        self.saved = []
        self.fail = fail

    def save(self, job, result, *, check_path=True):
        if self.fail:
            raise RuntimeError("database down")
        self.saved.append(SimpleNamespace(job=job, result=result, check_path=check_path))


class NoDecisions:
    def save(self, *args, **kwargs):
        raise AssertionError("a certificate must never write a moderation decision")


def serving(content: bytes, status=200):
    return httpx.MockTransport(lambda request: httpx.Response(status, content=content))


def certificate_job(media_id=None) -> Job:
    return Job(str(uuid4()), "", "", "pet_certificate", media_id or str(uuid4()), URL, "certificate", "",
               settings.certificate_ai.version, time())


def make_worker(redis_server, content=None, status=200, certificates=None):
    redis = fakeredis.FakeAsyncRedis(server=redis_server)
    return Worker(JobQueue(redis), IdempotencyStore(redis), NoDecisions(), "w1",
                  serving(jpeg_bytes() if content is None else content, status),
                  certificates=certificates or FakeCertificates())


def queued(w, job):
    async def go():
        await w.queue.ensure_groups()
        await w.queue.enqueue(job)
        return await w.step()
    return run(go())


def test_worker_writes_the_answer_and_clears_the_job(redis_server, queue_on, model, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "temp_dir", tmp_path)
    model.probability_value = 0.8
    w = make_worker(redis_server)
    job = certificate_job()
    assert queued(w, job) is True
    saved = w.certificates.saved
    assert len(saved) == 1 and saved[0].job.media_id == job.media_id
    assert (saved[0].result.value, saved[0].result.score) == ("true", 0.8)
    assert run(w.queue.redis.xlen(STREAM)) == 0
    assert list(tmp_path.glob("*.upload")) == []   # the downloaded file is gone


def test_worker_unreadable_file_is_an_answer(redis_server, queue_on, model, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "temp_dir", tmp_path)
    w = make_worker(redis_server, content=b"no certificate here")
    queued(w, certificate_job())
    assert w.certificates.saved[0].result.value == settings.certificate_ai.failed_value
    assert run(w.queue.redis.xlen(STREAM)) == 0


def test_worker_too_large_is_an_answer(redis_server, queue_on, model, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "temp_dir", tmp_path)
    monkeypatch.setattr(settings.certificate_ai, "max_bytes", 100)
    w = make_worker(redis_server)
    queued(w, certificate_job())
    result = w.certificates.saved[0].result
    assert result.value == settings.certificate_ai.failed_value and result.reason == "file_too_large"


@pytest.mark.parametrize("status", [404, 500])
def test_worker_download_problem_is_retried_not_answered(redis_server, queue_on, model, tmp_path, monkeypatch, status):
    monkeypatch.setattr(settings, "temp_dir", tmp_path)
    w = make_worker(redis_server, status=status)
    queued(w, certificate_job())
    assert w.certificates.saved == []
    assert run(w.queue.pending()) == 1   # still in the stream: reclaim() tries again


def test_worker_database_down_is_retried(redis_server, queue_on, model, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "temp_dir", tmp_path)
    w = make_worker(redis_server, certificates=FakeCertificates(fail=True))
    queued(w, certificate_job())
    assert run(w.queue.pending()) == 1


def test_give_up_writes_failed_so_nothing_stays_pending(redis_server, queue_on, model, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "temp_dir", tmp_path)
    w = make_worker(redis_server, status=500)
    job = certificate_job()
    queued(w, job)  # the download fails: the job stays in the stream

    async def first_entry():  # what reclaim() hands over after max_attempts
        entries = await w.queue.redis.xrange(STREAM)
        return Delivery(STREAM, entries[0][0].decode(), job)

    delivery = run(first_entry())
    run(w.give_up(delivery))
    saved = w.certificates.saved
    assert saved[0].result.value == settings.certificate_ai.failed_value and saved[0].check_path is False
    assert run(w.queue.redis.xlen(STREAM)) == 0


def test_photos_still_go_first(redis_server, queue_on):
    redis = fakeredis.FakeAsyncRedis(server=redis_server)
    q = JobQueue(redis)
    photo = Job(str(uuid4()), str(uuid4()), "", "pet_media", str(uuid4()), URL, "image", "post", "v1", time())

    async def go():
        await q.ensure_groups()
        await q.enqueue(certificate_job())
        await q.enqueue(photo)
        first = await q.next_job("w1")
        second = await q.next_job("w1")
        return first.job.content_type, second.job.content_type

    assert run(go()) == ("image", "certificate")
