"""Is a pet certificate AI-made? (ticket MMP-149, spec "Pet certificate check", section 6)

The app has already looked for AI tags in the file's metadata on the phone and calls us only
when it found none. We look again on the server (a picker can strip metadata on the phone, and
a PDF's creator fields are not read there), then ask Smaug. Smaug was trained on photos and art,
not documents: certificates made in Canva or Word may score high, so the answer is only a hint
for moderators, never a block.
"""
import logging
from dataclasses import dataclass, field
from pathlib import Path

import pypdfium2 as pdfium
from PIL import Image
from pillow_heif import register_heif_opener

from app.core.config import settings
from app.ml.registry import get_ai_model
from app.validation.metadata import generator_hints, read_image_metadata


register_heif_opener()  # iPhone photos of a certificate are HEIC

logger = logging.getLogger("mmp.certificates")

PDF_MAGIC = b"%PDF-"
PDF_TEXT_FIELDS = ("Creator", "Producer", "Title", "Subject", "Keywords", "Author")
IMAGE_FORMATS = {"JPEG", "PNG", "WEBP", "HEIF", "GIF", "MPO"}  # MPO: some phones' JPEGs


@dataclass
class CertificateResult:
    value: str                 # "true", "false" or settings.certificate_ai.failed_value
    score: float | None        # Smaug's probability, 0-1; 1.0 for a metadata tag; None when unread
    source: str                # metadata, model or unreadable
    hints: list[str] = field(default_factory=list)
    reason: str | None = None  # why it was unreadable


class Unreadable(Exception):
    """The file is not a certificate we can read: not an image or PDF, damaged, encrypted, empty."""


class ModelUnavailable(Exception):
    """Smaug is not loaded: no answer is possible now, so the job is retried."""


def unreadable(reason: str) -> CertificateResult:
    return CertificateResult(settings.certificate_ai.failed_value, None, "unreadable", reason=reason)


def is_pdf(path: Path) -> bool:
    with path.open("rb") as file:
        return file.read(len(PDF_MAGIC)) == PDF_MAGIC


def read_pdf(path: Path) -> tuple[Image.Image, list[str]]:
    """Page 1 drawn at most render_max_side pixels on its long side, and AI hints from the PDF's
    own text fields (Creator, Producer...)."""
    try:
        pdf = pdfium.PdfDocument(str(path))
    except pdfium.PdfiumError as exc:  # damaged, or needs a password
        raise Unreadable(f"pdf: {exc}") from exc
    try:
        if len(pdf) == 0:
            raise Unreadable("pdf: no pages")
        info = pdf.get_metadata_dict(skip_empty=True)
        hints = generator_hints(*(info.get(name) for name in PDF_TEXT_FIELDS))
        page = pdf[0]
        width, height = page.get_size()
        if width <= 0 or height <= 0:
            raise Unreadable("pdf: page 1 has no size")
        scale = settings.certificate_ai.render_max_side / max(width, height)
        image = page.render(scale=scale).to_pil().convert("RGB")
        return image, hints
    finally:
        pdf.close()


def read_image(path: Path) -> tuple[Image.Image, list[str]]:
    Image.MAX_IMAGE_PIXELS = settings.limits.image_max_pixels  # as for pet photos: 200 MP phones pass
    try:
        with Image.open(path) as img:
            if img.format not in IMAGE_FORMATS:
                raise Unreadable(f"not an image or PDF ({img.format})")
            if img.width * img.height > settings.limits.image_max_pixels:
                raise Unreadable("image: too many pixels")
            img.seek(0)  # an animated file: its first frame
            image = img.convert("RGB")
    except Unreadable:
        raise
    except Exception as exc:  # PIL raises many kinds for a damaged or unknown file
        raise Unreadable(f"image: {type(exc).__name__}") from exc
    return image, read_image_metadata(path).ai_hints


def read_certificate(path: Path) -> tuple[Image.Image, list[str]]:
    """The picture to judge and any AI tags found in the file's metadata."""
    return read_pdf(path) if is_pdf(path) else read_image(path)


def check_certificate(path: Path) -> CertificateResult:
    """Never raises for a bad file (that is an answer: failed_value). Raises ModelUnavailable
    when Smaug is not loaded, so the job waits for a worker that has it."""
    cfg = settings.certificate_ai
    try:
        image, hints = read_certificate(path)
    except Unreadable as exc:
        return unreadable(str(exc))
    if hints:
        return CertificateResult("true", 1.0, "metadata", hints)
    model = get_ai_model()
    if model is None:
        raise ModelUnavailable("the AI-image model is not loaded")
    probability = model.probability([image], crops=cfg.crops)[0]
    value = "true" if probability >= cfg.threshold else "false"
    return CertificateResult(value, round(probability, 4), "model")
