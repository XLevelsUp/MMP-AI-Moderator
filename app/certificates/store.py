"""Where a certificate's AI answer goes: two columns of the certificate row, nothing else.

The row's own lock trigger (migration MMP-149) stops app users writing the final answer; this
login (moderation_service) passes through it.
"""
import logging

import psycopg
from psycopg import sql

from app.certificates.ai_check import CertificateResult
from app.core.config import settings
from app.jobs.queue import Job
from app.jobs.results import MediaMismatch, paths_match, storage_path_of


logger = logging.getLogger("mmp.certificates")


def link_allowed(media_url: str) -> bool:
    """The link must point into one of the certificate buckets (any bucket while none is set)."""
    buckets = settings.certificate_ai.buckets
    return not buckets or storage_path_of(media_url).split("/", 1)[0] in buckets


def table_name() -> sql.Composable:
    return sql.Identifier(*settings.certificate_ai.table.split("."))


class CertificateStore:
    def __init__(self, url: str):
        self.url = url

    def save(self, job: Job, result: CertificateResult, *, check_path: bool = True) -> None:
        cfg = settings.certificate_ai
        columns = [sql.SQL("{} = %(value)s").format(sql.Identifier(cfg.result_column))]
        if cfg.score_column:
            columns.append(sql.SQL("{} = %(score)s").format(sql.Identifier(cfg.score_column)))
        update = sql.SQL("update {} set {} where {} = %(id)s").format(
            table_name(), sql.SQL(", ").join(columns), sql.Identifier(cfg.id_column))
        values = {"value": result.value, "score": result.score, "id": job.media_id}
        with psycopg.connect(self.url, connect_timeout=settings.database.connect_timeout_seconds) as db:
            if check_path and settings.media.check_row_path:
                select = sql.SQL("select {} from {} where {} = %(id)s").format(
                    sql.Identifier(cfg.path_column), table_name(), sql.Identifier(cfg.id_column))
                row = db.execute(select, values).fetchone()
                link = storage_path_of(job.media_url)
                if row and not paths_match(link, row[0]):
                    raise MediaMismatch(f"certificate {job.media_id} is {row[0]!r}, the link is {link!r}")
            found = db.execute(update, values).rowcount
        if not found:  # deleted while it waited
            logger.warning("certificate %s: no row to update", job.media_id)
