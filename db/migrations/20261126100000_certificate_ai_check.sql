-- Pet certificates' AI check (MMP-149): lets the worker write its answer.
-- Needs the backend's pet_certificate_checks.sql first (ai_generated column and its lock trigger).
-- Adds: the score column, the 'failed' value, and moderation_service's rights on these two
-- columns only (the worker connects as moderation_service, not service_role).
-- Staging first. Running it again changes nothing.
-- Undo with rollback/20261126100000_certificate_ai_check_down.sql.

begin;

set local lock_timeout = '5s';

-- Smaug's probability, 0-1 (1 = an AI tag in the file's metadata). Null = not checked by us.
alter table pets.pet_certificates
  add column if not exists ai_score real;

alter table pets.pet_certificates
  drop constraint if exists pet_certificates_ai_score_check,
  add constraint pet_certificates_ai_score_check
    check (ai_score is null or (ai_score >= 0 and ai_score <= 1));

-- 'failed': the file could not be read, or every attempt failed. A moderator looks at it.
alter table pets.pet_certificates
  drop constraint if exists pet_certificates_ai_generated_check,
  add constraint pet_certificates_ai_generated_check
    check (ai_generated is null or ai_generated in ('true', 'pending', 'false', 'failed'));

comment on column pets.pet_certificates.ai_score is
  'Smaug probability that the certificate is AI-made, 0-1, written by the ai-check worker (MMP-149).';

-- The worker: find the row and read its file path, write only the AI answer.
grant select (id, file_path), update (ai_generated, ai_score) on pets.pet_certificates to moderation_service;

do $$
begin
  if not has_column_privilege('moderation_service', 'pets.pet_certificates', 'ai_generated', 'UPDATE')
     or not has_column_privilege('moderation_service', 'pets.pet_certificates', 'ai_score', 'UPDATE')
     or has_column_privilege('moderation_service', 'pets.pet_certificates', 'pet_name', 'UPDATE') then
    raise exception 'SELF-CHECK FAILED: certificate AI check rights did not apply';
  end if;
  raise notice 'OK: certificate AI check rights applied';
end $$;

commit;
