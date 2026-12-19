-- Undoes 20261126100000_certificate_ai_check. Rows with ai_generated = 'failed' go back to
-- 'pending' first, or the old constraint would refuse them. Also set certificate_ai.enabled: false,
-- or the worker can't write and every certificate job fails.

begin;

set local lock_timeout = '5s';

revoke select (id, file_path), update (ai_generated, ai_score) on pets.pet_certificates from moderation_service;

update pets.pet_certificates set ai_generated = 'pending' where ai_generated = 'failed';

alter table pets.pet_certificates
  drop constraint if exists pet_certificates_ai_generated_check,
  add constraint pet_certificates_ai_generated_check
    check (ai_generated is null or ai_generated in ('true', 'pending', 'false'));

alter table pets.pet_certificates
  drop constraint if exists pet_certificates_ai_score_check,
  drop column if exists ai_score;

commit;
