-- =============================================================================
-- DGX TEST PREP: everything staging needs before the AI engine test, in one file.
-- STAGING ONLY (lavupsdacofpawqfwbfo). NEVER run on production: part 3 deletes data.
-- Run in the Supabase SQL editor. One transaction: if any part fails, nothing changes.
--
-- WHAT IT DOES
--   1. New pet photos and videos start at 'pending' instead of 'approved'.
--      (Changes the lock function moderation.lock_pet_media_status; nothing else in the lock.)
--   2. Certificates can take the AI's answer: adds ai_score, allows 'failed', and lets the
--      engine (moderation_service) write ONLY ai_generated and ai_score.
--      Same as 20261126100000_certificate_ai_check; running both is harmless.
--   3. Empties moderation.decisions (old results and the admin panel's mock rows).
--      ASK THE PANEL TEAM FIRST. Export the table from the Table Editor if anyone needs it.
--      The table itself, its rules and permissions stay.
--   4. Marks every feed row (pets.pet_media) as not checked yet: 'pending', no code.
--
-- WHAT IT DOES NOT DO
--   * Posts, profile photos and post_media still start at 'approved' (nothing sends them yet).
--   * Nothing is hidden from users: the read rules don't look at the status (migration 2 does).
--   * Certificate rows are not changed.
--
-- UNDO: rollback/20261210100000_moderator_to_testing_down.sql puts back parts 1 and 2.
--       Parts 3 and 4 change data and cannot be undone: deleted rows are gone.
-- =============================================================================

begin;

set local lock_timeout = '5s';

-- ── 1. New uploads start at 'pending' ───────────────────────────────────────
-- App users (authenticated / anon): a new file or a replaced file starts at 'pending'; any other
-- edit keeps the old status, code and AI-generated label. Everyone else passes through.
create or replace function moderation.lock_pet_media_status()
returns trigger language plpgsql set search_path = '' as $$
begin
  if current_user not in ('authenticated', 'anon') then
    return new;
  end if;
  if tg_op = 'INSERT'
     or new.url is distinct from old.url
     or new.storage_path is distinct from old.storage_path then
    new.moderation_status         := 'pending';
    new.moderation_rejection_code := null;
    new.is_ai_generated           := false;
  else
    new.moderation_status         := old.moderation_status;
    new.moderation_rejection_code := old.moderation_rejection_code;
    new.is_ai_generated           := old.is_ai_generated;
  end if;
  return new;
end;
$$;

revoke all on function moderation.lock_pet_media_status() from public, anon, authenticated;

-- ── 2. Certificates: room for the AI's answer ───────────────────────────────
alter table pets.pet_certificates
  add column if not exists ai_score real;

alter table pets.pet_certificates
  drop constraint if exists pet_certificates_ai_score_check,
  add constraint pet_certificates_ai_score_check
    check (ai_score is null or (ai_score >= 0 and ai_score <= 1));

alter table pets.pet_certificates
  drop constraint if exists pet_certificates_ai_generated_check,
  add constraint pet_certificates_ai_generated_check
    check (ai_generated is null or ai_generated in ('true', 'pending', 'false', 'failed'));

comment on column pets.pet_certificates.ai_score is
  'Smaug probability that the certificate is AI-made, 0-1, written by the ai-check worker (MMP-149).';

grant select (id, file_path), update (ai_generated, ai_score) on pets.pet_certificates to moderation_service;

-- ── 3. Empty moderation.decisions ───────────────────────────────────────────
delete from moderation.decisions;

-- ── 4. Every feed row: not checked yet ──────────────────────────────────────
-- Runs as the SQL editor's postgres login, so the lock lets it through.
update pets.pet_media
   set moderation_status = 'pending', moderation_rejection_code = null
 where moderation_status is distinct from 'pending' or moderation_rejection_code is not null;

-- ── 5. Self-check: stop everything if any part did not apply ────────────────
do $$
declare
  lock_body text := pg_get_functiondef('moderation.lock_pet_media_status()'::regprocedure);
  feed_rows bigint;
begin
  -- part 1
  if position('''pending''' in lock_body) = 0 or position('''approved''' in lock_body) > 0
     or position('is_ai_generated' in lock_body) = 0 then
    raise exception 'self-check: the lock does not start new files at pending (or lost the label lines)';
  end if;
  if not exists (select 1 from pg_trigger
                  where not tgisinternal and tgname = 'zz_moderation_lock_pet_media_status'
                    and tgrelid = 'pets.pet_media'::regclass) then
    raise exception 'self-check: trigger zz_moderation_lock_pet_media_status is missing';
  end if;
  -- part 2
  if not has_column_privilege('moderation_service', 'pets.pet_certificates', 'ai_generated', 'UPDATE')
     or not has_column_privilege('moderation_service', 'pets.pet_certificates', 'ai_score', 'UPDATE')
     or has_column_privilege('moderation_service', 'pets.pet_certificates', 'pet_name', 'UPDATE') then
    raise exception 'self-check: certificate rights are not exactly ai_generated + ai_score';
  end if;
  -- part 3
  if exists (select 1 from moderation.decisions) then
    raise exception 'self-check: moderation.decisions is not empty';
  end if;
  -- part 4
  if exists (select 1 from pets.pet_media where moderation_status <> 'pending' or moderation_rejection_code is not null) then
    raise exception 'self-check: some pet_media rows are not pending';
  end if;
  select count(*) into feed_rows from pets.pet_media;
  raise notice 'OK: lock starts at pending, certificates ready, decisions empty, % feed rows pending', feed_rows;
end $$;

commit;
