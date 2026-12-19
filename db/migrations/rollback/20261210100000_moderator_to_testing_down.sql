-- Undoes parts 1 and 2 of 20261210100000_moderator_to_testing:
--   1. New pet photos and videos start at 'approved' again (the lock as the 16 Nov label migration left it).
--   2. Certificates: the engine's rights, the 'failed' value and ai_score are removed.
--      Rows at 'failed' go back to 'pending' first, or the old rule would refuse them.
-- Parts 3 and 4 (emptied moderation.decisions, feed rows set to 'pending') changed data and
-- cannot be undone. Rows still at 'pending' stay so; set them by hand if the engine is not coming back.
-- After undoing part 2, also set certificate_ai.enabled: false on the engine, or certificate jobs fail.

begin;

set local lock_timeout = '5s';

-- ── 1. The lock back to 'approved' ──────────────────────────────────────────
create or replace function moderation.lock_pet_media_status()
returns trigger language plpgsql set search_path = '' as $$
begin
  if current_user not in ('authenticated', 'anon') then
    return new;
  end if;
  if tg_op = 'INSERT'
     or new.url is distinct from old.url
     or new.storage_path is distinct from old.storage_path then
    new.moderation_status         := 'approved';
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

-- ── 2. Certificates back to before ──────────────────────────────────────────
revoke select (id, file_path), update (ai_generated, ai_score) on pets.pet_certificates from moderation_service;

update pets.pet_certificates set ai_generated = 'pending' where ai_generated = 'failed';

alter table pets.pet_certificates
  drop constraint if exists pet_certificates_ai_generated_check,
  add constraint pet_certificates_ai_generated_check
    check (ai_generated is null or ai_generated in ('true', 'pending', 'false'));

alter table pets.pet_certificates
  drop constraint if exists pet_certificates_ai_score_check,
  drop column if exists ai_score;

do $$
begin
  if position('''approved''' in pg_get_functiondef('moderation.lock_pet_media_status()'::regprocedure)) = 0 then
    raise exception 'self-check: the lock was not put back to approved';
  end if;
  if has_column_privilege('moderation_service', 'pets.pet_certificates', 'ai_generated', 'UPDATE') then
    raise exception 'self-check: moderation_service can still write certificates';
  end if;
  raise notice 'OK: lock starts at approved again, certificate AI columns removed';
end $$;

commit;
