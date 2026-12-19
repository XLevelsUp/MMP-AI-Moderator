-- DGX test day (STAGING lavupsdacofpawqfwbfo only). Run in the Supabase SQL editor, one step at a
-- time, in this order. The SQL editor runs as postgres, so the lock triggers let these through.
-- Not a migration: these change test data, not structure. Never run on production.
-- Steps 2 and 3 are already done by migration 20261210100000_moderator_to_testing. Use them here only to
-- run the test again (empty the results, set the rows back to 'pending') without the migration.

-- ===== Step 1: look before deleting ==========================================================
-- How many decision rows exist, and for what. Ask the admin-panel team before Step 2: their mock
-- review queue lives in this table. Export it from the Table Editor first if anyone may need it.
select media_type, review_status, count(*) from moderation.decisions group by 1, 2 order by 1, 2;

-- ===== Step 2: empty moderation.decisions (only after the panel team says yes) ===============
-- Option A: everything.
-- delete from moderation.decisions;
-- Option B: only results for the real feed rows (keeps mock rows that point at made-up ids).
-- delete from moderation.decisions
--  where media_type = 'pet_media' and media_id in (select id from pets.pet_media);

-- ===== Step 3: mark every feed row as not checked yet ========================================
-- Run just before the batch send. 'pending' only marks which rows the worker has finished.
begin;
update pets.pet_media
   set moderation_status = 'pending', moderation_rejection_code = null
 where moderation_status is distinct from 'pending' or moderation_rejection_code is not null;
select moderation_status, count(*) from pets.pet_media group by 1;   -- expect: pending | 161
commit;

-- Certificates, only if they are in the test (needs migration 20261126100000 first):
-- update pets.pet_certificates set ai_generated = 'pending', ai_score = null;

-- ===== Step 4: progress (run every few minutes during the test) ==============================
select moderation_status, count(*) from pets.pet_media group by 1 order by 1;

select count(*) as decisions, min(created_at) as first, max(created_at) as last
  from moderation.decisions where media_type = 'pet_media';

-- ===== Step 5: results, one row per file (latest decision) ==================================
-- Export to CSV before the slot ends.
select pm.id, pm.kind, pm.moderation_status, pm.moderation_rejection_code,
       d.decision, d.rejection_code, d.review_status, d.ai_generated, d.ai_score,
       d.pet_score, d.composite_score, d.reason_codes, d.flags,
       d.processing_ms, d.model_version, d.created_at
  from pets.pet_media pm
  left join lateral (
        select * from moderation.decisions d
         where d.media_type = 'pet_media' and d.media_id = pm.id
         order by d.created_at desc limit 1) d on true
 order by d.created_at nulls last;

-- ===== Step 6: timing summary ================================================================
-- Put the batch function's started_at (from its answer) in place of the time below.
with t as (
  select d.content_type, d.processing_ms,
         extract(epoch from d.created_at - timestamptz '2026-12-11 10:00:00+05:30') as seconds_after_send
    from moderation.decisions d
   where d.media_type = 'pet_media' and d.created_at >= timestamptz '2026-12-11 10:00:00+05:30')
select content_type, count(*),
       percentile_cont(0.5)  within group (order by processing_ms) / 1000 as gpu_p50_s,
       percentile_cont(0.95) within group (order by processing_ms) / 1000 as gpu_p95_s,
       max(seconds_after_send) as all_done_after_s
  from t group by 1;

select decision, rejection_code, count(*) from moderation.decisions
 where media_type = 'pet_media' group by 1, 2 order by 3 desc;
