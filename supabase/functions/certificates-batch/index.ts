// certificates-batch: asks the moderation engine whether many pet certificates are AI-made,
// 5 at a time. You call it by hand. The worker fetches each decrypted file itself (through the
// certificate-file function) and writes pets.pet_certificates.ai_generated and ai_score later.
//
// NEEDS FIRST: the engine version whose /api/v1/ai-check takes only media_id. The current engine
// still wants media_url and answers 422 (reported as "skipped") to every request.
//
// POST, header x-function-secret: <FUNCTION_SECRET>, body:
//   {}                                certificates with ai_generated = 'pending'
//   {"ids": ["<uuid>"]}               just these (smoke test)
//   {"only_pending": false}           every certificate
//   optional "limit" (default 500) and "offset"
import postgres from "npm:postgres@3.4.5";
import {
  batchOptions, callerAllowed, engineConfig, EngineConfig, json, sendAll, sendToEngine, summarize,
} from "../_shared/engine.ts";

const sql = postgres(Deno.env.get("SUPABASE_DB_URL")!, { prepare: false, max: 3 });

async function loadIds(opts: { ids: string[] | null; onlyPending: boolean; limit: number; offset: number }) {
  const byId = opts.ids ? sql`and c.id in ${sql(opts.ids)}` : sql``;
  const byStatus = opts.onlyPending ? sql`and c.ai_generated = 'pending'` : sql``;
  const rows = await sql<{ id: string }[]>`
    select c.id from pets.pet_certificates c
     where true ${byId} ${byStatus}
     order by c.created_at, c.id
     limit ${opts.limit} offset ${opts.offset}`;
  return rows.map((r) => r.id);
}

Deno.serve(async (req) => {
  if (req.method !== "POST") return json({ error: "POST only" }, 405);
  if (!callerAllowed(req)) return json({ error: "forbidden" }, 403);

  let input: Record<string, unknown>;
  try {
    const text = await req.text();
    input = text.trim() ? JSON.parse(text) : {};
  } catch {
    return json({ error: "body must be JSON" }, 400);
  }

  let cfg: EngineConfig, opts;
  try {
    cfg = engineConfig();
    opts = batchOptions(input);
  } catch (err) {
    return json({ error: String((err as Error).message) }, 400);
  }

  const ids = await loadIds(opts);
  const startedAt = new Date().toISOString();
  const { results, stopped } = await sendAll(ids, cfg.concurrency,
    (id) => sendToEngine(cfg, "/api/v1/ai-check", id, { media_id: id }));
  const report = summarize("pet_certificates", startedAt, ids.length, results, stopped);
  console.log(JSON.stringify({ ...report, problems: report.problems.length }));
  return json(report, stopped ? 502 : 200);
});
