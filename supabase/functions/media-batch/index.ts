// media-batch: sends many pets.pet_media photos and videos to the moderation engine, 5 at a time.
// You call it by hand. The engine answers 202; its worker writes the results into the database
// later. This function never writes to the database.
//
// POST, header x-function-secret: <FUNCTION_SECRET>, body:
//   {}                                every row at 'pending' (the 161 after the migration)
//   {"ids": ["<uuid>"]}               just these rows (smoke test)
//   {"only_pending": false}           every row, whatever its status
//   optional "limit" (default 500) and "offset" for paging
// Answer: a report (started_at, sent, skipped, failed, problems).
import { batchOptions, callerAllowed, engineConfig, EngineConfig, json, sendAll, summarize } from "../_shared/engine.ts";
import { loadMediaRows, sendMediaRow } from "../_shared/media.ts";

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

  const rows = await loadMediaRows(opts);
  const startedAt = new Date().toISOString();
  const { results, stopped } = await sendAll(rows, cfg.concurrency, (row) => sendMediaRow(cfg, row));
  const report = summarize("pet_media", startedAt, rows.length, results, stopped);
  console.log(JSON.stringify({ ...report, problems: report.problems.length }));
  return json(report, stopped ? 502 : 200);
});
