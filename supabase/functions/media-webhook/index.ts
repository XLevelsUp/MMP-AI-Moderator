// media-webhook: called by a Supabase Database Webhook on pets.pet_media (INSERT and UPDATE).
// Sends a new photo or video, or a replaced file, to the moderation engine. Answers the webhook
// at once and sends in the background (webhooks only wait a few seconds).
//
// Ignored: deletes, and updates that don't change the file. The worker's own status update is
// such an update, so there is no loop.
// Webhook setting: HTTP header x-function-secret: <FUNCTION_SECRET>.
import { callerAllowed, engineConfig, EngineConfig, inBackground, json, summarize } from "../_shared/engine.ts";
import { loadMediaRows, sendMediaRow } from "../_shared/media.ts";

Deno.serve(async (req) => {
  if (req.method !== "POST") return json({ error: "POST only" }, 405);
  if (!callerAllowed(req)) return json({ error: "forbidden" }, 403);

  let event: Record<string, any>;
  try {
    event = await req.json();
  } catch {
    return json({ error: "body must be JSON" }, 400);
  }
  if (!event.record) return json({ error: "not a Database Webhook payload" }, 400);
  if (event.schema !== "pets" || event.table !== "pet_media") return json({ ignored: "not pets.pet_media" });
  if (event.type !== "INSERT" && event.type !== "UPDATE") return json({ ignored: event.type });
  const old = event.old_record;
  if (event.type === "UPDATE" && old && old.storage_path === event.record.storage_path && old.url === event.record.url) {
    return json({ ignored: "file unchanged" });
  }

  let cfg: EngineConfig;
  try {
    cfg = engineConfig();
  } catch (err) {
    return json({ error: String((err as Error).message) }, 500);
  }

  const rows = await loadMediaRows({ ids: [event.record.id], onlyPending: false, limit: 1, offset: 0 });
  if (rows.length === 0) return json({ ignored: "row not found" });

  inBackground((async () => {
    const startedAt = new Date().toISOString();
    const result = await sendMediaRow(cfg, rows[0]);
    console.log(JSON.stringify(summarize("pet_media webhook", startedAt, 1, [result])));
  })().catch((err) => console.error("media-webhook send failed", err)));

  return json({ accepted: event.record.id }, 202);
});
