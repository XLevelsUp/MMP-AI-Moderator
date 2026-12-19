// certificates-webhook: called by a Supabase Database Webhook on pets.pet_certificates INSERT.
// Sends a new certificate to the engine's AI check, only while its ai_generated is still
// 'pending' (the app's own metadata check did not already answer). Answers the webhook at once
// and sends in the background. No database access needed: the id is in the webhook payload.
//
// NEEDS FIRST: the engine version whose /api/v1/ai-check takes only media_id.
// Webhook setting: HTTP header x-function-secret: <FUNCTION_SECRET>.
import {
  callerAllowed, engineConfig, EngineConfig, inBackground, json, sendToEngine, summarize,
} from "../_shared/engine.ts";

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
  if (event.schema !== "pets" || event.table !== "pet_certificates") return json({ ignored: "not pets.pet_certificates" });
  if (event.type !== "INSERT") return json({ ignored: event.type });
  if (event.record.ai_generated !== "pending") return json({ ignored: `ai_generated is ${event.record.ai_generated}` });

  let cfg: EngineConfig;
  try {
    cfg = engineConfig();
  } catch (err) {
    return json({ error: String((err as Error).message) }, 500);
  }

  const id: string = event.record.id;
  inBackground((async () => {
    const startedAt = new Date().toISOString();
    const result = await sendToEngine(cfg, "/api/v1/ai-check", id, { media_id: id });
    console.log(JSON.stringify(summarize("pet_certificates webhook", startedAt, 1, [result])));
  })().catch((err) => console.error("certificates-webhook send failed", err)));

  return json({ accepted: id }, 202);
});
