// Shared by all four functions (media-batch, media-webhook, certificates-batch, certificates-webhook): who may call the function, how a request goes
// to the moderation engine, and the summary each run returns. Settings come from Edge Function
// secrets; nothing is hard-coded except the defaults below.

export type Outcome = "sent" | "skipped" | "failed";

export interface SendResult {
  id: string;
  outcome: Outcome;
  http?: number;
  attempts: number;
  detail?: string;
}

export interface EngineConfig {
  url: string;
  key: string;
  concurrency: number;
  maxAttempts: number;
  retryAfterSeconds: number;
  timeoutMs: number;
}

/** The engine refused our key: every other request would fail the same way, so the run stops. */
export class EngineKeyRejected extends Error {}

function numberSetting(name: string, fallback: number): number {
  const raw = Deno.env.get(name);
  const value = raw === undefined ? fallback : Number(raw);
  if (!Number.isFinite(value) || value <= 0) throw new Error(`${name} must be a positive number`);
  return value;
}

export function engineConfig(): EngineConfig {
  const url = Deno.env.get("ENGINE_URL");
  const key = Deno.env.get("ENGINE_API_KEY");
  if (!url || !key) throw new Error("Set the ENGINE_URL and ENGINE_API_KEY secrets");
  return {
    url: url.replace(/\/+$/, ""),
    key,
    concurrency: numberSetting("ENGINE_CONCURRENCY", 5),         // requests in flight at once
    maxAttempts: numberSetting("ENGINE_MAX_ATTEMPTS", 3),        // per row, for 503 / network errors
    retryAfterSeconds: numberSetting("ENGINE_RETRY_AFTER_SECONDS", 30), // when 503 has no Retry-After
    timeoutMs: numberSetting("ENGINE_TIMEOUT_MS", 15000),        // the engine answers 202 in milliseconds
  };
}

/** Only callers holding FUNCTION_SECRET (header x-function-secret) may start a run. */
export function callerAllowed(req: Request): boolean {
  const expected = Deno.env.get("FUNCTION_SECRET");
  const given = req.headers.get("x-function-secret");
  if (!expected || !given) return false;
  const a = new TextEncoder().encode(expected);
  const b = new TextEncoder().encode(given);
  let diff = a.length ^ b.length;
  for (let i = 0; i < Math.max(a.length, b.length); i++) diff |= (a[i] ?? 0) ^ (b[i] ?? 0);
  return diff === 0;
}

const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

/** One POST to the engine, with retries for a full queue (503) or a network error. */
export async function sendToEngine(
  cfg: EngineConfig, path: string, id: string, body: Record<string, unknown>,
): Promise<SendResult> {
  let last: SendResult = { id, outcome: "failed", attempts: 0 };
  for (let attempt = 1; attempt <= cfg.maxAttempts; attempt++) {
    let res: Response;
    try {
      res = await fetch(cfg.url + path, {
        method: "POST",
        headers: { "Content-Type": "application/json", "X-API-Key": cfg.key },
        body: JSON.stringify(body),
        signal: AbortSignal.timeout(cfg.timeoutMs),
      });
    } catch (err) {
      last = { id, outcome: "failed", attempts: attempt, detail: `network: ${err}` };
      if (attempt < cfg.maxAttempts) await sleep(2000);
      continue;
    }
    const text = (await res.text()).slice(0, 300);
    if (res.status === 202) return { id, outcome: "sent", http: 202, attempts: attempt };
    if (res.status === 401) throw new EngineKeyRejected("Engine answered 401: ENGINE_API_KEY is not in the engine's API_KEYS");
    if (res.status === 400 || res.status === 422) {
      return { id, outcome: "skipped", http: res.status, attempts: attempt, detail: text };
    }
    last = { id, outcome: "failed", http: res.status, attempts: attempt, detail: text };
    if (res.status === 503 || res.status === 429 || res.status >= 500) {
      if (attempt < cfg.maxAttempts) {
        const retryAfter = Number(res.headers.get("Retry-After"));
        await sleep((Number.isFinite(retryAfter) && retryAfter > 0 ? retryAfter : cfg.retryAfterSeconds) * 1000);
      }
      continue;
    }
    return last; // any other status: not worth retrying
  }
  return last;
}

/** Runs fn over items with at most `concurrency` at once. Stops early if the engine rejects our key. */
export async function sendAll<T>(
  items: T[], concurrency: number, fn: (item: T) => Promise<SendResult>,
): Promise<{ results: SendResult[]; stopped?: string }> {
  const results: SendResult[] = [];
  let next = 0;
  let stopped: string | undefined;
  async function lane() {
    while (!stopped && next < items.length) {
      const item = items[next++];
      try {
        results.push(await fn(item));
      } catch (err) {
        if (err instanceof EngineKeyRejected) stopped = err.message;
        else throw err;
      }
    }
  }
  await Promise.all(Array.from({ length: Math.min(concurrency, items.length) }, lane));
  return { results, stopped };
}

export function summarize(kind: string, startedAt: string, total: number, results: SendResult[], stopped?: string) {
  const count = (o: Outcome) => results.filter((r) => r.outcome === o).length;
  return {
    kind,
    started_at: startedAt,           // use this as the send time when you read the timings
    finished_at: new Date().toISOString(),
    rows: total,
    sent: count("sent"),
    skipped: count("skipped"),       // 400/422: the engine refused the request; see problems
    failed: count("failed"),         // still failing after the retries
    not_tried: total - results.length,
    stopped,                         // set when the engine rejected the key
    problems: results.filter((r) => r.outcome !== "sent"),
  };
}

export function json(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body, null, 2), {
    status, headers: { "Content-Type": "application/json" },
  });
}

const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

/** Reads limit / offset / ids from a batch request, refusing anything malformed. */
export function batchOptions(input: Record<string, unknown>) {
  const limit = input.limit === undefined ? 500 : Number(input.limit);
  const offset = input.offset === undefined ? 0 : Number(input.offset);
  if (!Number.isInteger(limit) || limit < 1 || limit > 5000) throw new Error("limit must be 1-5000");
  if (!Number.isInteger(offset) || offset < 0) throw new Error("offset must be 0 or more");
  let ids: string[] | null = null;
  if (input.ids !== undefined) {
    if (!Array.isArray(input.ids) || !input.ids.every((v) => typeof v === "string" && UUID.test(v))) {
      throw new Error("ids must be a list of uuids");
    }
    ids = input.ids as string[];
  }
  return { limit, offset, ids, onlyPending: input.only_pending !== false };
}

// Background work for webhook calls: answer the webhook at once, keep sending after.
declare const EdgeRuntime: { waitUntil(promise: Promise<unknown>): void } | undefined;
export function inBackground(promise: Promise<unknown>) {
  if (typeof EdgeRuntime !== "undefined") EdgeRuntime.waitUntil(promise);
}
