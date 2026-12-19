// Shared by media-batch and media-webhook: reading pets.pet_media rows and turning one row into
// a request for POST /api/v1/moderate.
import postgres from "npm:postgres@3.4.5";
import { EngineConfig, sendToEngine, SendResult } from "./engine.ts";

export const sql = postgres(Deno.env.get("SUPABASE_DB_URL")!, { prepare: false, max: 3 });

const SUPABASE_URL = Deno.env.get("SUPABASE_URL")!.replace(/\/+$/, "");
const PUBLIC_PREFIX = `${SUPABASE_URL}/storage/v1/object/public/`;
const IMAGE_BUCKET = Deno.env.get("MEDIA_IMAGE_BUCKET") ?? "pet-images";
const VIDEO_BUCKET = Deno.env.get("MEDIA_VIDEO_BUCKET") ?? "pet-videos";

export interface MediaRow {
  id: string;
  pet_id: string;
  kind: string;
  url: string | null;
  storage_path: string;
  owner_account_id: string | null;
}

/** pet_media rows with the pet owner's account id. Filter by ids and/or 'pending' only. */
export async function loadMediaRows(opts: { ids: string[] | null; onlyPending: boolean; limit: number; offset: number }) {
  const byId = opts.ids ? sql`and pm.id in ${sql(opts.ids)}` : sql``;
  const byStatus = opts.onlyPending ? sql`and pm.moderation_status = 'pending'` : sql``;
  return await sql<MediaRow[]>`
    select pm.id, pm.pet_id, pm.kind, pm.url, pm.storage_path, p.owner_account_id
      from pets.pet_media pm
      join pets.pets p on p.id = pm.pet_id
     where true ${byId} ${byStatus}
     order by pm.created_at, pm.id
     limit ${opts.limit} offset ${opts.offset}`;
}

function contentType(kind: string): "image" | "video" | null {
  const k = kind.toLowerCase();
  if (k.startsWith("video")) return "video";
  if (k.startsWith("image") || k.startsWith("photo")) return "image";
  return null;
}

/** The public storage link the worker downloads. The row's own url is used when it already is one. */
function mediaUrl(row: MediaRow, type: "image" | "video"): string {
  if (row.url?.startsWith(PUBLIC_PREFIX)) return row.url;
  const bucket = type === "video" ? VIDEO_BUCKET : IMAGE_BUCKET;
  let path = row.storage_path.replace(/^\/+/, "");
  if (path.startsWith(bucket + "/")) path = path.slice(bucket.length + 1);
  return PUBLIC_PREFIX + bucket + "/" + path.split("/").map(encodeURIComponent).join("/");
}

/** Builds the request for one row and sends it. */
export async function sendMediaRow(cfg: EngineConfig, row: MediaRow): Promise<SendResult> {
  const type = contentType(row.kind);
  if (!type) return { id: row.id, outcome: "skipped", attempts: 0, detail: `unknown kind '${row.kind}'` };
  if (!row.owner_account_id) return { id: row.id, outcome: "skipped", attempts: 0, detail: "pet has no owner_account_id" };
  return await sendToEngine(cfg, "/api/v1/moderate", row.id, {
    media_url: mediaUrl(row, type),
    content_type: type,
    account_id: row.owner_account_id,
    media_type: "pet_media",
    media_id: row.id,
    pet_id: row.pet_id,
    context: "post",
  });
}
