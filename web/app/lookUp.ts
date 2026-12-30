/** Asks the lookup function in Supabase which wine this is. See supabase/functions/look-up. */
import type { SupabaseClient } from "@supabase/supabase-js";
import { Shown } from "./db.ts";
import type { Wine } from "./match.ts";

const LONGEST_SIDE = 1600;

const REASONS: Record<number, string> = {
  401: "Your sign-in has ended. Sign out, then sign in again.",
  403: "This account does not belong to a cellar.",
  404: "The AI lookup is not set up yet.",
  429: "You have used today's 50 lookups. Wines in your cellar can still be found by name.",
  500: "The AI lookup is not set up yet.",
};

/** Draws the photo again, smaller. The copy has no location or other hidden details. */
async function redraw(photo: File): Promise<Blob> {
  const image = await createImageBitmap(photo).catch(() => {
    throw new Shown("This photo can't be opened. Take another photo, or type the name.");
  });
  const scale = Math.min(1, LONGEST_SIDE / Math.max(image.width, image.height));
  const canvas = document.createElement("canvas");
  canvas.width = Math.round(image.width * scale);
  canvas.height = Math.round(image.height * scale);
  canvas.getContext("2d")?.drawImage(image, 0, 0, canvas.width, canvas.height);
  image.close();
  const copy = await new Promise<Blob | null>((done) => canvas.toBlob(done, "image/jpeg", 0.85));
  if (!copy) throw new Error("The browser could not redraw the photo.");
  return copy;
}

/** Null means the AI could not tell which wine it is. */
export async function lookUp(sb: SupabaseClient, query: { name: string } | { photo: File }): Promise<Wine | null> {
  const body = "photo" in query ? await redraw(query.photo) : query;
  const { data, error, response } = await sb.functions.invoke<{ wine: Wine | null }>("look-up", { body, timeout: 45_000 });
  const reason = response && REASONS[response.status];
  if (error && reason) throw new Shown(reason);
  if (error && response) throw new Shown("The AI lookup is not answering. Try again in a minute.");
  if (error || !data) throw error ?? new Error("The lookup sent nothing back.");
  return data.wine;
}
