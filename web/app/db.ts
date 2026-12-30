/** Reads and writes the shared cellar in Supabase. The access rules live in sql/personal_ratings.sql. */
import type { SupabaseClient } from "@supabase/supabase-js";
import { hadBefore, type Bottle, type Rating, type Wine } from "./match.ts";

/** An error whose message is meant for the person using the app. */
export class Shown extends Error {}

export type Loaded = { cellarId: string; cellar: Bottle[] };

type TastingRow = {
  id: number;
  tasted_on: string | null;
  score: number;
  liked: boolean;
  tags: string[];
  comparison: "better" | "same" | "worse" | null;
  compared_to: number | null;
  created_at: string;
};

export type WineRow = {
  id: number;
  wine_name: string;
  producer: string | null;
  vintage: number | null;
  wine_color: Wine["color"];
  region: string | null;
  grape: string | null;
  smell: string | null;
  taste: string | null;
  body_style: Wine["body"];
  saved_at: string | null;
  bought_at: string | null;
  tastings: TastingRow[];
};

const COLUMNS =
  "id, wine_name, producer, vintage, wine_color, region, grape, smell, taste, body_style, saved_at, bought_at, " +
  "tastings(id, tasted_on, score, liked, tags, comparison, compared_to, created_at)";

const known = (text: string | null) => (text && text !== "Unknown" ? text : "");
const localDay = new Intl.DateTimeFormat("sv-SE");

/** Turns rows into bottles. The newest rating of a wine is the one that counts. */
export function toBottles(rows: WineRow[]): Bottle[] {
  const wineOf = new Map(rows.flatMap((row) => row.tastings.map((tasting) => [tasting.id, row.id] as const)));
  return rows.map((row) => {
    const last = row.tastings.toSorted((a, b) => Date.parse(b.created_at) - Date.parse(a.created_at) || b.id - a.id)[0];
    const toRating = (tasting: TastingRow | undefined): Rating | null => {
      if (!tasting) return null;
      const other = tasting.compared_to === null ? undefined : wineOf.get(tasting.compared_to);
      return {
        tastingId: tasting.id,
        score: tasting.score,
        liked: tasting.liked,
        at: tasting.created_at,
        date: tasting.tasted_on ?? localDay.format(new Date(tasting.created_at)),
        tags: tasting.tags,
        compared: other !== undefined && tasting.comparison ? { id: other, result: tasting.comparison } : undefined,
      };
    };
    return {
      id: row.id,
      name: row.wine_name,
      producer: known(row.producer),
      vintage: row.vintage,
      color: row.wine_color,
      region: known(row.region),
      grape: known(row.grape) || null,
      smell: row.smell,
      taste: row.taste,
      body: row.body_style,
      rating: toRating(last),
      waits: row.bought_at !== null && (!last || Date.parse(row.bought_at) > Date.parse(last.created_at)),
      saved: row.saved_at !== null,
      dates: { saved_at: row.saved_at, bought_at: row.bought_at },
    };
  });
}

function data<T>(result: { data: T | null; error: { code: string; message: string } | null }): T {
  if (result.error) throw new Error(`${result.error.code}: ${result.error.message}`);
  if (result.data === null) throw new Error("The database sent nothing back.");
  return result.data;
}

/** A change the access rules block comes back as "no rows", not as an error. */
function one(result: Parameters<typeof data<{ id: number }[]>>[0]): number {
  const row = data(result)[0];
  if (!row) throw new Error("The change was not saved.");
  return row.id;
}

// ponytail: Supabase returns at most 1,000 rows, so load in pages before the cellar gets that big.
export async function load(sb: SupabaseClient, me: string): Promise<Loaded> {
  const members: { cellar_id: string }[] = data(await sb.from("cellar_members").select("cellar_id").eq("user_id", me));
  const cellarId = members[0]?.cellar_id;
  if (!cellarId) throw new Shown("This account does not belong to a cellar.");
  const rows = data(
    await sb
      .from("wines")
      .select(COLUMNS)
      .eq("cellar_id", cellarId)
      .order("id"),
  ) as unknown as WineRow[];
  return { cellarId, cellar: toBottles(rows) };
}

type Dates = NonNullable<Bottle["dates"]>;

export async function setDates(sb: SupabaseClient, id: number, dates: Partial<Dates>): Promise<void> {
  one(await sb.from("wines").update(dates).eq("id", id).select("id"));
}

const details = (wine: Wine) => ({
  wine_name: wine.name,
  producer: wine.producer || null,
  vintage: wine.vintage,
  wine_color: wine.color,
  region: wine.region || null,
  grape: wine.grape,
  smell: wine.smell || null,
  taste: wine.taste || null,
  body_style: wine.body ?? null,
});

/** Corrects a wine for everyone in the cellar. */
export async function correct(sb: SupabaseClient, id: number, wine: Wine): Promise<void> {
  const result = await sb.from("wines").update(details(wine)).eq("id", id).select("id");
  if (result.error?.code === "23505") throw new Shown("Your cellar already has another wine with this name and year.");
  one(result);
}

/** Marks a wine as bought or saved, adding it first if it is new. Returns how to take that back. */
async function mark(sb: SupabaseClient, wine: Wine, { cellarId, cellar }: Loaded, dates: Partial<Dates>) {
  const had = hadBefore(wine, cellar);
  if (had && had.vintage === wine.vintage) {
    await setDates(sb, had.id, dates);
    const before = had.dates;
    return () => setDates(sb, had.id, before ?? { saved_at: null, bought_at: null });
  }
  const result = await sb
    .from("wines")
    .insert({
      cellar_id: cellarId,
      ...details(wine),
      saved_at: null,
      bought_at: null,
      ...dates,
    })
    .select("id");
  if (result.error?.code === "23505") {
    throw new Shown("This wine is already in your cellar. Find it on the Cellar screen.");
  }
  const id = one(result);
  // Nobody can delete a wine through the app. Without dates it is on no list.
  return () => setDates(sb, id, { saved_at: null, bought_at: null });
}

// The database reads "now" as its own clock, so two phones with different clocks still agree.
export const buy = (sb: SupabaseClient, wine: Wine, loaded: Loaded) =>
  mark(sb, wine, loaded, { bought_at: "now", saved_at: null });

export const save = (sb: SupabaseClient, wine: Wine, loaded: Loaded) => mark(sb, wine, loaded, { saved_at: "now" });

/** Adds a rating, or changes the last one if the wine has not been bought again since. */
export async function rate(sb: SupabaseClient, bottle: Bottle, rating: Rating, cellar: Bottle[]): Promise<void> {
  const compared = cellar.find((other) => other.id === rating.compared?.id)?.rating?.tastingId;
  const fields = {
    score: rating.score,
    liked: rating.liked,
    tasted_on: rating.date,
    tags: rating.tags ?? [],
    comparison: compared ? rating.compared?.result : null,
    compared_to: compared ?? null,
  };
  const change = bottle.waits ? undefined : bottle.rating?.tastingId;
  const table = sb.from("tastings");
  one(
    change === undefined
      ? await table.insert({ ...fields, wine_id: bottle.id }).select("id")
      : await table.update(fields).eq("id", change).select("id"),
  );
}
