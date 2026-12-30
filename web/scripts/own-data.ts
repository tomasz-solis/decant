/** Reads the owner's exported files in data/, which git ignores. */
import { readFileSync } from "node:fs";
import type { Bottle } from "../app/match.ts";

export const read = (name: string) =>
  readFileSync(new URL(`../../data/${name}`, import.meta.url), "utf8").replace(/^\uFEFF/, "");

export function rows(csv: string): Record<string, string>[] {
  const table: string[][] = [[]];
  for (const [, cell = "", end = ""] of csv.trimEnd().matchAll(/("(?:[^"]|"")*"|[^,\r\n]*)(,|\r?\n|$)/g)) {
    table.at(-1)!.push(cell.startsWith('"') ? cell.slice(1, -1).replaceAll('""', '"') : cell);
    if (end === "") break;
    if (end !== ",") table.push([]);
  }
  const [head = [], ...body] = table;
  return body.map((row) => Object.fromEntries(head.map((name, i) => [name, row[i] ?? ""])));
}

// The export is older than the corrections, so they are applied here too.
const fixes = ["wine_fixes.sql", "wine_names.sql"].flatMap((file) =>
  [...read(file).matchAll(/^\s+\((\d+),\s*'(\w+)',\s*(?:NULL|'(?:[^']|'')*'),\s*(?:NULL|'((?:[^']|'')*)')\)/gm)],
);
const scores = new Map(rows(read("old_ratings.csv")).map((row) => [row.id, row]));
/** The rated wines as the app sees them. */
export const cellar = rows(read("wines.csv")).map((row) => {
  for (const [, id, field, value] of fixes) if (id === row.id) row[field!] = value?.replaceAll("''", "'") ?? "";
  const known = (text?: string) => (text && text !== "null" && text !== "Unknown" ? text : "");
  const { old_score, old_liked } = scores.get(row.id)!;
  return {
    id: Number(row.id), name: row.wine_name, producer: known(row.producer), vintage: Number(row.vintage) || null, color: row.wine_color,
    region: known(row.region), grape: known(row.grape) || null, waits: false,
    rating: { score: Number(old_score), liked: old_liked === "true", date: row.added_on },
  } as Bottle;
});

export const mean = (list: number[]) => list.reduce((sum, x) => sum + x, 0) / list.length;
/** The average distance between two numbers in each pair. */
export const off = (pairs: [number, number][]) => mean(pairs.map(([a, b]) => Math.abs(a - b)));

/** How often the higher guess belonged to the higher score. Half is luck. */
export function ranking(pairs: [number, number][]) {
  const compared = pairs.flatMap(([score, guess], i) =>
    pairs.slice(i + 1).filter(([other]) => other !== score).map(([other, rival]) =>
      rival === guess ? 0.5 : Number(rival > guess === other > score)),
  );
  return mean(compared);
}
