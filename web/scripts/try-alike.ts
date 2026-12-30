/**
 * Tests the likeness model on your own ratings: hide one wine, guess it from the three closest, repeat.
 * Reads data/wines.csv, data/old_ratings.csv and data/wine_facts.json. Changes nothing.
 * Run in web/: node scripts/try-alike.ts
 * Add a number, such as 7, to count every score from there up as liked instead of the stored answer.
 * Add "together" to treat all scores as one shared taste instead of one per account.
 */
import { alike, ENOUGH, type Facts, type Group } from "../app/alike.ts";
import { closest, type Bottle } from "../app/match.ts";
import { read, rows } from "./own-data.ts";

const options = process.argv.slice(2);
const together = options.includes("together");
const number = options.find((option) => option !== "together");
const cutoff = number ? Number(number) : null;

const facts: Record<string, Facts> = JSON.parse(read("wine_facts.json"));
const old = new Map(rows(read("old_ratings.csv")).map((row) => [row.id ?? "", row]));
const wines = rows(read("wines.csv")).flatMap((row) => {
  const id = row.id ?? "";
  const answer = old.get(id);
  const known = facts[id];
  if (!answer || !known) return [];
  const score = Number(answer.old_score);
  const liked = cutoff === null ? answer.old_liked === "true" : score >= cutoff;
  const rating = { score, liked, date: row.added_on };
  const bottle = {
    id: Number(id), name: row.wine_name, producer: row.producer, vintage: Number(row.vintage) || null,
    color: row.wine_color, region: row.region, grape: known.grapes?.join(" ") ?? null,
    rating, waits: false,
  } as Bottle;
  return [{ id, by: together ? "A and B" : (answer.rated_by ?? ""), bottle, rating, facts: known }];
});
type Wine = (typeof wines)[number];

const model = (without?: Group) => (wine: Wine, rest: Wine[]) =>
  rest
    .flatMap((other) => {
      const result = alike(wine.facts, other.facts, without);
      return result && result.comparable >= (without ? ENOUGH / 2 : ENOUGH) ? [{ other, score: result.score }] : [];
    })
    .sort((a, b) => b.score - a.score)
    .slice(0, 3)
    .map(({ other }) => other);

const rules: Record<string, (wine: Wine, rest: Wine[]) => Wine[]> = {
  "always the usual answer": () => [],
  "today's rule": (wine, rest) =>
    closest(wine.bottle, rest.map((other) => other.bottle)).map(({ bottle }) => rest.find((other) => other.bottle === bottle)!),
  "this model": model(),
  "without taste": model("taste"),
  "without making": model("making"),
  "without age": model("age"),
  "without origin": model("origin"),
};

const mean = (list: number[]) => list.reduce((sum, x) => sum + x, 0) / list.length;
for (const by of [...new Set(wines.map((wine) => wine.by))].sort()) {
  const own = wines.filter((wine) => wine.by === by);
  console.log(`\n${by}: ${own.length} wines, ${own.filter((wine) => wine.rating.liked).length} liked`);
  for (const [name, rule] of Object.entries(rules)) {
    let right = 0;
    let answered = 0;
    const misses: number[] = [];
    for (const wine of own) {
      const rest = own.filter((other) => other !== wine);
      const found = rule(wine, rest);
      answered += Number(found.length > 0);
      // With nothing close, or a tie, fall back to this person's usual answer.
      const usual = mean(rest.map((other) => Number(other.rating.liked))) >= 0.5;
      const share = found.length ? mean(found.map((other) => Number(other.rating.liked))) : 0.5;
      right += Number((share === 0.5 ? usual : share > 0.5) === wine.rating.liked);
      misses.push(Math.abs(mean((found.length ? found : rest).map((other) => other.rating.score)) - wine.rating.score));
    }
    console.log(`  ${name.padEnd(24)} ${right}/${own.length} right, off by ${mean(misses).toFixed(2)}, had an answer for ${answered}`);
  }
}

const pairs = wines
  .flatMap((a, i) => wines.slice(i + 1).map((b) => ({ a, b, result: alike(a.facts, b.facts) })))
  .flatMap(({ a, b, result }) => (result ? [{ a, b, ...result }] : []));
const known = pairs.filter((pair) => pair.comparable >= ENOUGH).sort((a, b) => b.score - a.score);
console.log(`\n${known.length} of ${pairs.length} pairs of the same kind have enough facts`);
const show = (list: typeof known) => {
  for (const { a, b, score, comparable } of list) {
    console.log(`  ${score.toFixed(2)} (${comparable.toFixed(0)} points)  ${a.id} ${a.bottle.name}  |  ${b.id} ${b.bottle.name}`);
  }
};
console.log("Closest:");
show(known.slice(0, 10));
console.log("Furthest apart:");
show(known.slice(-5));
