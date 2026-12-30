/** Compares a wine with the bottles already in the cellar. */

export type Wine = {
  name: string;
  producer: string;
  vintage: number | null;
  color: "White" | "Red" | "Rosé" | "Orange" | null;
  region: string;
  grape: string | null;
  /** What it usually smells and tastes like. These are not your own words. */
  smell?: string | null;
  taste?: string | null;
  body?: "Light" | "Medium" | "Full" | null;
};

export type Rating = {
  /** The database row. The sample has none. */
  tastingId?: number;
  score: number;
  liked: boolean;
  date: string;
  /** The exact moment it was saved, to put ratings in order. The sample has none. */
  at?: string;
  tags?: string[];
  /** Your answer against one similar bottle. */
  compared?: { id: number; result: "better" | "same" | "worse" };
};

/**
 * A bottle in the cellar, with the rating you gave together or null if there is none.
 * `waits` is true when it has not been rated since it was bought. `saved` means it is on the list to buy.
 */
export type Bottle = Wine & {
  id: number;
  rating: Rating | null;
  waits: boolean;
  saved?: boolean;
  /** As the database wrote them, so Undo can put them back. The sample has none. */
  dates?: { saved_at: string | null; bought_at: string | null };
};

export type Close = { bottle: Bottle; rating: Rating; shared: string[] };

// Words that appear on many labels, so they say nothing about which wine it is.
const COMMON = new Set(
  ("the domaine domaines chateau weingut vino vinos vina vinha cantina estate cellars winery vineyard vineyards " +
    "bodega bodegas azienda agricola tenuta adega 1er premier grand cru reserve reserva gran riserva " +
    "doc doca docg aoc aop dop igt igp ava " +
    "de del la las el los di da do dos du des and et").split(" "),
);

/** Every word in a text, in lower case and without accents. */
export const allWords = (text: string): string[] =>
  text.normalize("NFD").replace(/\p{M}/gu, "").toLowerCase().match(/[\p{L}\p{N}]+/gu) ?? [];

/** The words that identify a wine, without years or common label words. */
export const words = (text: string) =>
  new Set(allWords(text).filter((word) => word.length > 1 && !COMMON.has(word) && !/^(19|20)\d\d$/.test(word)));

/** Shared words divided by all words: 1 is the same set, 0 has nothing in common. */
export function overlap(a: string, b: string): number {
  const left = words(a);
  const right = words(b);
  const all = left.union(right).size;
  return all ? left.intersection(right).size / all : 0;
}

const same = (a: string | null, b: string | null) => Boolean(a && b && overlap(a, b) >= 0.7);

/** Producers come short or in full, like "Riscal" and "Herederos del Marqués de Riscal". Takes the words of each. */
export function sameMaker(left: Set<string>, right: Set<string>): boolean {
  if (!left.size || !right.size) return false;
  const both = left.intersection(right).size;
  return both === left.size || both === right.size || both / (left.size + right.size - both) >= 0.7;
}

/** How alike two names are. One of them may include the producer and the other not. */
function alike(a: Wine, b: Wine): number {
  const makers = words(`${a.producer} ${b.producer}`);
  const rest = (wine: Wine) => [...words(wine.name).difference(makers)].join(" ");
  return Math.max(overlap(a.name, b.name), overlap(rest(a), rest(b)));
}

/** Without a producer on both sides, only the full name can tell. */
const sameWine = (a: Wine, b: Wine) =>
  a.color === b.color &&
  (a.producer && b.producer
    ? sameMaker(words(a.producer), words(b.producer)) && alike(a, b) >= 0.5
    : a.name === b.name || overlap(a.name, b.name) === 1);

/** The same wine in the cellar. A bottle of the same year wins over another year. */
export function hadBefore(wine: Wine | Bottle, cellar: Bottle[]): Bottle | null {
  // A wine picked from the cellar is itself, whatever is missing on its label.
  const itself = "id" in wine && cellar.find((bottle) => bottle.id === wine.id);
  if (itself) return itself;
  const ranked = cellar
    .filter((bottle) => sameWine(bottle, wine))
    .map((bottle) => ({
      bottle,
      rank: alike(bottle, wine) + (wine.vintage !== null && bottle.vintage === wine.vintage ? 1 : 0),
    }))
    .sort((a, b) => b.rank - a.rank);
  return ranked[0]?.bottle ?? null;
}

/** Up to three bottles you rated of the same colour that share a producer, grape or region. */
export function closest(wine: Wine, cellar: Bottle[]): Close[] {
  return cellar
    .flatMap((bottle) => {
      if (!bottle.rating || bottle.color !== wine.color) return [];
      const shared = [
        sameMaker(words(bottle.producer), words(wine.producer)) && "producer",
        same(bottle.grape, wine.grape) && "grape",
        same(bottle.region, wine.region) && "region",
      ].filter((part) => part !== false);
      return shared.length ? [{ bottle, rating: bottle.rating, shared }] : [];
    })
    .sort((a, b) => b.shared.length - a.shared.length || b.rating.date.localeCompare(a.rating.date))
    .slice(0, 3);
}

/** Name and year. Some names already contain the year. */
export const title = ({ name, vintage }: Wine) =>
  vintage && !name.includes(String(vintage)) ? `${name} ${vintage}` : name;
