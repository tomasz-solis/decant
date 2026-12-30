/**
 * Guesses your score for a wine, and learns from the difference between the guess and your real score.
 * It starts from what a million drinkers tend to like, then your own ratings move it.
 * Nothing is stored: every guess is worked out again from the ratings that came before it.
 * The settings come from scripts/tune_expected_score.py, which uses other people's ratings and never yours.
 * See step 6 of docs/NEXT_STEPS.md.
 */
import crowd from "./crowd.json" with { type: "json" };
import { allWords, sameMaker, words, type Bottle, type Rating, type Wine } from "./match.ts";

/** Below this many ratings the guess says little about you. */
export const ENOUGH = 10;

/** The usual score before you have rated anything. Your own ratings soon replace it. */
const START = 7.71;
/** How much the crowd's patterns count. */
const CROWD = 1.2;
/** How much two wines tell about each other when they share something. One rating's luck counts as 1. */
const SHARED = {
  you: 0.197, region: 0.04, country: 0.029, producer: 0.373, grape: 0.017, style: 0.012, age: 0.019, ageAndColor: 0.03,
};

type Style = keyof typeof crowd.styles;
type Look = {
  wine: Wine; maker: Set<string>; region: string; country: string; grapes: string[]; style: Style;
  /** Years since the harvest, on a scale where 1 to 2 years counts more than 20 to 21. Null if the year is unknown. */
  age: number | null;
  /** What the crowd would add to or take from your average. */
  usual: number;
};

const key = (text: string) => [...words(text)].sort().join(" ");
// The most rated place comes first in the file and wins when two have the same name.
const PLACES = new Map(
  [...crowd.regions, ...Object.entries(crowd.countries).map(([name, points]) => [name, name, points])]
    .reverse().map(([name, country, points]) => [key(name as string), { country: country as string, points: points as number }]),
);
const GRAPES = new Map(
  crowd.grapes.toReversed().flatMap(([name, points]) => (name as string).split("/").map((one) => [key(one), points as number])),
);
/** Other names for the same place or grape. */
const ALSO = new Map(Object.entries({
  burgundy: "Bourgogne", catalonia: "Catalunya", tuscany: "Toscana", piedmont: "Piemonte", "sanlúcar de barrameda": "Manzanilla",
  garnatxa: "Garnacha", "garnatxa blanca": "Garnacha Blanca", "ull de llebre": "Tempranillo", cencibel: "Tempranillo",
  "tinto fino": "Tempranillo", "tinta del país": "Tempranillo", "tinta de toro": "Tempranillo", samsó: "Cariñena",
  macabeu: "Macabeo", viura: "Macabeo", vranec: "Vranac", caíño: "Caiño Tinto", sousón: "Sousão", "palomino fino": "Palomino",
}).map(([from, to]) => [key(from), key(to)]));
const named = (text: string) => ALSO.get(key(text)) ?? key(text);

/** The known place with the most words in common, so "Rioja Alavesa, Spain" finds Rioja Alavesa. */
const found = new Map<string, string>();
function place(region: string): string {
  const before = found.get(region);
  if (before !== undefined) return before;
  const all = words(region.split(",").map(named).join(" "));
  let best = "";
  for (const known of PLACES.keys()) {
    const size = known.split(" ").length;
    if (known && size >= (best ? best.split(" ").length : 1) && known.split(" ").every((word) => all.has(word))) best = known;
  }
  best ||= [...all].sort().join(" ");
  found.set(region, best);
  return best;
}

/** The ageing style the name states. Catalan, Spanish, Italian, French and Portuguese words. */
export function style(name: string): Style {
  const all = new Set(allWords(name));
  const any = (list: string) => list.split(" ").some((word) => all.has(word));
  if (any("reserva reserves riserva reserve selezione")) return any("gran grande") ? "gran" : any("selezione") ? "none" : "reserva";
  if (any("crianza criança roble roure")) return "crianza";
  return any("joven jove novello nouveau primeur") ? "young" : "none";
}

/** Years from the harvest, in autumn, to a day. */
export function years(vintage: number | null, day: string): number | null {
  if (!vintage) return null;
  const date = new Date(day);
  return Math.min(60, Math.max(0, date.getUTCFullYear() + date.getUTCMonth() / 12 - vintage - 0.7));
}

const MIDDLES = [0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 7, 9, 11.5, 15, 21, 30];
/** What the crowd makes of a wine this old, drawn as a line between the age groups. */
function aged(color: Wine["color"], old: number | null): number {
  if (old === null) return 0;
  // ponytail: the app has no sparkling or sweet type, so those count as their colour.
  const points = crowd.ages[color === "Red" || color === "Rosé" ? color : "White"];
  const right = MIDDLES.findIndex((middle) => middle >= old);
  if (right === 0) return points[0]!;
  if (right === -1) return points.at(-1)!;
  const [from, to] = [MIDDLES[right - 1]!, MIDDLES[right]!];
  return points[right - 1]! + ((points[right]! - points[right - 1]!) * (old - from)) / (to - from);
}

function look(wine: Wine, day: string): Look {
  const region = place(wine.region);
  const known = PLACES.get(region);
  const grapes = [...new Set((wine.grape ?? "").split(",").map(named).filter(Boolean))];
  const old = years(wine.vintage, day);
  const kind = style(wine.name);
  return {
    wine, maker: words(wine.producer), region, country: known?.country ?? "", grapes, style: kind, age: old === null ? null : Math.log1p(old),
    usual: CROWD * (aged(wine.color, old) + crowd.styles[kind] + (known?.points ?? 0) + (GRAPES.get(grapes[0] ?? "") ?? 0)),
  };
}

/** How much a rating of one wine tells about the other. */
function tells(a: Look, b: Look): number {
  let sum = SHARED.you;
  if (a.region && a.region === b.region) sum += SHARED.region;
  if (a.country && a.country === b.country) sum += SHARED.country;
  if (a.wine === b.wine || sameMaker(a.maker, b.maker)) sum += SHARED.producer;
  const both = a.grapes.filter((grape) => b.grapes.includes(grape)).length;
  if (both) sum += (SHARED.grape * both) / Math.sqrt(a.grapes.length * b.grapes.length);
  if (a.style === b.style) sum += SHARED.style;
  if (a.age !== null && b.age !== null) {
    const near = Math.exp(-(((a.age - b.age) / 0.5) ** 2) / 2);
    sum += near * (SHARED.age + (a.wine.color === b.wine.color ? SHARED.ageAndColor : 0));
  }
  return sum;
}

const dot = (a: number[], b: number[]) => a.reduce((sum, x, i) => sum + x * b[i]!, 0);

/** Bayesian regression, solved one rating at a time. `row` and `learned` are a Cholesky factor and its solution. */
class Taste {
  private seen: { look: Look; row: number[]; learned: number }[] = [];

  private weigh(wine: Look) {
    const row: number[] = [];
    for (const one of this.seen) row.push((tells(wine, one.look) - dot(row, one.row)) / one.row.at(-1)!);
    return { row, raw: START + wine.usual + dot(row, this.seen.map((one) => one.learned)) };
  }

  guess(wine: Look): number {
    return Math.min(10, Math.max(1, this.weigh(wine).raw));
  }

  learn(wine: Look, score: number): void {
    const { row, raw } = this.weigh(wine);
    // Makers that match in part can leave a hair below the noise, so it never drops under half of it.
    const own = Math.sqrt(Math.max(0.5, tells(wine, wine) + 1 - dot(row, row)));
    this.seen.push({ look: wine, row: [...row, own], learned: (score - raw) / own });
  }
}

/** A rated bottle, with the expected score and your average as they were before that rating. */
export type Checked = { bottle: Bottle; score: number; expected: number; average: number };

/** Goes through your ratings from the oldest, guessing each one before learning from it. */
export function replay(cellar: Bottle[]) {
  const taste = new Taste();
  const checked: Checked[] = [];
  const rated = cellar
    .filter((bottle): bottle is Bottle & { rating: Rating } => bottle.rating !== null)
    .sort((a, b) => (a.rating.at ?? a.rating.date).localeCompare(b.rating.at ?? b.rating.date) || a.id - b.id);
  let total = 0;
  rated.forEach((bottle, count) => {
    const { score, date } = bottle.rating;
    const wine = look(bottle, date);
    if (count >= ENOUGH) checked.push({ bottle, score, expected: taste.guess(wine), average: total / count });
    taste.learn(wine, score);
    total += score;
  });
  return {
    checked,
    /** Null until there are enough ratings. The wine's age counts to `day`, which is today unless told otherwise. */
    expect: (wine: Wine, day = new Date().toISOString()) => (rated.length >= ENOUGH ? taste.guess(look(wine, day)) : null),
    /** How many more ratings the first guess needs. */
    missing: Math.max(0, ENOUGH - rated.length),
  };
}

/** How far the guesses were from your scores on average, and how far always guessing your average was. */
export function record(checked: Checked[]): { miss: number; averageMiss: number } | null {
  if (!checked.length) return null;
  const off = (guessed: (one: Checked) => number) =>
    checked.reduce((sum, one) => sum + Math.abs(one.score - guessed(one)), 0) / checked.length;
  return { miss: off((one) => one.expected), averageMiss: off((one) => one.average) };
}

const tenth = (value: number) => Math.round(value * 10) / 10;

/** The guess for one rated bottle next to your real score, in words. Null if there was no guess. */
export function compared(bottle: Bottle, cellar: Bottle[]): string | null {
  const past = replay(cellar).checked.find((one) => one.bottle.id === bottle.id);
  if (!past) return null;
  const expected = tenth(past.expected);
  const gap = tenth(past.score - expected);
  const difference = gap === 0 ? "exactly right" : `you gave ${Math.abs(gap)} ${gap > 0 ? "more" : "less"}`;
  return `Expected ${expected}, ${difference}.`;
}
