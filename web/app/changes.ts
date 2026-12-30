/** What happens to the cellar when a wine is bought, saved or rated. */
import { allWords, closest, hadBefore, type Bottle, type Rating, type Wine } from "./match.ts";

/** Bottles that have not been rated since they were bought. */
export const toRate = (cellar: Bottle[]) => cellar.filter((bottle) => bottle.waits);

/** A bottle you had or bought, not one that is only saved for later. */
export const owned = (bottle: Bottle) => Boolean(bottle.rating) || bottle.waits;

function put(wine: Wine, cellar: Bottle[], change: Partial<Bottle>): Bottle[] {
  const had = hadBefore(wine, cellar);
  if (had && had.vintage === wine.vintage) {
    return cellar.map((bottle) => (bottle === had ? { ...bottle, ...change } : bottle));
  }
  const id = Math.max(0, ...cellar.map((bottle) => bottle.id)) + 1;
  return [...cellar, { ...wine, id, rating: null, waits: false, ...change }];
}

/** Adds the wine, or finds the bottle you already have, and puts it on the list to rate. */
export const buy = (wine: Wine, cellar: Bottle[]) => put(wine, cellar, { waits: true, saved: false });

export const save = (wine: Wine, cellar: Bottle[]) => put(wine, cellar, { saved: true });

/** Takes a wine off the saved list. One you never had leaves the cellar. */
export const unsave = (id: number, cellar: Bottle[]) =>
  cellar.flatMap((bottle) => (bottle.id !== id ? [bottle] : owned(bottle) ? [{ ...bottle, saved: false }] : []));

export const rate = (id: number, rating: Rating, cellar: Bottle[]): Bottle[] =>
  cellar.map((bottle) => (bottle.id === id ? { ...bottle, rating, waits: false } : bottle));

/** Corrects the details of a wine. Ratings and dates stay. */
export const correct = (id: number, wine: Wine, cellar: Bottle[]): Bottle[] =>
  cellar.map((bottle) => (bottle.id === id ? { ...bottle, ...wine } : bottle));

/** The similar bottle you rated last, to compare this one with. */
export function lastSimilar(bottle: Bottle, cellar: Bottle[]): Bottle | null {
  const others = closest(bottle, cellar.filter((other) => other.id !== bottle.id));
  return others.sort((a, b) => b.rating.date.localeCompare(a.rating.date))[0]?.bottle ?? null;
}

/** Bottles where every typed word starts a word of the wine. Accents do not matter. */
export function search(text: string, cellar: Bottle[]): Bottle[] {
  const typed = allWords(text);
  return cellar.filter((bottle) => {
    const { name, producer, vintage, color, region, grape } = bottle;
    const known = allWords([name, producer, vintage, color, region, grape].join(" "));
    return typed.every((part) => known.some((word) => word.startsWith(part)));
  });
}

/** Best rated first. Bottles without a score come last, by name. */
export const bestFirst = (cellar: Bottle[]) =>
  cellar.toSorted((a, b) => (b.rating?.score ?? 0) - (a.rating?.score ?? 0) || a.name.localeCompare(b.name));
