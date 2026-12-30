import assert from "node:assert/strict";
import { test } from "node:test";
import { bestFirst, buy, correct, lastSimilar, owned, rate, save, search, toRate, unsave } from "../app/changes.ts";
import type { Rating, Wine } from "../app/match.ts";
import { CELLAR, SHOP } from "../app/sample.ts";

const [had, otherYear, fresh] = SHOP as [Wine, Wine, Wine];
const rating: Rating = { score: 6.5, liked: false, date: "2026-12-29" };
const names = (cellar: typeof CELLAR) => toRate(cellar).map((bottle) => `${bottle.name} ${bottle.vintage}`);

test("a bought wine waits to be rated, and rating it takes it off the list", () => {
  const bought = buy(fresh, CELLAR);
  assert.deepEqual(names(bought), ["Vallescura Nebbiolo 2020", "Marea Branca Albariño 2024", "Pedra Salgada Albariño 2024"]);
  const rated = rate(bought.at(-1)!.id, rating, bought);
  assert.deepEqual(names(rated), ["Vallescura Nebbiolo 2020", "Marea Branca Albariño 2024"]);
  assert.equal(new Set(bought.map((bottle) => bottle.id)).size, bought.length);
});

test("buying the same wine again adds no second bottle, but another year does", () => {
  const again = buy(had, CELLAR);
  assert.equal(again.length, CELLAR.length);
  assert.ok(names(again).includes("Luarmar Albariño 2022"));
  assert.equal(buy(otherYear, CELLAR).length, CELLAR.length + 1);
});

test("correcting a wine keeps its ratings", () => {
  const [before] = CELLAR as [typeof CELLAR[number]];
  const after = correct(before.id, { ...fresh, vintage: null }, CELLAR)[0]!;
  assert.deepEqual([after.id, after.name, after.vintage, after.rating], [before.id, fresh.name, null, before.rating]);
});

test("the comparison is with the similar bottle you rated last, never the bottle itself", () => {
  assert.equal(lastSimilar(CELLAR[0]!, CELLAR)?.name, "Brétema Albariño");
  assert.equal(lastSimilar(CELLAR[1]!, CELLAR)?.name, "Luarmar Albariño");
  assert.equal(lastSimilar(CELLAR[4]!, CELLAR), null);
});

test("a saved wine is not one you had, and buying it moves it to the list to rate", () => {
  const saved = save(fresh, CELLAR);
  const wish = saved.at(-1)!;
  assert.deepEqual([wish.saved, owned(wish), names(saved)], [true, false, names(CELLAR)]);
  const bought = buy(fresh, saved).at(-1)!;
  assert.deepEqual([bought.id, bought.saved, bought.waits], [wish.id, false, true]);
  assert.equal(unsave(wish.id, saved).length, CELLAR.length);
});

test("saving a wine you had, then removing it, keeps its ratings", () => {
  const saved = save(had, CELLAR);
  assert.equal(saved[0]!.saved, true);
  assert.deepEqual(unsave(1, saved)[0], { ...CELLAR[0], saved: false });
});

test("search ignores accents and order, and needs every word", () => {
  const find = (text: string) => search(text, CELLAR).map((bottle) => bottle.id);
  assert.deepEqual(find("albarino bret"), [2]);
  assert.deepEqual(find("red 2019"), [4]);
  assert.deepEqual(find("bodega olmos rioja"), []);
  assert.equal(find("  ").length, CELLAR.length);
});

test("the best rated bottles come first, and unrated ones last by name", () => {
  assert.deepEqual(bestFirst(CELLAR.filter(owned)).map((bottle) => bottle.id), [1, 2, 4, 3, 6, 5]);
});
