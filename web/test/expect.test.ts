import assert from "node:assert/strict";
import { test } from "node:test";
import { compared, ENOUGH, record, replay, style, years } from "../app/expect.ts";
import type { Bottle } from "../app/match.ts";

/** Made-up wines, one rated each day. Each has its own producer unless told otherwise. */
const bottle = (id: number, score: number | null, change: Partial<Bottle> = {}): Bottle => ({
  id, name: `Wine ${id}`, producer: `Maker${id}`, vintage: null, color: "Red", region: "", grape: null, waits: false,
  rating: score === null ? null : { score, liked: score >= 7, date: `2026-01-${String(id).padStart(2, "0")}` },
  ...change,
});
const near = (guess: number | null, score: number) => assert.ok(Math.abs(guess! - score) < 0.3, String(guess));
const start = Array.from({ length: ENOUGH }, (_, i) => bottle(i + 1, 7));

test("there is no guess before enough ratings", () => {
  const { expect, missing } = replay(start.slice(1));
  assert.deepEqual([expect(bottle(50, null)), missing], [null, 1]);
  near(replay(start).expect(bottle(50, null)), 7);
});

test("the difference moves the next guess for wines that share a part, and in the same direction", () => {
  const white = { color: "White", grape: "Godello", region: "Valdeorras" } as const;
  const wine = bottle(50, null, white);
  const unrelated = bottle(51, null, { color: "Orange" });
  const after = (score: number) => replay([...start, bottle(11, score, white)]);
  assert.ok(after(10).expect(wine)! > after(10).expect(unrelated)!);
  assert.ok(after(2).expect(wine)! < after(2).expect(unrelated)!);
});

test("a guess never uses the rating it is checked against, or a later one", () => {
  const first = (score: number, later: number) => replay([...start, bottle(11, score), bottle(12, later)]).checked[0]!;
  assert.equal(first(10, 1).bottle.id, 11);
  assert.equal(first(10, 1).expected, first(2, 9).expected);
  near(first(10, 1).expected, 7);
});

const day = "2026-06-01";
test("age plays a role, and your own ratings decide in which direction", () => {
  const guess = (young: number, old: number, vintage: number) =>
    replay(Array.from({ length: 20 }, (_, i) => bottle(i + 1, i % 2 ? young : old, { vintage: i % 2 ? 2025 : 2008 })))
      .expect(bottle(50, null, { vintage }), day)!;
  assert.ok(guess(7, 7, 2008) > guess(7, 7, 2025), "most drinkers score older reds higher");
  assert.ok(guess(9, 5, 2025) > guess(9, 5, 2008), "someone who loves young wines gets the opposite");
  assert.ok(guess(5, 9, 2008) - guess(5, 9, 2025) > guess(7, 7, 2008) - guess(7, 7, 2025));
});

test("the name tells the ageing style", () => {
  assert.deepEqual(
    ["Avia Gran Reserva 2015", "Antigues Reserves", "Barrel Riserva", "Avia Crianza", "Vi Jove", "Grand Cru", "Reservado"].map(style),
    ["gran", "reserva", "reserva", "crianza", "young", "none", "none"],
  );
  const guess = (name: string) => replay(start).expect(bottle(50, null, { name }), day)!;
  assert.ok(guess("Avia Gran Reserva") > guess("Avia") && guess("Avia") > guess("Avia Joven"));
});

test("a year that is missing, odd or in the future does no harm", () => {
  assert.equal(years(null, day), null);
  assert.equal(years(2030, day), 0);
  assert.equal(years(1900, day), 60);
  for (const vintage of [null, 1900, 2030]) assert.ok(Number.isFinite(replay(start).expect(bottle(50, null, { vintage }), day)));
});

test("a place is found by its local or English name, with extra words", () => {
  const guess = (region: string, grape: string) => replay(start).expect(bottle(50, null, { region, grape }), day);
  assert.equal(guess("Catalonia", "Garnatxa"), guess("Catalunya DO", "Garnacha"));
  assert.equal(guess("Priorat DOQ, Spain", "Syrah"), guess("Priorat", "Shiraz"));
  assert.notEqual(guess("Priorat", ""), guess("", ""));
});

test("the guess stays from 1 to 10", () => {
  const best = Array.from({ length: 20 }, (_, i) => bottle(i + 1, i % 2 ? 10 : 1, { color: i % 2 ? "White" : "Red" }));
  for (const color of ["White", "Red"] as const) {
    const guess = replay(best).expect(bottle(50, null, { color, producer: "" }))!;
    assert.ok(guess >= 1 && guess <= 10, String(guess));
  }
});

test("the record and the words show the difference", () => {
  const cellar = [...start, bottle(11, 8.5)];
  const [one] = replay(cellar).checked;
  assert.deepEqual(record([one!]), { miss: 8.5 - one!.expected, averageMiss: 1.5 });
  assert.equal(record([]), null);
  const shown = Math.round(one!.expected * 10) / 10;
  assert.equal(compared(cellar[10]!, cellar), `Expected ${shown}, you gave ${(8.5 - shown).toFixed(1)} more.`);
  assert.equal(compared(cellar[0]!, cellar), null);
  assert.equal(compared(bottle(11, shown), [...start, bottle(11, shown)]), `Expected ${shown}, exactly right.`);
});
