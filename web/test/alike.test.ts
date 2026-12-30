import assert from "node:assert/strict";
import { test } from "node:test";
import { alike, LINES, type Facts } from "../app/alike.ts";

const red: Facts = {
  color: "Red", sparkling: false, fortified: false, sweet: false,
  aromas: ["red fruit"], body: 2, acidity: 4, tannin: 2, oak: { wood: "none", months: 0 }, skins: "carbonic",
  age: 1, grapes: ["mencia"], producer: "Example", region: "Bierzo",
};

test("the points add up to 100", () => {
  assert.equal(LINES.reduce((sum, [, , points]) => sum + points, 0), 100);
});

test("a wine is fully like itself, in both directions", () => {
  const other: Facts = { ...red, body: 5, age: 9 };
  assert.equal(alike(red, red)?.score, 1);
  assert.deepEqual(alike(red, other), alike(other, red));
});

test("the way a wine was made can outweigh producer, grape and region", () => {
  const sameMaker: Facts = {
    ...red, aromas: ["black fruit", "smoke"], body: 5, tannin: 4, oak: { wood: "new", months: 18 }, skins: "long", age: 8,
  };
  const sameStyle: Facts = { ...red, grapes: ["gamay"], producer: "Other", region: "Beaujolais" };
  assert.ok(alike(red, sameStyle)!.score > alike(red, sameMaker)!.score);
});

test("different kinds are never close, but orange can be close to white", () => {
  const white: Facts = { ...red, color: "White" };
  assert.equal(alike(red, white), null);
  assert.equal(alike(white, { ...white, fortified: true }), null);
  assert.equal(alike(white, { ...white, sparkling: true }), null);
  assert.equal(alike(white, { ...white, sweet: true }), null);
  assert.ok(alike(white, { ...white, color: "Orange" }));
});

test("unknown facts are left out and typical ones count for half", () => {
  const full = alike(red, red)!.comparable;
  assert.equal(alike(red, { ...red, body: undefined })!.comparable, full - 8);
  assert.equal(alike(red, { ...red, typical: ["body"] })!.comparable, full - 4);
  assert.equal(alike(red, { ...red, body: undefined })!.score, 1);
});
