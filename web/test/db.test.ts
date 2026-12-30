import assert from "node:assert/strict";
import { test } from "node:test";
import { toRate } from "../app/changes.ts";
import { toBottles, type WineRow } from "../app/db.ts";
import { checkEnv } from "../scripts/check-env.mjs";

const wine: WineRow = {
  id: 1, wine_name: "Alpha", producer: "Unknown", vintage: 2020, wine_color: "White", region: null, grape: null,
  smell: null, taste: null, body_style: null,
  saved_at: null, bought_at: "2026-01-01T10:00:00.000001+00:00", tastings: [],
};
const tasting = {
  id: 5, tasted_on: "2026-01-02", score: 7.5, liked: true, tags: [], comparison: null,
  compared_to: null, created_at: "2026-01-02T10:00:00+00:00",
};
const one = (row: Partial<WineRow>) => toBottles([{ ...wine, ...row }])[0]!;

test("a wine waits until it is rated, and again after it is bought again", () => {
  assert.equal(one({}).waits, true);
  assert.equal(one({ tastings: [tasting] }).waits, false);
  // A score from before the move carries the same time as the purchase.
  assert.equal(one({ tastings: [{ ...tasting, created_at: wine.bought_at! }] }).waits, false);
  assert.equal(one({ tastings: [tasting], bought_at: "2026-01-03T00:00:00+00:00" }).waits, true);
  assert.deepEqual(toRate(toBottles([{ ...wine, bought_at: null }])), []);
});

test("the latest rating counts, and unknown details stay blank", () => {
  const later = { ...tasting, id: 6, score: 4, created_at: "2026-02-01T00:00:00+00:00" };
  const bottle = one({ tastings: [later, tasting] });
  assert.equal(bottle.rating?.score, 4);
  assert.deepEqual([bottle.producer, bottle.region], ["", ""]);
});

test("a build stops when the key is secret or a setting is missing", () => {
  const url = "https://x.supabase.co";
  const token = (role: string) => `x.${Buffer.from(JSON.stringify({ role })).toString("base64url")}.x`;
  const check = (key?: string, address = url) => () =>
    checkEnv({ NEXT_PUBLIC_SUPABASE_URL: address, NEXT_PUBLIC_SUPABASE_KEY: key });
  assert.throws(check("sb_secret_x"), /secret/);
  assert.throws(check(token("service_role")), /secret/);
  assert.throws(check(), /both/);
  assert.throws(check("sb_publishable_x", "http://x.supabase.co"), /https/);
  assert.throws(check("sb_publishable_x", `${url}/rest/v1/`), /no path/);
  check("sb_publishable_x")();
  check(token("anon"))();
});
