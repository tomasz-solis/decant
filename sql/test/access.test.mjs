// Runs personal_ratings.sql and tasting_notes.sql on a throwaway Postgres and checks who can do what.
//
//   npm install --prefix <folder> @electric-sql/pglite
//   PGLITE_DIR=<folder> node --test sql/test/access.test.mjs
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { join } from "node:path";
import { before, beforeEach, afterEach, test } from "node:test";

const require = createRequire(join(process.env.PGLITE_DIR ?? process.cwd(), "x.js"));
const { PGlite } = require("@electric-sql/pglite");
const read = (name) => readFileSync(new URL(name, import.meta.url), "utf8");
const MIGRATION = read("../personal_ratings.sql");
const NOTES = read("../tasting_notes.sql");

const CELLAR = "10000000-0000-0000-0000-000000000000";
const user = (letter) => `00000000-0000-0000-0000-00000000000${letter}`;
const ANA = { role: "authenticated", sub: user("a"), email: "ana@example.com" };
const BEN = { role: "authenticated", sub: user("b"), email: "ben@example.com" };
const OUTSIDER = { role: "authenticated", sub: user("c"), email: "outsider@example.com" };
const GUEST = { role: "anon" };

let db;
before(async () => {
  db = new PGlite();
  await db.exec(read("before.sql"));
  // The hole this migration closes: any account could edit any wine.
  await db.exec("BEGIN");
  assert.equal((await as(OUTSIDER, "UPDATE wines SET price = 1")).affectedRows, 2);
  await db.exec("ROLLBACK");
  await db.exec(MIGRATION);
  // Twice, because running it again must be safe.
  await db.exec(NOTES);
  await db.exec(NOTES);
});
beforeEach(() => db.exec("BEGIN"));
afterEach(() => db.exec("ROLLBACK"));

/** Run one statement as a person, the way the Supabase API does. */
async function as(who, sql) {
  await db.exec("RESET ROLE");
  await db.query("SELECT set_config('request.jwt.claims', $1, true)", [JSON.stringify(who)]);
  await db.exec(`SET LOCAL ROLE ${who.role}`);
  return db.query(sql);
}
const rows = async (who, sql) => (await as(who, sql)).rows;
async function refused(who, sql, why = /permission denied|row-level security/) {
  await db.exec("RESET ROLE; SAVEPOINT attempt");
  await assert.rejects(as(who, sql), why, `${who.email ?? "guest"}: ${sql}`);
  await db.exec("ROLLBACK TO attempt");
}

const TABLES = ["wines", "tastings", "cellars", "cellar_members"];
const ADD_WINE = `INSERT INTO wines (cellar_id, wine_name, vintage) VALUES ('${CELLAR}', 'New', 2021) RETURNING *`;
const RATE = "INSERT INTO tastings (wine_id, score, liked) VALUES (1, 6, false) RETURNING *";

test("the scores you gave are copied for every member, wait for nothing, and are backed up", async () => {
  for (const who of [ANA, BEN]) {
    assert.deepEqual(await rows(who, "SELECT wine_id, score, liked, tasted_on FROM tastings ORDER BY wine_id"), [
      { wine_id: 1, score: 8, liked: true, tasted_on: null },
      { wine_id: 2, score: 4, liked: false, tasted_on: null },
    ]);
  }
  await db.exec("RESET ROLE");
  const { rows: waiting } = await db.query("SELECT 1 FROM wines w JOIN tastings t ON t.wine_id = w.id WHERE w.bought_at > t.created_at");
  assert.equal(waiting.length, 0);
  const { rows: copy } = await db.query("SELECT vintage FROM private.wines_before_tastings ORDER BY id");
  assert.deepEqual(copy, [{ vintage: 2020 }, { vintage: 0 }]);
  assert.equal((await db.query("SELECT vintage FROM wines WHERE id = 2")).rows[0].vintage, null);
});

test("wines from before count as bought when they were added", async () => {
  const { rows: off } = await db.query("SELECT id FROM wines WHERE bought_at IS DISTINCT FROM created_at AT TIME ZONE 'UTC'");
  assert.deepEqual(off, []);
});

test("a guest can do nothing", async () => {
  for (const table of TABLES) await refused(GUEST, `SELECT * FROM ${table}`);
  await refused(GUEST, ADD_WINE);
  await refused(GUEST, "UPDATE wines SET price = 1");
  await refused(GUEST, "DELETE FROM wines");
  assert.equal((await rows(GUEST, "SELECT * FROM storage.objects")).length, 0);
  assert.equal((await as(GUEST, "DELETE FROM storage.objects")).affectedRows, 0);
  await refused(GUEST, "INSERT INTO storage.objects (bucket_id, name) VALUES ('wine-images', 'wines/x.png')");
});

test("a signed-in outsider sees and changes nothing", async () => {
  for (const table of TABLES) assert.equal((await rows(OUTSIDER, `SELECT * FROM ${table}`)).length, 0, table);
  await refused(OUTSIDER, ADD_WINE);
  await refused(OUTSIDER, RATE);
  assert.equal((await as(OUTSIDER, "UPDATE wines SET price = 1")).affectedRows, 0);
  assert.equal((await as(OUTSIDER, "UPDATE tastings SET score = 1")).affectedRows, 0);
  assert.equal((await rows(OUTSIDER, "SELECT * FROM storage.objects")).length, 0);
  await refused(OUTSIDER, "INSERT INTO storage.objects (bucket_id, name) VALUES ('wine-images', '1/x.jpg')");
});

test("nobody can make themselves a member", async () => {
  const join = `INSERT INTO cellar_members (cellar_id, user_id) VALUES ('${CELLAR}', '${user("c")}')`;
  for (const who of [GUEST, OUTSIDER, ANA]) {
    await refused(who, join);
    await refused(who, "UPDATE cellar_members SET role = 'owner'");
    await refused(who, "DELETE FROM cellar_members");
    await refused(who, "SELECT * FROM private.wines_before_tastings");
  }
});

test("a member reads the cellar, adds a wine and edits its details", async () => {
  assert.equal((await rows(ANA, "SELECT * FROM wines")).length, 2);
  assert.equal((await rows(ANA, "SELECT * FROM cellar_members")).length, 2);
  const [wine] = await rows(ANA, ADD_WINE);
  assert.deepEqual([wine.user_id, wine.added_by, wine.score, wine.saved_at, wine.bought_at !== null], [ANA.sub, ANA.email, null, null, true]);
  assert.equal((await as(BEN, `UPDATE wines SET region = 'Rueda' WHERE id = ${wine.id}`)).affectedRows, 1);
});

test("a member cannot rewrite ownership or other cellars", async () => {
  await refused(ANA, `UPDATE wines SET user_id = '${BEN.sub}'`);
  await refused(ANA, "UPDATE wines SET cellar_id = gen_random_uuid()");
  await refused(ANA, "UPDATE wines SET score = 10, liked = true");
  await refused(ANA, "UPDATE wines SET acidity = 1");
  await refused(ANA, "DELETE FROM wines");
  await refused(ANA, "INSERT INTO wines (cellar_id, wine_name) VALUES (gen_random_uuid(), 'Elsewhere')");
});

test("members share one set of ratings", async () => {
  const [added] = await rows(ANA, RATE);
  assert.equal(added.rater_id, ANA.sub);
  assert.equal((await as(BEN, `UPDATE tastings SET score = 7 WHERE id = ${added.id}`)).affectedRows, 1);
  assert.equal((await rows(ANA, `SELECT score FROM tastings WHERE id = ${added.id}`))[0].score, 7);
  await refused(ANA, `INSERT INTO tastings (wine_id, rater_id, score, liked) VALUES (1, '${BEN.sub}', 1, false)`);
  await refused(ANA, `UPDATE tastings SET rater_id = '${BEN.sub}'`);
  await refused(ANA, "UPDATE tastings SET wine_id = 2");
  assert.equal((await as(OUTSIDER, "DELETE FROM tastings")).affectedRows, 0);
  assert.equal((await as(BEN, `DELETE FROM tastings WHERE id = ${added.id}`)).affectedRows, 1);
});

test("a rating stays when the account that typed it is deleted", async () => {
  const count = async () => (await db.query("SELECT count(*)::int AS n FROM tastings")).rows[0].n;
  const before = await count();
  await db.query("DELETE FROM auth.users WHERE id = $1", [BEN.sub]);
  assert.equal(await count(), before);
});

test("a comparison points at an earlier rating in the same cellar", async () => {
  const [first] = await rows(ANA, RATE);
  const compare = (to, answer = "'better'") =>
    `INSERT INTO tastings (wine_id, score, liked, comparison, compared_to) VALUES (2, 8, true, ${answer}, ${to}) RETURNING *`;
  await db.exec(`RESET ROLE;
    INSERT INTO cellars (id, created_by) VALUES ('20000000-0000-0000-0000-000000000000', '${OUTSIDER.sub}');
    INSERT INTO wines (id, wine_name, user_id, cellar_id) VALUES (900, 'Elsewhere', '${OUTSIDER.sub}', '20000000-0000-0000-0000-000000000000');
    INSERT INTO tastings (wine_id, score, liked) VALUES (900, 5, true)`);
  const { rows: [other] } = await db.query("SELECT id FROM tastings WHERE wine_id = 900");
  await refused(ANA, compare(other.id));
  await refused(ANA, compare(9999));
  await refused(ANA, `UPDATE tastings SET comparison = 'same', compared_to = ${other.id} WHERE id = ${first.id}`);
  await refused(ANA, compare(first.id, "NULL"), /tastings_comparison_complete/);
  await refused(ANA, compare(first.id, "'nicer'"), /violates check constraint/);
  await refused(ANA, `UPDATE tastings SET comparison = 'same', compared_to = id WHERE id = ${first.id}`, /tastings_comparison_complete/);
  const [second] = await rows(BEN, compare(first.id));
  assert.equal((await as(ANA, `DELETE FROM tastings WHERE id = ${first.id}`)).affectedRows, 1);
  const [left] = await rows(ANA, `SELECT * FROM tastings WHERE id = ${second.id}`);
  assert.deepEqual([left.score, left.compared_to], [8, null]);
});

test("the API sees one link between ratings and wines", async () => {
  const { rows: links } = await db.query(
    "SELECT conname FROM pg_constraint WHERE contype = 'f' AND conrelid = 'public.tastings'::regclass AND confrelid = 'public.wines'::regclass",
  );
  assert.equal(links.length, 1);
});

test("saved and bought are shared, and buying again asks for a new rating", async () => {
  const [wine] = await rows(ANA, `INSERT INTO wines (cellar_id, wine_name, grape, saved_at, bought_at) VALUES ('${CELLAR}', 'Wish', 'Godello', 'now', NULL) RETURNING *`);
  assert.deepEqual([wine.grape, wine.bought_at, wine.saved_at !== null], ["Godello", null, true]);
  // Taken off the saved list without buying: not on the list to rate.
  await as(ANA, `UPDATE wines SET saved_at = NULL WHERE id = ${wine.id}`);
  assert.equal((await rows(ANA, `SELECT bought_at FROM wines WHERE id = ${wine.id}`))[0].bought_at, null);

  const change = `UPDATE wines SET saved_at = NULL, bought_at = 'now' WHERE id = ${wine.id}`;
  assert.equal((await as(OUTSIDER, change)).affectedRows, 0);
  await refused(GUEST, change);
  assert.equal((await as(BEN, change)).affectedRows, 1);

  // now() stands still inside a test's transaction, so times are written out.
  const buyAt = (when) => as(ANA, `UPDATE wines SET bought_at = '${when}' WHERE id = ${wine.id}`);
  const waiting = async () => (await rows(ANA, `
    SELECT 1 FROM wines w WHERE w.id = ${wine.id} AND w.bought_at > coalesce(
      (SELECT max(t.created_at) FROM tastings t WHERE t.wine_id = w.id), '-infinity')`)).length;
  assert.equal(await waiting(), 1);
  await rows(ANA, `INSERT INTO tastings (wine_id, score, liked) VALUES (${wine.id}, 7, true) RETURNING id`);
  await buyAt("2020-01-01");
  assert.equal(await waiting(), 0);
  await buyAt("2100-01-01");
  assert.equal(await waiting(), 1);
});

test("members can describe smell, taste and body, and nobody else can", async () => {
  const describe = "UPDATE wines SET smell = 'Lime', taste = 'Dry', body_style = 'Light' WHERE id = 1";
  assert.equal((await as(BEN, describe)).affectedRows, 1);
  assert.equal((await as(OUTSIDER, describe)).affectedRows, 0);
  await refused(GUEST, describe);
  await refused(ANA, "UPDATE wines SET body_style = 'Huge' WHERE id = 1", /check constraint/);
});

test("bad values are refused, missing values are not", async () => {
  const bad = /violates check constraint/;
  const wine = (column, value) => `UPDATE wines SET ${column} = ${value} WHERE id = 1`;
  await refused(ANA, wine("wine_color", "'Sparkling'"), bad);
  await refused(ANA, wine("sweetness", "'Off-Dry'"), bad);
  await refused(ANA, wine("price", "-1"), bad);
  await refused(ANA, wine("grape", "repeat('x', 301)"), bad);
  await refused(ANA, wine("vintage", "0"), bad);
  await refused(ANA, wine("photo_path", "'2/other.jpg'"), bad);
  await refused(ANA, "INSERT INTO tastings (wine_id, score, liked) VALUES (1, 11, true)", bad);
  await refused(ANA, "INSERT INTO tastings (wine_id, score, liked) VALUES (1, 'NaN', true)", bad);
  await refused(ANA, `INSERT INTO wines (cellar_id, wine_name, acidity) VALUES ('${CELLAR}', 'X', 0)`, bad);
  await refused(ANA, "INSERT INTO tastings (wine_id, liked) VALUES (1, true)", /null value/);
  assert.equal((await as(ANA, wine("sweetness", "NULL"))).affectedRows, 1);
});

test("one entry per wine, many tastings", async () => {
  await rows(ANA, ADD_WINE);
  await refused(BEN, ADD_WINE, /unique_cellar_wine_vintage/);
  const noVintage = `INSERT INTO wines (cellar_id, wine_name) VALUES ('${CELLAR}', 'NV')`;
  await rows(ANA, noVintage);
  await refused(BEN, noVintage, /unique_cellar_wine_vintage/);
  await rows(ANA, RATE);
  await rows(ANA, RATE);
  await rows(BEN, RATE);
});

test("photos are private to members and stay in a wine's folder", async () => {
  assert.equal((await db.query("SELECT public FROM storage.buckets WHERE id = 'wine-images'")).rows[0].public, false);
  assert.deepEqual((await rows(ANA, "SELECT name FROM storage.objects")).map((o) => o.name), ["1/photo.jpg"]);
  await as(ANA, "INSERT INTO storage.objects (bucket_id, name) VALUES ('wine-images', '2/new.jpg')");
  await refused(ANA, "INSERT INTO storage.objects (bucket_id, name) VALUES ('wine-images', '999/new.jpg')");
  await refused(ANA, "INSERT INTO storage.objects (bucket_id, name) VALUES ('wine-images', 'loose.jpg')");
  await refused(ANA, "INSERT INTO storage.objects (bucket_id, name) VALUES ('other', '1/new.jpg')");
  assert.equal((await as(BEN, "DELETE FROM storage.objects WHERE name = '2/new.jpg'")).affectedRows, 1);
});

test("each member gets 50 AI lookups a day, and nobody else gets any", async () => {
  const use = async (who) => (await rows(who, "SELECT use_lookup() AS ok"))[0].ok;
  await refused(GUEST, "SELECT use_lookup()");
  await refused(OUTSIDER, "SELECT use_lookup()", /Not a cellar member/);
  for (let n = 0; n < 50; n++) assert.equal(await use(ANA), true);
  assert.equal(await use(ANA), false);
  assert.equal(await use(BEN), true);
  await refused(ANA, "DELETE FROM private.lookups");
  await db.exec("RESET ROLE");
  await db.query("UPDATE private.lookups SET day = day - 1");
  assert.equal(await use(ANA), true);
});

test("unrelated storage policies survive", async () => {
  const { rows: kept } = await db.query("SELECT policyname FROM pg_policies WHERE policyname = 'unrelated_policy'");
  assert.equal(kept.length, 1);
});

test("the undo script lets the old app write again, for members only", async () => {
  const old = new PGlite();
  const now = db;
  try {
    db = old;
    await db.exec(read("before.sql"));
    await db.exec(MIGRATION);
    await db.exec(read("../undo_personal_ratings.sql"));
    await db.exec("BEGIN");
    const [wine] = await rows(ANA, `INSERT INTO wines (cellar_id, wine_name, vintage, score, liked) VALUES ('${CELLAR}', 'Old way', 0, 7, true) RETURNING *`);
    assert.equal((await as(BEN, `UPDATE wines SET score = 8 WHERE id = ${wine.id}`)).affectedRows, 1);
    assert.equal((await rows(OUTSIDER, "SELECT * FROM wines")).length, 0);
    await refused(GUEST, "SELECT * FROM wines");
    await db.exec("ROLLBACK");
  } finally {
    db = now;
  }
});

test("a second run stops and changes nothing", async () => {
  const fresh = new PGlite();
  await fresh.exec(read("before.sql"));
  await fresh.exec(MIGRATION);
  await assert.rejects(fresh.exec(MIGRATION), /already run/);
  await fresh.exec("ROLLBACK");
  assert.equal((await fresh.query("SELECT count(*)::int AS n FROM tastings")).rows[0].n, 2);
});
