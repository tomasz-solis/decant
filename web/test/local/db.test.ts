// The app's own database code against a real Postgres and PostgREST. See README.md for how to run it.
import assert from "node:assert/strict";
import { after, before, test } from "node:test";
import { createClient, type SupabaseClient } from "@supabase/supabase-js";
import { buy, correct, load, rate, save, setDates, Shown } from "../../app/db.ts";
import type { Rating, Wine } from "../../app/match.ts";
import { lookUp } from "../../app/lookUp.ts";
import { ai, KEY, PASSWORD, start, URL_ } from "./supabase.mjs";

const wine: Wine = {
  name: "Brétema Albariño", producer: "Pazo Brétema", vintage: null, color: "White", region: "Rías Baixas", grape: "Albariño",
};
const good: Rating = { score: 8.5, liked: true, date: "2026-12-29", tags: ["Fresh"] };

let local: Awaited<ReturnType<typeof start>>;
let ana: SupabaseClient, ben: SupabaseClient, outsider: SupabaseClient;
const ids = new Map<SupabaseClient, string>();
const see = (who: SupabaseClient) => load(who, ids.get(who)!);
const find = async (who: SupabaseClient, name = wine.name) => (await see(who)).cellar.find((one) => one.name === name)!;

async function signedIn(email: string) {
  const sb = createClient(URL_, KEY, { auth: { persistSession: false, autoRefreshToken: false } });
  const { data, error } = await sb.auth.signInWithPassword({ email, password: PASSWORD });
  assert.equal(error, null);
  ids.set(sb, data.user!.id);
  return sb;
}

before(async () => {
  local = await start();
  ana = await signedIn("ana@example.com");
  ben = await signedIn("ben@example.com");
  outsider = await signedIn("outsider@example.com");
});
after(() => local?.stop());

test("both members see the scores from before, and those wines do not wait", async () => {
  for (const who of [ana, ben]) {
    const { cellar } = await see(who);
    assert.deepEqual(cellar.map((one) => [one.name, one.rating?.score, one.rating?.liked, one.waits]), [
      ["Alpha", 8, true, false],
      ["Beta", 4, false, false],
    ]);
  }
});

test("save, buy and undo", async () => {
  const undoSave = await save(ana, wine, await see(ana));
  let bottle = await find(ben);
  assert.deepEqual([bottle.saved, bottle.waits, bottle.grape], [true, false, "Albariño"]);
  const undoBuy = await buy(ben, wine, await see(ben));
  bottle = await find(ana);
  assert.deepEqual([bottle.saved, bottle.waits], [false, true]);
  await undoBuy();
  assert.deepEqual([(await find(ana)).saved, (await find(ana)).waits], [true, false]);
  await undoSave();
  assert.deepEqual([(await find(ana)).saved, (await find(ana)).waits], [false, false]);
  await buy(ana, wine, await see(ana));
  assert.equal((await see(ana)).cellar.filter((one) => one.name === wine.name).length, 1);
});

test("rate, change it, compare, buy again and rate again", async () => {
  await rate(ana, await find(ana, "Alpha"), { ...good, score: 6 }, (await see(ana)).cellar);
  const alpha = await find(ana, "Alpha");
  const compared = { id: alpha.id, result: "better" as const };
  await rate(ana, await find(ana), { ...good, compared }, (await see(ana)).cellar);
  let bottle = await find(ana);
  assert.deepEqual(bottle.rating, { ...good, compared, tastingId: bottle.rating!.tastingId, at: bottle.rating!.at });
  assert.equal(bottle.waits, false);

  await rate(ben, bottle, { ...good, score: 4, liked: false }, (await see(ana)).cellar);
  const changed = await find(ana);
  assert.deepEqual([changed.rating!.score, changed.rating!.tastingId, changed.rating!.compared], [4, bottle.rating!.tastingId, undefined]);

  await buy(ben, wine, await see(ben));
  bottle = await find(ana);
  assert.equal(bottle.waits, true);
  await rate(ana, bottle, { ...good, score: 9 }, (await see(ana)).cellar);
  const { rows } = await local.db.query("SELECT score FROM tastings WHERE wine_id = $1 ORDER BY id", [bottle.id]);
  assert.deepEqual(rows.map((row: { score: number }) => row.score), [4, 9]);
});

test("a name that is taken, and a change the rules block, are both reported", async () => {
  const loaded = await see(ana);
  await assert.rejects(buy(ana, { ...wine, producer: "Someone Else" }, loaded), Shown);
  const alpha = loaded.cellar[0]!;
  await assert.rejects(see(outsider), Shown);
  await assert.rejects(setDates(outsider, alpha.id, { saved_at: "now" }), /not saved/);
  await assert.rejects(rate(outsider, alpha, good, []));
  await assert.rejects(save(outsider, { ...wine, name: "Intruder" }, loaded));
});

test("a member can correct a wine for both, and an outsider cannot", async () => {
  const fixed: Wine = { ...wine, name: "Brétema Vieja", vintage: 2020, color: "Orange", region: "", grape: null,
    smell: "Lime", taste: "Dry", body: "Full" };
  const { id, rating } = await find(ana);
  await correct(ben, id, fixed);
  const seen = await find(ana, fixed.name);
  assert.deepEqual([seen.id, seen.vintage, seen.color, seen.region, seen.grape], [id, 2020, "Orange", "", null]);
  assert.deepEqual([seen.smell, seen.taste, seen.body], ["Lime", "Dry", "Full"]);
  assert.deepEqual(seen.rating, rating);
  await assert.rejects(correct(ana, id, { ...fixed, name: "Alpha" }), Shown);
  await assert.rejects(correct(outsider, id, wine), /not saved/);
  await correct(ana, id, wine);
});

test("members can look a wine up, outsiders and guests cannot, and the limit holds", async () => {
  const query = { name: "costa neboa 2022" };
  const answered = await lookUp(ana, query);
  assert.deepEqual([answered?.name, answered?.vintage, answered?.grape], ["Costa Néboa", 2022, "Loureiro"]);
  assert.equal(ai.sent.length, 1);
  await assert.rejects(lookUp(outsider, query), /does not belong/);
  const guest = createClient(URL_, KEY, { auth: { persistSession: false } });
  await assert.rejects(lookUp(guest, query), /sign in again/);
  await local.db.query("UPDATE private.lookups SET used = 50");
  await assert.rejects(lookUp(ana, query), /today's 50/);
  assert.equal(ai.sent.length, 1); // OpenAI was never asked for the refused ones.
});

test("a guest reads nothing", async () => {
  const guest = createClient(URL_, KEY, { auth: { persistSession: false } });
  for (const table of ["wines", "tastings", "cellars", "cellar_members"]) {
    const { data, error } = await guest.from(table).select("*");
    assert.equal(data, null);
    assert.equal(error!.code, "42501");
  }
});
