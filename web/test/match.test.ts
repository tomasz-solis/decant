import assert from "node:assert/strict";
import { test } from "node:test";
import { buy } from "../app/changes.ts";
import { closest, hadBefore, title, words, type Bottle, type Wine } from "../app/match.ts";
import { CELLAR, SHOP } from "../app/sample.ts";

const [had, otherYear, fresh, unrated, nothing] = SHOP as [Wine, Wine, Wine, Wine, Wine];

test("accents, years and common label words do not change a wine's identity", () => {
  assert.deepEqual(words("Château Brétema Reserva 2021"), words("bretema"));
});

test("a wine you had is found, and the same year wins over another year", () => {
  const older: Bottle = { ...CELLAR[0]!, vintage: 2018 };
  assert.equal(hadBefore(had, [older, ...CELLAR])?.vintage, 2022);
  assert.equal(hadBefore(otherYear, CELLAR)?.vintage, 2019);
  assert.equal(hadBefore({ ...had, vintage: null }, CELLAR)?.name, had.name);
  assert.equal(hadBefore(unrated, CELLAR)?.rating, null);
});

test("a wine without a year finds the bottle without one, so buying it again adds nothing", () => {
  const undated: Bottle = { ...CELLAR[0]!, id: 90, vintage: null };
  const cellar = [...CELLAR, undated];
  assert.equal(hadBefore({ ...had, vintage: null }, cellar), undated);
  assert.equal(buy({ ...had, vintage: null }, cellar).length, cellar.length);
});

test("another producer's wine, or the red of a white, is not the same wine", () => {
  assert.equal(hadBefore(fresh, CELLAR), null);
  assert.equal(hadBefore({ ...had, color: "Red" }, CELLAR), null);
});

test("closest bottles are yours, rated, of the same colour, nearest first and three at most", () => {
  assert.deepEqual(
    closest(fresh, CELLAR).map((close) => [close.bottle.name, close.shared]),
    [
      ["Brétema Albariño", ["grape", "region"]],
      ["Luarmar Albariño", ["grape", "region"]],
      ["Costa Néboa", ["region"]],
    ],
  );
  assert.equal(closest(fresh, [...CELLAR, ...CELLAR]).length, 3);
  assert.deepEqual(closest(fresh, CELLAR.map((bottle) => ({ ...bottle, rating: null }))), []);
  assert.deepEqual(closest(nothing, CELLAR), []);
});

test("an unknown grape never counts as a shared one", () => {
  const blank = CELLAR.map((bottle) => ({ ...bottle, grape: null, region: "" }));
  assert.deepEqual(closest({ ...fresh, grape: null, region: "" }, blank), []);
});

test("a name with the producer in it is the same wine as one without", () => {
  const full = { ...CELLAR[0]!, name: "Pazo Brétema Albariño", producer: "Pazo Brétema" };
  assert.equal(hadBefore({ ...had, name: "Albariño", producer: "Pazo de Brétema" }, [full]), full);
  assert.equal(hadBefore({ ...had, name: "Loureiro Joven", producer: "Pazo Brétema" }, [full]), null);
});

test("a short and a full producer name match, and IGT or DOCa does not split a region", () => {
  const short = { ...CELLAR[0]!, name: "Brétema Albariño", producer: "Brétema", region: "Toscana", grape: null };
  const full = { ...had, name: "Brétema Albariño", producer: "Herederos del Pazo de Brétema", region: "Toscana IGT", grape: null };
  assert.equal(hadBefore(full, [short]), short);
  assert.equal(hadBefore({ ...full, producer: "Viña Néboa" }, [short]), null);
  assert.deepEqual(closest(full, [short])[0]?.shared, ["producer", "region"]);
});

test("a wine with no producer is still recognised", () => {
  const bare = { ...CELLAR[0]!, id: 90, producer: "" };
  assert.equal(hadBefore({ ...bare, id: 91 }, [bare]), bare);
  assert.equal(hadBefore({ ...bare, id: 91, name: "Luarmar" }, [bare]), null);
  // Picked from the cellar: itself, even when another bottle has the same name and year.
  assert.equal(hadBefore(bare, [{ ...bare, id: 89 }, bare]), bare);
});

test("the year shows once, also when the name contains it", () => {
  assert.equal(title({ ...had, name: "Alpha", vintage: 2022 }), "Alpha 2022");
  assert.equal(title({ ...had, name: "Alpha 2022", vintage: 2022 }), "Alpha 2022");
  assert.equal(title({ ...had, name: "Alpha", vintage: null }), "Alpha");
});
