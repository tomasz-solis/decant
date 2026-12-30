// Runs both exports on a throwaway Postgres, before and after personal_ratings.sql.
// See access.test.mjs for how to run it.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { join } from "node:path";
import { test } from "node:test";

const require = createRequire(join(process.env.PGLITE_DIR ?? process.cwd(), "x.js"));
const { PGlite } = require("@electric-sql/pglite");
const read = (name) => readFileSync(new URL(name, import.meta.url), "utf8");

test("both exports work before and after the move, and leak no account or old score", async () => {
  const db = new PGlite();
  await db.exec(read("before.sql"));
  for (const move of ["", read("../personal_ratings.sql")]) {
    await db.exec(move);
    // Proves that the exports only read.
    await db.exec("BEGIN READ ONLY");
    const [wines] = (await db.exec(read("../export_wines.sql"))).slice(-1);
    const [old] = (await db.exec(read("../export_old_ratings.sql"))).slice(-1);
    await db.exec("COMMIT");

    assert.equal(wines.rows.length, 2);
    assert.equal(wines.rows.find((row) => row.id === 2).vintage, null);
    assert.ok(!wines.fields.some(({ name }) => ["score", "liked", "notes"].includes(name)));
    assert.deepEqual(old.rows.map((row) => [row.id, row.rated_by, row.old_score]), [[1, "A", 8], [2, "B", 4]]);
    assert.doesNotMatch(JSON.stringify([wines.rows, old.rows]), /0000-0000|@/);
  }
});
