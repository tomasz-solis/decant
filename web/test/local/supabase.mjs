/**
 * A throwaway Supabase on this computer: real Postgres with the files in sql/, real PostgREST, and a
 * small stand-in for the sign-in server. Run it directly to try the app against it (see README.md).
 *
 * Set EMBEDDED_POSTGRES to a folder with the npm package embedded-postgres, and POSTGREST to the program.
 */
import { spawn } from "node:child_process";
import { createHmac } from "node:crypto";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { createServer, request } from "node:http";
import { tmpdir } from "node:os";
import { delimiter, join } from "node:path";
import { pathToFileURL } from "node:url";
import { handle } from "../../../supabase/functions/look-up/index.ts";

const [PG, REST, PORT] = [54329, 54330, 54331];
const SECRET = "only-for-the-local-test-database-0000";
export const URL_ = `http://localhost:${PORT}`;
export const KEY = "sb_publishable_local";
export const PASSWORD = "local-test-only";
const PEOPLE = { "ana@example.com": "a", "ben@example.com": "b", "outsider@example.com": "c" };

const read = (name) => readFileSync(new URL(`../../../sql/${name}`, import.meta.url), "utf8");
const part = (value) => Buffer.from(JSON.stringify(value)).toString("base64url");

function session(email) {
  const user = { id: `00000000-0000-0000-0000-00000000000${PEOPLE[email]}`, aud: "authenticated", role: "authenticated", email };
  const now = Math.floor(Date.now() / 1000);
  const body = `${part({ alg: "HS256", typ: "JWT" })}.${part({ sub: user.id, email, role: user.role, aud: user.aud, iat: now, exp: now + 3600 })}`;
  const access_token = `${body}.${createHmac("sha256", SECRET).update(body).digest("base64url")}`;
  return { access_token, token_type: "bearer", expires_in: 3600, expires_at: now + 3600, refresh_token: email, user };
}

async function signIn(req, res) {
  let text = "";
  for await (const chunk of req) text += chunk;
  const reply = (status, body) => res.writeHead(status, { "content-type": "application/json" }).end(JSON.stringify(body));
  if (req.url.startsWith("/auth/v1/logout")) return res.writeHead(204).end();
  if (!req.url.startsWith("/auth/v1/token")) return reply(404, { message: "Not part of the stand-in" });
  const { email, password, refresh_token } = JSON.parse(text);
  if (refresh_token in PEOPLE) return reply(200, session(refresh_token));
  if (email in PEOPLE && password === PASSWORD) return reply(200, session(email));
  return reply(400, { code: 400, error_code: "invalid_credentials", msg: "Invalid login credentials" });
}

/** What the pretend OpenAI answers, and what it was sent. No test calls the real one. */
export const ai = {
  wine: { found: true, name: "Costa Néboa", producer: "Viña Néboa", vintage: 2022, color: "White", region: "Rías Baixas", grape: "Loureiro" },
  sent: [],
};
const pretendFetch = async (url, init) => {
  if (!String(url).startsWith("https://api.openai.com/")) return fetch(url, init);
  ai.sent.push(JSON.parse(init.body));
  return Response.json({
    status: "completed",
    output: [{ type: "message", content: [{ type: "output_text", text: JSON.stringify(ai.wine) }] }],
  });
};

async function runFunction(req, res) {
  const chunks = [];
  for await (const chunk of req) chunks.push(chunk);
  const answer = await handle(
    new Request(URL_ + req.url, { method: req.method, headers: req.headers, body: Buffer.concat(chunks) }),
    { databaseUrl: URL_, openaiKey: "pretend", fetch: pretendFetch },
  );
  res.writeHead(answer.status, Object.fromEntries(answer.headers)).end(await answer.text());
}

export async function start() {
  const { default: Postgres } = await import(
    pathToFileURL(join(process.env.EMBEDDED_POSTGRES, "node_modules/embedded-postgres/dist/index.js")).href
  );
  const databaseDir = mkdtempSync(join(tmpdir(), "decant-pg-"));
  const pg = new Postgres({
    databaseDir, port: PG, user: "postgres", password: "postgres", persistent: true,
    initdbFlags: ["--encoding=UTF8", "--locale=C"], onLog: () => {}, onError: () => {},
  });
  await pg.initialise();
  await pg.start();
  const db = pg.getPgClient();
  await db.connect();
  await db.query(read("test/before.sql"));
  await db.query(read("personal_ratings.sql"));
  await db.query(read("tasting_notes.sql"));

  // On Windows PostgREST needs libpq.dll, which comes with Postgres.
  const libpq = join(process.env.EMBEDDED_POSTGRES, "node_modules/@embedded-postgres/windows-x64/native/bin");
  const env = { ...process.env };
  // Windows may call it Path, and two spellings would clash.
  delete env.Path;
  env.PATH = [libpq, process.env.PATH].join(delimiter);
  const rest = spawn(process.env.POSTGREST, [], {
    env: {
      ...env, PGRST_DB_URI: `postgres://postgres:postgres@127.0.0.1:${PG}/postgres`, PGRST_DB_SCHEMAS: "public",
      PGRST_DB_ANON_ROLE: "anon", PGRST_JWT_SECRET: SECRET, PGRST_SERVER_PORT: String(REST), PGRST_SERVER_HOST: "127.0.0.1",
    },
    stdio: ["ignore", "ignore", "pipe"],
  });
  let log = "";
  rest.stderr.on("data", (data) => (log += data));
  rest.on("error", (error) => (log += error));
  rest.on("exit", (code) => (log += `It stopped with code ${code}.`));

  const proxy = createServer((req, res) => {
    res.setHeader("access-control-allow-origin", "*");
    res.setHeader("access-control-allow-headers", req.headers["access-control-request-headers"] ?? "*");
    res.setHeader("access-control-allow-methods", "GET, POST, PATCH, DELETE");
    if (req.method === "OPTIONS") return res.writeHead(204).end();
    if (req.url === "/functions/v1/look-up") return void runFunction(req, res);
    if (!req.url.startsWith("/rest/v1/")) return void signIn(req, res);
    const headers = { ...req.headers };
    // Supabase treats the public key on its own as a guest.
    if (headers.authorization === `Bearer ${KEY}`) delete headers.authorization;
    const up = request({ host: "127.0.0.1", port: REST, path: req.url.slice(8), method: req.method, headers }, (answer) => {
      delete answer.headers["access-control-allow-origin"];
      res.writeHead(answer.statusCode, answer.headers);
      answer.pipe(res);
    });
    up.on("error", () => res.writeHead(502).end());
    req.pipe(up);
  });
  await new Promise((done) => proxy.listen(PORT, "127.0.0.1", done));

  const stop = async () => {
    proxy.closeAllConnections();
    proxy.close();
    rest.kill();
    await db.end();
    await pg.stop();
    rmSync(databaseDir, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 });
  };
  for (let tries = 0; ; tries++) {
    const ready = await fetch(`http://127.0.0.1:${REST}/cellars`).then((answer) => answer.status === 401, () => false);
    if (ready) return { db, stop };
    if (tries > 50 || rest.exitCode !== null) {
      await stop();
      throw new Error(`PostgREST did not start.\n${log}`);
    }
    await new Promise((done) => setTimeout(done, 200));
  }
}

if (import.meta.main) {
  await start();
  console.log(`Ready at ${URL_}`);
}
