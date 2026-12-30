// Runs after `next build`. The sign-in is kept in the browser, so each page may run only its own
// scripts and talk only to our database. Next writes inline scripts, which are allowed by hash.
import { createHash } from "node:crypto";
import { globSync, readFileSync, writeFileSync } from "node:fs";
import env from "@next/env";

env.loadEnvConfig(process.cwd());
const database = process.env.NEXT_PUBLIC_SUPABASE_URL ? new URL(process.env.NEXT_PUBLIC_SUPABASE_URL).origin : "";

for (const file of globSync("out/**/*.html")) {
  const html = readFileSync(file, "utf8");
  const inline = [...html.matchAll(/<script(?![^>]*\ssrc=)[^>]*>([\s\S]*?)<\/script>/g)];
  const hashes = inline.map(([, code]) => `'sha256-${createHash("sha256").update(code).digest("base64")}'`);
  const policy = [
    "default-src 'none'",
    `script-src 'self' ${[...new Set(hashes)].join(" ")}`,
    `connect-src 'self' ${database}`.trim(),
    "style-src 'self' 'unsafe-inline'",
    "font-src 'self'",
    "img-src 'self' blob: data:",
    "manifest-src 'self'",
    "base-uri 'none'",
    "form-action 'none'",
  ].join("; ");
  writeFileSync(file, html.replace("<head>", `<head><meta http-equiv="Content-Security-Policy" content="${policy}"/>`));
}
