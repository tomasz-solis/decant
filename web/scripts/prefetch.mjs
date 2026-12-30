// Runs after `next build`. On Windows, Next writes the files that load a screen ahead of time as
// rate/__next.rate/__PAGE__.txt, but the app asks for rate/__next.rate.__PAGE__.txt. Elsewhere this does nothing.
import { globSync, renameSync, rmSync } from "node:fs";

const files = globSync("out/**/__next.*/**/*.txt").map((file) => file.replaceAll("\\", "/"));
for (const file of files) {
  const start = file.indexOf("/__next.") + 1;
  renameSync(file, file.slice(0, start) + file.slice(start).replaceAll("/", "."));
}
for (const folder of globSync("out/**/__next.*/")) rmSync(folder, { recursive: true });
