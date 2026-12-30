/**
 * Stops a build that would publish a secret key or has only half its settings.
 * @param {Record<string, string | undefined>} settings
 */
export function checkEnv({ NEXT_PUBLIC_SUPABASE_URL: url, NEXT_PUBLIC_SUPABASE_KEY: key }) {
  if (!url && !key) return;
  if (!url || !key) throw new Error("Set both NEXT_PUBLIC_SUPABASE_URL and NEXT_PUBLIC_SUPABASE_KEY, or neither.");
  let role;
  try {
    role = JSON.parse(Buffer.from(key.split(".")[1] ?? "", "base64url").toString()).role;
  } catch {
    // Newer keys are not tokens.
  }
  if (key.startsWith("sb_secret_") || (role && role !== "anon")) {
    throw new Error("NEXT_PUBLIC_SUPABASE_KEY is a secret key. Use the publishable (anon) key.");
  }
  const { protocol, hostname, pathname } = new URL(url);
  if (pathname !== "/") throw new Error("NEXT_PUBLIC_SUPABASE_URL must end at .supabase.co, with no path after it.");
  if (protocol !== "https:" && hostname !== "localhost") {
    throw new Error("NEXT_PUBLIC_SUPABASE_URL must start with https.");
  }
}
