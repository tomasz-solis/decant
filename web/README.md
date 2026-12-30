# Decant web app

The replacement for the Streamlit app. Today it has three screens, Check, Rate and Cellar, and two ways to run. Without settings it shows made-up wines, and what you do lasts until you reload the page. With a Supabase address and key it asks you to sign in, then loads and saves your real cellar.

In the real cellar, Check looks for a typed name among your own wines first. A photo or an unknown name goes to the AI lookup, a small function that runs in Supabase and holds the OpenAI key. The AI searches the web for every lookup. The phone sends a smaller copy of the photo, without its location. The photo is not saved. You can correct what the AI filled in before you buy or save the wine, and correct any wine later on the Cellar screen.

## Try it on a phone

The phone and the computer must be on the same Wi-Fi. Run these from `web/`:

```powershell
npm run build
```

```powershell
..\.venv\Scripts\python.exe -m http.server 8597 -d out
```

Open `http://<computer's IPv4 address>:8597` on the phone. `ipconfig` shows the address. If Windows asks, allow Python on private networks only. Press Ctrl+C to stop.

## Use the real cellar

Do this only after the steps in [docs/DATABASE.md](../docs/DATABASE.md), because the key becomes public with the site.

1. Copy `.env.example` to `.env.local` and fill in the project address and the publishable (anon) key. Git ignores `.env.local`.
2. Run `npm run build`. It stops if the key is a secret one or a setting is missing.

The browser keeps you signed in on that device until you sign out. Supabase checks passwords and limits sign-in attempts. The build limits each page to its own scripts and to your database address.

## Put it online

Cloudflare serves the finished files, on the free plan. You publish from this computer, so nothing has to be on GitHub. Allow 10 minutes the first time. Run these from `web/`:

1. Sign in. Your browser opens and asks you to allow Wrangler, Cloudflare's own tool. The first run also asks to download it.

   ```powershell
   npx wrangler@4.177.0 login
   ```

2. Build and publish.

   ```powershell
   npm run deploy
   ```

3. Open the address it prints, `https://decant.<your subdomain>.workers.dev`, on your phone. Add it to the home screen from the browser's menu.

Without `.env.local` this publishes the made-up wines, which is a safe way to try the app on a phone. For the real cellar, follow "Use the real cellar" above, then run step 2 again. Every later change is also step 2.

Anyone with the address can open the sign-in page. Only members of the cellar can read it. Search engines are asked not to list it.

To go back, open the Worker `decant` in Cloudflare, then Deployments, and roll back to an earlier version. To take the site offline, delete the Worker. Neither touches the cellar.

To check the site the way Cloudflare serves it, without signing in or publishing, build it and run `npx wrangler@4.177.0 dev`. It prints a local address.

## Work on it

| Command | What it does |
|---|---|
| `npm ci` | Installs the pinned packages |
| `npm run dev` | Runs it on this computer with live updates |
| `npm test` | Tests how wines are matched, bought, saved, rated, searched and looked up |
| `npm run test:local` | Tests loading and saving on a throwaway database. See below |
| `npm run lint` and `npm run typecheck` | Check the code |

| File | What it holds |
|---|---|
| `app/Check.tsx`, `app/rate/Rate.tsx`, `app/cellar/Cellar.tsx` | The three screens |
| `app/match.ts` | Finds a wine you had, or your closest bottles |
| `app/changes.ts` | What buying, saving and rating change, and how the lists are built |
| `app/expect.ts` | The expected score, and how it learns from the difference with your real score |
| `app/crowd.json` | What drinkers in general think of each age, ageing style, place and grape. Made by `scripts/tune_expected_score.py` from X-Wines (CC0) |
| `app/Store.tsx` | Who is signed in, and the cellar the screens share |
| `app/db.ts` | Every read and write in Supabase |
| `app/lookUp.ts` | Shrinks the photo and calls the AI lookup |
| `app/WineForm.tsx` | The form that corrects a wine, used by Check and Cellar |
| `../supabase/functions/look-up/index.ts` | The AI lookup itself |
| `app/sample.ts` | Made-up data, shown when no database is set |
| `wrangler.jsonc`, `public/_headers` | How Cloudflare serves the site |

## Test on a throwaway database

This runs real Postgres and PostgREST on this computer, with `sql/personal_ratings.sql` and `sql/tasting_notes.sql`, made-up people and a pretend OpenAI. It never touches Supabase and costs nothing. It needs two downloads outside the repo:

1. `npm install --prefix <folder> embedded-postgres@17.12.0-beta.19`
2. `postgrest.exe` 16.8 from the [PostgREST releases](https://github.com/PostgREST/postgrest/releases/tag/v16.8). Version 18.0 for Windows lacks a file and does not start.

Then run it from `web/`:

```powershell
$env:EMBEDDED_POSTGRES = "<folder>"; $env:POSTGREST = "<path to postgrest.exe>"; npm run test:local
```

`node test/local/supabase.mjs` keeps the database running, so you can build the app against it. The address, key, people and password are in that file.
