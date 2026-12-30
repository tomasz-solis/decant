# Database

Supabase holds one cellar with its members, wines and ratings. The structure is the live one plus [sql/personal_ratings.sql](../sql/personal_ratings.sql) and [sql/tasting_notes.sql](../sql/tasting_notes.sql).

| Table | Holds | Who can change it |
|---|---|---|
| `cellars`, `cellar_members` | The cellar and who belongs to it | Nobody through the app. Use the Supabase dashboard |
| `wines` | Facts about a bottle, and when you saved or bought it. Shared by both of you | Any member can add and edit |
| `tastings` | One rating of one wine, given together, and how it compared with an earlier one. The newest counts | Any member can add, edit and remove |

Guests and signed-in people who are not members can read and change nothing. Photos sit in the private `wine-images` bucket, in a folder per wine, and follow the same rule.

## Move the live database

Allow 20 minutes. The version of the app that is online now stops working at step 3 and works again after step 4, so do them together.

1. In Supabase Auth settings, turn off public sign-up. Check that Users lists only the two of you.
2. Make a backup you can open yourself: in the Table Editor, export `wines` as CSV and keep it out of git.
3. In the SQL editor, run `SHOW server_version;`. It must say 15 or higher. If it is lower, stop here: the update would fail and change nothing. Then run all of [sql/personal_ratings.sql](../sql/personal_ratings.sql). If any part fails, nothing changes. The last result should show 40 and 40 (or your current number of wines) and 0 leftover policies.
4. Deploy this version of the app, then sign in and save a rating.
5. Upload the photos that are in the repo. It asks for your Decant sign-in:

   ```bash
   python scripts/migrate_images_to_supabase.py
   ```

After this, both of you see all your scores as before, and no wine asks for a new one.

The update also adds the grape, the comparison, and the saved and bought dates. Only the new web app will use them. They start empty, so similar bottles match on producer and region until a grape is filled in.

A wine is on your list to rate if it was bought and nobody has rated it since. Every wine you have now counts as bought on the day it was added. A wine that is only saved for later has no bought date, so it stays off the list.

## Add smell, taste and body

Allow 5 minutes. Keep this order, because the new app cannot load the cellar without the new columns.

1. In the SQL editor, run all of [sql/tasting_notes.sql](../sql/tasting_notes.sql).
2. In Edge Functions, replace the code of `look-up` with [supabase/functions/look-up/index.ts](../supabase/functions/look-up/index.ts) and deploy.
3. Publish the web app.

A wine you look up after this comes with its smell, taste and body. They say how the wine usually is, in the AI's words. When it finds no description of the wine, it goes by the grape, region and winemaking. You can correct them like any other detail. The expected score does not use them.

## Set up the AI lookup

Allow 10 minutes, after the steps above. Only the new web app uses it.

1. In OpenAI, set a monthly budget for the project whose key you will use.
2. In Supabase, open Edge Functions, then Secrets. Add `OPENAI_API_KEY`.
3. Choose Deploy a new function, then Via Editor. Name it `look-up`, replace the code with [supabase/functions/look-up/index.ts](../supabase/functions/look-up/index.ts) and deploy. Leave the JWT check on.

Each member gets 50 lookups a day, counted in `private.lookups`. A failed lookup counts too. Every lookup searches the web. In a test of 15 photos on 2026-12-30 one lookup cost 1.7 US cents, so two people at the limit would cost about $1.70 a day. Three typed names cost the same. To change the limit, change the number in `public.use_lookup()`, and in the message in `web/app/lookUp.ts`.

The function sends OpenAI the photo or the typed name, and nothing about you or your ratings. OpenAI uses what it reads there to search the web.

## Go back

Run [sql/undo_personal_ratings.sql](../sql/undo_personal_ratings.sql) and deploy the previous version of the app. Nothing is deleted. The old app will show the scores from before the move, and only to members. Ratings made since the move stay in `tastings`.

The migration also keeps a full copy of the old table in `private.wines_before_tastings`.

## Test the access rules

The test runs both migrations on a throwaway Postgres and tries each action as a guest, an outsider and a member. It needs Node and downloads one package:

```bash
npm install --prefix /tmp/pg @electric-sql/pglite
PGLITE_DIR=/tmp/pg node --test sql/test/access.test.mjs
```

[sql/test/before.sql](../sql/test/before.sql) is the live structure from 2026-12-29 with made-up data. If the live database changes, export it again with [sql/export_schema.sql](../sql/export_schema.sql). Keep the export out of git, because it contains account ids.
