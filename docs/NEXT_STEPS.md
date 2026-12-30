# Next steps for Decant

Council audit of commit 623fa61, 2026-12-29. Three auditors reviewed the repo separately, then reviewed each other's findings. The code for steps 1 and 2 is done. What is left of them happens in Supabase: turn off public sign-up, then follow [DATABASE.md](DATABASE.md).

## The answer

Decant scores 33 out of 100 today. It is a good wine diary, but its match score does not predict what you like. Remove the score, collect clean ratings, move to a phone-first web app, and bring a score back only when it proves itself.

## Why it recommends average wines

The match score was tested on the live cellar (40 wines, 25 liked). Each wine was scored by an engine trained on the other 39.

| Check | Result |
|---|---|
| Ranking liked above not liked (0.50 is a coin flip) | 0.44, 90% interval 0.27 to 0.59 |
| Wines rated "Strong Match" | 35 of 40 |
| "Strong Match" wines that were liked | 22 of 35 (63%), the same as liking everything (25 of 40) |
| Match for the average red | 99.7% |
| Match for the average white | 99.5% |

There are four causes:

1. The score compares a wine with the average of all colours, so it mostly detects that a red is red (`palate_engine.py:109-119`, `239-265`).
2. Your 1-10 rating is never used. Only liked or not liked counts.
3. The form fills in the rating for you. The slider starts at the AI's own score and "Did you like it?" turns on when the app predicts a match (`tab_add_wine.py:493-528`). Saving without touching them teaches the app its own guess.
4. The five flavour numbers are AI guesses from the label or name, and your taste profile is included in the prompt that makes them.

Better maths alone does not fix it. Two alternatives looked strong on the 15 bundled wines and fell back on the full 40:

| Method | 15 wines | 40 wines |
|---|---:|---:|
| Current engine | 0.50 | 0.44 |
| Compare within the same colour | 0.80 | 0.51 |
| Regression on the 1-10 score | 0.71 | 0.53 |

You gave the 40 scores together and stand by them. There are too few to prove an idea, but enough to rule one out.

## Step 1: stop the damage in the current app

| Fix | Done when |
|---|---|
| Turn off public sign-up in Supabase and review existing users | The auth settings report `disable_signup: true` |
| Start every rating blank, and allow "save for later" without one | Saving untouched stores no score and no like |
| Remove the percentage, the verdict and "Why you'll like it" | The screen shows only "you've had this" and the wine's details |
| Take your taste profile out of both extraction prompts | Neither prompt contains past wines |
| Key gallery edit fields by wine id, not grid position | Filtering and then editing changes only the chosen wine |
| Key photo state by file content | Two photos named `image.jpg` give two results |
| Remove the false "data will reset" banner, and never score against sample data after a database error | A database error shows an error |

## Step 2: change the data model

1. Back up the live table and export its real schema and policies with `sql/export_schema.sql`.
2. Add a `tastings` table: wine, date, score, liked and reason tags. The app makes no guess today, so add columns for the guess and its version when a score returns. You give one score together, and the table allows a second tasting of the same wine.
3. Add a `cellar_members` table that the browser cannot write to, and make every policy check it. Remove older policies, because one loose policy overrides the strict ones.
4. Add database limits for score range, colour and sweetness. Keep missing values empty instead of turning them into 0 or "not liked".
5. Move photos from local disk to a private Supabase bucket, keyed by wine id.
6. Copy the 40 existing scores, so both of you see them.

Done when tests show that a stranger, a signed-in non-member and a member can each do only what they should.

## Step 3: replace Streamlit

Yes, a full rewrite is possible, and the phone layout justifies it. At 375 px wide the tabs start 1,130 px down on an 812 px screen, and the gallery is about 32,400 px tall.

| Option | For | Against |
|---|---|---|
| **Next.js static site, Supabase, one Edge Function (chosen)** | Fast on a phone, camera and home-screen icon, no server to run, same build and hosting as `trackside-labs/site` | Moves the app code to TypeScript. The Supabase key becomes public, so step 2 must land first |
| FastAPI with HTMX | Keeps Python, fewer security changes | Needs a running Python host. Better only if a Python model must run on each request |
| Keep Streamlit, restyle it | No migration | 1,712 lines of CSS already fight the framework, and login is lost when the session ends |

The Edge Function holds the OpenAI key, checks that the caller is a member, caps image size and daily use, and validates the reply. `trackside-labs/site` proves the build and hosting only. It has no login or database calls to copy.

All three screens exist in [web/](../web/README.md), with sign-in, loading, saving and the AI lookup. These passed on a local copy of the database with a pretend AI, not on the live one. The real AI then answered four test lookups (three names and one small product picture) for 0.2 US cents in total. It has not read a photo taken with a phone yet. It gave a wrong region for one wine, so both of you can now correct a wine's details.

On 2026-12-30 three options read the 15 bottle pictures in `data/wine_images/`. The answer key was set from the labels, shops and importers before the run. It has 57 facts: name, producer, region, and the grape where a source was found. The run cost 30 US cents.

| Option | Right | Wrong | Blank | Typical time | Cost per photo |
|---|---|---|---|---|---|
| gpt-5.4-mini | 44 | 9 | 4 | 1.4 s | 0.06 cents |
| gpt-5.4 | 50 | 4 | 3 | 1.7 s | 0.19 cents |
| gpt-5.4-mini with web search, in use now | 57 | 0 | 0 | 2.9 s | 1.7 cents |

All three got the colour right and none invented a year. The pictures are clean product shots, so this does not show how well a label is read in a shop. Typed names were not compared. Afterwards the final version answered three typed names and one photo for 6.8 US cents. It gave Tignanello as Chianti Classico, though it is sold as Toscana. The instruction for the region was then changed, and the real AI answered "Toscana IGT" and "Rioja" for the two wines it was tried on.

Matching was checked with the 15 answers against `data/history.csv`. It recognised 9 as wines already saved, up from 6 before short and full producer names were matched. The other 6 have a different name or producer in the file than on the label or in the answer, such as "Camino a Padron" for Camino a Pardos.

After the setup in [DATABASE.md](DATABASE.md), publish the web app with [Put it online](../web/README.md#put-it-online). The version with made-up wines has been on Cloudflare since 2026-12-30. The real cellar is connected since the same day.

Build three screens:

| Screen | What it does |
|---|---|
| Check | Photo or name. Shows "You had this: 8/10", or up to three of your own closest bottles with their ratings, then Buy, Skip or Save for later |
| Rate | Takes about 10 seconds: a blank score, one tap for "better than your last similar bottle?", and optional reason tags such as too sour or great value |
| Cellar | A compact list with search, a person switch and a "to rate" list |

Run both apps on a copy first, make Streamlit read-only for the switch, compare row counts, then delete `app.py`, `src/decant/ui/` and the cosine engine. Do not spend time polishing them. About 3,200 lines of old scripts, `database.py` and `auth.py` can go as well, once the schema is exported.

Done when both of you can check, save and rate a wine on your own phones without help. After that, more users can each get their own cellar and invite others to it.

## Step 4: make learning feel fast

- Match similar bottles on taste, making, age and origin, as planned in [SIMILARITY.md](SIMILARITY.md). Today the app uses only colour, region, producer and grape.
- Ask for one comparison per tasting. Ten of the 40 wines share the top score of 9, so the 1-10 scale cannot separate your favourites.
- Show what each rating changed, for example "Rías Baixas: 4 of 5 liked".
- Let each person add remembered wines, including ones they disliked. Keep these out of accuracy tests.
- Save a hidden guess before each tasting and reveal it after the rating. This builds an honest record.

## Step 5: scan a wine list

Photograph a menu or shelf, then flag the wines you have had and those close to your favourites, with prices. This is the feature most likely to make the app stand out. Do not rank the list or name a top pick until step 6 passes.

## Step 6: bring the score back

The web app shows an expected score since 2026-12-30, at the owners' request. The rule in `web/app/expect.ts` was replaced the same day. Every guess is worked out from earlier ratings only, so nothing extra is stored.

A guess has two parts:

1. What drinkers in general add to or take from their own average for a wine of this age, colour, ageing style, place and grape. These points are in `web/app/crowd.json`.
2. What your own ratings say. Each rating moves the guess for wines that share the producer, place, grape, ageing style or age. Age counts more between wines of the same colour. If you love young wines, your ratings turn the crowd's pattern around.

| Reds, points against a drinker's own average | Under 1 year | 3 | 5 | 10 to 12 | 17 to 24 |
|---|---:|---:|---:|---:|---:|
| Crowd | -0.18 | 0.02 | 0.15 | 0.37 | 0.43 |

The ageing style is read from the name. Against wines that state none, young wines get -0.43, crianza -0.32, reserva 0 and gran reserva +0.19. An older reserva still gains from its age.

The settings come from [X-Wines](https://github.com/rogerioxavier/X-Wines), 21 million public ratings under CC0. `scripts/tune_expected_score.py` learns the crowd's points from most drinkers, tunes on 350 others and checks on 1,200 more. The owners' 40 ratings were not used. They were looked at only afterwards.

| Test | Expected score, off by | Average, off by | Ranking accuracy |
|---|---:|---:|---:|
| 1,200 other drinkers, 50 guesses each | 0.90 | 0.99 | 0.66 |
| Same drinkers, first rule | 1.00 | 0.99 | 0.53 |
| Owners, in the order wines were added, 30 guesses | 1.41 | 1.44 | 0.49 |
| Owners, first rule, same 30 | 1.55 | 1.44 | 0.41 |
| Owners, hiding one wine at a time, 40 guesses | 1.38 | 1.38 | 0.49 |

So the new rule is better for most people, and better than the first rule for the owners. It is not yet proven better than their average. Many of their wines share one date, so the order is by number. `node scripts/try-expect.ts` in `web/` repeats the owners' rows. Do not change the settings to improve them. Judge the rule on new ratings.

Using the crowd's score for the exact wine instead of its place and grape would help most: off by 0.83 and ranking 0.74 for the same 1,200 drinkers. That needs a source for the score of each wine, and none was found on 2026-12-30:

- The AI web lookup gave a score with a source for 7 of 10 wines. The pass mark was 8 with none wrong. One of the 7 may be another producer's wine, and three had a wrong number of ratings or the wrong year. All sources were Vivino, whose terms forbid automated reading. Do not build this.
- X-Wines may be used, but it holds only about 6 of the 40 wines.

Show a verdict such as "love it" only when all three hold:

- Ranking accuracy is at least 0.65, and its 90% interval stays above 0.50.
- The average error is at least 10% lower than always guessing that person's mean.
- The app shows "right on N of M" next to the result for always saying yes.

The cut-offs are a judgement. A method that truly scores 0.65 passes the interval test about half the time at 40 tastings and about 86% of the time at 100 (approximate).

An AI that reads the full rating history was tested on 2026-12-30 and failed with two models. Each guessed all 40 wines from the other 39, without web search. The rules were fixed before the first call.

| 40 guesses, `node scripts/try-ai.ts` in `web/` | gpt-5.4-mini, off by | Ranking accuracy | gpt-6.1-terra, off by | Ranking accuracy |
|---|---:|---:|---:|---:|
| Always the average | 1.38 | | 1.38 | |
| AI with the real scores | 1.43 | 0.49 | 1.36 | 0.52 |
| AI with only the average | 1.32 | 0.56 | 1.35 | 0.45 |
| AI with the scores mixed up | 1.57 | 0.45 | 1.58 | 0.44 |

The real scores had to beat both the average and no scores, by 0.2 points in the second test. They did not with either model. Do not try more models on the same 40 wines, because one will win by chance. Test again with new ratings, at about 80 wines.

## Score

| Dimension | Max | Now | Step 1 | Steps 2 to 4 | Step 5 | Step 6 |
|---|---:|---:|---:|---:|---:|---:|
| Data operations | 15 | 7 | 9 | 12 | 12 | 12 |
| Business impact | 20 | 3 | 3 | 8 | 12 | 18 |
| Business insights | 15 | 4 | 4 | 8 | 8 | 13 |
| Clarity | 15 | 5 | 10 | 13 | 13 | 13 |
| Business acumen | 15 | 6 | 9 | 11 | 11 | 13 |
| Product maturity | 20 | 8 | 9 | 16 | 18 | 18 |
| **Total** | **100** | **33** | **44** | **68** | **74** | **87** |

"Now" is the council's score. The later columns are estimates. The first pass gave 47, and the live test lowered it to 33. The gap from 87 to 95 needs a real track record and an outside user who can set the app up alone.

## Disagreements settled

| Question | Decision |
|---|---|
| Fix the cosine engine or delete it? | Delete. The fixes failed on the live data |
| Rank the wine list? | Not until step 6 passes |
| List two user ids in the policies, or add a members table? | Members table. The key becomes public and the table is small |
| Ask for a comparison between bottles? | Yes, as one optional tap, because the top scores are tied |
| Separate models per person? | Store who rated now. Separate training showed no clear gain yet |

## Not checked

- The step 2 app against the live database. The access rules passed on a local copy of its structure.
- The signed-in flow. The AI extraction was read in code and never run.
- The gallery and photo bugs. They were found by reading the code, not reproduced on a phone.

## Guest access

The step 2 migration closes it. Until then anyone with the public key can read every column, including notes and account ids. If you want a public page later, use a view with name, region and photo only.
