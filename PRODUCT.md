# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Stack

Next.js static site in `web/`, Supabase, and one Edge Function that holds the OpenAI key. Chosen in `docs/NEXT_STEPS.md`.

## Users

Two people who share one cellar and buy wine together. They mostly use the Check screen in a shop, with a bottle in one hand and a phone in the other.

## Product Purpose

Help the two of them decide which wine to buy or try. It works when both can check, save and rate a wine on their own phones without help.

## Positioning

It answers from their own bottles and ratings: "you had this, you gave it 8". For a new wine it also gives an expected score, always next to how far these guesses are usually off. It says so while they are no better than guessing the average. No love it or skip it verdict until the guesses pass the tests in `docs/NEXT_STEPS.md`.

## Capabilities and Constraints

- Login is required, because each lookup costs money.
- A wine has one rating, which the two of them give together.
- A missing price, year or rating stays empty. The app never fills in a guess.
- Later, not now: more users, each with their own cellar, who can share it or invite others.

## Evidence on Hand

The repository is public. Screens and tests use made-up wines and people, never the real cellar.

## Accessibility & Inclusion

WCAG 2.2 AA, usable by keyboard and with one hand on a phone.
